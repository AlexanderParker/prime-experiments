# Session 6 (2026-11-22): the uniform coordinate, offsets no row can reach, runs of empty stretches

Script: `session6.py` (modes `x`, `islands`, `free`, `census`, `ext`, `gap2`); census data
`s6_census.txt` (row h, E(h) for every prime row 5..30,000). Kernel statements for this round: `GearColumnX.lean`, `GearColumnXCheck.lean`, kernel-checked 2026-11-24 (clean compile, standard axioms, no sorry); round-5 kernel now checked: `GearColumnGen.lean`,
`GearColumnGenCheck.lean`, `GearColumnPairClasses.lean` (standard axioms, no sorry).

## Round-5 kernel, now checked

The two exhaustive checks (periods 35 and 143) went to their own file, `GearColumnGenCheck`,
with the strike evaluated as a Boolean on natural numbers (`strB`) and carried back to
`Struck` by `struck_nat_iff`. Compiled one file at a time: `GearColumnGenCheck` (420 s),
`GearColumnGen` (216 s), `GearColumnPairClasses` (85 s). Axioms of all 18 names: propext,
Classical.choice, Quot.sound. C9 (generator, sparse run), C10 (stretch length), the residue
form, and C8 for every class (5, 7, 11, 13 included) are in the kernel.

## Deliverable 1. The uniform coordinate. PROVED, kernel `struck_x`

Law X. Put x = 6p + 1. For every prime row k >= 5 and every integer p:

  row k strikes p  <=>  x = 0, 1 or 2 (mod k).

Rows 2 and 3: row 2 strikes p <=> x = 1 (mod 12); row 3 strikes p <=> x = 1 (mod 18)
(kernel statements `struck_two_x`, `struck_three_x`).

Argument: the three numbers row k looks at are 6p - 1 = x - 2, 6p = x - 1, 6p + 1 = x, three
consecutive integers. k is prime to 6, so k | p exactly when k | x - 1. Row k strikes exactly
when it divides one of the three consecutive integers x - 2, x - 1, x. Check: rows 2..400,
p in [-2000, 2000), 0 mismatches.

In x the teeth are the same three consecutive residues for every row; the column c_h of the
p-coordinate is gone (it was 6^-1 mod h, the image of x = 0 and x = 2 under p = (x - 1)/6). A
gear column is the triple x - 2, x - 1, x with x - 1 = 6p; it is open when x - 2, x and
(x - 1)/6 are prime.

The laws in x (positions step by 6 in x: p -> p + d is x -> x + 6d):

| law | in p | in x |
|---|---|---|
| C2 three teeth | p = 0, +-c_h (mod h) | x = 0, 1, 2 (mod k), every row |
| C3 window law | no row with h^2 <= 6p + 1 strikes p | x - 2, x, (x - 1)/6 prime <=> no prime k <= sqrt(x) has x mod k in {0, 1, 2}, and x != 1 (mod 12), (mod 18) |
| C4 struck run | window ((q + 1)/6, q] in one struck run | every x = 1 (mod 6) in (q + 2, 6q + 1] has x mod k in {0, 1, 2} for a row k <= sqrt(6q + 1), or x = 1 (mod 12) or (mod 18) |
| C9 generator | h divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2) | two strikes of row k at x and x + 6d: 6d is within 2 of a multiple of k |
| C5 one row alone | rows >= 11 never strike neighbours | 6 within 2 of a multiple of k: k = 5, 7 only |
| gap lemmas | row >= 17 never at p, p + 2; row >= 11 at p - 2, p + 2 only for 11, 13, 23 | 12 within 2 of a multiple of k: k = 5, 7, 11, 13; 24: k = 5, 11, 13, 23 |
| C8 pairs | the table of L(h, k) | unchanged; every entry is read off C9 |
| C6 stretch law | 6p -+ 1 = h m | stretch(h) is x in [h^2, h'^2); a new strike of row h has x = h m or x - 2 = h m, m prime, h < m, h m < h'^2 |
| C7 map | open <=> open below h and not in N_h | the same, with N_h = {x : x or x - 2 = h m} |
| C10 stretch length | (h' - h)(h' + h)/6 | the x-range [h^2, h'^2) in steps of 6 |
| residue form | k divides (h^2 + 6i - 2)(h^2 + 6i - 1)(h^2 + 6i) | offset i: x = h^2 + 6i; row k strikes it <=> h^2 + 6i mod k in {0, 1, 2} (kernel statement `struck_offset`) |

C2, C5, the gap lemmas and C9 become one sentence: row k strikes x and x + 6d for some x
exactly when 6d is within 2 of a multiple of k.

## Deliverable 2. Offsets no row can reach. PROVED, kernel `island_exact`

Prior art in the project (lookup "island", card island_witness objects 5, 7): the two-tooth
island, offsets from the q^2 column that no gear 5..B strikes at any q (B = 7: i = 5, 10, 12,
17 mod 35). Here: the three-tooth version, in the stretch frame.

Law I. Row k >= 5, offset i of a stretch (position s_h + i, x = h^2 + 6i). Row k reaches
offset i in the stretch of some prime row h != k exactly when one of -6i, 1 - 6i, 2 - 6i is a
nonzero square mod k. So the offsets row k never reaches are the i for which a = -6i (mod k)
starts a run a, a + 1, a + 2 of three consecutive residues that are each 0 or a non-square.

Argument: h != k is prime, so h^2 mod k is a nonzero square r. By X, row k strikes offset i
exactly when r + 6i is 0, 1 or 2, that is r is one of -6i, 1 - 6i, 2 - 6i. If none of the three
is a nonzero square, no row h ever gives a strike (`island_unreachable`). If one is, r = c^2
with c != 0, and every row h = c (mod k) strikes it (`island_reachable`); a prime row h in that
class above k exists by Dirichlet's theorem (prior art, Mathlib
`Nat.forall_exists_prime_gt_and_eq_mod`), so the rule is exact both ways (`island_exact`).

The lists (rule against a direct sweep of h^2 mod k over the primes h < 10^5: 0 mismatches;
kernel `island_lists`):

| row | islands i (mod row) | a = -6i | count |
|---|---|---|---|
| 5 | none | | 0 |
| 7 | 5 | 5 | 1 |
| 11 | 10 | 6 | 1 |
| 13 | 10, 12 | 5, 6 | 2 |
| 17 | 2, 4 | 5, 10 | 2 |
| 19 | 1, 17 | 12, 13 | 2 |
| 23 | 8, 12, 16 | 19, 20, 21 | 3 |
| 29 | 2, 8 | 10, 17 | 2 |
| 31 | 12, 17, 21, 24 | 11, 21, 22, 29 | 4 |
| 37 | 4, 21, 28, 34 | 13, 17, 18, 22 | 4 |
| 41 | 5, 9, 16, 23, 32, 39 | 11, 12, 13, 26, 27, 28 | 6 |
| 43 | 9, 10, 17, 24, 40 | 18, 26, 27, 28, 32 | 5 |
| 47 | 3, 16, 17, 24, 25, 32 | 29, 38, 39, 43, 44, 45 | 6 |

The owner's hand check holds: row 5 none, row 7 i = 5, row 11 i = 10. Row 5 has none because
its non-squares and zero are {0, 2, 3}, which never hold three consecutive residues mod 5. A
run of four zero-or-non-square residues a..a + 3 gives two neighbouring islands (rows 23, 41, 43,
47: a = 19..21 at 23). Every three-tooth island is a two-tooth island of the same row (13 rows,
0 exceptions): the third tooth x - 1 only removes islands, and it removes all of row 5's.

Combined over rows 7..B (CRT on the lists; kernel `island_B11`, `island_B13`):
- B = 7: i = 5 (mod 7), one class in 7.
- B = 11: i = 54 (mod 77), one class in 77.
- B = 13: i = 285, 439 (mod 1001), two classes in 1001.

Free island: an island offset of the stretch of h (for B) that rows 2, 3, 5 leave open at that
h and that no row in (B, h] strikes. By X, C3 and the lists it is an open gear column. The
script asserts this for every one found.

Results, every stretch of rows 17..5000 (663 stretches):

| B | empty stretch with a free island | stretches with no free island | last row with none |
|---|---|---|---|
| 7 | 0 | 165 | 4931 |
| 11 | 0 | 497 | 4999 |
| 13 | 0 | 609 | 4999 |

Share of stretches holding a free island, by band of rows:

| rows | 17-99 | 100-499 | 500-999 | 1000-1999 | 2000-2999 | 3000-3999 | 4000-5000 |
|---|---|---|---|---|---|---|---|
| B = 7 | 0.316 | 0.457 | 0.589 | 0.719 | 0.843 | 0.883 | 0.899 |
| B = 11 | 0.000 | 0.143 | 0.123 | 0.215 | 0.307 | 0.317 | 0.345 |
| B = 13 | 0.000 | 0.086 | 0.041 | 0.067 | 0.118 | 0.100 | 0.076 |

Mean free islands per stretch at B = 7 rises 0.42, 0.73, 1.14, 2.06, 3.00, 3.66, 4.66. The
prediction "the share rises with h for B = 7, 11, 13" holds for B = 7. It is FALSE AS STATED for
B = 11 (0.143 then 0.123) and B = 13 (0.086 then 0.041, and 0.118, 0.100, 0.076 from row 2000).
Mechanism: an island class of B = 13 covers 2/1001 of the offsets against 1/7 for B = 7, so it
gives about 0.07 times as many candidates. Each candidate escapes only two fewer rows (11 and
13 can no longer strike it), and the share of candidates that survive those two rows is
(8/11)(10/13) = 0.56. So the number of free B = 13 islands is about 0.07 / 0.56 = 0.025 times
the number for B = 7, which puts it near 0.1 per stretch at rows 4000..5000 (measured 0.08). At
that level the share is set by the stretch lengths of the band, not by h.

## Deliverable 3. Runs of empty stretches

Law R. PROVED, kernel `gc_fail_stretch_empty`. For q >= 185: if GC_q fails,
every stretch the window holds is empty, the two end pieces included. A full stretch of row h
lies in the window exactly when q + 2 < h^2 and h'^2 <= 6q + 7. Argument: the stretches
partition the positions (law W, session 5). GC_q fails exactly when no position of the window
is an open gear column, and each piece is a set of window positions.

So the full stretches inside the window form a run of F(q) consecutive empty stretches, where
F(q) is the number of consecutive prime pairs h < h' with q + 2 < h^2, h'^2 <= 6q + 7.

F(q) >= 4 for every q >= 185. PROVED by the construction plus prime spacing:
- Let p_j be the prime below the first row of the window, so q >= p_j^2 - 2.
- F(q) >= 4 needs five consecutive primes past p_j inside the window. That holds whenever
  p_{j+5}^2 <= 6 p_j^2 - 5.
- Checked for every prime 13 <= p_j <= 2,199,931: 0 violations. The largest p_{j+5}/p_j is
  2.385, at p_j = 13 (sqrt 6 = 2.449).
- Above 2,010,760 there is a prime in (x, x(1 + 1/16597)) (prior art: Schoenfeld 1976), so
  p_{j+5}/p_j < 1.001 there.
- Values: F = 4 at q = 185 and 191, 7 at 500, 9 at 1009, 23 at 7553, 71 at 10^5, 194 at 10^6,
  535 at 10^7, 1487 at 10^8.

Consequence. GC_q fails at some q >= 185 only if at least four consecutive stretches are empty,
and at least F(q) of them, a number that grows like sqrt q / log q. So GC_q for every
q >= 185 follows from one statement on the stretches alone:

  OPEN: no four consecutive prime rows h >= 17 all have empty stretches.

Census to row 30,000 (three-tooth machine on positions 0..150,110,020, each row acting from its
square; gated against direct primality for every p in [31, 200000)):
- 127,639 open gear columns.
- 34 empty stretches: 17, 19, 29, 31, 37, 71, 83, 101, 107, 127, 137, 149, 191, 197, 227,
  229, 239, 277, 461, 541, 641, 827, 1031, 1091, 1301, 1427, 1481, 1487, 1877, 1997, 2237,
  2381, 3467, 6791. Only one beyond row 5000: 6791 (gap 2).
- Runs of consecutive empty stretches: 27 of length 1, 2 of length 2 ([17, 19], [227, 229]),
  1 of length 3 ([29, 31, 37]). None of length 4 or more. Prediction held.
- Gap to the next prime: 2 in 26, 4 in 5, 6 in 3.
- Smallest E(h) by band: 0 up to 8000; 3 on [8000, 16000); 4 on [16000, 30000].

GC_q from the census: no two consecutive open gear columns a < b with a >= 31 have b >= 6a.
The largest b/a is 2.19, at 47 -> 103. So GC_q is MEASURED for every q in
[185, 150,110,020], 0 exceptions, which extends the earlier 10^8 by a separate instrument.

Gap 2. The 25 empty stretches with h' = h + 2 to row 5000 are 17, 29, 71, 101, 107, 137, 149,
191, 197, 227, 239, 461, 641, 827, 1031, 1091, 1301, 1427, 1481, 1487, 1877, 1997, 2237, 2381,
3467; to row 30,000 add 6791. Their residues, against all 123 gap-2 rows 17..5000:

| mod | h^2 among the 25 empty | h^2 among all 123 gap-2 rows |
|---|---|---|
| 7 | 1: 11, 2: 8, 4: 6 | 1: 49, 2: 56, 4: 18 |
| 11 | 1: 2, 3: 6, 4: 5, 5: 6, 9: 6 | 1: 27, 3: 30, 4: 15, 5: 28, 9: 23 |
| 13 | 1: 4, 3: 5, 4: 2, 9: 4, 10: 5, 12: 5 | 1: 21, 3: 22, 4: 9, 9: 23, 10: 24, 12: 24 |

They share no class: every nonzero square class mod 7, 11 and 13 occurs among the 25. The
24 distinct triples (h^2 mod 7, 11, 13) repeat only at (2, 5, 1), for 1481 and 2237. The null
prediction holds. The residues every gap-2 row must have are the only ones these rows share:
- h = 5 (mod 6);
- h != 5 (mod 7), so h mod 7 is in {1, 2, 3, 4, 6};
- h != 9 (mod 11);
- h != 11 (mod 13);
- in short, h + 2 is prime.

Two lean departures from the gap-2 base, too few rows to be read as a law:
- h^2 = 4 (mod 7) in 6 of 25, against 18 of 123.
- h = 29 (mod 30) in 3 of 25, against 39 of 123.

Next test: R.8.1, the statement "no four consecutive empty stretches". Take the three-run
29, 31, 37 and the two-runs (17, 19) and (227, 229). For each, find which rows strike the
positions of the next stretch that rows 2, 3, 5 leave open, and why those rows cannot all line
up again on four consecutive stretches.
