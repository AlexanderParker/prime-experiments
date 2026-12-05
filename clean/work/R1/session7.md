# Session 7: anatomy of the empty runs and the small-row frame (R.8.1.1, R.8.1.2)

Date 2026-11-22. Script `session7.py` (modes `anatomy`, `frame`, `four`, `lone`). Coordinates:
position p, x = 6p + 1; offset i = p - s_h inside the stretch of row h, s_h = (h^2 - 1)/6, so
x = h^2 + 6i. Row k >= 5 strikes p exactly when x = 0, 1, 2 (mod k) (law X); the three members are
x - 2 = 6p - 1, x - 1 = 6p, x = 6p + 1.

## Pre-registered (copied from TREE.md, R.8.1.1 and R.8.1.2)

R.8.1.1. Closing rule: offset i of stretch h is closed by row k exactly when h^2 + 6i = 0, 1, 2
(mod k); the first closer is the least prime >= 7 dividing (x - 2)(x - 1)x, on a member k m with
every prime of m >= k. Predictions: 0 mismatches; rows 7, 11, 13 close at least 70% of the
positions of each empty stretch; every first closer k > 13 in an empty stretch is lone; no
survivor of the stretches after the runs sits at the row-7 island i = 5 (mod 7). Second test:
every one of the 34 empty stretches to row 30,000 has at least one load-bearing closure
(a frame-open position struck by exactly one row 11..h); at most 5 empty stretches carry
row h's own new strike.

R.8.1.2. F1: 16 open classes per 210, p = 7, 13, 17, 23 (mod 30) and p = 2, 3, 4, 5 (mod 7), gap
word palindromic, summing to 210, longest gap >= 13. F2: the frame word of stretch h is the
window of length L at s_h mod 210, a function of h^2 mod 1260 (18 classes, all met); as a
function of h^2 mod 210 alone FALSE AS STATED (instance 11, 59). Run of four at rows
17, 19, 23, 29: about 9 frame-open positions, the unstruck ones exactly 103, 107, 137.

## Scorecard

| prediction | result |
|---|---|
| closing rule, 0 mismatches | holds: 158 positions, 0 mismatches |
| rows 7, 11, 13 close >= 70% of each empty stretch | FALSE AS STATED: stretch 29 (1 of 2), 37 (4 of 6), 229 (28 of 42); pooled 60/85 = 0.706 |
| every first closer k > 13 in an empty stretch is lone | FALSE AS STATED: 13 instances, first stretch 227, p = 8627, rows 37 and 191 |
| no survivor at the row-7 island | FALSE AS STATED: 107, 9067, 9277 (i = 5 mod 7) |
| every empty stretch has a load-bearing closure | holds: 34 of 34 |
| at most 5 empty stretches carry row h's new strike | holds: 3 (19, 229, 277) |
| F1: 16 classes, rule, palindrome, longest >= 13 | holds; longest 33 |
| F2 over h^2 mod 1260 | holds: 18 classes, 0 mismatches, every prime row 11..30,000 |
| F2 over h^2 mod 210 alone | FALSE AS STATED, as predicted: instance h = 11, 59 |
| run of four at 17: about 9 frame-open, unstruck = 103, 107, 137 | 8 frame-open; unstruck exactly 103, 107, 137 |

## 1. Anatomy of the empty runs

### The closing rule

Row k closes offset i of stretch h exactly when (h^2 mod k) + 6i is 0, 1 or 2 (mod k). The whole
closing pattern of a stretch is therefore fixed by the vector of residues h^2 mod k, 7 <= k <= h:
each row k lays its three teeth at the offsets i = 6^(-1)(j - h^2) (mod k), j = 0, 1, 2. PROVED
(law X with x = h^2 + 6i; kernel statement `struck_offset`). Checked against direct division on
all 158 positions below: 0 mismatches.

The first closer of a position is the least prime k >= 7 dividing one member; that member is
k m with m free of primes below k (the position is open under 2, 3, 5 and under every row below
k). For the 25 first closers k > 13 in the seven empty stretches of the three runs, m is prime in 23
and m = 23^2 or 31 x 103 in the other two (both at k = 17, stretch 229).

### The runs, position by position

Open under rows 2, 3, 5 means p = 7, 13, 17, 23 (mod 30); in x, x = 7, 31 (mod 36) and x = 3, 4
(mod 5). Columns: p, offset i, x, first closer k, the member it divides, every closer among 7..h.

Run [17, 19] and the stretch after it (23):

| stretch | p | i | x | first | member | all closers |
|---|---|---|---|---|---|---|
| 17 | 53 | 5 | 319 | 11 | x = 11 x 29 | 11 |
| 19 | 67 | 7 | 403 | 13 | x = 13 x 31 | 13 |
| 19 | 73 | 13 | 439 | 19 | x - 2 = 19 x 23 | 19 |
| 19 | 77 | 17 | 463 | 7 | p = 7 x 11 | 7, 11 |
| 19 | 83 | 23 | 499 | 7 | x - 2 = 7 x 71 | 7 |
| 23 | 97 | 9 | 583 | 7 | x - 2 = 7 x 83 | 7, 11 |
| 23 | **103** | 15 | 619 | none | | |
| 23 | **107** | 19 | 643 | none | | |
| 23 | 113 | 25 | 679 | 7 | x = 7 x 97 | 7 |
| 23 | 127 | 39 | 763 | 7 | x = 7 x 109 | 7 |
| 23 | 133 | 45 | 799 | 7 | p = 7 x 19 | 7, 17, 19 |
| 23 | **137** | 49 | 823 | none | | |

Run [29, 31, 37] and the stretch after it (41):

| stretch | p | i | x | first | member | all closers |
|---|---|---|---|---|---|---|
| 29 | 143 | 3 | 859 | 11 | p = 11 x 13 | 11, 13 |
| 29 | 157 | 17 | 943 | 23 | x = 23 x 41 | 23 |
| 31 | 163 | 3 | 979 | 11 | x = 11 x 89 | 11 |
| 31 | 167 | 7 | 1003 | 7 | x - 2 = 7 x 11 x 13 | 7, 11, 13, 17 |
| 31 | 173 | 13 | 1039 | 17 | x - 2 = 17 x 61 | 17 |
| 31 | 187 | 27 | 1123 | 11 | p = 11 x 17 | 11, 17, 19 |
| 31 | 193 | 33 | 1159 | 13 | x - 2 = 13 x 89 | 13, 19 |
| 31 | 197 | 37 | 1183 | 7 | x = 7 x 13^2 | 7, 13 |
| 31 | 203 | 43 | 1219 | 7 | p = 7 x 29 | 7, 23, 29 |
| 31 | 217 | 57 | 1303 | 7 | p = 7 x 31 | 7, 31 |
| 31 | 223 | 63 | 1339 | 7 | x - 2 = 7 x 191 | 7, 13 |
| 31 | 227 | 67 | 1363 | 29 | x = 29 x 47 | 29 |
| 37 | 233 | 5 | 1399 | 11 | x - 2 = 11 x 127 | 11 |
| 37 | 247 | 19 | 1483 | 13 | p = 13 x 19 | 13, 19 |
| 37 | 253 | 25 | 1519 | 7 | x = 7^2 x 31 | 7, 11, 23, 31, 37 |
| 37 | 257 | 29 | 1543 | 23 | x - 2 = 23 x 67 | 23 |
| 37 | 263 | 35 | 1579 | 19 | x - 2 = 19 x 83 | 19 |
| 37 | 277 | 49 | 1663 | 11 | x - 2 = 11 x 151 | 11 |
| 41 | **283** | 3 | 1699 | none | | |
| 41 | 287 | 7 | 1723 | 7 | p = 7 x 41 | 7, 41 |
| 41 | 293 | 13 | 1759 | 7 | x - 2 = 7 x 251 | 7 |
| 41 | 307 | 27 | 1843 | 7 | x - 2 = 7 x 263 | 7, 19 |

Run [227, 229] and the stretch after it (233): 20, 42 and 62 positions open under 2, 3, 5;
listed in full by `session7.py anatomy`. First closers: stretch 227 {7: 10, 11: 4, 13: 1, 19: 1,
23: 2, 37: 1, 59: 1}; stretch 229 {7: 18, 11: 6, 13: 4, 17: 5, 19: 3, 29: 1, 47: 1, 71: 1, 83: 1,
151: 1, 229: 1}; stretch 233 {7: 25, 11: 10, 13: 7, 17: 1, 19: 2, 23: 2, 29: 1, 31: 1, 37: 2,
43: 1, 53: 1, 59: 1, 67: 1, 127: 1, 193: 1} and 5 survivors. Stretch 229 holds row 229's own new
strike p = 8893, x - 2 = 229 x 233 (law C6 with m = h'), and it is the only closer of that position.

### Load-bearing closures (all 34 empty stretches to row 30,000)

A closure is load-bearing when the position is frame-open (rows 2, 3, 5, 7 leave it) and exactly
one row 11..h strikes it: deleting that one row opens the position.

- Every empty stretch has at least one: 34 of 34.
- Six empty stretches rest on exactly one (corrected in session 8; 29 was dropped here): 17 (row 11
  at p = 53), 29 (row 23 at p = 157, x = 23 x 41), 101 (row 37), 107 (row 13), 149 (row 13),
  227 (row 59 at p = 8663, x = 59 x 881).
- The load-bearing share of the frame-open positions falls with h: 1.00 at 17 and 19, 0.17 at
  101, 0.10 at 227, 0.09 at 6791; 236 of 1692 pooled (0.139).
- Row h's own new strike (C6) is load-bearing in 3 empty stretches: 19 (p = 73), 229 (p = 8893),
  277. Of the 42 rows whose new strike falls on a frame-open position not struck by 11..h-, 3
  have an empty stretch.

### Why the stretch after each run opens

A survivor is a frame-open position with x mod k outside {0, 1, 2} for every row 11 <= k <= h, so
its three members have no prime factor up to h; inside the stretch (x < h'^2) that makes all three
prime, and the only rows that could strike it are its own members, all larger than h.

| stretch | p | i | x | x mod 7, 11, 13 | i mod 7, 11, 13 | island offset |
|---|---|---|---|---|---|---|
| 23 | 103 | 15 | 619 | 3, 3, 8 | 1, 4, 2 | none |
| 23 | 107 | 19 | 643 | 6, 5, 6 | 5, 8, 6 | row 7 |
| 23 | 137 | 49 | 823 | 4, 9, 4 | 0, 5, 10 | row 13 |
| 41 | 283 | 3 | 1699 | 5, 5, 9 | 3, 3, 3 | none |
| 233 | 9067 | 19 | 54403 | 6, 8, 11 | 5, 8, 6 | row 7 |
| 233 | 9203 | 155 | 55219 | 3, 10, 8 | 1, 1, 12 | row 13 |
| 233 | 9277 | 229 | 55663 | 6, 3, 10 | 5, 9, 8 | row 7 |
| 233 | 9413 | 365 | 56479 | 3, 5, 7 | 1, 2, 1 | none |
| 233 | 9433 | 385 | 56599 | 4, 4, 10 | 0, 0, 8 | none |

Corrected in session 8 (the earlier "share no residue" was loose). Per modulus, the residues of
x common to all three survivor sets S23, S41, S233: mod 7 none (S23 = S233 = {3, 4, 6}, S41 =
{5}); mod 11 the residue 5 (643, 1699, 56479); mod 13 none. Five of nine sit at an island offset of row 7 or 13; the share expected from the
island sizes alone is 1 - (3/4)(4/5)(7/8) = 0.475, so 4.3 of 9.

Stretch 23 opens around the frame's mirror point 105: 103 and 107 are 105 -+ 2, the two ends of
the frame's shortest gap (104..106), and stretch 23 (positions 88..139) contains the whole
symmetric block 74..136 of the frame word (gaps 29, 3, 29).

The run [29, 31, 37] followed by 41 is the run of four with the fewest openings to row 30,000:
one, at p = 283 (13 frame-open positions in the four stretches).

## 2. The small-row frame (rows 2, 3, 5, 7)

### F1: the frame word

Row 7's teeth in p are 0, +-1 (mod 7) (6^(-1) = -1 mod 7), the same as row 5's (6^(-1) = 1
mod 5). The frame leaves the 16 classes

17, 23, 37, 47, 53, 67, 73, 103, 107, 137, 143, 157, 163, 173, 187, 193 (mod 210),

exactly p = 7, 13, 17, 23 (mod 30) and p = 2, 3, 4, 5 (mod 7). PROVED (C2 for rows 5, 7; rows 2, 3
strike p = 0; CRT); count 2 (5 - 3)(7 - 3) = 16 as `count_machine` gives.

Gap word (struck runs after each open class, starting after 17):

5, 13, 9, 5, 13, 5, 29, 3, 29, 5, 13, 5, 9, 13, 5, 33   (sum 194; 194 + 16 = 210).

It is a palindrome: the frame is mirror-symmetric about 0 (`open_neg`) and so also about 105.
The longest gap, 33, is the run -16..16 around the origin: the positions open under 2, 3, 5 near
0 are +-7 and +-13, and 7 = 0, 13 = -1 (mod 7) are row 7's teeth, so row 7 closes all four. The
two 29s (74..102 and 108..136) flank the shortest gap 3 (104..106) at the mirror point 105.
Rows 5 and 7 alone give 8 (C8 reproduced).

### F2: the frame word of a stretch

The frame word of stretch h is the window W[r, r + L) of the periodic frame word, with
r = s_h mod 210 = ((h^2 mod 1260) - 1)/6 and L = (h' - h)(h' + h)/6 (C10, a multiple of 4).
PROVED: 6 s_h = h^2 - 1, so s_h mod 210 is fixed by h^2 mod 1260 and conversely.

The start r takes exactly 18 values for prime rows h >= 11: h^2 = 1 (mod 4) always, h^2 mod 9 in
{1, 4, 7}, h^2 mod 5 in {1, 4}, h^2 mod 7 in {1, 2, 4}, and CRT gives 3 x 2 x 3 = 18 classes of
h^2 mod 1260; every class is met by infinitely many prime rows (published step: Dirichlet 1837,
on a unit class mod 1260 squaring to it). In the residues of r: r even; r mod 3 any; r = 0, 3
(mod 5); r = 0, 4, 6 (mod 7). Test: every prime row 11..30,000, frame word against the window,
0 mismatches; all 18 classes met.

| h^2 mod 1260 | r | frame-open offsets below 60 |
|---|---|---|
| 1 | 0 | 17, 23, 37, 47, 53 |
| 109 | 18 | 5, 19, 29, 35, 49, 55 |
| 121 | 20 | 3, 17, 27, 33, 47, 53 |
| 169 | 28 | 9, 19, 25, 39, 45 |
| 289 | 48 | 5, 19, 25, 55, 59 |
| 361 | 60 | 7, 13, 43, 47 |
| 421 | 70 | 3, 33, 37 |
| 529 | 88 | 15, 19, 49, 55 |
| 541 | 90 | 13, 17, 47, 53 |
| 589 | 98 | 5, 9, 39, 45, 59 |
| 709 | 118 | 19, 25, 39, 45, 55 |
| 781 | 130 | 7, 13, 27, 33, 43, 57 |
| 841 | 140 | 3, 17, 23, 33, 47, 53 |
| 949 | 158 | 5, 15, 29, 35 |
| 961 | 160 | 3, 13, 27, 33 |
| 1009 | 168 | 5, 19, 25, 59 |
| 1129 | 188 | 5, 39, 45, 59 |
| 1201 | 200 | 27, 33, 47, 57 |

So the gap patterns a stretch can have are exactly the 18 families of windows W[r, r + L), r in
the list above, L the stretch length; no other start occurs. Offset 0 (x = h^2) is always struck
(row 2: s_h = 0 mod 4). The longest struck lead-in is 27 positions (h^2 = 1201 mod 1260), then 19
(709) and 17 (1). As a function of h^2 mod 210 alone: FALSE AS STATED. h^2 mod 210 fixes r mod 35
only, and each of its 6 classes allows three starts r, r + 70, r + 140; instance h = 11 and
h = 59, both h^2 = 121 (mod 210), s_11 = 20, s_59 = 580 = 160 (mod 210).

### The run of four at the smallest row

For q >= 185 the window's first full stretch is row 17, and F(185) = 4: rows 17, 19, 23, 29,
positions 48..159, length 112, start r = 48. The frame leaves 8 positions open there, with the
full frame gaps 13, 5, 29, 3, 29, 5, 13 between them (lead-in 5, tail 2). The rows that would
have to strike them, among 11..h of their stretch:

| stretch | p | x | strikers among 11..h | |
|---|---|---|---|---|
| 17 | 53 | 319 | 11 | x = 11 x 29 |
| 19 | 67 | 403 | 13 | x = 13 x 31 |
| 19 | 73 | 439 | 19 | x - 2 = 19 x 23 |
| 23 | 103 | 619 | none | members 103, 617, 619 all prime |
| 23 | 107 | 643 | none | members 107, 641, 643 all prime |
| 23 | 137 | 823 | none | members 137, 821, 823 all prime |
| 29 | 143 | 859 | 11, 13 | p = 11 x 13 |
| 29 | 157 | 943 | 23 | x = 23 x 41 |

Rows 11, 13, 19, 23 close five; the other three could be struck only by rows 103, 107, 137 or
their members, none of which acts before position s_103 = 1768. Three of the eight frame-open
positions of the run are open gear columns, all in stretch 23, two of them at 105 -+ 2.

## Where the line stands

R.8.1 OPEN: no four consecutive prime rows h >= 17 all have empty stretches. MEASURED to row
30,000 (longest run 3; the closest run of four, 29..41, has one opening). The frame gives every
stretch's struck/open word from h^2 mod 1260 and L; an empty run is a run whose frame-open
positions are all closed by rows 11..h, and every empty stretch measured rests on load-bearing
closures (5 of 34 on a single one). Next test: the load-bearing rows of consecutive stretches.
Row k can be load-bearing at p in stretch h and at p + d in the next only when
k | (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2) (C9); measure, for the runs [17, 19], [29, 31, 37],
[227, 229], which load-bearing pairs across neighbouring stretches share a row and at which d,
and whether a run of four would need a row to carry two load-bearing strikes closer than C9
allows.
