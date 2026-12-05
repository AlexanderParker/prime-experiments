# Session 24: the twins' neighbours; flip back on partial primorials

## T1 (pre-registered): the two nearest home-open neighbours of each twin, s = 11, 13, 17

Period of scale s: columns 6 P_s^2 + i, |i| <= (P_s - 1)/2, members X + 6i - 1 and X + 6i + 1, X = 36 P_s^2. A twin
column i0 has no striker among the rows s < k <= R (R the root of the period). Its neighbours: the nearest
home-open columns i0 - d1 and i0 + d2. Their strikers are listed exactly (every row s < k <= R with
k | X + 6i +- 1).

Statements (PROVED).
- N1. A row k dividing d (the neighbour's distance) never strikes that neighbour: its classes for i0 + d are its
  classes for i0, and the twin is not struck.
- N2. A row k with 6d = +2 (mod k) strikes the neighbour i0 + d only on its upper member X + 6(i0 + d) + 1: the
  lower member X + 6(i0 + d) - 1 is congruent to the twin's upper member X + 6 i0 + 1, which k does not divide.
  With 6d = -2 (mod k), only on the lower member. (C9-2: these are the rows k | (6d - 2)(6d)(6d + 2).)
- Islands at a square centre. The centre X = (6 P_s)^2 is a square prime to every row k > s, so row k reaches a
  column i only if -(6i + 1) or -(6i - 1) is a nonzero square mod k; when both are non-squares, i is an island of
  row k (law I2 read at a square phase): no square centre prime to k strikes i.
Predictions.
- N1: 0 strikes of a neighbour by a row dividing its distance. N2: 0 strikes on the excluded member.
- Twins with both neighbours struck by rows whose islands contain the twin's column (each neighbour has at
  least one striker k for which i0 is an island of k): a share above that of the control (every struck home-open
  column taken as centre, its nearest home-open neighbours, the same test), the ratio between 1.1 and 2.0 summed
  over the three scales (a twin escapes the rows for which it is an island for free, so twins carry more such
  rows).
Refuted by: any N1 or N2 exception (a code fault); a ratio outside [1.1, 2.0].

## T1 results (`session24.py t1`; log `s24_t1.out`)

Twins: 14 (s = 11), 91 (13), 1002 (17); all 1107 have two home-open neighbours.
- N1: 0 strikes of a neighbour by a row dividing its distance. N2: 10 strikes of neighbours by rows with
  6d = +-2 (mod k) (rows 19: 5, 23: 2, 29: 2, 31: 1), all on the predicted member: 0 exceptions.
- Both neighbours struck by rows for which the twin's column is an island: twins 289 of 1107 (0.2611); control
  (every struck home-open column as centre) 6052 of 22,782 (0.2656); ratio 0.983, z -0.35.
- Examples (s = 17): twin i0 = -42485, neighbours i = -42487 (strikers 167 island, 13309, 117259) and -42483 (47,
  67 island); twin i0 = -42448, neighbours -42450 (12241) and -42445 (31 island, 109, 9013 island).
Scorecard: N1, N2 hold; "ratio between 1.1 and 2.0" FALSE AS STATED (0.983).

Reading. A striker of a neighbour member u' at the square centre X = (6 P_s)^2 needs -u' to be a nonzero square
mod k (X = -u'); whether the twin's own column is an island of that row is a separate residue condition, and the
two are met independently: the islands of the twin's column carry no weight on its neighbours. What does carry
weight is C9-2: rows dividing the distance never strike the neighbour (N1), rows with 6d = +-2 strike it on one
member only (N2), and every other row strikes it at 2/(k - 1) (session 23).

## T2 (pre-registered): flip back on partial primorials

Window (q, q^2] with q prime in [6 P_s + 1, 6 P_s'), s = 11, 13, 17. Levels r: the primes 5 <= r < s. Centres
(6 P_r t)^2, t >= 1, whose home period (members within 3 P_r of the centre) lies in (q, q^2]. Around each, the
rows of P_r are home rows (F1); its home-open columns number H_r = 3, 15, 135, 1485 for r = 5, 7, 11, 13.

Statements (PROVED). (a) The window statement at q holds when the home period of one centre of one level holds a
twin pair (FL with P_r in place of P_s: the period lies in (q, q^2] by the choice of t). (b) The periods of one
level are disjoint: consecutive centres differ by (6 P_r)^2 (2t + 1) > 6 P_r.
Predictions, at q = the largest prime below 6 P_s' (the most centres) and at q = the smallest prime above 6 P_s.
- Centres per level at the largest q: s = 17 (q near 9.7 x 10^6): r = 5 about 3.2 x 10^5, r = 7 about 4.6 x 10^4,
  r = 11 about 4200, r = 13 about 320; s = 13 (q near 5.1 x 10^5): about 17,000, 2400, 220; s = 11 (q near 30,000):
  about 1000, 140.
- Share of centres whose period holds a twin: r = 5: 0.01 to 0.05; r = 7: 0.05 to 0.30; r = 11: 0.4 to 0.95;
  r = 13: above 0.9.
- Independence: at each level, the consecutive pairs (t, t + 1) with both periods empty match the product of the
  local empty shares (blocks of consecutive t) within three standard deviations.
Refuted by: a share outside its range; a pair count outside three standard deviations.

## T2 results (`session24.py t2`; data `s24_levels.json`, log `s24_t2.out`)

| s | q | level r | centres | with a twin | share | consecutive both empty (obs / exp, z) |
|---|---|---|---|---|---|---|
| 11 | 2311 | 5 | 76 | 11 | 0.145 | 56 / 54.9 (+0.30) |
| 11 | 2311 | 7 | 11 | 9 | 0.818 | 0 / 0.3 (-0.58) |
| 11 | 30,029 | 5 | 995 | 92 | 0.092 | 816 / 815.5 (+0.04) |
| 11 | 30,029 | 7 | 142 | 83 | 0.585 | 25 / 24.3 (+0.15) |
| 13 | 30,047 | 5 | 996 | 92 | 0.092 | 817 / 816.5 (+0.04) |
| 13 | 30,047 | 7 | 143 | 84 | 0.587 | 25 / 24.2 (+0.18) |
| 13 | 30,047 | 11 | 13 | 13 | 1.000 | 0 / 0.0 |
| 13 | 510,481 | 5 | 16,993 | 871 | 0.051 | 15,217 / 15,224.0 (-0.18) |
| 13 | 510,481 | 7 | 2427 | 950 | 0.391 | 912 / 902.1 (+0.42) |
| 13 | 510,481 | 11 | 220 | 218 | 0.991 | 0 / 0.0 (-0.14) |
| 17 | 510,529 | 5 | 16,994 | 871 | 0.051 | 15,218 / 15,225.0 (-0.18) |
| 17 | 510,529 | 7 | 2428 | 951 | 0.392 | 912 / 901.8 (+0.43) |
| 17 | 510,529 | 11 | 221 | 219 | 0.991 | 0 / 0.0 (-0.14) |
| 17 | 510,529 | 13 | 17 | 17 | 1.000 | 0 / 0.0 |
| 17 | 9,699,667 | 5 | 323,219 | 11,231 | 0.035 | 299,622 / 299,702.4 (-0.57) |
| 17 | 9,699,667 | 7 | 46,174 | 13,119 | 0.284 | 23,744 / 23,637.8 (+1.00) |
| 17 | 9,699,667 | 11 | 4197 | 4054 | 0.966 | 4 / 5.9 (-0.80) |
| 17 | 9,699,667 | 13 | 322 | 322 | 1.000 | 0 / 0.0 |

Scorecard: centre counts hold at every level (323,219, 46,174, 4197, 322 at q = 9,699,667; 16,993, 2427, 220 at
510,481; 995, 142 at 30,029). The shares hold at the largest q (0.035, 0.284) and for r = 13, and are FALSE AS
STATED elsewhere: r = 5 at 0.145, 0.092, 0.051 above 0.05 at q <= 510,529; r = 7 at 0.818, 0.585, 0.391 above 0.30;
r = 11 at 0.966 to 1.000 above 0.95 (the ranges were set for the largest window, and the share falls as the window
rises). Independence holds at every level (largest |z| 1.00).

## What the window statement needs (item 2)

PROVED: (a) a twin pair in the home period of one centre of one level r < s gives the window statement at q;
(b) the periods of one level are disjoint; (c) the levels nest: a centre of level r' > r is the centre of level r
with t multiplied by P_r'/P_r, and its home period of P_r' contains the home period of P_r around the same centre.
So the window statement at q fails only if every period of every level inside (q, q^2] is empty.
MEASURED: at q = 9,699,667 the levels hold 11,231, 13,119, 4054 and 322 centres with a twin; the share of a level
falls as the window rises (r = 5: 0.145 at q = 2311 to 0.035 at 9.7 x 10^6); empty periods of consecutive centres
occur together at the product of their shares, at every level: the centres of one level are independent, as the
scales were in session 23.

## Next

R.9.4 stays OPEN (one twin per scale in the period around (6 P_s)^2). The partial levels add, per window, a number
of independent centres that grows as q/(6 P_r). Next test: the empty centres themselves, at the level where the
share is lowest (r = 5, 3 home-open columns): for an empty centre, which rows above 5 strike its three columns,
and whether the striking rows of empty centres repeat in t (stripes of F2) beyond the product of the stripes.
