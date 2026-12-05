# Session 22: home-rich twin rows; the primorial flip in two teeth

## T1 (pre-registered): the home-rich twin rows

Twin rows h = 6n - 1 (h + 2 prime) with 35 | n (h = 210m - 1) and with 385 | n (h = 2310m - 1), h up to
200,000. Stretch: columns 6n^2 + i, -2n <= i < 2n (4n columns). Home rows: the primes 5 <= k < h dividing n.
By M1 a home row strikes column i exactly when k divides 6i + 1 or 6i - 1, the small-number pattern, the same
at every such n; the pattern has period P_H = product of the home rows, and 4n is a multiple of P_H
(P_H | n).

Statements (PROVED). The home rows strike exactly 4n (1 - prod_{k home} (1 - 2/k)) columns and leave exactly
4n prod_{k home} (1 - 2/k): with 35 | n they leave 3/7 of the stretch, with 385 | n 27/77 (each home row strikes
2 classes of i mod k, independent across the home rows by CRT, and the stretch is a whole number of periods).
The home rows never strike the columns i with 6i +- 1 free of the home rows, whatever n.

Predictions.
- The counts of columns the home rows strike and leave equal the formula at every such row: 0 mismatches.
- Of the columns the home rows leave, the other rows (k < h, k not dividing n) and row h strike all but the
  open ones; the open share of the stretch (open columns / 4n) at home-rich rows is within the spread of the
  other twin rows of the same size (per row, every row strikes 2 classes; home status does not change the
  count): the mean open share of the 35 | n rows divided by that of the other twin rows in the same h range
  lies between 0.8 and 1.25.
- Columns closed only by home rows: about the share 4n prod(1 - 2/k over the other rows) of what home rows
  strike; listed.
Refuted by: a count mismatch (a code fault); a mean open-share ratio outside [0.8, 1.25].

## T2 (pre-registered): the primorial flip in two teeth

P_s = the product of the rows 5..s (P_5 = 5, P_7 = 35, P_11 = 385, P_13 = 5005). Centre M = 6 P_s t; the
columns around M^2 are c = M^2/6 + i, members x - 2 = M^2 + 6i - 1 and x = M^2 + 6i + 1.

Statements (PROVED).
- F1 (home rows of P_s). For a row k | P_s, M^2 = 0 (mod k), so k strikes column i exactly when k divides
  6i + 1 or 6i - 1, for every t: around every centre M^2 the rows of P_s are home rows and draw the
  small-number pattern, period P_s in i.
- F2 (stripes). Fix i0 with 6 i0 +- 1 prime to P_s. A row k > s strikes (t, i0) exactly when
  36 P_s^2 t^2 = -(6 i0 + e) (mod k) for e = +1 or -1, that is t = +-r with r^2 = -(6 i0 + e)(36 P_s^2)^(-1)
  (mod k): for each e two classes of t when the right side is a nonzero square, one class (t = 0) when k
  divides 6 i0 + e, none when it is a non-square. The stripes of i0 under row k are at most 4 classes of t mod
  k, and i0 is open at t exactly when t avoids the stripes of every row k with s < k and k^2 <= M^2 + 6 i0 + 1.

The window (q, q^2]: for each prime q in [31, 20,000], s = the largest of 5, 7, 11 with 6 P_s <= q, the
centres t = 1 .. floor(q/(6 P_s)) (so M^2 <= q^2), and the home-open columns |i| <= (P_s - 1)/2 (one period
of the home pattern; 3 columns for s = 5, 15 for s = 7, 135 for s = 11). The least t with an open column
(both members prime, inside (q, q^2]).
Predictions.
- F1 and F2 agree with direct division: 0 mismatches (s = 5, 7, 11; |i0| <= 200; rows to 400; t < 120).
- Size of the least t: 1 at 90% or more of the q with s = 11 (q >= 2310; 135 columns per centre); at most 3 for
  every q >= 210; for s = 5 (q < 210, 3 columns per centre, centres t <= q/30) some q have no t at all.
- Every least t found lies far below the record's bound (q^2 - 1)/(2 P_s) (the centres used stop at q/(6 P_s)).
Refuted by: a mismatch; a q >= 210 with least t above 3 or with no t.

## T1 results (`session22.py t1`; data `s22_home.json`, log `s22_t1.out`)

2159 twin rows to 200,000; 136 with 35 | n; 15 with 385 | n: 2309, 9239, 11549, 25409, 34649, 43889, 55439,
78539, 92399, 110879, 117809, 133979, 152459, 168629, 180179.
- The columns the home rows leave equal 4n prod(1 - 2/k) at all 136 rows: 0 mismatches.
- h = 2309 (n = 385, home rows 5, 7, 11): 1540 columns; the home rows strike 1000 and leave 540 (27/77); the other
  rows strike 489 of the 540; 51 open; 111 columns closed by home rows alone. h = 180179 (n = 30030, home rows 5, 7,
  11, 13): 120,120 columns, home rows strike 84,480 and leave 35,640; other rows strike 33,963 of them; 1677 open;
  4441 closed by home rows alone. h = 43889 (n = 7315, home rows 5, 7, 11, 19): leave 9180 of 29,260, 547 open.
- Open share of the 35 | n rows against the other twin rows within 25% in h: mean ratio 1.007 (min 0.808, max
  1.565, 136 rows). Home rows alone close 4.9% of the columns they strike (largest 13.3%).
Scorecard: the formula holds exactly; the mean open-share ratio lies in [0.8, 1.25] (1.007).

What the home rows decide: a fixed share of the stretch, the same pattern at every such n (the columns i with
6i +- 1 divisible by a home row), struck for every n and leaving 4n prod(1 - 2/k) columns; the rest is left to
the other rows, which act there at their usual rate: home-rich rows open no more often than the others
(ratio 1.007).

## T2 results (`session22.py t2`; data `s22_flip.json`, log `s22_t2.out`)

- F2 (stripes) against direct division: 4,864,244 cases (s = 5, 7, 11; |i0| <= 200; rows to 400; t < 120),
  0 mismatches. F1 (home rows of P_s): 0 mismatches.
- Least t, 2252 primes q in [31, 20,000]: t = 1 at 2216 q, t = 3 at 22 q, none at 14 q (31, 37, ..., 89, all with
  s = 5: centres t <= q/30 <= 2 and 3 columns per centre).
- s = 7 (q in [211, 2309], 297 q): least t = 1 at every q; the centre 210^2 = 44100 holds twins at i = -12, -2, 5,
  17 (i = -12: 44,027/44,029; i = -2: 44,087/44,089; ...); s = 11 (q >= 2311, 1919 q): least t = 1 at every q; the centre 2310^2 = 5,336,100 holds
  14 twins in its home period (i = -177, -138, -133, -95, -80, -45, -23, -10, 3, 7, 28, 63, 103, 122).
- The record bound (q^2 - 1)/(2 P_s) is 96, 636, 6936 at the smallest q of each s; every least t is 1 or 3.
Scorecard: 0 mismatches holds; least t = 1 at 90% or more for s = 11 holds (100%); at most 3 for every q >= 210
holds (always 1); some q with s = 5 have no t holds (14 q).

## T3 (pre-registered): one centre per s

Statement (law FL, PROVED). For each prime s >= 7 let s' be the next prime. If the home period around (6 P_s)^2,
the columns 6 P_s^2 + i with |i| <= (P_s - 1)/2, holds a twin column, then every window (q, q^2] with q prime in
[6 P_s + 1, 6 P_s') holds a twin pair: the twin lies in [36 P_s^2 - 3 P_s - 1, 36 P_s^2 + 3 P_s + 1], above
6 P_s' > q (36 P_s^2 - 3 P_s > 6 P_s s' as 6 P_s > s') and below q^2 (q >= 6 P_s + 1 gives
q^2 >= 36 P_s^2 + 12 P_s + 1). So the window statement for every prime q >= 211 follows from one twin per s in
the home period around (6 P_s)^2. That period holds H_s = P_s prod_{5 <= k <= s} (1 - 2/k) home-open columns
(15, 135, 1485, 22275, 378675 for s = 7, 11, 13, 17, 19), struck only by the rows above s.
Predictions: twin columns in the period: s = 7: 1 to 10; s = 11: 5 to 40; s = 13: 40 to 300; s = 17: 400 to
3000; s = 19: 4000 to 40,000 (the home-open count times the rate at which the rows s < k <= 6 P_s leave a
column open, about (log s / log 6 P_s)^2). Refuted by a count outside its range, or a period with no twin.

## T3 results (`session22.py t3`)

| s | P_s | centre (6 P_s)^2 | home-open columns | twin columns in the period | nearest i | nearest twin pair |
|---|---|---|---|---|---|---|
| 7 | 35 | 44,100 | 15 | 4 | -2 | 44,087 / 44,089 |
| 11 | 385 | 5,336,100 | 135 | 14 | 3 | 5,336,117 / 5,336,119 |
| 13 | 5005 | 901,800,900 | 1485 | 91 | -12 | 901,800,827 / 901,800,829 |
| 17 | 85,085 | 260,620,460,100 | 22,275 | 1002 | 10 | 260,620,460,159 / 260,620,460,161 |
| 19 | 1,616,615 | 94,083,986,096,100 | 378,675 | 12,338 | -38 | 94,083,986,095,871 / 94,083,986,095,873 |

Every count lies in its pre-registered range. With law FL, the five centres give a twin pair in (q, q^2] for every
prime q from 211 to 6 P_23 = 223,092,870 (q in [6 P_s + 1, 6 P_s') for s = 7, 11, 13, 17, 19). MEASURED.

## The flip in two teeth (item 2)

Around (6 P_s t)^2 the rows of P_s are home rows and draw the small-number pattern (F1); the rows above s act on a
fixed column i0 through stripes, at most four classes of t mod k each (F2). In the window (q, q^2] the least
centre is t = 1 at every prime q from 211 to 20,000, so the flip needs no search in t: one centre per s,
(6 P_s)^2, serves every q from 6 P_s to 6 P_s' (law FL), and its home period holds 4, 14, 91, 1002, 12,338 twin
columns for s = 7..19. The record's bound (q^2 - 1)/(2 P_s) on t is never approached.

## Next

R.9.4 (OPEN), one centre per s. Statement: for every prime s >= 7 the home period around (6 P_s)^2 (columns
6 P_s^2 + i, |i| <= (P_s - 1)/2) holds a twin column. With FL it gives a twin pair in every window (q, q^2],
q >= 211. The period has H_s = P_s prod_{5 <= k <= s} (1 - 2/k) home-open columns, struck only by the rows above s,
each through two classes of i mod k. Next test: per s = 7..19, the rows above s that strike the home-open
columns of the period, by the classes of i they take (6i = -36 P_s^2 -+ 1 mod k), and how many rows a single
home-open column needs to be closed.
