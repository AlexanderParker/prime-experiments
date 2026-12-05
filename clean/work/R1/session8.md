# Session 8: load-bearing closures as members, and the covering condition (R.8.1.3)

Date 2026-11-24. Script `session8.py` (modes `t1`..`t4`). Coordinates as in session 7: position p,
x = 6p + 1, stretch of row h is h^2 <= x < h'^2 (h' the next prime), members 6p - 1 = x - 2,
p, 6p + 1 = x. Frame: rows 2, 3, 5, 7. Frame-open: p odd, 3 does not divide p, x mod 5 and
x mod 7 outside {0, 1, 2}. Load-bearing closure: a frame-open p of an empty stretch h struck by
exactly one row k in 11..h.

## Scorecard

| test | prediction | result |
|---|---|---|
| T1 | six empty stretches rest on one load-bearing closure: 17, 29, 101, 107, 149, 227 | holds |
| T1 | common residues of the three survivor sets: mod 7 none, mod 11 {5}, mod 13 none | holds |
| T2 | unstruck members prime; struck member k^(a+1) q^b, b <= 1, q >= h' | holds, 236 closures, 0 exceptions; PROVED |
| T2 | owner: m prime and m > h | holds in 232 of 236; FALSE AS STATED at 4, all with k^2 dividing the member |
| T2 | k^2 instances only at k = 11, 13, 17 and only with k^2 < h' | holds: (277, 11), (1091, 11), (2381, 11), (6791, 17) |
| T3 | one shared row between neighbouring stretches: 11, stretches 31 and 37 | holds |
| T3 | C9 at every shared pair | holds (forced: both positions struck by k) |
| T4 | frame-open offsets 8, about 12, 13 at h = 17, 19, 29 | 8, 12, 13 |
| T4 | unstruck offsets 103, 107, 137 (17 and 19), 283 (29) | holds |
| T4 | every frame-open offset has at least 3 possible strikers | FALSE AS STATED: three offsets have 2 |
| T4 | refutation trigger: an offset with a single possible striker | none |

## T1. Corrections to the session-7 record

- The empty stretches resting on exactly one load-bearing closure are six: 17 (row 11, p = 53),
  29 (row 23, p = 157, x = 943 = 23 x 41; its other frame-open position 143 is struck by 11 and
  13), 101 (row 37), 107 (row 13), 149 (row 13), 227 (row 59, p = 8663). Session 7 dropped 29.
- Survivors of the stretches after the runs: S23 = {103, 107, 137}, S41 = {283},
  S233 = {9067, 9203, 9277, 9413, 9433}. Residue sets of x:

  | modulus | S23 | S41 | S233 | common to all three |
  |---|---|---|---|---|
  | 7 | 3, 4, 6 | 5 | 3, 4, 6 | none |
  | 11 | 3, 5, 9 | 5 | 3, 4, 5, 8, 10 | 5 |
  | 13 | 4, 6, 8 | 9 | 7, 8, 10, 11 | none |

  The restatement "no residue of x mod 7, 11 or 13 is common to all three survivor sets" is
  FALSE AS STATED at mod 11: x = 643, 1699, 56479 are all 5 (mod 11). Exact form: mod 7 and
  mod 13 no residue is common to the three sets; mod 11 exactly the residue 5 is.

## T2. Load-bearing closures as members

### Law M (PROVED for every row h >= 11)

Let p be frame-open in the stretch of row h and struck by exactly one row k with 11 <= k <= h.

1. k divides exactly one member: k | p and k | 6p -+ 1 give k | 1; k | 6p - 1 and k | 6p + 1
   give k | 2.
2. Every prime factor q != k of every member satisfies q >= h'. The members are prime to 2 and 3
   (p odd, 3 does not divide p, 6p -+ 1 prime to 6), prime to 5 and 7 (frame-open), and a prime
   11 <= q <= h other than k dividing a member would be a second striker (law X).
3. Every member is below h'^2 (6p + 1 < h'^2 in the stretch).
4. So each of the two members k does not divide is a product of primes >= h' below h'^2:
   it is prime.
5. The struck member is k^(a+1) q^b with b <= 1 and q a prime >= h' (b >= 2 gives a member
   >= h'^2). So the cofactor m is k^a q or k^a.
6. m is a prime > h exactly when k^2 does not divide the struck member. k^2 dividing it with
   b = 1 needs k^2 h' <= member < h'^2, so k^2 < h': for k = 11 only rows with h' > 121.

A load-bearing closure is therefore a near gear column: two of p, 6p - 1, 6p + 1 are prime and
the third is k times a prime >= h' (or k^2 times such a prime, or a power of k).

### Census: all 236 load-bearing closures of the 34 empty stretches

- Unstruck members: 472 of 472 prime.
- Cofactor shapes: m = q prime >= h' in 232; m = k q in 4; m = k^a alone in 0.
- The four with k^2 dividing the struck member (owner's prediction FALSE AS STATED there):

  | stretch | p | row | struck member | k^2 < h' |
  |---|---|---|---|---|
  | 277 | 12967 | 11 | 6p + 1 = 11^2 x 643 | yes (121 < 281) |
  | 1091 | 198823 | 11 | 6p + 1 = 11^2 x 9859 | yes |
  | 2381 | 945857 | 11 | p = 11^2 x 7817 | yes |
  | 6791 | 7688893 | 17 | 6p + 1 = 17^2 x 159631 | yes |

- Struck member: 6p + 1 in 95, 6p - 1 in 82, p in 59.
- Row h's own new strike is one of these closures at 19 (6p - 1 = 19 x 23), 229 (229 x 233) and
  277 (277 x 281): there m = h', the next prime.

### Shared rows across the runs (T3)

| run | load-bearing (p, row) per stretch |
|---|---|
| [17, 19] | 17: (53, 11); 19: (67, 13), (73, 19) |
| [29, 31, 37] | 29: (157, 23); 31: (163, 11), (173, 17), (227, 29); 37: (233, 11), (257, 23), (263, 19), (277, 11) |
| [227, 229] | 227: (8663, 59); 229: (8753, 29), (8783, 151), (8867, 83), (8887, 71), (8893, 229), (8963, 11), (8983, 13) |

Neighbouring stretches share a load-bearing row once: row 11, stretch 31 to 37.

| row | p -> p + d | d | x mod 11 | 6d mod 11 |
|---|---|---|---|---|
| 11 | 163 -> 233 | 70 | 0 -> 2 | 2 |
| 11 | 163 -> 277 | 114 | 0 -> 2 | 2 |

C9 holds at both, as it must: row k strikes x and x + 6d exactly when 6d = t2 - t1 (mod k) with
t1, t2 in {0, 1, 2} the teeth hit, and here the teeth are 0 then 2. Inside the run [29, 31, 37]
row 11 is load-bearing three times (163, 233, 277; 233 and 277 on the same tooth, d = 44 = 0 mod
11) and row 23 twice (157 in stretch 29, 257 in stretch 37, d = 100, teeth 0 -> 2, 6d = 2 mod 23).
The runs [17, 19] and [227, 229] share no load-bearing row.

## T4. Offsets from h^2: the covering condition

### Statement (PROVED from X and C3)

Let h = h1 < h2 < h3 < h4 be consecutive prime rows, h5 the next. Write every position of the four
stretches as x = h^2 + 6j, 0 <= j < (h5^2 - h^2)/6, and let r(j) be the row of j's stretch (the
largest hi with hi^2 <= x). The four stretches are all empty exactly when for every frame-open
offset j there is a prime k with 11 <= k <= r(j) and

  h^2 mod k in {-6j, 1 - 6j, 2 - 6j} (mod k).

The frame-open offsets are fixed by h^2 mod 1260 (C11). The residue h^2 mod k is 0 for k = h and
a nonzero square for 11 <= k < h and for k = h2, h3, h4. Row k is a possible striker of offset j
when one of its three needed residues is allowed (a nonzero square, or 0 for k = h); law I says
it is impossible exactly when j is an island of k relative to h^2.

### Worked: h = 17 (rows 17, 19, 23, 29), 8 frame-open offsets

Actual residues: 17^2 = 3 (mod 11), 3 (mod 13), 0 (mod 17), 4 (mod 19), 13 (mod 23), 28 (mod 29).

| j | p | stretch | needed h^2 mod k (k = 11, 13, 17, 19, 23, 29) | actual strikers | possible |
|---|---|---|---|---|---|
| 5 | 53 | 17 | 11: 3,4,5; 13: 9,10,11; 17: 4,5,6 | 11 | 2 (11, 13) |
| 19 | 67 | 19 | 11: 7,8,9; 13: 3,4,5; 17: 5,6,7; 19: 0,1,2 | 13 | 3 |
| 25 | 73 | 19 | 11: 4,5,6; 13: 6,7,8; 17: 3,4,5; 19: 2,3,4 | 19 | 2 (11, 19) |
| 55 | 103 | 23 | 11: 0,1,2; 13: 8,9,10; 17: 10,11,12; 19: 12,13,14; 23: 15,16,17 | none | 3 |
| 59 | 107 | 23 | 11: 0,9,10; 13: 10,11,12; 17: 3,4,5; 19: 7,8,9; 23: 14,15,16 | none | 4 |
| 89 | 137 | 23 | 11: 5,6,7; 13: 0,1,12; 17: 10,11,12; 19: 0,17,18; 23: 18,19,20 | none | 4 |
| 95 | 143 | 29 | 11: 2,3,4; 13: 2,3,4; ... | 11, 13 | 4 |
| 109 | 157 | 29 | 11: 6,7,8; 13: 9,10,11; 17: 9,10,11; 19: 11,12,13; 23: 13,14,15; 29: 13,14,15 | 23 | 4 |

What closing 103, 107, 137 would need (allowed residues only):
- 103: 17^2 = 1 (mod 11), or 9, 10 (mod 13), or 16 (mod 23).
- 107: 9 (mod 11), or 10, 12 (mod 13), or 7, 9 (mod 19), or 16 (mod 23).
- 137: 5 (mod 11), or 1, 12 (mod 13), or 17 (mod 19), or 18 (mod 23).

Row 17 can strike none of the three: it is row h, with residue 0, and none needs 0.

### Worked: h = 19 (rows 19, 23, 29, 31), 12 frame-open offsets

Actual residues: 9 (11), 10 (13), 4 (17), 0 (19), 16 (23), 13 (29), 20 (31). Unstruck: 103, 107,
137. One actual striker: 67 (13), 73 (19), 157 (23), 163 (11), 173 (17), 227 (29). Possible
strikers 2 at j = 77 (p = 137: rows 11 at residue 1, 17 at 15 or 16); 3 to 7 elsewhere.
Closing them would need: 103: 3, 4 (mod 13), 15, 16 (mod 17), 18 (mod 23); 107: 4, 5 (mod 11),
4 (mod 13), 8, 9 (mod 17), 18 (mod 23); 137: 1 (mod 11), 15, 16 (mod 17).

### Worked: h = 29 (rows 29, 31, 37, 41), 13 frame-open offsets

Actual residues: 5 (11), 9 (13), 8 (17), 5 (19), 13 (23), 0 (29), 4 (31), 27 (37), 21 (41).
Unstruck: 283 only (j = 143). One actual striker: 157 (23), 163 (11), 173 (17), 227 (29),
233 (11), 257 (23), 263 (19), 277 (11), 8 of the 12 struck offsets. Possible strikers 4 to 8.
Closing 283 would need one of: 1 (mod 11), 1 (mod 13), 9 (mod 17), 16, 17 (mod 19), 16, 18
(mod 23), 10 (mod 31), 30 (mod 37), 4, 5 (mod 41): 8 possible rows, every one off by its residue.
29 to 41 is the run of four with the fewest openings to row 30,000.

### Single strikers

- Single actual striker: 4 offsets of 8 at h = 17, 6 of 12 at h = 19, 8 of 13 at h = 29.
- Single possible striker: none in the three unions. The fewest possible strikers is 2, at
  p = 53 and 73 (h = 17) and 137 (h = 19).

## Where the line stands

R.8.1 OPEN: no four consecutive prime rows h >= 17 all have empty stretches. Written as the
covering condition above, a run of four is a choice of residues h^2 mod k (k = 11..h4) that hits,
for every frame-open offset, one of that offset's needed residues. Next test (R.8.1.4): for
h = 17, 19, 29 with the run's stretch lengths fixed, count the residue vectors (nonzero squares
mod each k < h, 0 at h, the frame class mod 1260 fixed) that satisfy the covering condition,
by backtracking over the offsets with the fewest possible strikers first. Zero covering vectors
at a given gap pattern would make that pattern impossible for every h with it.
