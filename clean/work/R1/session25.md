# Session 25: the square difference (SD); the empty centres of level 5

## Law SD (owner) and its proof

At a centre M = 6 P t the column i = (1 - a^2)/6 (a = +-1 mod 6) has lower member
M^2 + 6i - 1 = M^2 - a^2 = (M - a)(M + a), composite for 1 <= a < M - 1: struck at every t by algebra, not by a
row's phase. (a = 1 is the centre column i = 0; at a twin row it is 36 n^2 - 1 = h(h + 2), session 21.) The upper
member M^2 + 6i + 1 is never of this form: 6i + 1 = -a^2 would need a^2 = -1 (mod 6).

The two t-independent strikes (PROVED). A member of a fixed column is f(t) = A t^2 + c with A = 36 P^2 and
c = 6i +- 1 (c = +-1 mod 6). Two identities make f composite at every t:
- a fixed prime divisor: a prime p divides f(t) for every t exactly when p divides both A and c, so p is a row of P
  dividing 6i +- 1 (F1, the home pattern; p = 2, 3 do not divide c). A prime p >= 5 not dividing A divides f(t) for
  at most 2 classes of t mod p (f mod p has degree 2), so no single prime outside P divides every f(t);
- a factorisation over the integers: A t^2 + c has non-constant integer factors exactly when -c/A is a rational
  square, i.e. (A = (6P)^2) when -c is a perfect square a^2: f(t) = (6Pt - a)(6Pt + a), the SD columns.

Correction (owner, session 26). The classification "f is composite at every t only through these two identities"
is not proved by this argument. The argument shows that no single prime outside P divides f(t) for every t; it does
not show that the classes of t struck by different primes leave some t uncovered. That is the statement that f
takes a prime value, and for a twin column both members must take prime values at the same t. The classification
is OPEN (tree, child of R.9.4). SD and the home pattern stand as the two t-independent strikes, PROVED.

Kernel: `C:/dev/primes/proofs/SquareDifference.lean`, `SquareDifference.F1`, `SquareDifference.SD`
(y + a^2 = M^2, 1 <= a, a + 2 <= M -> y not prime), `SD_centre` (M = 6 P t). Compiled alone, `lake env lean
--threads=1` on a copy with `#print axioms` (2197 MB free): first compile stopped at `dvd_sub`, `dvd_add` (an
import missing); second 13 s, exit 0, no errors or warnings; F1, SD, SD_centre depend on [propext,
Classical.choice, Quot.sound]. Lakefile target `SquareDifference` added, not a default target.

## T1 (pre-registered): SD columns and the corrected counts of sessions 22-24

SD columns of the home period of P_s: i = (1 - a^2)/6 with a = +-1 mod 6, a > 0 prime to P_s, |i| <= (P_s - 1)/2,
and 6i + 1 = 2 - a^2 prime to P_s (so that the column is home-open).
Predictions.
- SD columns are struck at every centre t: 0 exceptions for t <= 2000 at s = 5, 7, 11, 13; none is a twin.
- Counts per scale: s = 5: 1 (a = 1, i = 0); s = 7: 1 to 3; s = 11: 3 to 8; s = 13: 10 to 25; s = 17: 40 to 90;
  s = 19: 150 to 350 (about sqrt(3 P_s)/3 values of a times the share prime to P_s with 2 - a^2 also prime to P_s).
- The corrections are small: the twin counts stay the same; the session 23 first-striker counts and mean strikers
  move by under 1%; the session 24 neighbour ratio stays within 0.9..1.1.
Refuted by: an SD column open at some t; a count outside its range.

## T1 results (`session25.py t1`; log `s25_t1.out`; neighbour recount `session24.py t1sd`)

SD columns of the home period (i, a): s = 5: 1 ((0, 1)); s = 7: 1 ((0, 1)); s = 11: 5 ((0, 1), (-28, 13), (-60, 19),
(-88, 23), (-140, 29)); s = 13: 17; s = 17: 54; s = 19: 216. All on the negative side (i = (1 - a^2)/6 <= 0).
- Struck at every t <= 2000 (s = 5, 7, 11, 13), each lower member equal to (M - a)(M + a): 0 exceptions; no SD
  column is a twin at any scale.
- Corrected home-open counts per period: 3 -> 2 (s = 5), 15 -> 14, 135 -> 130, 1485 -> 1468, 22,275 -> 22,221,
  378,675 -> 378,459 (s = 7, 11, 13, 17, 19). Twin counts unchanged (4, 14, 91, 1002, 12,338).
- Session 23 corrected: mean strikers per home-open column 1.0667 -> 1.0000 (s = 7), 2.1630 -> 2.1385 (11),
  2.4949 -> 2.4782 (13), 2.8579 -> 2.8541 (17), 3.1662 -> 3.1652 (19); first strikers, e.g. s = 19: row 23
  32,932 -> 32,914, 29: 23,847 -> 23,822, 31: 20,743 -> 20,720; s = 7: row 11 2 -> 1.
- Session 24 corrected: per-centre home-open columns at levels r = 5, 7, 11, 13: 2, 14, 130, 1468 (were 3, 15, 135,
  1485); the shares of centres holding a twin are unchanged. Neighbours without SD columns: twins 289 of 1107 (0.2611),
  control 6032 of 22,706 (0.2657), ratio 0.983 (unchanged); N1, N2 0 exceptions.
- Session 22: the home-open columns per centre in the flip test were 3, 15, 135 (now 2, 14, 130); the least t is
  unchanged (an SD column is never open).
Scorecard: SD struck at every t holds; all six counts lie in their ranges; "corrections under 1%" holds at
s = 13, 17, 19 and is FALSE AS STATED at s = 7 (one of 15 columns, 6.7%; mean strikers 1.067 -> 1.000) and s = 11
(mean strikers -1.1%); the neighbour ratio within 0.9..1.1 holds (0.983).

## T2 (pre-registered): the empty centres of level 5, columns i = +-2

Centres M = 30t, t = 1..323,322 (the level-5 centres up to the window q = 9,699,667 of session 24). Column +2:
members 900t^2 + 11 and 900t^2 + 13; column -2: 900t^2 - 13 and 900t^2 - 11 (i = 0 is SD). A centre is empty
when both columns are struck. Row k >= 7 strikes the member 900t^2 + c exactly when t^2 = -c / 900 (mod k): the
stripes, 0, 1 or 2 classes of t per member, at most 4 per column (F2); rows up to 30 T + 1.
Predictions.
- Stripes against primality of the four members: 0 mismatches over all t.
- Empty centres: share between 0.90 and 0.99 of the t (session 24: 3.5% of the level-5 centres held a twin at the
  largest window, with three columns).
- No repetition beyond the stripes: for each row k from 7 to 97 and each class c of t mod k, the empty centres in
  class c match the product model (row k's own stripes decide the class's type; every other row as in the overall
  rates of the two columns), pooled by type (c struck by k on both columns, on +2 only, on -2 only, on neither)
  within three standard deviations.
Refuted by: a mismatch; a pooled type outside three standard deviations.

## T2 results (`session25.py t2`; log `s25_t2.out`)

- Stripes against primality of the four members: 0 mismatches on the t checked (t < 400 and every t = 0 mod 7:
  46,370 centres, 185,480 members). The check covered these t, not all 323,322 as pre-registered.
- 323,322 centres: column +2 open at 4566 (0.0141), column -2 open at 6771 (0.0209), both at 92; empty centres
  312,077 (0.9652; prediction 0.90..0.99 holds).
- First striker at the empty centres, column +2: row 7 89,689, 11 62,177, 17 17,855, 19 14,088, 31 13,140,
  13 12,920, 23 10,394, 29 7542; column -2: 7 90,506, 17 22,430, 11 20,994, 19 17,722, 13 16,150, 23 13,092,
  43 11,291, 29 9497.
- Repetition beyond the stripes, rows 7..97, every class of t mod k, pooled by type:

| type of the class under row k | empty observed | product model | z |
|---|---|---|---|
| struck by k on both columns | 54,262 | 54,262.0 | +0.00 |
| on +2 only | 465,259 | 465,287.3 | -0.27 |
| on -2 only | 329,995 | 330,008.3 | -0.18 |
| on neither | 6,016,178 | 6,016,136.3 | +0.09 |

  (The pooled counts sum over the rows 7..97, so each centre is counted once per row; the z uses the per-class
  binomial spread.) Prediction holds: the empty centres repeat in t exactly as the stripes and their product give.

The asymmetry of the two columns is the stripe count per row (law I2 at the square centre). Row 11: 900 = 9 and
1/900 = 5 (mod 11); column +2 needs t^2 = 0 (member 900t^2 + 11) or t^2 = 1 (900t^2 + 13): three classes of t;
column -2 needs t^2 = 10, a non-square (900t^2 - 13), or t^2 = 0 (900t^2 - 11): one class. Row 11 strikes column
+2 in 3 of 11 classes and column -2 in 1, and is the first striker of +2 three times as often (62,177 against
20,994); row 17 the reverse. Column -2 opens at 0.0209 against 0.0141.

## Findings

- SD (PROVED, kernel `SquareDifference.SD`, `SD_centre`, with `F1`): the columns i = (1 - a^2)/6 are struck at
  every centre by M^2 - a^2 = (M - a)(M + a); the home pattern (F1) and SD are the two t-independent strikes
  (fixed divisors are the rows of P dividing 6i +- 1; factorisation over the integers needs -c a perfect square).
  Whether they are the only columns struck at every t is OPEN (correction above). SD columns per period: 1, 1, 5,
  17, 54, 216 (s = 5..19).
- Level 5 after SD: two columns per centre; 96.5% of the 323,322 centres empty; the empty centres follow the
  product of the stripes in every class of t mod k for k = 7..97 (|z| <= 0.27).

## Next

R.9.4 stays OPEN. With SD removed, the home period of scale s holds H_s - SD_s columns (2, 14, 130, 1468, 22,221,
378,459), each struck at a given centre only through the stripes of the rows above s. Next test: per scale, the
columns of the period ranked by the number of stripe classes their two members carry under the
rows s < k <= 97 (I2 at the square centre: 0 to 4 classes per row), against which columns are the twins.
