# Session 90, line S: the maps that go up

PRE-REGISTRATION (written before the check script ran)

Frame of sessions 87 to 89. A turn pair {u, 2 - u}: columns k_u and -k_u, numbers -u and u - 2; its size is |k_u|.
Arrows of u: the rows of 2 - u. An upward map sends a turn pair to one at a larger column. A blocker of the image is
NAMED when the map says which smaller pair it is a row of, or gives a condition every blocker meets beyond dividing
the number; otherwise UNNAMED.

Part 1 (carry). Predictions.
- C1 (B1): 2 - s u = s (2 - u) + 12 k_s and k_(s u) = k_s + s k_u; in columns the new partner is the carry of the old
  partner shifted by -2 k_s. A row of s never blocks 2 - s u; a row r not on s blocks it iff u = 2/s (mod r). An arrow
  r of u stays an arrow of s u iff r | k_s. Multipliers |s|, |u| < 600: 0 exceptions.
- C2: along a progression of carries v = v0 + M m, the rows that never block 2 - u v are exactly the rows of u and
  the rows of M not dividing 2 - u v0; every other row blocks in exactly one class of m mod r. Prediction: the
  question "some s and pair keep the partner's blockers off a whole class of carries" holds only for those rows.
  0 exceptions over u, v0, M small.
Part 2 (product). Predictions.
- C3 (B2): (2 - u)(2 - u') = (2 - u u') + 72 k_u k_u'; an arrow r of u is an arrow of u u' iff r | k_u'; a common
  arrow is never kept. 0 exceptions.
Part 3 (cubic steps). Predictions.
- C4 (B3): f(u) = u (3 - 2u)^2, 2 - f = (2 - u)(2u - 1)^2, k_(3-2u) = -2 k_u, k_f = 144 k^3 - 3k; every row of both
  image numbers is a row of the pair at column k or at column -2k; the image is never a twin pair for k != 0.
  0 exceptions.
- C5 (B4): the level step column n -> 36 n^3 - 3 n; g(u) = (1 + u)(2 - u)^2 - 1; image numbers T(X) -+ 1 with
  T(X) - 1 = 1 mod (X + 1)^2, T(X) + 1 = -1 mod (X - 1)^2; no row of X^2 - 1 on them; every row on them = +-1 mod 9;
  no row with X = -2..2 mod p. Columns |n| <= 300: 0 exceptions.
- C6 (B5): the level image of column 2n is column 2m, m the square image of column n. 0 exceptions.
- C7 (B6): over the twin columns n <= 3000 the next-level numbers: every row dividing T(X) - 1 is 1 mod (X + 1)^2 or
  lies below the root only when the number is composite; printed as examples.
Part 4. Predictions.
- C8 (a): a twin image's two rows are larger than every number of a smaller pair. 0 exceptions (twin columns to
  20,000).
- C9 (c): "every blocker of a level image of a twin pair walks back to that twin pair" predicted FALSE AS STATED;
  instance predicted: column 2 (11, 13) -> 1691 = 19 * 89, 19 -> 17 only.
Refuted by any exception.

Whether the kernel laws decide these, before working them: `partner_index`, `partner_never` (K49) decide B1's
blocker rule (at x = -u) and the rows of s; `carry_mirror` (K48) the column form; `linear_live` (K37) gives one strike
per row along a linear family and so decides one direction of C2; `T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one`,
`step_coprime`, `orbit_coprime`, `band` (K37, K38) decide the square step at X = 12k and the named conditions of the
level step; `pock_row`, `pock_order`, `prime_of_large_factors`, `size_left`, `size_right` (K41) decide the left-leg
witness statement. New: the kept-arrow rule in multiplier form, the converse of C2, the turn-pair reading of the two
cubic steps and B5, and Part 4.

STATUS. Every pre-registered statement was decided. The six facts of the manager's pre-check (B1..B6) are confirmed;
B4's class +-1 (mod 9) is session 76's written proof, checked here on 148 rows. Two statements are FALSE AS STATED,
both as predicted: a progression of carries keeping off a row that is neither on u nor on its modulus (1.3), and "a
blocker of a level image walks back to its base pair" (4.3(c)). The four upward maps sort into two kinds:
- the carry, the product and the square step name a row of a smaller pair on every image, so they never make a twin
  pair from a twin pair;
- the level step names only exclusions and congruences, and its twin images exist (column 1 -> column 33, (197, 199)).
Between "new rows only" and "single rows" stands the witness of session 80. Kernel: `LineSK51Up`, 6 theorems.

## Part 1. The carry on a turn pair, one row s first

### 1.1 Pre-registration and the kernel laws

Above. `partner_index` and `partner_never` (K49, at x = -u) decide the blocker rule; `carry_mirror` (K48, at s = 0)
decides the column form; `linear_live` (K37) gives one direction of 1.3. The kept-arrow rule in multiplier form and
the converse of 1.3 are new.

### 1.2 Where the new partner sits, and who blocks it. PROVED (`carry_arrow`, `partner_index`, `partner_never`, `carry_mirror`)

For a multiplier s = 1 - 6 k_s and a turn pair {u, 2 - u}, the image is {s u, 2 - s u}.
- Numbers: 2 - s u = s (2 - u) + 12 k_s. The new right number s u - 2 is s times the old one, shifted by -12 k_s.
- Columns: k_(s u) = k_s + s k_u. The new partner column -k_(s u) is the carry of the old partner column -k_u
  (k_s - s k_u), shifted by -2 k_s. As an offset from k_s it is -s k_u - 2 k_s. The carried pair is symmetric about
  k_s (the mirror of index s, session 87); the turn pair is symmetric about 0, and the difference is the shift
  -2 k_s.
- Blockers of 2 - s u:
  - a row of s never (`partner_never`);
  - a row r not on s iff u = 2/s (mod r) (`partner_index` with w = 1/s);
  - a row of 2 - u stays a blocker iff r | k_s (`carry_arrow`), and otherwise moves to the class 2/s.
C1: |s|, |u| < 600, 13,400 pairs, rows to 37: 0 exceptions.

### 1.3 Can a class of carries keep the blockers away? PROVED in exact form (`progression_rows`, from `linear_live`)

Along a progression of carries v = v0 + M m (m any integer), a row r never blocks 2 - u v iff
- r divides u, or
- r divides M and not 2 - u v0.
Every other row blocks exactly once per period r. Argument: 2 - u (v0 + M m) = -(u M) m + (2 - u v0), linear in m,
and `linear_live` strikes when r does not divide u M; when r | M the value is constant mod r.

The question as I posed it, "some row s and some pair keep the partner's blockers off a whole class of carries", read
for a row on neither u nor M, is FALSE AS STATED. Instance: u = 1 (home), M = 6, v0 = 1, r = 5: v = 7 gives
2 - 7 = -5.
- Counterpoint: the rows of u and the rows of M with r not dividing 2 - u v0 are kept away for the whole progression.
- Adjudication: refuted for every other row; the exact form above is PROVED.
What is left after `linear_live`: which m escape every row up to the root of 2 - u v. That is a sieve on one linear
family. That such m exist infinitely often for 2 - u v alone is Dirichlet 1837; the image pair's other number u v is
composite whenever |u| > 1 and |v| > 1.
C2: 0 exceptions.

### 1.4 In arrows

- Kept: the arrows r of u with r | k_s.
- Lost: the arrows of u with r not dividing k_s, among them every common arrow of u and s (`common_arrow_lost`).
- New: the rows r of 2 - s u that are not on 2 - u; each meets the class u = 2/s (mod r) and nothing else.
- Named blockers of the image: every row of the left number -s u (rows of s and of u: smaller pairs), the exclusion
  of s's rows from the right number, the kept arrows.
- Unnamed: the new arrows.

## Part 2. The turn of a product

### 2.1 Pre-registration

Above.

### 2.2 The rule. PROVED (`carry_arrow`, `common_arrow_lost`; the identity by algebra)

(2 - u)(2 - u') = (2 - u u') + 72 k_u k_u', in columns k_((2-u)(2-u')) = k_(2 - u u') - 12 k_u k_u'.
- An arrow r of u is an arrow of u u' iff r | k_u' (u' = 1 mod r).
- An arrow common to u and u' is never an arrow of u u'.
- Rows of u or u' are never arrows of u u'.
- New arrows: rows of 2 - u u' on neither 2 - u nor 2 - u'.
C3: 0 exceptions. The image {u u', 2 - u u'} is the carry of {u, 2 - u} by u' (Part 1). Part 2 reads it against the
product of the two partners, which is itself a multiplier at the shifted column.

### 2.3 Old law or new

The kept rule is session 87's ladder rule in another arrangement. Rows with r | k_p stay put because multiplying an
index by p* = 1 (mod r) leaves it fixed mod r. In session 88's terms, the arrow r of u is the row blocking home about
the index 1/u at r, and u' = 1 (mod r) leaves that index fixed. New here: the offset identity 72 k_u k_u' and the loss
of common arrows.

### 2.4 Named and unnamed

- Named: the rows of u and u' (absent from the right number, present on the left), the kept arrows, and the lost
  common arrows.
- Unnamed: the new arrows.

## Part 3. The two cubic steps

### 3.1 Pre-registration and what K37 to K41 decide

- `T_sub_two`, `T_add_two` at X = 12k decide the square step's numbers.
- `T_sub_one`, `T_add_one`, `step_coprime`, `orbit_coprime`, `band` decide the level step's named conditions.
- `pock_row`, `pock_order`, `prime_of_large_factors`, `size_left`, `size_right` decide the left-leg witness.
The turn-pair reading adds the positions (columns and multipliers), the two-sided carry reading, the arrows, and B5.

### 3.2 The square step. PROVED (`square_step`; K37 `T_sub_two`, `T_add_two`)

f(u) = u w^2 with w = 3 - 2u.
- 2 - w = 2u - 1, so {w, 2 - w} is the turn pair at column k_w = -2 k_u.
- 2 - f = (2 - u)(2 - w)^2, and f sits at column 144 k^3 - 3k.
- Its left number is -f = (T(12 k) - 2)/2, and 2 - f = (T(12 k) + 2)/2: K37's two factorisations at X = 12k, halved.
- In 88's terms the image is the two-sided carry of the pair at column k by (w^2, (2 - w)^2): forward cofactor -u,
  backward cofactor u - 2.
- Every row of -f is a row of u or of w; every row of f - 2 is a row of 2 - u or of 2 - w. Every blocker is named:
  the pairs at columns k and -2k.
- The arrows of f (rows of 2 - f) are arrows of u and of w, so the walk from the image (session 89) lands on the
  walks from the pairs at k and -2k.
- For k != 0, |w| >= 11 and -f is composite, so the image is never a twin pair.
C4: |k| <= 400, 0 exceptions. Examples: column 1 (5, 7) with column -2 (13, 11) gives column 141: 845 = 5 * 13^2,
847 = 7 * 11^2. Column 5 (29, 31) with column -10 gives column 17985: 107909 = 29 * 61^2, 107911 = 31 * 59^2.

### 3.3 The level step in turn-pair form. PROVED (`level_column`, `level_multiplier`; K37, K38; session 76 written)

Column n -> 36 n^3 - 3n (X = 6n -> T(X)). On multipliers u = 1 - X: g(u) = (1 + u)(2 - u)^2 - 1 = 1 - T(1 - u), and
2 - g = (3 - u) u^2 - 1 = T(1 - u) + 1. The image numbers are T(X) - 1 and -(T(X) + 1).

Named conditions on a row p of the image:
1. Not a row of X - 1 or X + 1 (`step_coprime`).
2. Not a row of any earlier level of its orbit, and a row of one level is on no later level (`orbit_coprime`).
3. p = +-1 (mod 9); at level k of the orbit of 3t, p = +-1 (mod 3^(k+1)) (session 76, written; prior art Dickson,
   the cyclic cubic of conductor 9).
4. X is not -2..2 (mod p) (`band`).
5. T(X) - 1 = 1 (mod (X + 1)^2) and T(X) + 1 = -1 (mod (X - 1)^2) (`T_sub_one`, `T_add_one`). So for p | T(X) - 1,
   (X - 2)(X + 1)^2 = -1 (mod p) and 2 - X is a square mod p. For p | T(X) + 1, X + 2 is a square mod p (session 80,
   the squares layer).
The exact unnamed remainder: p | T(X) - 1 iff X (mod p) is one of the three roots of y^3 - 3y - 1, and p | T(X) + 1
iff it is one of the three roots of y^3 - 3y + 1. Conditions 1 to 5 say which rows have roots and which rows are
excluded. Nothing names which columns fall on the roots. Rows of other smaller pairs are not excluded: column 2,
(11, 13), goes to column 282 with 1691 = 19 * 89, and 19 is a row of column 3's pair (17, 19).
C5: |n| <= 300 for the identities and congruences, |n| <= 60 for the rows (148 rows): 0 exceptions. Examples: column
1 -> 33, (197, 199); column 2 -> 282, 1691 = 19 * 89 and 1693 prime; column 3 -> 963, 5777 = 53 * 109 and 5779 prime;
column 7 -> 12327, 73961 prime and 73963 = 37 * 1999.

### 3.4 The two steps at two scales. PROVED (`level_column`)

36 (2n)^3 - 3 (2n) = 2 (144 n^3 - 3n): the level image of column 2n is column 2m, where m is the square image of
column n. Both come from the one number T(12 n):
- the square image (column m) holds (T(12n) -+ 2)/2, every row named;
- the level image (column 2m) holds T(12n) -+ 1, new rows only.
C6: 0 exceptions.

### 3.5 From a twin pair, in arrow form

Base: X - 1 = L and X + 1 = R both rows. Image numbers N = T(X) - 1 = (X - 2) R^2 + 1 and N' = T(X) + 1 =
(X + 2) L^2 - 1; the image pair is {g, 2 - g} with -g = N and 2 - g = N'.
- K: neither L nor R divides N or N' (`step_coprime`); N = 1 (mod R^2) and N' = -1 (mod L^2) (`T_sub_one`,
  `T_add_one`).
- K (`pock_row`, `pock_order`, `prime_of_large_factors`, `size_left`): if some a has a^(N-1) = 1 (mod N) and
  gcd(a^((N-1)/R) - 1, N) = 1, every row of N is 1 (mod R^2), above the root, and N is a single row.
- W: conversely a primitive root serves when N is prime. The right number likewise with a Lucas sequence and L
  (prior art Lehmer, Morrison; `size_right` K).
- Arrows: when N is a row, N* = -N and its arrows are the rows of N* - 2 = -N'. When N' is a row, its arrows are the
  rows of N. So the arrows of a member of the image are the rows of the other number, each meeting conditions 1 to
  5 of 3.3. A witness for the other number puts them all in one class mod L^2 or R^2 above the root, so that number
  is a single row and the arrow is the twin arrow.
C7: twin columns n <= 3000, both congruences, 0 exceptions. In the first ten twin columns the next left number is
prime at n = 1, 7, 23 and the right at n = 1, 2, 3, 18; where a number is composite its rows are not 1 mod (X + 1)^2
(no witness).

## Part 4. The statement left

### 4.1 Pre-registration

Above.

### 4.2 The four maps, one line each

- Carry by s (|s|, |u| > 1): left number -s u carries the named rows of s and u; right number: rows of s excluded,
  kept arrows named, new arrows unnamed. Twin to twin: never. From home (u = 1) the image is {s, 2 - s}, the walk's
  reverse.
- Product: the same map read against (2 - u)(2 - u'); the same blockers. Twin to twin: never.
- Square step (k != 0): every blocker named, the pairs at columns k and -2k. Twin to twin: never.
- Level step: exclusions (base, earlier levels), the classes +-1 mod 3^(k+1), the band, the two square congruences;
  the root classes unnamed. Twin to twin: yes, column 1 -> 33.

### 4.3 Candidates

(a) PROVED. A twin image's two rows are its own numbers 6N -+ 1, larger in absolute value than every number of a
pair at a smaller column. So a row of a smaller pair on an image makes it not a twin pair, and a map that names such a
row on every image (carry and product with |s|, |u| > 1, square step with k != 0) never yields a twin pair. A map that
yields a twin pair leaves the rows of that image unnamed by smaller pairs. C8: twin columns to 20,000, 0 exceptions.

(b) PROVED, with the precision below. The level step is such a map: it yields twin pairs, and the rows of its twin
images are new. It names no row of a smaller pair. Its non-twin images may hold rows of smaller pairs outside its
orbit (1691 = 19 * 89, 19 on column 3). Between "new rows only" and "single rows" stands the witness:
- N is a single row iff a witness a exists for the single prime R;
- N' is a single row iff a Lucas witness exists for L (session 80).
The construction stops there, OPEN: a construction, from the column alone, of a witness that serves for a twin base
pair. Session 80: none found for general t; closed forms only on the power-of-2 families.

(c) "Every blocker of a level image of a twin pair walks back to that twin pair." FALSE AS STATED. Instance: column 2,
(11, 13), goes to 1691 = 19 * 89; the only arrow of 19 is 17, and 19's walk ends on (17, 19). C9: 64 blockers from
twin bases to column 59, of which 5 walk back: 89 and 1693 (column 2), 379 and 1583 (column 5), 307 (column 10). The count 64 is of rows up to the sieve bound 3 * 10^6; all rows give 71, and none of the 7 extra walks back.
- Counterpoint: the laws in hand speak of s, not of s* - 2.
  - `step_coprime` and `orbit_coprime` keep s off the base and the earlier levels.
  - Class 3 gives s* = 1 (mod 9) (s* = 1 mod 3), so s* - 2 = -1 (mod 9), which names no row.
- Adjudication: refuted. No proved law ties the rows of s* - 2 to the base pair or the level. The statement that would
  tie them: "for a row s on T(X) -+ 1, some row of s* - 2 lies on X^2 - 1 or on an earlier level". It is FALSE AS
  STATED by the same instance (17 is on neither 11 * 13 nor the orbit of 12). The relation between s* - 2 and X stays
  OPEN with no candidate law.

(d) My own. PROVED (`level_column`, `square_step`). The square step and the level step are the two halves of one
number T(12n): the square image (column m) is (T(12n) -+ 2)/2, the level image (column 2m) is T(12n) -+ 1. The same
cube puts its square factors on the first, fully named, and leaves the second with new rows only. In the turn-pair
frame the level step is the only one of the four maps whose image numbers carry no base factor identically
(T(X) - 1 = (X - 2)(X + 1)^2 + 1).

### 4.4 The twin statement in this form

- Equal form: for every Q there is a row s above Q such that the carry of home by s, {s, 2 - s}, is a twin pair. This
  is session 89's 4.2 (the upward arrow) read as an upward map from home.
- Stronger form: the level step sends infinitely many twin pairs to twin pairs. Over a twin base this asks for both
  witnesses of 3.5.
What it names that 4.2 did not: the sorting of blockers by upward maps. Every map that names a smaller pair's row on
its images is closed off from twin pairs, so the twin statement is carried only by images whose rows are all
unnamed. For the level step the remaining condition is exactly the witness of session 80.

## 5. Runs

- `work/S/session90.py` (about six seconds; output in `work/S/session90_out.txt`): C1..C9. The first run reported one
  exception in C8, which came from a check that compared a column with itself (m = n at n = 1); I restricted it to
  smaller columns (m < n) and reran: 0 exceptions.
- Kernel: `LineSK51Up` (6 theorems) built alone, one thread, after checking every name against the kernel: exit 0,
  empty log. Audit: 641 theorems in 54 files, 0 sorryAx; `carry_arrow`, `common_arrow_lost`, `progression_rows` on
  propext, Classical.choice and Quot.sound, `square_step`, `level_column`, `level_multiplier` on propext and Quot.sound.
  Output in `work/S/session90_axioms.txt`.

## 6. The ledger of line S, sessions 50 to 90

Kinds: K = kernel; KH = kernel with hypotheses (each named); W = written only; N = computed.

| session | PROVED entry | kind | where; the hypotheses |
|---|---|---|---|
| 50 | size form of M; the class machine; the columns at the mirror centre | W | |
| 50 | EL'(q) at 5..13; S2(q) at 5..29 | N | enumerations |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 | K | `LineSK9Pairs.D1_tooth`, `D1_twin` |
| 51 | PH0; the need identity; R1 | K | `PH0`, `PH0_phase`, `need_identity`, `R1` |
| 51 | E | KH | `E_bound`; hypothesis NoShare(up; S, {y}) |
| 51 | E, run form (up = the rows above 3L + 1) | K | `LineSK17RunE.E_run_twin`, `E_run_tooth`; NoShare derived from `twin_one_each_sharp` (exact: `sharp_example`) |
| 51 | the forms of the hazard | W | |
| 51 | N(L) even (L >= 1) | K | `LineSK22Even.Nwin_twin_even`, `Nwin_le_one` (rows p >= 5; primality and coprimality not used) |
| 51 | the first lap, N(q) <= rho P for q > 10^7 | N | C_q < 1.4174 and the two estimates of Rosser and Schoenfeld |
| 52 | OnePrimeWalk | K | `OnePrimeWalk.lean` |
| 52 | C0 | KH + N | `C0_conditional` (the two Rosser–Schoenfeld bounds) for q >= 101; q <= 97 by the table |
| 52 | M1 one tooth with its exact sum; L d^2 | K | `M1_exact`, `M1_le`, with `pair_tooth` |
| 52 | the closed form of the shortfall (g / phi(g)^2) | W | |
| 52 | the pairs a multiple of r apart at most 1/r | K | `M1_multiples` |
| 52 | E C(X, 2) = sum (L - j) P(0, j open) | K | `LineSK18PairSum.choose_two_tooth` (rows p > 0); `choose_two_mean` for any shift-invariant pair law |
| 52 | Var X <= L d (1 - d) | KH | `ranges_sum` with `M1_le`; hypothesis: the variance identity (its pair part is now `choose_two_tooth`; E X^2 = E X + 2 E C(X, 2) and E X = L d not assembled) |
| 52 | C1 two teeth | W | |
| 52 | C2 | K | `C2_le`, `C2_ge` |
| 52 | GF at L <= 46 and L <= 10, every q | KH + N | C2 (K) on the machines of the rows below L/2 (one tooth) or up to 3L - 2 (two teeth), whose GF is the integer certificate (N) |
| 52 | C3; PAIR(1) | K; KH | `C3_window`, `C3_mean`; `PAIR_one` with the hypothesis E N_2 = (L - 2r) P(0, 2r) (E C(X, 2) now K) |
| 53 | (I1), (I2) | K | `I1`, `I2`, `I1_gen` |
| 53 | OS gives SB, TS; TS gives GF; SB gives the exponential form | K | `OS_gives_SB`, `OS_gives_TS`, `TS_gives_GF` (mean, mass, d < 1), `SB_gives_exp` |
| 53 | B2: OS through an easy row | K | `OS_easy` (d >= 0, |V| <= L) |
| 53 | B2: an independent row; one period (TS and OS) | K | `indep_T`, `indep_TS`, `period_T`, `period_TS`; coefficients `LineSK16Coeff.period_Tk`, `period_OS` (A = d P, A <= P, the law moved up by A), `indep_OS` (the thinning G_b(z) = G_a(theta + (1 - theta) z)) |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | KH + N | the easy-row step K; OS on 2..5 and 2..7 K on the machine (`os_2_3_5_machine`, `os_2_7_machine` through `osAt_link`); 2..11 to 2..23 and 5..5 to 5..23 N |
| 53 | B3: the recursion of T through any row | K | `T_any_row` |
| 54 | theorem A; G_q(z) >= (1/P_y) z^(delta X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts` |
| 54 | the gate in closed form | K | `gate_binomial`, `gate_binomial_at`, `gate_exp`, `gate_exp_at`, `K_ge_dI` |
| 54 | the step of rho (band factor) | K | `LineSK23DeltaRho.Phi_step` (r prime, the rows below primes other than r), `rho_step` (L > 0, Phi(L) != 0) |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law; the closed form of Delta_2 | K | `I3`; `delta_chain`, `delta_step`; `LineSK23DeltaRho.delta_two` (every z), `delta_two_tilt` |
| 54 | B3: D through an easy row; DK passes an easy row | K | `D_recursion`; `DK_easy` (P(Y = 1) = d on M) |
| 54 | DK: independent row; one period | K (period); KH (independent) | `period_Dk`, `period_DK`; `indep_NC`, `indep_D`, `indep_DK` (hypotheses: the share of the next column of both laws, the thinning of both) |
| 54 | NC at L <= 57 | N | DK cells on B_L and the gap tables |
| 54 | B4: D through any row | K | `D_any_row` |
| 55 | B1: which classes exceed which statement | K | `exceed_GF_iff`, `exceed_EXP_iff` (theta >= 0), `Z_LEM_necessary` |
| 55 | B2: Proposition R | K (a); KH + N (b) | `PropR_a`; `rho_lower` (the bounds of pi and of d_y), `PropR_b_LEM`, `PropR_b_GF_EXP`; the range of g and the grid N |
| 55 | B2 (c): kappa >= 0.895 exceeded | N | sieve counts and product bounds |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R; the identity of a band; Z_B; B6 | K | K2, K6, K4, K5 theorems |
| 56 | the two-term bound | K | `bonferroni_count`, `two_term`, `abel_blocks`, `abel_bound`, `block_majorant`; its instances N |
| 56 | theorem B; the instances of B2 to B4 | W + N | Rankin, the bounds of pi, theta and the product |
| 57 | A2_R; the gate with twin products | K | K2 theorems with `twinRow` |
| 57 | lemma K2; theorem Z2 | K | `tail_twin`, `twin_one_each`, `theorem_Z_twin` |
| 57 | the instance of Z2 | KH + N | `exceeds_of_Z_twin`; C = 20,410,209 and the product bounds |
| 57 | the band identity in two teeth; the four-case count | K | `band_twin`; `four_case` (y1 <= y2, 6L + 1 below the squares) |
| 57 | theorem B in two teeth | W + N | as theorem B |
| 59 | the twin covering of the aligned classes below independent | N | 51 cells |
| 60 | F3: the class average and the reduction | K | `LineSK15Classes.class_average`, `exactC_eq_c`, `F3_reduction`, `F3_period`, `F3_twin`, `exists_class_above` |
| 60 | GF of the row 5 alone, every L, every z >= 0 | K | `row_five_base` |
| 60 | GF of the rows 5, 7 at L <= 200 at the tilts | N | exact rationals |
| 60 | D_f <= 0 at every class of y = 5, 7, every L <= W | N | 5..19 to 5..29, the chain gated against the runs count |
| 60 | R_i + U_i <= 0 at every column (mu^U_i >= delta) | K | `LineSK20Chain.muU_twin` (rows p >= 2; any class, any column, any marking of the old rows), from `harris`, `monP_cover`, `Elev_chain_ge`, `chain_ge`, `muU_ge` |
| 61 | the twin lemma at L from D_f <= 0 at the five classes of the row 5 | K | `LineSK19Compose.twin_from_row5` (rows prime, distinct); `Nwin_row5` |
| 61 | below one start: lemma at L = N(L) = 0 = every class empty = D_f <= 0 at every class | KH | `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`; hypothesis P (1 - d)^L < 1 |
| 61 | a class with a start left has D_f > 0 | KH | `class_left_above` (`c_ge_inv`, `class_pow_le`); hypothesis P (1 - d)^L < 1 |
| 61 | the per-class form of FW at W | KH | `FW_classes_C0`; hypotheses: the two bounds of Rosser and Schoenfeld, q >= 101 (as `C0_conditional`) |
| 61 | the rows above 3L + 1 cover at most independently (the rest of the split >= 0) | K | `LineSK21Split.rest_nonneg` (big rows prime, p >= 5, p >= 3L + 2) |
| 61 | the prefix slack s_f(i) >= 0 along every class of y = 5, 7 | N | 5..19 to 5..29, gated against the runs count |
| 61 | every drop of s_f at y = 5 covered by the gains of the earlier columns sharing a class or a phase with it (T1h) | N | 57 spending columns on 5..19 to 5..29, 0 exceptions |
| 62 | a drop needs a link: no phase on c and an earlier column gives mu >= delta | K | `LineSK24Link.no_link_no_drop` (any rows, any phases; no primality) |
| 62 | T3h (each gain paid once, forward, by a linked row) gives s_f >= 0 at every prefix | K | `t3h_prefix` |
| 62 | T3h on the five classes of the row 5 | N | 5..19, 5..23, 5..29, 57 drops, 0 exceptions (maximum flow and oldest-first) |
| 62 | N(L) <= P (1 - d)^L < 2 gives N(L) = 0; N does not increase with the window; FW from the lemma at one L <= W | K | `FW_of_lt_two`, `Nwin_anti`, `FW_two` (rows p >= 5, L >= 1) |
| 62 | the C0 form with the factor 2 | K | `lt_two_of_rate` |
| 62 | the lemma at L is D_f <= 0 at the five classes, below two starts | KH | `FW_iff_classes_two`; hypothesis P (1 - d)^L < 2 |
| 62 | the least L with P (1 - d)^L < 2 | N | 51, 70, 91 against W = 57, 84, 135 (q = 19, 23, 29); table q = 5..131 |
| 63 | the class covering does not depend on the order of the chain (H1) | K | `LineSK25Order.chainProd_eq`, `chainProd_order` (every row with a phase, every prefix with a start left), `c_empty`, `telescope` |
| 63 | negative windows of a row-5 class need the row 7 (link distance 2) | N | 587 sets F of primes 7..53, prod F <= 2e5: 225 of 225 sets with the row 7, 0 of 362 without |
| 63 | an order with every prefix >= 0 exists iff the window is >= 0 | N | the test family, 176 of 176 windows, exact subset search |
| 63 | the greedy order keeps every prefix >= 0, and T3h holds in it | N | the test family, 176 of 176 (recorded as computed) |
| 63 | every negative window has a free row p > L (H2) | N | 677 of 677; 3 of 14,900 windows with every free row p <= L |
| 64 | at L >= p every phase of the row p strikes two columns of the window | K | `LineSK26Real.twin_two_strikes` (p prime, p >= 5), with `six_ne_zero`, `two_ne_zero_zmod` |
| 64 | at L >= q no row reaches 3L + 2 (the rest of the split is empty) | K | `no_rows_above` |
| 64 | the comb sum of C1 split by the part of g on the rows above L | K | `comb_split` |
| 64 | both groups of the split <= 0 (H_1: the rows <= L alone; H_rest) | N | every L <= 250, every prime q in [L, 3L + 1], 10,812 cells, 0 exceptions |
| 64 | at L >= q the link losses of a class stay below its R + U gains (Lambda <= G, losses / G <= 0.784) | N | 5..19, 5..23, 5..29, every alive L >= q, 136 cells, 0 exceptions |
| 64 | every class of the row 5 empty below the factor-2 L | N | from L = 25, 34, 43 against 51, 70, 91 (q = 19, 23, 29); 24 and 33 gated by the direct sieve |
| 65 | the longest struck run of 5..19, 5..23, 5..29 is 24, 33, 42 | N | the open columns built by the Chinese remainder theorem over the whole period |
| 65 | U1: 1 - mu_k <= (1 - mu^U_k) + beta_k, the loss at a linked column at most the share on a linking phase | K | `LineSK27Death.union_core`, `union_bound` (any rows under `RowOK`, `FreshInv`), `union_twin` (rows prime >= 5; old rows with their phases on c striking E), with `rowOK_chain`, `allOK_twin`, `freshInv_cover` |
| 65 | the death move: at a column every alive tuple leaves open, every one-row move onto it opens a pin of that row | K | `death_move` (valid tuples), `strike_has_row`, `valid_set`, `opn_set_hit`, `opn_set_pin` |
| 65 | two teeth: a phase is fixed by one column in each of its classes; the other phases on one class are the neighbours f -+ 3^-1 | K | `twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus` (p prime >= 5) |
| 65 | the law of the death (X(c) iff the class survives c; the class dies where Y(c)) | K + W | the parts above; the assembly over tuples written |
| 65 | rigidity is kept as the window grows; a rigid tuple dies at its own first open fixed column | W | |
| 65 | at the death every row has a pin at a non-link distance; every alive tuple rigid on 5..23, 5..29 | N | 1,275, 66, 35 pairs; 11 of 11, 5 of 5 tuples (1 of 255 on 5..19) |
| 66 | U1 in two teeth with K20's old marking: no hypothesis beyond the rows prime >= 5 | K | `LineSK28Rigid.oldOK_of_old`, `union_twin_old` (with `twin_hit_shift`) |
| 66 | a one-row move keeps E struck iff the new phase strikes every pin of the row | K | `move_keeps_iff` (with `opnOff`, `opn_set_eq`) |
| 66 | the death law over tuples: the class dies at c iff no valid alive tuple has a one-row move onto c keeping E struck; iff every such move misses a pin | K | `death_iff`, `death_iff_pins` (any rows) |
| 66 | alive and pins persist as the window grows; a rigid row has no move at any larger window | K | `alive_mono`, `pin_persist`, `rigid_persist` |
| 66 | two teeth: the row strikes c iff c is congruent to one of its two pins; the phase is the only one on both pins; a rigid tuple has no alive one-row neighbour | K | `twin_hit_pins`, `rigid_phase_unique`, `rigid_no_move`, `rigid_isolated` (p prime >= 5) |
| 66 | a rigid tuple ends its run at the first fixed column congruent to no pin modulo its row | K | `rigid_run` (with `opn_iff_rows`); check 17 of 17 |
| 66 | the placement in first-pin order holds at every step where g_k is a pin | W | section 2.3 |
| 66 | at the death the rigid point lies 2 to 7 columns before c*; the pins are 83 to 92 per cent of E | N | 17 rigid tuples on 5..19, 5..23, 5..29 |
| 67 | the mirror walk on the leg e, one proof for both legs, no factor step: home open; the mirror image 6P + e of the other leg's home on the leg e and open; the first stop at a column at most P; an open number below (q + 1)^2 a prime above q | K | `MirrorLegs.leg_walk` (`home_open`, `mirror_home`, `first_stop`, `window_prime`) |
| 67 | the landing of a leg below (q + 1)^2 iff a prime of that leg in (q, (q + 1)^2); one leg lands by Bertrand; both legs land for 5 <= q < 788537 | K | `lands_iff_first`, `lands_iff_prime`, `one_leg_lands`, `both_legs_land_upto` |
| 67 | the pair shift: row p strikes the right cell at n iff the left cell at n + h_p; the version n - h_p false | K | `shift_law`, `shift_minus_false` |
| 67 | a row leaves both cells of a column open iff the columns since its last left strike are neither 0 nor p - h_p | K | `twin_cell_iff` (p prime >= 5); check 0 of 412 columns |
| 67 | row 5 strikes a cell next to every twin column, by the class mod 5; two neighbouring twin columns start at n = 2 mod 5 | K | `twin_neighbour_five`, `quad_class_five`; check 0 of 112 twins |
| 67 | the columns h_p back from a right strike and h_p on from a left strike are free of the row on both legs | K | `back_column_free`, `fore_column_free` |
| 67 | the gap words of the twins on 5..5 to 5..29: equal stops 0.471, alternation 0.226, one-row blocks 0.596 to 1.0 | N | 104 gaps, 112 twins |
| 68 | (e) of the mirror walk for every q >= 5: the first stop of each leg in the window and a prime above q | KH | `MirrorLegs.leg_walk_lands` (hypothesis `LegsLand`; prior art Breusch 1932) |
| 68 | (e) for 5 <= q < 788537 | K | `MirrorLegs.both_legs_land_upto` |
| 68 | the one-class move: a row pinned in one class keeps every pin at the neighbour phase f - h or f + h; the tuple has an alive one-row neighbour | K | `LineSK29Move.one_class_move`, `one_class_neighbour` (with `twin_hit_minus_move`, `twin_hit_plus_move`, `not_dvd_h`) |
| 68 | the placement law at the pin steps | K | `placement_pin_step` (any rows, any linear order) |
| 68 | a rigid tuple of m twin rows has 2m distinct pins: 2m <= \|E\| | K | `pins_card` (with `opnOff_other`) |
| 68 | every run ends at the class death or before | K | `dies_ends` |
| 68 | a tuple rigid at r: e - r <= c*(a) - f_2m(a) | W | section 4, steps 1 to 4 (from `rigid_run`, `dies_ends`, `pins_card`) |
| 68 | a tuple rigid at r ends its run before r + q; at most three struck fixed columns after r | N | every tuple of every class on 5..19, 5..23, 5..29: 91 tuples with a rigid point, e - r0 at most 2, 5, 7, 0 exceptions |
| 69 | the window of a rigid tuple: a column is open iff it is congruent to no pin; the run ends at the class death c or before; 2m <= \|E\|; r is at least the 2m-th fixed column | K | `LineSK30Window.rigid_window` (valid tuple, a pin in each class over E = {x in Fx \| x <= r}, the class dying at c; no alive hypothesis) |
| 69 | at a class death every row of every valid alive tuple has a pin, and each phase of the row on c misses one | K | `death_row_pinned` (with `twin_phase_on`) |
| 69 | every column has a phase of the twin row on it (p prime, p >= 5) | K | `twin_phase_on` |
| 69 | a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end | K | `one_class_neighbour` with E = the fixed columns below e; 0 exceptions in 1781 + 47 moves |
| 69 | the neighbour passes e iff e is congruent to the moved row's new residue (u - h after an A-move, u + 2h after a B-move); passing e it ends at c* | N | every tuple with e >= c* - 2 on 5..19, 5..23, 5..29 (120 neighbours pass e, all to c*) |
| 69 | a tuple with a rigid point strikes at most R2 fixed columns after r0 (T2) | N | 91 tuples on 5..19, 5..23, 5..29, 0 exceptions; no map (section 2.3) |
| 70 | N1: a tuple with a row pinned in one class over the fixed columns below e has a valid one-row neighbour u' != f striking all of them, open only at e or later | K | `LineSK31Peak.neighbour_end_ge` (no hypothesis that the tuple strikes those columns) |
| 70 | the peak law: every row of a peak has a pin below e, and every phase of that row on e misses one of its pins | K | `peak_row_pinned` (`IsPeak`, `EndsAt`) |
| 70 | a peak of m rows has m distinct pins: m <= \|E\|, e at least the (m+1)-th fixed column | K | `peak_card` |
| 70 | every run end is at most the end of some peak; the walk along moves that pass e terminates | KH | `exists_peak_above` (hypothesis: every valid tuple leaves some column of the finite set Fx open), with `exists_end` |
| 70 | in a class dying at c, every tuple ending at c is a peak and every run end is at most c: c* is the largest peak end | K | `death_peak` |
| 70 | a tuple ending at e is a peak iff every row is pinned and every row pinned in one class only has its new residue (u - h, u + 2h) off e | W | section 1, from `move_keeps_iff` (gates (c), (d): 8080 covers and the peaks at c* - 1, c* - 2 checked by the definition) |
| 70 | the least peak end is the (m+1)-th fixed column, and every least peak is an exact partition (one pin per row, k = m) | N | all 15 classes of 5..19, 5..23, 5..29 |
| 70 | the peaks: 5529, 41,730, 400,634; rigid share 0.054, 0.067, 0.015 per cent; mode of k is m - 1 | N | every peak of 5..19, 5..23, 5..29 by the cover search from the pins |
| 70 | on 5..29, c* - 1 (classes 0, 1) is struck by row 13 alone in class A for the one tuple alive there | N | session 65 tuples; `work/S/session70a.py` |
| 71 | the peak test: a valid tuple ending at e is a peak iff every row has a pin below e and every row with all pins in one class has its new residue off e | K | `LineSK32PeakIff.peak_iff` (h_p with p \| 3h - 1), with `one_class_onto`, `hit_zmod`, `exists_shift` |
| 71 | a row pinned in both classes has no phase on e whose move keeps E struck | K | `both_pinned_passes` |
| 71 | in a class dying at c, every run end lies below the end of a pinned tuple ending at c or before, and every tuple ending at c is pinned: c is the largest end of a pinned tuple | KH | `cstar_pinned` (hypothesis: every valid tuple leaves some column of Fx open) |
| 71 | a peak is a local maximum of the run end under one-row moves | K | `peak_local_max` |
| 71 | a one-row neighbour that ends below the tuple's end is never a peak; two peaks with different ends are never one-row neighbours | K | `no_descent` (with `opnOff_of_opn`) |
| 71 | at a peak, D (the columns struck twice or more) <= the fixed columns in [f_{m+1}, e) < e - f_{m+1} for e >= f_{m+1} + 2 | W | section 4, from `peak_card` |
| 71 | the peaks at c* on 5..23 and 5..29 (and at c* - 2) have D = 2 to 4, and every such column is the residue repeat of a pin | N | 11 + 26 and 5 + 3 peaks; on 5..19, 205 of 255 and 189 of 246 |
| 72 | F1: five consecutive terms of a progression of difference p coprime to 5 hold exactly three fixed columns; of k terms at most 3 floor(k/5) + min(3, k mod 5) | K | `LineSK33Budget.block_three`, `fixed_ap_blocks`, `fixed_ap_le` |
| 72 | the strike identity: when E is struck, the strikes summed equal \|E\| + the sum over E of (mult - 1) | K | `strike_identity` |
| 72 | the bare count: if s(q) < 1 then e - 1 <= (4 + 6m)/(1 - s(q)); 218 and 582 at q = 19, 23, above L2 = 51, 70 | W | section 1, steps 1 and 2 |
| 72 | O >= (pair coincidences) - (triple coincidences) in E; a pair forces at least 3 floor(floor(N/(p p'))/5) fixed coincidences per class, none when p p' > N | W | section 1, 3b (from `fixed_ap_blocks` with difference p p', and mult - 1 >= C(mult, 2) - C(mult, 3)) |
| 73 | A2: the turn n -> P - n exchanges the legs; the aligned columns are symmetric about P/2 | K | `LineSK34Legs.leg_swap`, `leg_swap'`, `aligned_swap` |
| 73 | equal steps at the mirror; k_L(P) = k_L(n - 1) + k_R(P - n) + 1 and its mirror; D(P - n) = D(n - 1); the steps at P - a for aligned a | K | `window_swap`, `steps_mirror`, `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `mirror_steps_aligned` (1 <= n <= P) |
| 73 | an aligned column strictly inside (0, P), t P/5 = 2 mod 5; the first aligned column n* exists, n* < P; k_L(n*) + k_R(n*) <= n* + 1 | K | `aligned_inside`, `first_aligned` (q >= 5), `steps_first_aligned` |
| 73 | n* is the run end of line S's real tuple (class a = 0, real phases), so FW(q) implies n* <= L2(q); the real tuple is the only tuple symmetric under the turn | W | section 2.5 |
| 73 | the averaging identity: sum over v of hits(p, v, U) = 2 \|U\| for every row p > z, so the sum of the row maxima is at least s_big \|U\| | W | section 3.2 |
| 73 | T3 at q = 29 by count: at all 35 phasings of the rows up to z the row maxima above z sum below \|U\| (instance) | N | section 3.2 |
| 74 | in the window zone (6n + 1 < (q + 1)^2) column n >= 1 is aligned iff 6n - 1, 6n + 1 are primes above q; a column aligned for a machine z with its numbers above q and below (z + 1)^2 is aligned for q | K | `LineSK35Descent.open_of_prime_gt`, `descent_open`, `descent_aligned`, `aligned_iff_twin`, `first_aligned_le` |
| 74 | C(q): floor((q + 1)/6) + L2(z') <= L2(q) and z' < q, z' = floor sqrt(6 L2(q) + 1), every prime q >= 7 | W | section 2.6: Rosser–Schoenfeld bounds for q >= 400; exact check 7 <= q < 400, smallest margin 3 |
| 74 | the descent: if the real machine z (6(t0 + L2(z)) + 1 < (z + 1)^2, t0 = floor((q + 1)/6)) has an aligned column in (t0, t0 + L2(z)], then n*(q) <= t0 + L2(z) <= L2(q); FW at z_min(q) (about 1.5 sqrt q) at one tuple implies the mirror line at q | W | section 2.6 (K35 and C(q)) |
| 74 | every tuple is the real tuple seen from an origin t (CRT); e(t - 1) = e(t) + 1 at a non-aligned t, so the overall c* is attained only at aligned origins; the turn adds nothing on n* beyond ±n and M1 | W | sections 2.7, 2.8 |
| 74 | the height lemma: at height h, row p hits U_z beyond its own column only if 6(h + N) + 1 >= p z+ | W | section 2.7 |
| 74 | T3 at q = 31, N = 115, every class: (ii') at 13 phasings, exact near-maximal search with 0 covers at the other 22; FW(31) (instance) | N | section 3 |
| 75 | B1: a column aligned for q and struck for q' is struck by a prime in (q, q'] dividing 6n - 1 or 6n + 1; B5: such a prime is the number itself or the number is at least p (q + 1); B6: every column n >= 1 is struck at the machine 6n + 1 | K | `LineSK36Life.blockers`, `blocker_own_or_large`, `struck_eventually` |
| 75 | a column aligned for z with 6n + 1 < (z + 1)^2 stays aligned for every machine below 6n - 1; at the root machine (z^2 <= 6n + 1 < (z + 1)^2) aligned iff 6n - 1, 6n + 1 prime | K | `unblockable`, `root_iff_twin` |
| 75 | the shift by P keeps the aligned set; the aligned set shrinks as rows are added | K | `aligned_add_P`, `rows_mono`, `aligned_mono` |
| 75 | the symmetries of the aligned set of machine q are n -> +-n + jP (translation by t iff P \| t; reflection about c iff c = 0 mod P) | W | section 1.3 (CRT) |
| 75 | the B2 carry never reaches its own root: (q', sqrt(6 P(q'))] holds a prime for every q' >= 7 | W | section 1.2 (Bertrand) |
| 75 | column n is aligned iff the left leg is open at n and at -n (and at P - n); the product carry controls one leg only | W | section 1.3 |
| 76 | the step T(x) = x^3 - 3x: T(X) -+ 2 = (X -+ 2)(X +- 1)^2, T(X) -+ 1 forms (D5); every level T^k(3t) is 0 mod 6 | K | `LineSK37Curve.T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one`, `six_dvd_T`, `six_dvd_T_three` |
| 76 | a prime p >= 5 dividing X^2 - 1 divides neither T(X) - 1 nor T(X) + 1; along one orbit a row p >= 5 strikes at most one level | K | `step_coprime`, `orbit_coprime` (with `T_modEq`, `orbit_two`, `orbit_neg_two`) |
| 76 | a linear family a m + b is struck by every prime not dividing a: affine constructions decide only the rows of their modulus | K | `linear_live` |
| 76 | row rules D1 (by p mod 24), D2 (by p mod 5) for every row | W | section 2a (reciprocity) |
| 76 | level k: X = T^k(3t) is struck by row p >= 5 iff p = +-1 mod 3^(k+1), with 3^k classes of t per leg; every prime factor of X -+ 1 is = +-1 mod 3^(k+1) | W | section 2a (u + 1/u, cyclic groups of order p -+ 1); re-check k = 3 over rows 5..3000, 0 exceptions |
| 76 | the mean struck classes per row of a family is the number of irreducible factors of its legs (2 when both are irreducible); the share silent on both legs is at most 1 - 1/d, attained iff both legs split completely in one field of degree d | W | section 2b (prior art Chebotarev, Burnside) |
| 76 | on the orbit of t, row p strikes exactly level v_3(r) - 1 when the u-order r of 3t mod p is 3^e or 2 . 3^e (e >= 1), else no level; over all levels 3^a - 1 classes of t | W | section 2d |
| 76 | the Fermat family 2 m^k decides only the rows with (p - 1) \| k, all <= k + 1, below a root above 2^(k/2) | W | section 1d (Bertrand) |
| 76 | the T carry never reaches its root at the level of the family: for k >= 0, t >= 3 a prime factor of T^(k+1)(3) - 1 is a live row below the root of the level-(k+1) column at t | W | section 2d |
| 77 | E1: the turn swaps the legs; T(y^2 - 2) = T(y)^2 - 2; S(S(S(y))) - y = (y - 2)(y + 1)(y^3 + y^2 - 2y - 1)(y^3 - 3y + 1) | K | `LineSK38Cubic.Tc_neg`, `Tc_S`, `S_cycle` |
| 77 | E3: at a struck class x + 2, 3(2 - x) (right) and 2 - x, 3(x + 2) (left) are squares mod p (p != 3); E2: -3(x^2 - 4) is a square | K | `right_squares`, `left_squares`, `right_type`, `left_type` |
| 77 | E4: no row p >= 5 strikes at x = -2..2 mod p | K | `band` |
| 77 | in u: E2 is "u_p lies in the group holding order 9", the first square of E3 is "u_p is a square in its group"; two independent controls | W | section 2 |
| 77 | at a live row the quadratic layer passes (p - 3 - (3/p) - (-3/p))/4 classes per leg | W | section 3 (character sums); re-check over 142 live rows, 0 exceptions |
| 77 | the u-coordinate is global: u_p = eta mod p, eta = (x + sqrt(x^2 - 4))/2; X + 1 = eta^-3 Phi_9(eta), X - 1 = eta^-3 Phi_18(eta); the quadratic layer is abelian (residue classes of p mod 12(9t^2 - 4)), the cube and odd layers are non-abelian | W | section 3 |
| 77 | the unit family x_n = D_n(x): X_n + 1 is composite unless n is a power of 3 (the T-orbit) | W | section 3 (cyclotomic factors) |
| 77 | a column with no row left (every live row up to the root in the band or failing the quadratic layer on both legs) is a twin pair; t <= 60: exactly 1, 2, 5 | W, N | section 4 |
| 78 | G1: T(v + 1/v) = v^3 + v^-3; for x passing E2, u_p is a cube in G iff y^3 - 3y - x has a root mod p, then 3 roots | K, W | `LineSK39CubeLayer.T_unit`; section 2 |
| 78 | G2: in Z/(dn), nk (k prime to 3, 3 \| d) is three times an element iff 3 \| n; a struck u_p is a cube iff 27 \| m | K | `cube_layer` |
| 78 | the discriminant of y^3 - 3y - x is -27(x^2 - 4); a represented row with 4p^2 <= \|D\| is a reduced first coefficient | K | `disc_cubic`, `reduced_first` |
| 78 | G3: the cube layer of a row passing E2 is chi_t(class of p) for a cubic character chi_t of C(-27(9t^2 - 4)); the cube classes are ker chi_t, index 3, containing all classes of order <= 2; chi_t trivial iff x = T(y0) iff eta a cube | W | section 3 (Hasse, ring class fields) |
| 78 | the n-th power layer is abelian over F_n = K(zeta_n)^rho of degree phi(n); binary forms read exactly the layers n = 3 and n = 4; the 9th-power layer is non-abelian over k_t | W | section 4 |
| 78 | rows left after the cube layer: a share 5/9 of L(t) (eta not a cube), 5/24 of the live rows to the root | W | section 5 (Chebotarev) |
| 79 | H1: at a right strike the 2-part of u_p is 1 (a 2^b-th power for every b); at a left strike it is -1 (a 2^b-th power iff 2^(b+1) \| m) | K | `LineSK40FourthLayer.power_layer` |
| 79 | H2: D_4(v + 1/v) = v^4 + v^-4; z^4 - 4z^2 + 2 - x has 4 roots or none (4 \| m), 2 or none (2 exactly dividing m), by u_p a 4th power (a square) | K, W | `D4_unit`, `quartic_split`; section 2 |
| 79 | the 4th-power field M_4 = Q(s, sqrt(2 - x), sqrt(2 + s)) is cyclic over F = Q(sqrt(4 - x^2)), unramified at odd primes, inside the ring class field of conductor 16 | K, W | `norm_two`; section 3 |
| 79 | for live rows passing E2: 4 \| m iff (3/p) = 1 iff p splits in F; the kinds are chi_4 = 1, -1, +-i (h/4, h/4, h/2 classes) | W | section 3 |
| 79 | joint rule: at rows with 4 exactly dividing m passing the squares, the 4th-power layer names one leg and never decides the row; shares 55/288 (some leg) and 5/24 (per leg) | W | section 4 (Chebotarev) |
| 80 | Pocklington row lemma: a^M = 1, a^(M/q) != 1 in F_p, q^e \| M give q^e \| p - 1; d \| M, d not dividing M/q give q^e \| d | K | `LineSK41Crossing.pock_row`, `pock_order` |
| 80 | every prime factor of N above F and N < (F + 1)^2 give N prime; x^3 - 3x - 1 < (x + 1)^4; x^3 - 3x + 1 < ((x - 1)^2 - 1)^2 (x >= 4) | K | `prime_of_large_factors`, `size_left`, `size_right` |
| 80 | J2 for every t: the left number is prime iff a witness a exists for the primes of x + 1 (every striking row = 1 mod (x + 1)^2, above the root); J3 likewise with Lucas sequences for x - 1 | K, W | section 2 (Pocklington; Lehmer, Morrison) |
| 80 | x - 2 = Psi_1^2, x + 2 = Psi_2^2, x + 1 = Psi_3, x - 1 = Psi_6 (cyclotomic values of eta); eta has order 18 or 9 mod every prime factor and cannot serve | W | section 3 |
| 80 | a = 3 serves the 2-part at every odd t ((3/N) = -1); on x + 1 = 4^i: N prime iff 3^((N-1)/2) = -1 mod N; on x - 1 = 2^j (j odd >= 3): N' prime iff ((1 + sqrt-2)/(1 - sqrt-2))^((N'+1)/2) = -1 mod N' | W, N | section 3 (Pepin, Lucas-Lehmer); re-check i <= 11, j <= 23, 0 disagreements |
| 80 | over a twin pair at level k: left_(k+1) prime iff a witness for the single prime R_k; right_(k+1) likewise with L_k; left_(k+1) = 1 mod R_k^2, right_(k+1) = -1 mod L_k^2 | K, W | section 4 |
| 81 | the least f of the 4th-power layer is a function of x mod 2^(v+5), v = max(v_2(x - 2), v_2(x + 2)); exact table: odd x by x mod 8 (4, 2, 4, 1 at 1, 3, 5, 7); x = 0 mod 4: 16; x = 2 mod 4 by side, v and c mod 4 | W, N, K | section 2 (local class field theory; reciprocity certificates per class; `norm_one_two_even`, `norm_one_two_odd`, `norm_one_four` for v >= 7) |
| 81 | B: at 8 \| m, right strike an 8th power, left strike an 8th power iff 16 \| m; C: D_8(z) = x has 8 roots or none | K, W | `power_layer`, `D8_unit`, `D8_comp`; section 3 |
| 81 | the 8th-power layer: cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)) (H8), group C8 ⋊ (Z/8)^* over Q; 8 \| m iff p splits completely in F_8 | W | section 3 |
| 81 | no abelian extension of Q(sqrt 2), F, Q(sqrt(-2D)) or any quadratic field disjoint from M_8 F_8 reads the 8th-power layer; it is read by the ring class group of F_8 over Z[sqrt 2], conductor dividing 32 | K, W | `comm_eight`, `comm_four`; section 4 |
| 81 | 2-part rule at every level: the 2-power layers decide a row iff u_2 != +-1; shares 215/1152 (some leg), 55/288 (per leg) after the 8th power; 5/27 after all 2-power layers | W | section 5 |
| 82 | slack of disjoint row groups is superadditive: disjoint groups with total forced slack > delta exclude every cover of U | K | `LineSK43LocalSlack.slack_superadd`; section 3 |
| 82 | for coprime p, p' with N < p p', a column of [1, N] is fixed by its classes; two rows above z share at most 4 columns; a group of g rows has forced slack <= 4 C(g, 2); groups of size <= g need delta < 2(g - 1) r | K, W | `crt_once`, `pair_cap`, `pair_cap4`; section 3 |
| 82 | (K) at q = 31: the least sets are 6 pairs, the same at the 4 phasings, which are one configuration under x -> x - 1 and x -> 116 - x; (11, 13) by slack alone (forced slack 2 > delta = 1); sigma(11, 13) > delta at all 22 phasings with delta >= 0 | N | section 2 (`work/S/session82.py`) |
| 83 | averaging identity: sum over the p phases of hits(p, v, U) = 2 \|U\|; delta >= (s_big - 1)\|U\| at every phasing; groups of size <= g carry <= 2(g - 1) r | K | `LineSK44OddLayers.avg_hits`, `group_cap`; Part 1 |
| 83 | size of (K_q, g): (s_big - 1) mean\|U\| / (2r) ~ 2(2 ln 2 - 1) ln q; for each fixed g, (K_q, g) with cut floor(sqrt N) fails for all q >= q0(g); the cut-moved variant survives the size argument | W | Part 1, 1.2-1.3 (Mertens, PNT) |
| 83 | A, B: at a strike u is a 3^b-th power iff 3^(b+2) \| m; T(T(w)) = x has 9 roots or none | K, W | `power_layer`, `D9_unit`; 2.2 |
| 83 | 9th-power layer: cyclic of order 9 over the sextic CM field F_9 = Q(zeta_9)^+(sqrt(-3D)) (x != T(y)); no quadratic field reads it; at x = T(3t') it is the cube layer of t' | W | 2.2 |
| 83 | C, C': a struck u is an l^b-th power for every l >= 5; D_5(y) = x has 5 roots or none; 5-layer cyclic over the quartic CM field F_5 (x != D_5(y)); no quadratic field reads any l-layer, l >= 5 | K, W | `power_layer`, `D5_unit`; 2.3 |
| 83 | n \| m iff p splits completely in F_n; the odd towers never name a leg; all towers together leave exactly the striking rows; shares 41/243, 1/6, 2/15, 19/144; l-tower factor (l^2 - l - 1)/(l^2 - 1) | K, W | `l_tower`, `three_shares`; 2.4 |
| 84 | raising the cut never raises delta: D(q, z') is non-increasing; D(q, q) < 0 iff FW(q); D(q, z') < 0 at any cut gives FW(q); floor: FW(q) gives \|U'\| > r' at every phasing and cut | K, W | `LineSK45Cut.cut_raise`, `hits_mono`; Part 1, 1.2 |
| 84 | delta' = E - (1 - s')\|U'\| (E = total excess of the maxima over their means); s' >= 1 gives delta' >= 0, so z_c(q) >= z_1(q) = q^(0.6065 + o(1)); mean part ~ (1 - 2 ln(1/theta)) q/theta^2 at cut q^theta | K, W | `avg_hits`, `count_floor`; 1.3 |
| 84 | (Z_f): z_c(q) <= f(q) implies FW(q) and is strictly stronger; it needs f(q) >= z_1(q) | W | 1.5 |
| 84 | least deciding prime of a row = least l \| m whose l-part differs from a strike's; <= m/18 (<= m/54 at x = T(y0) past the cube); = m/18 on the rows m = 18l passing squares and cube | K, W | `deciding_bound`; Part 2, 2.2 |
| 85 | flip lambda(pN) = -lambda(N); lambda multiplicative; carry sigma(n) = lambda(p(6n-1)) lambda(p(6n+1)); sigma(n) = lambda(36n^2 - 1); comb signs -lambda(m) lambda(pm +- 2); no row divides both members | K | `LineSK46Sign.liou_flip`, `liou_mul`, `carry`, `no_double`; Part 1 |
| 85 | one row's visible sign: mean (p-3)/(p+1) over a full period, against ((p-1)/(p+1))^2 for independent legs; covariance -4/(p+1)^2 | W | 1.4 |
| 85 | Omega(N) <= 2 when every prime factor exceeds c and N < c^3; on members in (c, c^3): 2T = \|U\| + sum_U sigma - 2 S2, so a twin column in I iff sum_U sigma > 2 S2 - \|U\| (equal statement) | K, W | `omega_le_two`, `pow_le_prod`; 2.2-2.6 |
| 85 | sign recursion across the cut: S(F; c) = S(F; c+) - S(F_A^p; c) - S(F_B^p; c), closing on pairs of linear forms of determinant 12 (M(u, v): uB - vA = 2); S1, S2 = sums of twin-type counts of M(u, v) | K, W | `det_comb`, `liou_flip`; 3.5 |
| 86 | the open-sign F_c is multiplicative (0 at rows <= c, -1 at other primes); a row p > c keeps openness at c, flips F_c, keeps the pair sign; a row 5 <= p <= c closes pN | K | `LineSK47Carry.Fc_mul`, `openc_carry`, `Fc_flip`, `Fc_carry`, `open_fail`; 1.2-1.3 |
| 86 | the carry above the cut: n -> p(6n - 1) maps U_c(I) one to one onto the comb of p in the open set at c of the gap-2p machine on pI, sign kept, kinds one gear up | K, W | 1.3 |
| 86 | in the gap-2p machine row p has one tooth, every other row two; the machine pairs column n with n + (p -+ 1)/3 by p mod 6; over a full period its open count is exactly p times its comb's | K, W | `one_tooth`, `two_teeth`; 1.4 |
| 86 | p[p \| a] = 1 + sum_j e(ja/p): sum over p of p times the comb sum = three-number sum + twisted correlations at j/p; the statement left is equal to 85's, with margin exactly 2T/\|U\|; at phase zero T = \|U\| - (struck by rows in (c, q]); hits H = S1 + 2S2 + b | W | 3.2-4.4 |
| 87 | strike rule under M_s (x -> -x - 2t, t = 3s + 1): row r's own tooth a_r = 6^-1, mirror tooth a_r - t h_r (mod r); one tooth iff r \| t; a row on both numbers of a pair divides t | K | `LineSK48Mirror.row_one_tooth`, `mirror_tooth`; 1.2 |
| 87 | M_s keeps the leg's open set at cut c iff every row <= c divides t (if: kernel; only if: CRT); the leg's symmetries are T_(mP) and these mirrors; with the twin symmetries they generate every translation and mirror; A_t = A_t' iff t = t' mod P; leg symmetries carry A_1 onto A_t iff t = +-1 mod P, one sign | K, W | `keep_open`, `row_moves`; 1.3 |
| 87 | the centre of M_s is an alignment at every cut iff s = 0 | K | `centre_even`, `centre_odd`, `row_of`, `MirrorLegs.home_open`; 1.4 |
| 87 | the carry by u = 1 - 6k conjugates M_s to M_s', 3s' + 1 = u(3s + 1), for every s; carries compose to the carry by the product, in either order; at a cut below p the carry by p* maps the alignments about M_s one to one onto those about M_s' on p's comb | K | `carry_num`, `carry_mirror`, `carry_comp`, `aligned_carry`, `comb_is_carry`; 2.2, 4.2 |
| 87 | row p replays the leg line from its own column k_p: tooth k_p + p* m holds p* x(m); M_(s_p) is the reflection about k_p (about the number -p*), pairing tooth m with -m; the carried twin column n sits at k_p +- p* n | K, W | `carry_num`, `carry_mirror`; 2.3 |
| 87 | about M_(s_p) the pair at offset d from k_p is (-p* + 6d, -p* - 6d): sum kind (same signs, \|x\| + \|y\| = 2p) iff 6\|d\| < p, difference kind (2p apart) otherwise, comb iff p \| d; home is of the sum kind iff p = 1 mod 6; no off-comb alignment is the image of a carry | K, W | `row_one_tooth`; 3.2, 3.3(c) |
| 87 | M_s M_s' = T_(s' - s); T_(k_p) conjugates M_0 to M_(s_p) and carries A_0 onto A_(s_p) at cut c iff p = +-1 mod each row <= c (sign free per row) | W | 3.3(a); C12 |
| 87 | at a cut below every row of t, A_t is the disjoint union over the signed divisors d of t of the carries by d of the primitive alignments about M_(t/d) | K, W | `comb_is_carry`, `aligned_carry`, `row_one_tooth`; 4.2 |
| 87 | ladder: adding p to D (t -> t p*) puts row p's mirror tooth on its own tooth, keeps the rows of D, moves every other row's mirror tooth by 2 t k_p (mod r); at the top (D = every row) taking p out loses exactly the open columns in x = -2t' (mod p), nothing else | K, W | `ladder_top`, `keep_open`; 4.3 |
| 87 | column n != 0 is a twin column iff n and -n are own columns of rows iff (n = k_p) the turn-conjugate M_(-s_p) (t = 2 - p*) of M_(s_p) is a single carry of M_0; every column n != 0 is the carry by its least row of one column with no smaller row | W | 4.4 (K36 `root_iff_twin`, `struck_eventually`; unique factorisation) |
| 88 | the turn sends row p's own column into row r's replay iff r \| p* - 2, at the tooth m with p* = 2 + r* x(m), offset r* m = (p* + r* - 2)/6 from k_r; m = 0 iff p* + r* = 2 (twin pair) | K | `LineSK49Turn.own_turn`, `own_turn_lands`, `own_turn_zero`; 1.2 |
| 88 | along row r's replay the turn partner of tooth m (number -r* x(m) - 2) is never struck by r and is struck by r' != r iff m = a_r' - h_r'/r* (mod r') | K | `partner_never`, `partner_index`, `index_tooth`, `partner_strike`; 1.3 |
| 88 | cofactor pair (x, -v x - 2) open at cut c iff (x, -x - 2 tau) is, tau = iota(v) (1/v at rows not dividing v, 0 at rows dividing v); for v with no row <= c the tooth pair (v x, -v x - 2) has pattern A_(1/v); the class 1/v is realised by one class of s mod P_c (t = 3s + 1), centres at -t, carried by v to home's class | K | `cofactor_pair`, `turn_pair`, `openc_umul`, `index_exists`; 1.4 |
| 88 | home aligned about A_t at cut c iff no row <= c divides 2t - 1 iff none divides 2 - iota(t); tooth 0 of r: turn partner r* - 2, blocked exactly by the prime factors of r* - 2 (the rows whose replay receives k_r under the turn); at cut r - 1 open iff r* = -r and r + 2 prime | K, W | `home_aligned`, `home_inverse`, `own_turn_lands`; 1.5, 4.3(a) |
| 88 | link line of rows r, r': r* m + r'* m' = D = (r* + r'* - 2)/6, equivalently r* x(m) + r'* x(m') = -2; solutions step by (r'*, -r*); (0, 0) iff D = 0 (twin pair) | K | `link_line`, `link_iff`, `link_defect`, `link_base`, `link_step`, `coprime_rows`; 2.2 |
| 88 | on a link line row r strikes only the r-tooth and r' only the r'-tooth; every other row strikes in exactly two classes mod itself, one per side, never both | K, W | `no_both`, `partner_never`; 2.3 |
| 88 | the linked offsets o = r* m, o' = r'* m' are the CRT halves of D: o + o' = D, o = 0 (r), o = D (r'), o' = D (r), o' = 0 (r') | K | `link_halves`; 2.4 |
| 88 | two-sided carry v x(a) + u x(b) = -2: a on one class mod \|u\|, forward pattern A_(iota(v)), backward A_(iota(u)); tooth pairs give exactly the unit indices, cofactor pairs every index; every pair machine of session 85, 3.5 produced by the recursion is a two-sided carry | K, W | `turn_pair`, `cofactor_pair`, `cofactor_leg`, `carry_num`; 3.2, 3.3 |
| 88 | map form across the cut: the alignments about M_0 at cut c are one to one with the quadruples (v, u, a, b), v, u signed products of rows in (c, q], x(a), x(b) open at cut q, v x(a) + u x(b) = -2; inverse j = k_v + v a | K, W | `split_exists`, `split_unique`, `sign_fix`, `cofactor_leg`, `carry_num`, `openc_umul`, `no_both`; 3.4 |
| 88 | the inversion on unit indices is realised by the carry by u = t^-2: A_(1/t) = k_u + u A_t (mod P_c); with the multiplications it generates a group of order 2 phi(P_c) on the units; iota on the ladder moves the other rows' mirror teeth by -2 k_p iota(t p*) and fixes the ends | K, W | `carry_mod`, `openc_congr`, `carry_mirror`; 4.3(a), 4.3(b) |
| 88 | tooth 0 of r lies on the link line of (r, r') iff r' \| r* - 2; at every cut c < r: home aligned about 1/r* iff the turn-conjugate mirror (2 - r*) has two teeth at every row <= c iff no link line from a row <= c passes through tooth 0 of r; the twin statement equals: above every q a row r whose tooth 0 lies on no link line from below | K, W | `link_line`, `own_turn_lands`, `home_inverse`; 4.2, 4.3(c) |
| 88 | FALSE AS STATED: "home is aligned about M_t at cut c iff neither t nor 2t - 1 is on a row"; instance c = 5, t = 10 (s = 3), home pair (-1, -19) open, 5 \| 10; holds on the units | W | 4.3(a) |
| 89 | the arrow r -> r' (r' \| r* - 2): every row has one; 2 - r* is the product of the signed arrow rows with multiplicity; the turn sends k_r to k_(2 - r*), home carried by the arrow rows | K, W | `LineSK50Walk.arrow_exists`, `row_factor`, `row_mod6`, `arrow_signed`, `turn_multiplier`; 1.2 |
| 89 | every arrow goes down (r' <= r - 2 for r = 1 mod 6; r' <= (r + 2)/5 for r = 5 mod 6) except the arrow from a lower twin p to p + 2, which is then p's only arrow; off the twin members every arrow is strictly down | K | `arrow_down_one`, `arrow_down_five`, `arrow_up`, `not_twin_down`; 1.2 |
| 89 | the rows of a twin pair have exactly one arrow each, to each other | K | `twin_arrow_lower`, `twin_arrow_upper`; 1.2 |
| 89 | every walk reaches a twin member; every nonempty closed set of rows holds a twin pair; the minimal nonempty closed sets are exactly the twin pairs | K | `walk_ends`, `closed_has_twin`, `twin_pair_closed`, `twin_minimal`, `minimal_is_twin`; 1.2 |
| 89 | landing tooth of r -> r' is k_w, w = (2 - r*)/r'*, cofactor -w; the other arrows are the rows of w; \|k_r'\| < \|k_r\| except on twin arrows (k_r' = -k_r); one step = the turn, then the inverse carry by w on w's comb; only the choice of r' is outside the family | K, W | `landing_own`, `carry_comp`; 1.3 |
| 89 | T(r'): tooth m' is an arrow iff its turn partner is an own column of a row; the rows keeping it out sit at m' = a'' - h''/r'*; the arrow's other arrows are the rows on column m' of the leg line | K, W | `landing_own`, `partner_strike`, `partner_never`; 2.2 |
| 89 | step above S: the rows with every arrow in S correspond one to one to the multipliers u made of S's signed rows with \|2 - u\| prime (r* = 2 - u); -k_r = k_u sits at tooth k_(u/s*) of each row s of u | K, W | `arrows_of_multiplier`, `turn_multiplier`, `landing_own`; 2.3 |
| 89 | on r -> r' -> r'' the walk enters r''s replay at offset D(r, r') from k_r' and leaves at offset 0; D = 0 exactly on twin arrows | W | `landing_own`, `link_halves`; 3.2 |
| 89 | along a walk: home and the twin own columns (k_p, -k_p) are alignments no row below p blocks; every other step r -> r' is the block of r's tooth-0 alignment by the smaller row r', and every blocker of tooth 0 is an arrow | K, W | `prime_open`, `own_turn_zero`, `not_twin_down`, `MirrorLegs.home_open`; 3.4 |
| 89 | the twin statement equals: above every q a row with an upward arrow, equivalently minimal closed sets above every q; equal to session 88's 4.2 (the same witnesses) | W | 4.2 |
| 89 | ends(r) (twin pairs reached) is nonempty; for non-twin r it is the union over the arrows; lower members at most r; depends only on the rows of 2 - r*; r = q^2 - 2 reaches exactly what q reaches | W | `walk_ends`, `closed_has_twin`, `not_twin_down`; 4.3(a) |
| 89 | on home's carry orbit the turn is u -> 2 - u, fixed point home; the pair (k_u, k_(2-u)) is aligned at cut c iff no row <= c divides u(2 - u) | W | `turn_multiplier`; 4.3(c) |
| 90 | carry of a turn pair {u, 2 - u} by s = 1 - 6k_s: 2 - su = s(2 - u) + 12k_s, k_(su) = k_s + s k_u; a row of s never blocks 2 - su, a row r not on s blocks iff u = 2/s mod r; an arrow r of u stays an arrow of su iff r \| k_s; a common arrow of u and s is never an arrow of su | K | `LineSK51Up.carry_arrow`, `common_arrow_lost`, `partner_index`, `partner_never`; 1.2, 2.2 |
| 90 | along carries v = v0 + Mm the rows that never block 2 - uv are exactly the rows of u and the rows of M not dividing 2 - u v0; every other row blocks once per period r | K | `progression_rows` (from `linear_live`); 1.3 |
| 90 | turn of a product: (2 - u)(2 - u') = (2 - uu') + 72 k_u k_u'; kept arrows of u are those with r \| k_u' (session 87's ladder rule in another arrangement) | W | 2.2, 2.3 |
| 90 | square step: w = 3 - 2u is the multiplier at column -2k_u with 2 - w = 2u - 1; f = u w^2 at column 144k^3 - 3k, 2 - f = (2 - u)(2 - w)^2, 2(-f) = T(12k) - 2; every row of the image is a row of the pairs at columns k and -2k; never a twin pair for k != 0 | K | `square_step`, `T_sub_two`, `T_add_two`; 3.2 |
| 90 | level step on turn pairs: column n -> 36n^3 - 3n, u -> (1 + u)(2 - u)^2 - 1 = 1 - T(1 - u), 2 - g = (3 - u)u^2 - 1 = T(1 - u) + 1; the level image of column 2n is column 2m, m the square image of column n | K | `level_column`, `level_multiplier`; 3.3, 3.4 |
| 90 | a map naming a row of a smaller pair on every image never yields a twin pair (the image's rows are its own numbers, above every smaller pair's numbers); carry and product with \|s\|, \|u\| > 1 and the square step are such maps | W | 4.3(a) |

FALSE AS STATED this session:
- (1.3) "A progression of carries v = v0 + Mm keeps a row r off 2 - uv, for r on neither u nor M." Instance: u = 1,
  M = 6, v0 = 1, r = 5; m = 1 gives v = 7 and 2 - 7 = -5. Counterpoint: the rows of u, and the rows of M not dividing
  2 - u v0, are kept off for the whole progression. Adjudication: refuted for every other row; `progression_rows`
  is the exact form.
- (4.3(c)) "Every blocker of a level image of a twin pair walks back to that twin pair", and its sharpened form "for a
  row s on T(X) -+ 1 some row of s* - 2 lies on X^2 - 1 or on an earlier level". Instance: column 2, (11, 13), goes
  to 1691 = 19 * 89; 19* - 2 = 17, on neither 11 * 13 nor T(12) -+ 1, and 19's walk ends on (17, 19).
  Counterpoint: the laws in hand speak of s (off the base, off earlier levels, s = +-1 mod 9), never of s* - 2.
  Adjudication: refuted; the relation between s* - 2 and X stays OPEN with no candidate law.

## 7. Where line S stands

PROVED in the kernel this session: `LineSK51Up` (6 theorems). The kernel holds 641 theorems in 54 files.
- The four upward maps on turn pairs sort into two kinds. The carry, the product and the square step put a row of a
  smaller pair on every image (every blocker named), so they never make a twin pair. The level step names only
  exclusions and congruences (off the base and earlier levels, +-1 mod 3^(k+1), the band, 1 mod (X + 1)^2 and
  -1 mod (X - 1)^2), and yields twin pairs (column 1 -> 33).
- The square step and the level step are the two halves of one number T(12n): (T(12n) -+ 2)/2 at column m with every
  row named, T(12n) -+ 1 at column 2m with new rows only.
- Between "new rows only" and "single rows" stands session 80's witness: N = T(X) - 1 is a single row iff a witness
  exists for the single prime X + 1, and N' likewise with X - 1.
- The statement left, OPEN: a construction, from the column alone, of a witness that serves for a twin base pair
  (equivalently, by the level step, twin pairs sent to twin pairs infinitely often); in the form of session 89,
  a single row u above every Q with 2 - u a single row.
- OPEN on the tree, not worked here: the matched comparison of session 86, (Z1), (Z2), FW(q).

## 8. Next test (proposal)

The new rows of the level image, as a map on rows. For a row p = +-1 mod 9, the columns X with p | T(X) - 1 are the
three roots of y^3 - 3y - 1 mod p, and they are the images under T of the roots of the previous level. Build, for
one row p first, where its three root classes sit relative to the classes of the base pair's rows (which p is
excluded from by `step_coprime`) and to the classes where p's own arrow rows (the rows of p* - 2) sit on the leg line:
a rule on offsets, argument first. This is the place 4.3(c) leaves open: the tie, if any, between the arrows of a new
blocker and the column that made it.

## 9. Prior art

- Dirichlet 1837 (one linear family, 1.3).
- Dickson polynomials and the cyclic cubic of conductor 9 (the class +-1 mod 3^(k+1), session 76).
- Pocklington 1914; Lehmer 1930 and Morrison 1975 (the witness, session 80).

