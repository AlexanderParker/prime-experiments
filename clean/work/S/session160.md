# Session 160, line S: descent on the cancellation sum

Child of S159 (`session159.md`; `unstick_S.md` section 32, idea 32-i(i)). Date: 2026-12-17.

Record point: `session159.md` section 11 now records the manager's independent check of the three level-4 generators
and of the primes 163 and 647.

Notation as in S159. pi is a generator of P above p (theta = r0 mod p, the first root). x = eps pi with eps a
cyclotomic unit times a sign. f(eps) = Sum_J log|2 - x_J| = log|N(2 - x)|. A window point is x with N(x) = -p,
N(2 - x) = p + 2 (D = 2).

## 1. The descent in its own coordinate (written before computing)

**1.1 f on the unit lattice.** Write eps = +-prod_b eta_b^(k_b) over the LLL-reduced cyclotomic units eta_b
(S159, n - 1 of them). The coordinate is k in Z^(n-1) with a sign bit. Each J contributes log|2 - x_J|:
- it is large where |x_J| is large;
- it is near log 2 where |x_J| is small or x_J < 0;
- it is very negative where x_J is near 2.

So f is governed by the embeddings with large |x_J| (they cost log|x_J|) and by the few embeddings near 2 (they pay
for them). The window value log(p + 2) is reached by cancellation of these two kinds of terms, not by every term
being small. A local move k -> k +- e_b multiplies every x_J by eta_b(J)^(+-1): it moves all embeddings at once, by
the log vector of eta_b (length 3.9 .. 6.2 at v = 3, 7.7 .. 14.5 at v = 4).

**1.2 The congruence.** x = 2 mod Q at the root s reads dl(pi(s)) + Sum k_b dl(eta_b(s)) + e (p + 1)/2 = dl(2) in
Z/(p + 1). This is updated in O(n) per move at all n roots. Every state reached is tested at all roots. A congruent
x has N(2 - x) = +-(p + 2) k with k a nonzero integer. Then k = +-1 together with N(x) = -p and D = 2 is a window
point, checked by an exact norm.

**1.3 The method (bounded beam).**
- Starts: for each generator pi, eps = 1 and the Babai point toward the constant target log(p)/n (S159).
- At each step every state in the beam is expanded by the 2(n - 1) moves +-e_b, each with both signs.
- The W states with the smallest f that are not yet visited are kept.
- Every expanded state is tested for the congruence.
- Bound: W = 64 states, T = 60 steps, every generator found by the S159 coset search.
- Coverage: one P per Galois orbit; every Q above p + 2, through the congruence at all roots; the units are the words
  reached in T steps from the starts.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| GATE | the descent of 1.3 reaches a window point for 1188 and for 1755 at v = 3 | no | either column with no window point in the bound |
| LDS3 (the law) | EW => at v = 3 for 675: the descent of 1.3 reaches x with N(x) = -4049, N(2 - x) = 4051 | no (K109 is the converse) | the bounded descent with no window point for 675 |
| LDS4 | EW => at v = 4 for 1620: the descent of 1.3 reaches a window point for 9719, 9721 | no | the bounded descent with no window point for 1620 |

Predictions:
- GATE holds.
- LDS3 holds: f allows cancellation, so the descent finds the configurations S159 missed.
- LDS4 fails in the bound. The moves at v = 4 are about twice as long as at v = 3, against a cap half as large.
- If either fails, the smallest congruent cofactor is fully factored and read against the ramified prime and small
  split primes.

**Scorecard:** section 4.

## 3. Results

Script: `session160a.py v p [W] [T]`. Generators come from the S159 coset search; for v = 4 they are read from
`session159a_gens_v4_9719.txt`. Outputs, each with the full per-generator table, every window point found and the
three smallest congruent cofactors (exact, factored):
- `session160a_v3_{4049,7127,10529,9719,13931,16361,17657,20897,21059}.txt`;
- `session160a_v3_16361_W256.txt`;
- `session160a_v4_9719.txt`, `session160a_v4_9719_W256.txt`.

Exact norms are resultants with T^v(x) + 1, of degree 27 or 81.

**3.1 Gate (W = 64, T = 60).**

| column | pair | generators | states tested | congruent | distinct window points (D = 2) |
|---|---|---|---|---|---|
| 1188 | 7127, 7129 | 5 | 1816284 | 6696 | 3 |
| 1755 | 10529, 10531 | 6 | 2177594 | 5844 | 5 |

GATE holds.
- For 1188, one window point is a generator itself (step 0). The other two are reached at steps 32 and 48.
- For 1755, the window points are reached at steps 0, 7, 25, 47 and 59.
- f reaches 0 for every generator: the descent runs down to x with 2 - x a unit. The window points are crossings of
  the level log(p + 2) on the way down, with the congruence.

**3.2 675 (4049, 4051), W = 64, T = 60.** There are 18 generators, 6527524 states, 42760 congruent and **8 distinct
window points of A_3**, with exact norms N(x) = -4049, N(2 - x) = 4051, D = 2. One of them, at step 31:
x = 1 - c_4 + c_6 + c_7 - c_11 + c_13 + c_14 - c_18 - c_19 + c_20 + c_21 - c_25 - c_26 (basis 1, c_1 .. c_26), and
Z = 1 - x. **EW => at v = 3 for 675: PROVED by instance.**

**3.3 The other open level-3 columns (read-across at v = 3).**

| column | pair | generators | bound | distinct window points | one window x (basis 1, c_1 ..) |
|---|---|---|---|---|---|
| 1620 | 9719, 9721 | 4 | W 64, T 60 | 1 | (0,0,0,0,0,1,-1,1,0,1,-1,1,-1,0,-1,0,0,0,0,0,0,-1,1,0,0,-1,0) |
| 2322 | 13931, 13933 | 2 | W 64, T 60 | 1 | (0,0,1,0,0,1,0,1,1,0,0,-1,0,0,0,0,-1,-1,-1,0,1,0,1,1,0,1,1) |
| 2727 | 16361, 16363 | 2 | W 64, T 60: 0 (min k = 3); W 256, T 150: 11 | 11 | (1,0,1,-1,1,-1,0,1,-1,2,-2,2,-1,1,0,-1,1,-2,2,-1,1,0,-1,1,-1,2,0) |
| 2943 | 17657, 17659 | 1 | W 64, T 60 | 1 | (0,1,0,-1,1,1,1,0,0,0,0,0,-2,-2,0,1,-1,-1,3,2,-1,-1,2,1,-3,-1,2) |
| 3483 | 20897, 20899 | 1 | W 64, T 60 | 1 | in `session160a_v3_20897.txt` |
| 3510 | 21059, 21061 | 3 | W 64, T 60 | 3 | in `session160a_v3_21059.txt` |

Every point has exact norms N(x) = -p, N(2 - x) = p + 2, D = 2. Together with S157-S158 (135, 270, 378, 432, 837,
1188, 1755) this gives:

**EW => at v = 3 holds for all 14 window twins of level >= 3** (135, 270, 378, 432, 675, 837, 1188, 1620, 1755,
2322, 2727, 2943, 3483, 3510). Each is a window point of A_3, by an exact instance. With EW <= (S151, K109) the window
twins of level >= 3 and the window points of A_3 are the same set of pairs.

**3.4 v = 4, 1620 (9719, 9721).**

| bound | states tested | congruent | min f reached, per generator | smallest congruent cofactor k (exact) |
|---|---|---|---|---|
| W 64, T 60 | 3517220 | 28893 | 29.26, 23.65, 45.96 | -295245492819551 = -20899 * 14127254549 (generator 0, its start) |
| W 256, T 150 | 35462538 | 295035 | 23.65, 23.65, 38.68 | the same element, reached from generator 1 at step 34 |

The other two cofactors at W 64 are:
- -22461504325328561631 = -3 * 7487168108442853877;
- -41320720630371368817 = -3^3 * 3889 * 393519429257939.

At W 256 the third is -2657069104010394057 = -3 * 1459 * 27701 * 21914464141. All factorizations are complete.

**No window point at v = 4.** The descent has a floor at f = 23.65 against the window level log 9721 = 9.18: it never
crosses the window level.

**3.5 The cofactors (read-out).** Every prime in the cofactors is 3 (the ramified prime) or = +-1 mod 243:
20899 = 1, 14127254549 = -1, 3889 = 1, 393519429257939 = -1, 7487168108442853877 = -1, 1459 = 1, 27701 = -1,
21914464141 = 1. This is
the decomposition law: a prime dividing a norm from K_4 to the first power splits completely. Every one-step unit move
from these near-misses was tested in the beam, and none lowers the cofactor. Removing a split prime from 2 - x needs a
non-unit change of x.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| GATE | window points for 1188 and 1755 | 3 and 5 distinct | holds |
| LDS3 | EW => at v = 3 for 675 by the descent | 8 distinct window points | **PROVED** (instance) |
| LDS4 | (predicted to fail) a window point for 1620 at v = 4 | none at W 64, T 60 nor at W 256, T 150; floor f = 23.65 | FALSE AS STATED for both bounds (my prediction of failure held) |
| read-across | (not pre-registered) the remaining open level-3 columns | 1620, 2322, 2727, 2943, 3483, 3510 all reached | EW => at v = 3 complete: all 14 |

## 5. Mechanism

**Level 3.** The descent on f runs from a generator down to f = 0, where 2 - x is a unit. On the way it crosses the
level log(p + 2). Where a crossing state satisfies the congruence x = 2 mod Q, it is a window point. The descent
follows f itself, so the cancellation across embeddings that S159 could not steer is allowed.

The window points are therefore points on descent paths from P's generators to elements of P whose complement is a
unit. Every column of level >= 3 has such a path within the bound, 2727 only with the wider beam.

**Level 4.** The reduced unit steps are about twice as long (log lengths 7.7 .. 14.5 against 3.9 .. 6.2), and the
descent from the three generators settles in a basin with floor 23.65, above log 9721 = 9.18. The window level is never
crossed, so no congruent state with k = +-1 can occur. The floor is the same for two generators and two beam widths.

Prior art: the decomposition law for primes dividing norms from an abelian field (3.5); beam search as a heuristic
descent.

## 6. Counterpoints and adjudications

- **LDS4 (no point at v = 4).** Counterpoint: the floor belongs to the starts and the move set, not to the field. With
  three generators and one-step moves of length at least 7.7, the descent may sit in one basin. Adjudication: LDS4 is
  FALSE AS STATED for the bounds W 64, T 60 and W 256, T 150. EW => at v = 4 for 1620 is OPEN. The next family must
  either start in other basins (more generators, other seeds) or move with shorter steps.
- **EW => at v = 3 by instances.** Counterpoint: fourteen instances at one level are a check, not a law across levels.
  Adjudication: the statement "every window twin of level >= 3 is a window point of A_3" is finite and now settled
  (fourteen exact instances). The converging statement needs every v, and it stays OPEN.

## 7. What it gives

- **The window side at v = 3 is complete.** With EW <= (K109), the window points of A_3 are exactly the window twins
  of level >= 3, and all fourteen are realised. EW => is now settled at v = 1, 2 (S151, measured), v = 3 (S160, exact).
- The level-4 floor is the obstruction now in view. The descent crosses the window level at v = 3 and not at v = 4
  from these starts.
- The converging statement (window points of A_v at unboundedly many v) needs a construction across v. The level-3
  points lie on descent paths that end at units 2 - x. That is the object to carry to v = 4.
- K50-K109 decide none of this session's statements.
- Filter verdict: OPEN.

## 8. Laws

- GATE: holds.
- EW => at v = 3 (every window twin of level >= 3 is a window point of A_3): PROVED, fourteen exact instances
  (S157-S160).
- LDS3 (675): PROVED (instance).
- LDS4: FALSE AS STATED for both stated bounds.

## 9. Open items

- **Next test (two-sided descent at v = 4).** Descend alternately on f(x) = log|N(2 - x)| with x = eps pi, and on
  g(y) = log|N(2 - y)| with y = eps' rho (rho a generator of Q, so that 2 - y lies in P). The left leg x and the right
  leg 2 - x are each other's mirror. Test whether the two descents meet at a common x.
- More starts at v = 4: generators from a wider coset search and Babai seeds toward perturbed targets, to leave the
  f = 23.65 basin.
- The paths at v = 3: read the unit 2 - x at the end of each path that crosses a window point, and whether those units
  have a level-free form.

## 10. Files

`session160a.py` and the outputs in section 3. No kernel file.
## 11. Record (S161)

The manager checked the following independently:
- **The level-3 window rows.** An own script (80 digits over the 27 embeddings of K_3, basis 1, c_1 .. c_26)
  recomputes every window row of this session's level-3 output files. That is 34 distinct elements (675: 8,
  1188: 3, 1755: 5, 1620: 1, 2322: 1, 2727: 11 at W 256, 2943: 1, 3483: 1, 3510: 3), each with N(x) = -p and
  N(2 - x) = p + 2. There are 0 failures.
- **The list of columns.** The window twins of level >= 3 below 161^2 are exactly 135, 270, 378, 432, 675, 837,
  1188, 1620, 1755, 2322, 2727, 2943, 3483, 3510 (14).
- **The level-4 cofactor arithmetic.**
  - 295245492819551 = 20899 * 14127254549 and 2657069104010394057 = 3 * 1459 * 27701 * 21914464141.
  - Every factor is prime and +-1 mod 243, except the 3.
  - 9721 times each cofactor gives the recorded N(2 - x).

Not checked by the manager: the level-4 descent runs (the level-4 elements are not in the output files), the floor
23.65, the step lengths, and the text changes in STATE.md, TREE.md, unstick_S.md section 33 and
line_S_construction.md.