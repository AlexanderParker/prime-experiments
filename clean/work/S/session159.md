# Session 159, line S: EW => at level 4 for 9719, 9721 by unit steering

Child of S158 (`session158.md`; `unstick_S.md` section 31, idea 31-i). Date: 2026-12-16.

Record point: `session158.md` section 11 now records the manager's independent check of the six level-3 forms and of
the mean-log caps.

Notation. N = 3^(v+1), n = 3^v, K_v = Q(theta_v) with embeddings J (1 <= J <= (N - 1)/2, 3 not dividing J),
c_k = zeta^k + zeta^-k (c_0 = 2), s_a = zeta^a - zeta^-a. A window point for the twin pair (p, p + 2) is
x = 1 - Z with N(x) = -p and N(2 - x) = p + 2 (D = 2); x generates a prime P above p, and 2 - x generates a prime Q
above p + 2.

## 1. The steering in its own coordinate (written before computing)

**1.1 The generator.** A generator pi of P (|N(pi)| = p) is taken from the sparse search of S158: signed sums of at
most six cosines Z, matched by meet in the middle on Z = 1 mod P and Z = -1 mod Q. Every match with |N(1 - Z)| = p is a
generator pi = 1 - Z, whatever N(1 + Z) is. If the search finds one, P is principal, with no class-number theorem
used. In S158 at v = 4 for 9719, two of the 81 cosets carried such an element (log-gap part 0.000).

**1.2 The unit lattice.** The cyclotomic units u_a = s_a/s_1, for 2 <= a <= (N - 1)/2 with 3 not dividing a, number
n - 1. They are units of K_v. Their log vectors (log|u_a(J)|)_J span a lattice Lambda of rank n - 1 in the hyperplane
sum = 0. Its index in the full log-unit lattice is h(K_v) (prior art: Washington, Thm 8.2); the index is not used.
Lambda is LLL-reduced (python-flint) on an integer scaling of the log vectors.

**1.3 The target and the condition.** For x = eps pi, log|x_J| = log|pi_J| + (log vector of eps)_J. The window needs
|x_J| and |2 - x_J| near 1 together, so x_J near 1 with a positive sign. The target is the constant vector
T_J = log(p)/n, which has the right sum. Babai's nearest plane on the reduced Lambda gives eps_0. The condition that
makes the norm small and exact is the congruence x = 2 mod Q, read as a discrete logarithm in F_(p+2)^* (order p + 1)
at each of the n roots s:
dl(pi(s)) + sum m_a dl(u_a(s)) + e (p + 1)/2 = dl(2) mod (p + 1), with e the sign bit.
When it holds, N(2 - x) = +-(p + 2) k with k a nonzero integer, and the window is k = +-1.

**1.4 The family searched (complete).** Around each Babai point: every move of at most two steps +-b along the
reduced basis vectors b, times both signs. That is 1 + 2(n - 1) + 4 C(n - 1, 2) unit choices, times 2 signs, for
every generator found and every target in a stated list (the constant target and R random perturbations of it, with
the seed stated). Each candidate is tested for the congruence at all n roots s, and every congruent candidate with
estimated |k| = 1 is checked by an exact norm.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| GATE3 | at v = 3 the steering finds a window point for at least one of the seven columns with a known point (135, 270, 378, 432, 837, 1188, 1755), and its members are exact | no | none of the seven |
| LST (the law) | EW => at v = 4 for 1620: some eps pi in the steered family of 1.4 has N(eps pi) = -9719 and N(2 - eps pi) = 9721 | no (K109 is the converse) | the complete family of 1.4 with no window point |
| LST3 | steering reaches at least one of the seven level-3 columns that have no point yet (675, 1620, 2322, 2727, 2943, 3483, 3510) | no | none of them in the family |

Predictions: GATE3 holds. LST holds: the congruence forces N(2 - x) into (p + 2)Z, and the steering keeps |2 - x_J|
near 1, so some congruent candidate has k = +-1. LST3 holds for at least one column.

If LST fails: the smallest |k| reached among the congruent candidates, then the shadow.

**Scorecard:** section 4.

## 3. Results

Script: `session159a.py`, with three modes:
- `gens v p`: generators of P from the sparse coset search;
- `steer v p R`: the steering;
- `gate3 R`: gens and steer for every window twin of level >= 3.

Outputs: `session159a_gate3.txt`, `session159a_gens_v3_809.txt`, `session159a_gens_v3_9719.txt`,
`session159a_gens_v4_9719.txt`, `session159a_steer_v3_809.txt`, `session159a_steer_v3_9719.txt`,
`session159a_steer_v4_9719.txt`. Norms are exact resultants with T^v(x) + 1 (python-flint).

**3.1 Gate at v = 3 (constant target and 20 perturbed targets, moves of at most two reduced steps).**

| y | pair | generators of P found | congruent candidates | min abs(k) | window hits (exact, D = 2) |
|---|---|---|---|---|---|
| 135 | 809, 811 | 247 | 446823 | 1 | 247 |
| 270 | 1619, 1621 | 58 | 54868 | 1 | 58 |
| 378 | 2267, 2269 | 66 | 42504 | 1 | 132 |
| 432 | 2591, 2593 | 36 | 21456 | 1 | 36 |
| 675 | 4049, 4051 | 18 | 6930 | 3 | 0 |
| 837 | 5021, 5023 | 16 | 4720 | 1 | 16 |
| 1188 | 7127, 7129 | 5 | 1215 | 3 | 0 |
| 1620 | 9719, 9721 | 4 | 584 | 1941 = 3 * 647 | 0 |
| 1755 | 10529, 10531 | 6 | 822 | 1941 | 0 |
| 2322 | 13931, 13933 | 2 | 226 | 489 = 3 * 163 | 0 |
| 2727 | 16361, 16363 | 2 | 178 | 3 | 0 |
| 2943 | 17657, 17659 | 1 | 80 | 27 | 0 |
| 3483 | 20897, 20899 | 1 | 76 | 163 | 0 |
| 3510 | 21059, 21061 | 3 | 228 | 489 | 0 |

Here k is the cofactor in N(2 - x) = +-(p + 2) k. A hit counts every (generator, target, move) that reaches a window
point, so one element is counted many times. The first window x per column (basis 1, c_1 .. c_26) is in
`session159a_gate3.txt`.
- **GATE3 holds:** the steering refinds window points for 135, 270, 378, 432 and 837 (5 of the 7 with a known point).
- It misses 1188 and 1755, where it found 5 and 6 generators.
- It reaches none of the seven columns without a point.
- Where it misses, the smallest cofactors are 3, 27, 163 and their products. 163 = 2 * 81 + 1 and 647 = 8 * 81 - 1
  split completely, and 3 is the ramified prime, so 2 - x picks up one extra small prime.

**3.2 v = 4, 1620 (9719, 9721).**
- P (theta = 25 mod 9719) is principal. The coset search gives three generators of exact norm +-9719, each with
  T2 = 1053:
  - 1 + c_6 + c_65 - c_83 - c_92 - c_116 + c_119 (norm -9719);
  - 1 - c_6 - c_27 + c_30 + c_59 - c_62 + c_89 (norm -9719);
  - 1 + c_1 + c_42 - c_55 - c_104 + c_117 + c_121 (norm 9719).
  The AM-GM floor is 101.6.
- The unit lattice: 80 cyclotomic units, LLL-reduced, with reduced log-basis lengths 7.73 .. 14.54. The Babai error
  bound sqrt(sum |b*|^2)/2 is 27.99, that is 3.11 per embedding (at v = 3: lengths 3.91 .. 6.18, bound 9.45, 1.82 per
  embedding).
- The family: 3 generators x 51 targets x 25602 unit choices. Congruent candidates appear for every (generator,
  target).
- **No window point.** The smallest cofactor among the congruent candidates is k = 4.68 * 10^21 (N(2 - x) about
  4.5 * 10^25), against k = 1 needed.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| GATE3 | a window point for at least one of the seven known columns | 5 of 7 (135, 270, 378, 432, 837) | holds |
| LST | a window point for 1620 at v = 4 in the steered family | none; min k = 4.68 * 10^21 | FALSE AS STATED (complete family of 1.4: 3 generators, 51 targets, two-step moves) |
| LST3 | a new level-3 column | none of 675, 1620, 2322, 2727, 2943, 3483, 3510; min k = 3 at 675, 1188, 2727 | FALSE AS STATED (same family at v = 3) |

My predictions LST and LST3 are refuted.

## 5. Mechanism

The steering controls x = eps pi only to within the covering of the cyclotomic log-unit lattice, and that covering does
not shrink with the level:

| v | per-embedding Babai error | mean-log cap for a window member |
|---|---|---|
| 3 | 1.82 | 0.376 |
| 4 | 3.11 | 0.153 |

The cap is the mean of log|x_J| and of log|2 - x_J| allowed by a member below F_v^2. So the steered x has embeddings
spread over e^(+-3) at v = 4, and |2 - x_J| is uncontrolled. The congruence makes N(2 - x) a multiple of p + 2 but
leaves the cofactor at the size of the spread.

At v = 3 the steering found window points where the coset search had already found many sparse generators (247 for
135). Those are where sparse generators lie close to window points, and the units moved them only a few steps. The
window points themselves are not near-unit at every embedding (T2(x) = 243 = 9n at v = 3): they have
Sum log|x_J| = log p with large positive and negative parts that cancel.

So the mechanism is cancellation across embeddings, and a unit chosen by distance to a fixed target cannot steer it.

Prior art: the short-generator recovery of Cramer-Ducas-Peikert-Regev (cyclotomic units, Babai in the log-unit
lattice).

## 6. Counterpoints and adjudications

- **LST (refuted in the family).** Counterpoint 1: the target is wrong. The window points have spread embeddings, so
  the right target is not constant. Counterpoint 2: moves of two steps are too few against an error of 28.
  Adjudication: LST is FALSE AS STATED for the family of 1.4. EW => at v = 4 for 1620 is OPEN. The next family must
  steer f = Sum log|2 - x_J| itself, not the distance to a target.
- **LST3.** Counterpoint: at 675, 1188 and 2727 the cofactor is 3, one ramified prime from a window point.
  Adjudication: FALSE AS STATED for the family. The near-misses k = 3 are a lead: 2 - x = (p + 2)-prime times lambda.

## 7. What it gives

- P above 9719 in K_4 is principal, with a six-term generator.
- No window point of A_4 is in hand. The converging statement (window points of A_v at unboundedly many v, through
  K109) still has instances only at v = 1, 2, 3.
- Unit steering by distance does not reach the window at v = 4, because the log-unit covering per embedding (3.11)
  exceeds the window's mean-log cap (0.153) twentyfold.
- K50-K109 decide none of this session's statements.
- Filter verdict: OPEN.

## 8. Laws

- GATE3: holds (5 of 7).
- P above 9719 in K_4 is principal: PROVED by the instance generators above (exact norms).
- LST: FALSE AS STATED for the steered family of 1.4.
- LST3: FALSE AS STATED for the same family at v = 3.

## 9. Open items

- **Next test (steer f itself).** At v = 4 for 1620, run a descent on f = Sum log|2 - x_J| over the reduced unit steps,
  from each Babai point and each generator. Keep the congruence at the end by testing the congruent neighbours of the
  minimum; the statement to test is a window point within the stated number of descent steps.
- The near-misses k = 3 at v = 3 (675, 1188, 2727): 2 - x = lambda times a generator of Q. Test whether dividing by
  the ramified prime's generator (2 - theta-type, norm 3) turns them into window points at the next index.
- More generators at v = 4 (the gate shows success tracks the number of generators): coset matches with halves of four
  terms, in a stated sub-family.

## 10. Files

`session159a.py` and the outputs in section 3. No kernel file.
## 11. Record (S160)

The manager checked the three level-4 generators independently with an own script (100 digits over the 81 embeddings
of K_4, c_k = 2cos(2 pi k j / 243), 3 not dividing j, j <= 121):
- 1 + c_6 + c_65 - c_83 - c_92 - c_116 + c_119 has norm -9719;
- 1 - c_6 - c_27 + c_30 + c_59 - c_62 + c_89 has norm -9719;
- 1 + c_1 + c_42 - c_55 - c_104 + c_117 + c_121 has norm 9719;
- each has T2 = 1053.

The manager also checked that 163 and 647 are prime, with 163 = 1 and 647 = -1 mod 81.

Not checked by the manager: the steering runs (gate3 and the steer files), the discrete-log congruence test, the Babai
errors 1.82 and 3.11, and the text changes in STATE.md, TREE.md, unstick_S.md section 32 and line_S_construction.md.