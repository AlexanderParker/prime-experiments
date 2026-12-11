# Session 116, line S: the split of a leg into row times cofactor, and the cross alignment as a mirror walk

Parent: session 115 (the carry, K76). Spawned by its blocking object: the set of cofactor columns {t} of the rows of
each composite leg. Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

Wording correction to S115 (from primes-ce's check). "172's level 3 is 971 * (82-digit prime) * (79-digit prime)" is
across both legs. The level-3 minus leg of 172 is itself an 82-digit prime; the plus leg is 971 * (79-digit prime).
Similarly 30: the minus leg is a 61-digit prime, the plus leg 487 * 647 * (56-digit prime).

## 1. Pre-registration (written before any computation)

Coordinates.
- Column x holds the signed value 1 - 6x, and cplus x t = x + t - 6xt, with (1 - 6x)(1 - 6t) = 1 - 6 cplus x t
  (K55 `cplus_spec`).
- Level value Y = 6m. Minus leg: signed value 1 - Y = 1 - 6m, column m. Plus leg: signed value Y + 1 = 1 - 6(-m),
  column -m (K66 `legs_one_tree`).
- A row x of the minus leg with cofactor column t: cplus x t = m. A row x' of the plus leg: cplus x' t' = -m.
- Mirror slot of x: 1 + 6x, the value of column -x.

Theory.
(1) The split as an object.
  - Fixed classes: 3^k | x (K75), and the cofactor column is fixed by the row (cancellation: 1 - 6x != 0).
  - Exchange law (cplus identity): two rows x1, x2 of one leg with x2 dividing the cofactor of x1, i.e.
    t1 = cplus x2 s, have t2 = cplus x1 s. So the cofactor columns of one leg are the cplus complements in one
    factorization. The set {t} is the set {x} read through the complement map x -> (column of L*/(1 - 6x)).
  - Two legs: (1 - 6x)(1 - 6t) + (1 - 6x')(1 - 6t') = 2 (the legs differ by 2).
  - Nothing else: given the leg, {x} is its set of prime divisors, and {t} follows. The kernel laws act on residues of
    Y; the split is the divisor set of the integer 1 - 6m.
(2) The cross alignment as a walk.
  - A prime d = |1 - 6z| divides the mirror slot 1 + 6x iff x takes one step to z (K66 `step_iff_dvd`).
  - So d divides the mirror slots of a left row x and a right row x' iff x and x' share the one-step target z (K65
    `common_arrow`). By K76 `row_align_cross` that holds iff d | 12(t + t') - 2.
  - The mirror slot of x is prime iff x's one-step targets are only 0 and -x (its own mirror step, K66
    `mirror_step`).
  - The cross law acts only on shared targets. A target z of x that no row of the other leg (or of the same leg, or an
    earlier level, or a pin) also reaches is private. No law in K50-K76 acts on a private target.
  - So excluding the cross alignment for every d below a bound gives gcd(mirror x, mirror x') = 1 for that pair, not
    primality. The brief's "if excluded for all d below the square root, that mirror slot is prime" holds only for the
    d that a row of the other leg could share.
(3) The converging question. A law forcing a prime mirror slot would have to exclude the private targets of some row.
  The construction offers no relation through which a private target is seen. Every relation in K50-K76 (pins, carry,
  row alignment) is a congruence shared with another object of the construction. The blocking object is the private
  target set of the rows: the prime factors of 1 + 6x shared with no other mirror slot, leg or pin of the base's tower.

What the kernel already decides (read first).
- cplus algebra: K55 `cplus_spec`, `cplus_comm`; the leg columns: K64 `leg_cplus`, `leg_cplus'`.
- Steps and mirror steps: K66 `step_iff_dvd`, `mirror_step`, `div_step`; shared targets: K65 `common_arrow`.
- The cross congruence: K76 `row_align_cross`.
- Not stated: cofactor uniqueness, the exchange law, the two-leg sum, the cross law as a shared-target statement, and
  the mirror slot prime iff the trivial step set.

Predictions.
- P1 kernel: `cofactor_unique`, `row_exchange`, `cross_sum`, `cross_target`, `mirror_prime_steps`.
- P2 data, the 55 bases at levels 1, 2 (complete factoring of legs and mirror slots):
  - the exchange law on every ordered pair of distinct rows of a leg: 0 exceptions;
  - the cross law (shared target iff d | 12(t + t') - 2) on every prime d of a mirror slot and every row of the other
    leg: 0 exceptions.
- P3 the prime factors of composite mirror slots, as (row, d) pairs: the private ones are more than 50% of all pairs.
  Shared means one of:
  - the cross leg;
  - another row of the same leg;
  - a pin (A, B, an earlier leg);
  - a carried prime (a mirror slot of an earlier-level row).
- P4 measurement:
  - the 20 capped level-3 cofactors of S115 split completely with FLINT's factoring (quadratic sieve), timings
    printed, at least one new level-3 edge among the 9 capped bases;
  - level 4 of 30 and 172 with ECM-smooth search to 64 bits, caps printed.

Refutation. P2: one exception refutes the law or the script. P3: 50% or less would mean shared primes carry most of
the mirror slots' factors; then the next child is the shared-target graph. P4 is a measurement; a cofactor that does
not split is printed as a cap.

Next child, fixed in advance. If P3 holds: the private target set of a row as an object in its own coordinate. A
private target z of x is a step x -> z with no other edge of the base's tower into z. Read whether the private targets
of the rows of one level are fixed by anything at a larger scale: the tree below z, the level of z's own gear, and
whether z is a row of some later level of the same base.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | five kernel laws | 6 theorems (K77): the five plus `same_target` | holds |
| P2 | exchange and cross laws, 0 exceptions | exchange 0 of 942; cross 0 of 2532; two-leg sum 0 | holds |
| P3 | private pairs > 50% | 648 of 961 = 67.43% | holds |
| P4 | 20 cofactors split; at least one new level-3 edge; level 4 of 30, 172 with caps | all 20 split; no new edge; level 4 see section 3 | split holds; new-edge prediction FALSE AS STATED |

## 2. Setup

The kernel file is `proofs/LineSK77Split.lean` (imports LineSK76Carry).

Scripts:
- `session116.py` (output `session116_out.txt`): the 55 bases n <= 300, levels 1 and 2. Legs and mirror slots are
  factored completely (sympy factorint, no limit).
- `session116b.py` (output `session116b_out.txt`):
  - the 20 composite level-3 cofactors left by S115 (factorint limit 10^7), completed with FLINT's `fmpz.factor`
    (trial division, ECM, quadratic sieve); each time is printed;
  - level 4 of bases 30 and 172 with FLINT's `factor_smooth(64)`. CAP: two level-4 legs keep a composite cofactor,
    printed with its digit count.

## 3. Results

The split (PROVED).
- `cofactor_unique`: the cofactor column of a row is determined by the row (1 - 6x is never 0).
- `row_exchange`: if x2 divides the cofactor of x1 (t1 = cplus x2 s), then t2 = cplus x1 s. The cofactor columns of one
  leg are the cplus complements of its row columns in its factorization.
- `cross_sum`: a minus-leg row and a plus-leg row of one level have (1 - 6x)(1 - 6t) + (1 - 6x')(1 - 6t') = 2.
- Check: exchange law 0 exceptions on 942 ordered pairs of distinct rows of one leg; cplus x t = leg column for every
  row; two-leg sum 0 exceptions.

So the set {t} of one leg carries no information beyond the set {x} of its rows. Both are the divisor set of the
integer 1 - 6m, read in columns.

The cross alignment as a walk (PROVED, `cross_target`, `same_target`). Let z be a one-step target of a row x (that is,
1 - 6z divides the mirror slot of x).
- z is a one-step target of a row x' of the other leg iff 1 - 6z | 12(t + t') - 2.
- z is a one-step target of a row x' of the same leg iff 1 - 6z | 12(t' - t).
- Check: cross law 0 exceptions on 2532 checks; the other mirror slot is divisible in 142.

The mirror slot as a step set (PROVED, `mirror_prime_steps`). For x != 0, 1 + 6x is prime iff the only one-step targets
of x are 0 and -x. A twin column x is a column whose step set and whose mirror's step set are both trivial.

The prime factors d >= 5 of composite mirror slots at levels 1, 2, as (row, d) pairs: 961 pairs, of which 648
(67.43%) are private. The full table of flags (shared through: cross leg, same leg, pin, carry):

| flags | pairs |
|---|---|
| private | 648 |
| pin | 68 |
| same | 34 |
| cross | 33 |
| carry | 30 |
| pin + carry | 22 |
| cross + pin | 21 |
| same + pin | 19 |
| cross + carry | 19 |
| cross + same + pin | 14 |
| same + carry | 12 |
| same + pin + carry | 10 |
| cross + same + pin + carry | 9 |
| cross + same | 8 |
| cross + pin + carry | 8 |
| cross + same + carry | 6 |

Level 3, completed. All 20 cofactors split, 0.5 s to 1172.7 s each (the 86-digit cofactor of 247's minus leg is the
slowest). The factors are listed in full in `session116b_out.txt`.
- Every level-3 row has 27 | y.
- The level-3 edges of the 18 bases are the same 10 as in S115, at 7 bases. The completed cofactors add no edge.
- With level 3 complete, the bases with no edge at levels 1..3 are 30, 38, 70, 87, 110, 137, 138, 170, 172, 213, 247
  (11 bases).

Level 4 of 30 and 172 (factor_smooth(64); every row found has 81 | y):

| base | leg | digits | rows found | mirror prime | cap |
|---|---|---|---|---|---|
| 30 | - | 183 | 2444128507, a 174-digit prime | none | complete |
| 30 | + | 183 | 51031, 2204009, 38366966070868663 | 2204009 | 156-digit composite |
| 172 | - | 245 | 2917, 181277, 4693303, 1019970354830689 | none | 214-digit composite |
| 172 | + | 245 | 309583, a 239-digit prime | none | complete |

- Base 30 has an edge at level 4. The row 2204009 = 6 * 367335 - 1 is prime, its mirror slot 2204011 is prime, and the
  row is above R = 182. So 30 -> 367335, with 3^4 | 367335 (= 81 * 4535), as `edge_three` requires.
- Base 172 has no edge among the rows found at level 4, with a 214-digit cofactor capped.

## 4. Mechanism

The split is the divisor set of one integer.
- A leg's signed value 1 - 6m factors as a cplus product of the row columns. Each cofactor column is the cplus product
  of the others (`row_exchange`), and is fixed by its row (`cofactor_unique`).
- The two legs are tied by one relation, their signed sum 2 (`cross_sum`), which is the legs differing by 2.

The cross alignment is a shared step target. A prime d = |1 - 6z| of the mirror slot of x is the step x -> z (K66).
It is also a step x' -> z from a row of the other leg iff 12(t + t') = 2 mod d. That is a mirror-walk relation between
the two legs: two rows meeting at one target.

But a mirror slot is prime iff x has no nontrivial target at all (`mirror_prime_steps`). The cross law, the same-leg
law, the pins and the carry each act only on targets that x shares with another object of the base's tower. A target
of x that nothing else reaches is private, and no law in K50-K77 sees it. In range, 67.43% of the targets of rows with
composite mirror slots are private.

The converging question. A law forcing a prime mirror slot would have to exclude every private target of some row.
Every relation the construction provides is a congruence between two of its objects, so it only sees shared targets.
The blocking object is the private target set of the rows: the prime factors of 1 + 6x that divide no other mirror slot,
no leg, no pin and no carried value of the base's tower.

Excluding the cross alignment for all d below a bound, for a pair (x, x'), gives only gcd(1 + 6x, 1 + 6x') = 1 below
that bound. It does not make 1 + 6x prime.

Prior art: the divisor structure of an integer; no other line needed.

## 5. Laws

Kernel file `proofs/LineSK77Split.lean`, importing LineSK76Carry: 6 theorems.
- It was built alone on one thread; the first build was clean. Olean written.
- Audit `session116_axioms.txt`: 999 theorems in 80 files, 0 sorryAx. Five new theorems rest on propext,
  Classical.choice and Quot.sound; `cross_sum` rests on propext and Quot.sound.

The laws:
- L77.1 `cofactor_unique` PROVED. cplus x t = cplus x t' gives t = t'.
- L77.2 `row_exchange` PROVED. From cplus x1 t1 = m, cplus x2 t2 = m and t1 = cplus x2 s follows t2 = cplus x1 s.
- L77.3 `cross_sum` PROVED. From cplus x t = m and cplus x' t' = -m follows (1 - 6x)(1 - 6t) + (1 - 6x')(1 - 6t') = 2.
- L77.4 `cross_target`, `same_target` PROVED. The shared-target form of K76 `row_align_cross`, `row_align_same`.
- L77.5 `mirror_prime_steps` PROVED. For x != 0: Prime (1 + 6x) iff every one-step target of x is 0 or -x.
- L77.6 Private targets: no law in K50-K77 acts on a step target of a row that is shared with no other object of the
  base's tower. This is a statement about the kernel. MEASURED: 648 of 961 (row, d) pairs are private.

## 6. Counterpoints and adjudications

- P4 FALSE AS STATED. "At least one new level-3 edge among the 9 capped bases": the 20 cofactors split completely and
  add no edge.
  - Counterpoint: the new rows are large primes (15 to 61 digits). A prime mirror slot of that size is rare, while the
    rows that gave the 10 edges were small.
  - Adjudication: the prediction is refuted. Level 3 of the 18 bases is now complete, with 11 bases having no edge at
    levels 1..3. Level 4 gives base 30 an edge.
- The brief's reading "if the cross alignment is excluded for all d below the square root of a mirror slot, that
  mirror slot is prime" is FALSE AS STATED as a general rule.
  - Counterpoint: it holds when every prime of the mirror slot is shared with the other leg.
  - Adjudication: in range most primes of composite mirror slots are private (67.43%), and the cross law does not
    act on them (section 4).
- The split as an object adds no law beyond cplus algebra.
  - Counterpoint: the split is the object the open statement depends on.
  - Adjudication: the exchange, uniqueness and sum laws are all there is at the level of columns. What decides the
    statement is the private targets, which the construction does not relate to anything.

## 7. Where the line stands

- The open statement (mirrorPrime for every twin base) is a condition on the private step targets of the rows of some
  level: some row x above R must have none.
- The construction relates every shared target (cross, same leg, pin, carry) by a congruence (K75-K77). It relates no
  private target to anything.
- In range: 44 of 55 bases have an edge at levels 1..3 (complete), plus base 30 at level 4. The 10 bases left are 38,
  70, 87, 110, 137, 138, 170, 172, 213, 247.
  - Base 172: level 4 is read up to a 214-digit cap.
  - The other 9: level 4 not read.

Open items.
- OPEN: every twin base has a row of some level k >= 1 whose step set is trivial (mirror slot prime) and which lies
  above R.
  Next test, fixed at registration: the private target set of a row as an object. Read where a private target z sits:
  - the level of z's own gear as a gear of the base, i.e. whether 1 - 6z is a row of a later level of the same base
    (`gear_one_leg`, K58 order law);
  - the tree below z.
  The question is whether "private" is itself fixed by the base's tower at a larger scale.
- OPEN, measurement: level 4 of the 10 bases with no edge at levels 1..3 (ECM-smooth search, caps printed).
Correction (session 117): the private classification above did not test the legs of the row's own level. 104 of the 648 private pairs are rows of that level (102 in the other leg through d | t, K58 cross_arrow_N; 2 in the same leg). The private set is 544 of 961 pairs (56.61%); see session117.md section 4.
