# Session 117, line S: the private step targets of the rows, read against the base's own tower

Parent: session 116 (the split, K77). Spawned by its blocking object: the private step targets of the rows (primes of a
mirror slot shared with no other mirror slot, leg, pin or carried value). The owner said "Go" after the S116 report; this
round is the next test fixed in S116.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, level value Y = T^k X. A row x of a level-k leg has cofactor column t; a step target of
x is a prime d = |1 - 6z| of its mirror slot 1 + 6x. The tower root: u with u + 1/u = X modulo d (in F_d when
X^2 - 4 is a square mod d, in the norm-one part of F_{d^2} otherwise), ord(u) its order.

Theory.
(1) Pinned orbit. A target d of x pins Y = 12t - 1 (minus leg) or 1 - 12t (plus leg) mod d (K76 `hand_pin`). So for
    every later level j, d divides T^j Y - s iff d divides T^j(12t - 1) - s (resp. 1 - 12t). The target's whole future
    on the tower is the T-orbit of one residue.
(2) Order law reading (K58, K59). d divides a leg of the base's tower at level j iff ord(u) = 2 * 3^(j+1) (minus leg)
    or 3^(j+1) (plus leg). So a private target is reached by the tower at some level iff ord(u) is 3^a or 2 * 3^a.
    Otherwise the orbit of X mod d never meets 1, -1, 2 or -2: the target is private on the whole tower, at every
    scale. Kernel gate: a target of a level-k row that becomes a row at level k + j has 3^(k+j+1) | d - 1 or d + 1.
(3) Consequence for the line. A private target that the tower never reaches is a gear whose u has order with a prime
    factor >= 5 or with 4 | ord(u). Such gears are outside the tower's gear set; the mirror slots draw most of their
    primes from outside it.

What the kernel already decides (read first).
- The pinned residue: K76 `hand_pin_L`, `hand_pin_R`; iteration: K62 `tc_iter_dvd_sub`.
- The order law and its gate: K58 `level_lucas`, K59 `gate_depth`.
- Not stated: the target form (a step target of a row and a later leg), and the gate for a target in tower levels.

Predictions.
- P1 kernel: `target_leg_L`, `target_leg_R` (pinned orbit), `target_gate_L`, `target_gate_R` (3^(k+j+1) gate).
- P2 data (the 648 private (row, d) pairs of S116, levels 1, 2, 55 bases n <= 300; complete factoring of d -+ 1):
  - the order classification agrees with a direct computation of T^j X mod d at the predicted level: 0 exceptions;
  - the pinned orbit T^(j-k)(12t - 1) or T^(j-k)(1 - 12t) agrees with T^j X mod d for j = k..k+6: 0 exceptions.
- P3 reach: the tower reaches fewer than 5% of the 648 private targets at any level; more than 90% are never reached.
- P4 exploratory: the 3-adic valuation of ord(u) against the row's level k. Prediction: no constraint; v3(ord) < k + 1
  occurs in more than 25% of pairs.

Refutation.
- P2: one exception refutes the kernel reading or the script.
- P3: 5% or more reached would make "private" mostly a scale effect; the next child would then be the reach level as a
  function of the row.
- P4: v3(ord) >= k + 1 for every pair would be a new law (the mirror primes inherit the row's 3-depth); the next child
  would prove it.

Next child, fixed in advance. If P3 holds: the mirror primes are gears off the tower. The object is then the order
ord_d(u) for the primes d of a row's mirror slot, against the row's own order 2 * 3^(k+1) or 3^(k+1): which part of
ord_d(u) the row's mirror relation 2 - q* = 0 mod d fixes.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | four kernel laws | 4 theorems (K78) | holds |
| P2 | order classification and pinned orbit, 0 exceptions | 0 and 0 | holds |
| P3 | reached < 5%, never > 90% | reached 105 (16.20%), never 543 (83.80%) | FALSE AS STATED (section 6) |
| P4 | v3(ord) < k + 1 in > 25% of pairs | 529 of 648 (81.64%) | holds |

## 2. Setup

- Kernel file `proofs/LineSK78Private.lean` (imports LineSK77Split).
- `session117.py` (output `session117_out.txt`): the 648 private (row, d) pairs of S116 (reproduced: 648), levels 1, 2,
  55 twin bases n <= 300. For each pair: ord(u) from the complete factorization of d - (X^2 - 4 | d) (sympy, no limit),
  using V_m(X) = 2 mod d iff u^m = 1; the reach level checked by T^j X mod d; the pinned orbit checked for 7 levels;
  the orbit of X mod d walked to its cycle for every never-reached d with fewer than 200000 states.
- `session117b.py` (output `session117b_out.txt`): the same-level reached targets against K58 `cross_arrow_N`.

## 3. Results

Pinned orbit and order law (P2): 0 exceptions on the pinned orbit (648 pairs, 7 levels each) and 0 on the order
classification.

Where the tower reaches the 648 targets:

| reach | pairs |
|---|---|
| earlier level | 0 |
| same level | 104 |
| later level | 1 |
| never | 543 |

- Same level, 104 pairs: the target d is itself a row of the same level.
  - 102 divide the other leg, and then d | t, the row's cofactor column (K58 `cross_arrow_N`).
  - 2 are another row of the same leg (d | c).
  - 0 exceptions (session117b).
- Later level, 1 pair: base 220, level-1 row 1009 (plus leg), target 53, which is a row of the level-2 minus leg.
- The 105 reached pairs are listed in full in `session117_out.txt`.

Why the 543 never-reached targets stay off the tower:

| part of ord(u) | pairs |
|---|---|
| a prime >= 5 | 321 |
| a prime >= 5 and 4 | 132 |
| 4 only | 90 |

The 3-part of ord(u) against the row's level, v3(ord) - (k + 1):

| offset | pairs |
|---|---|
| -3 | 266 |
| -2 | 216 |
| -1 | 47 |
| 0 | 117 |
| 1 | 1 |
| 3 | 1 |

- v3(ord) < k + 1 holds in 529 of 648 pairs (81.64%).
- The 104 same-level pairs sit at offset 0 and the later pair at offset 1.
- Among the 543 never-reached targets, 14 have v3(ord) >= k + 1.

## 4. Mechanism

A target d of a row x pins the level value to one residue: 12t - 1 for a minus-leg row, 1 - 12t for a plus-leg row
(K76). Every later level is the T-orbit of that residue (`target_leg_L`, `target_leg_R`). On the tower root u
(u + 1/u = X mod d), level j is u^(3^j) + u^(-3^j). That equals -1 or 1 exactly when u^(3^j) is a primitive cube or
sixth root of unity, i.e. ord(u) = 3^(j+1) or 2 * 3^(j+1) (K58 order law). Tripling the exponent never removes a prime
factor >= 5 from the order, and never removes the factor 4. So the tower reaches d iff ord(u) is a power of 3 or twice
one, and then only at the one level that power fixes (`target_gate_L`, `target_gate_R`: 3^(k+j+1) | d -+ 1).

Correction to S116. Its private classification did not test the legs of the row's own level. 104 of its 648 private
pairs are targets that are rows of the same level:
- 102 are in the other leg, through d | t (K58);
- 2 are in the same leg, through d | c.
The private set is 544 pairs, not 648. The S116 reading stands with this count: 544 of 961 = 56.61%.

So private targets are, with one exception in range, gears off the tower: primes whose u has order with a prime
factor >= 5 or with 4 dividing it. The mirror slots of the rows draw their primes from outside the tower's gear set.
The tower's own law (the order law) is silent on them at every level. That is the structural sense in which they are
private: not by scale, but by the order of u.

Prior art: the order of a Lucas sequence's root modulo a prime (rank of apparition).

## 5. Laws

Kernel file `proofs/LineSK78Private.lean`, importing LineSK77Split: 4 theorems.
- It was built alone on one thread; the first build was clean. Olean written.
- Audit `session117_axioms.txt`: 1003 printed lines, 998 blocks, 0 errors, 0 sorryAx. All 4 new theorems rest on
  propext, Classical.choice and Quot.sound.

The laws:
- L78.1 `target_leg_L`, `target_leg_R` PROVED. Let d | 1 + 6x for a row x with cofactor column t. Then for every j and
  s, d | T^j Y - s iff d | T^j(12t - 1) - s (minus leg) or T^j(1 - 12t) - s (plus leg).
- L78.2 `target_gate_L`, `target_gate_R` PROVED. Let Y = T^k X and q prime >= 5 be such a target. If the pinned orbit
  meets 1 or -1 at step j, then 3^(k+j+1) | q - 1 or q + 1.
- L78.3 Reach classification. A target d of a row is a row of the base's tower at some level iff ord(u) in
  {3^a, 2 * 3^a}. This is the K58 order law applied to d. MEASURED: 0 exceptions on 648 pairs.
- L78.4 Same-level targets. A target in the other leg of the same level is the K58 `cross_arrow_N` case d | t; a target
  in the same leg divides the cofactor. MEASURED: 104 pairs, 0 exceptions.
- L78.5 MEASURED. Of the 544 private pairs, the tower reaches 1 (base 220, d = 53, level 2) and never reaches 543.

## 6. Counterpoints and adjudications

- P3 FALSE AS STATED ("reached < 5%, never > 90%"): reached 105 of 648 (16.20%), never 543 (83.80%).
  - Counterpoint: 104 of the 105 reached targets are rows of the row's own level. S116 should have counted them as
    shared; they are not private.
  - Adjudication: the prediction is refuted as stated. On the corrected private set (544), the tower reaches 1 (0.18%)
    and never reaches 543 (99.82%), so the theory behind P3 holds. The S116 count is corrected in place in this
    document.
- P4 holds: no inherited 3-depth. 
  - Counterpoint: the 117 pairs at offset 0 could suggest one.
  - Adjudication: 104 of those 117 are the same-level rows, whose order is fixed by the order law. The never-reached
    targets have v3(ord) >= k + 1 in only 14 of 543.

## 7. Where the line stands

- OPEN: every twin base has a row of some level k >= 1, above R, whose mirror slot is prime.
- A mirror slot's private primes are gears off the tower: ord(u) carries a prime >= 5 or a factor 4. No tower law sees
  them, at any level (L78.3).
- Every relation in K50-K78 is a congruence along the tower or between its objects. A law forcing a prime mirror slot
  has to reach gears off the tower.

The only relation that touches an off-tower gear d is the row's own mirror relation q* = 2 mod d, with q a tower gear.

Next test, fixed at registration: the pair (q, d) of a row q and a prime d of its mirror slot, as an object.
- ord_q(u) is 3^(k+1) or 2 * 3^(k+1) (tower).
- ord_d(u) is off the tower.
- q* = 2 mod d.
Read whether ord_d(u) is fixed in any part by q. For example, whether the Lucas root of 2 (the residue q* takes mod d)
under T relates to u mod d, through T^j(2) = 2 and the pinned residue 12t - 1. Pre-register: no part fixed (the
random-order baseline), and test against the 543 never-reached pairs.