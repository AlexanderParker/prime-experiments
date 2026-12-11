# Session 123, line S: the private part of the slot as an object

Parent: session 122 (the box restated as F2, `levelFree n`: the base fixed, the level free; the size floor and the
alignment sizes, K83; the object that stops a size law: the private part of the slot,
P(q*) = |2 - q*| / (gcd(2 - q*, L_opp) gcd(2 - q*, L)), the factors of the slot that are not level-k rows of n). The
brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

Record of the session-122 build (the peer asked for the exact command). This session's Bash tool refused every
command for set-up length, so the build ran from PowerShell:
`Set-Location C:\dev\primes\proofs; lake env lean --threads=1 -o .lake/build/lib/lean/LineSK83Free.olean LineSK83Free.lean`.
The first run exited 0 and printed five linter lines: `haveI` where `have` is preferred (three places),
`Prime.not_unit` deprecated (use `Prime.not_isUnit`), and an unreachable branch after `interval_cases q <;> first |
omega | ...`. I changed the file (have, not_isUnit, `interval_cases q <;> omega`) and ran the same command again: exit 0,
no output. The file the peer rebuilt is the second version; its 0-byte log is the same result.

## 1. Pre-registration, part 1 (written before any computation)

### 1.1 The object

For a row q* of level k of base n (session-122 table: n = 1..300, levels 1, 2, 2954 rows, slot factorizations
complete), each prime factor d >= 5 of the slot 2 - q* has a place in the tower of n:
- pin: d | X^2 - 4 (X = 6n);
- level j >= 0: the j with d | T^j(X) - 1 (minus leg) or d | T^j(X) + 1 (plus leg); at most one such j and one leg
  (K74 `legs_disjoint`, `gear_one_leg`); level 0 means d | 6n -+ 1;
- none: neither.
Relative to the row's level k: below (0 <= j < k), equal (j = k; the shared part), above (j > k), none, pin. The leg
of d is recorded as the same leg as the row or the opposite leg.

### 1.2 What the kernel already decides about the null, and in which population

- Population A, the bases at a fixed row. Fix the row q (prime, level k) and a prime d | 2 - q*, d != q. The bases
  with q a row of level k are a union of residue classes mod q (K79 `row_class`). The place of d in the tower of n is a
  function of n mod d (`row_class` again). The two residues are free together (K80 `crt_free`; K82 `slot_free`
  states exactly this at a fixed row). So in population A the place of d has the residue distribution of a uniform
  n mod d. The counts per place are WRITTEN (session 121): for X uniform over the allowed residues mod d, the trace X
  fixes {u, 1/u}; X = +-2 is a pin; each order m > 2 dividing N = d -+ 1 carries phi(m)/2 traces; order 3^(j+1)
  is level j on the plus leg, order 2 * 3^(j+1) level j on the minus leg (K58 `order_law_N(')`); orders 3 and 6
  (X = -1, 1) are level 0. Twin bases exclude X = +-1 (d - 2 residues, unless d = 6n -+ 1); the other bases use all d
  residues.
- Population B, the levels of one base. Fix n and let the level grow. Then n mod d is fixed and the slot, hence d,
  changes with the level. No kernel law fixes the distribution of the places in this population. The table holds two
  levels per base, so population B is not tested here; the test is population A, mixed over the 300 bases.

### 1.3 The session-121 row deficit, decided in advance

S121: on the 55 twin bases, slot factors (rows with c != 1, d != 6n -+ 1) that are rows of n at a level >= 1: 28
against 44.0 expected, z -2.92.
- It counts as a law if: on the 245 other bases alone (a sample disjoint from S121's) the same bin has z <= -3, and on
  all 300 bases z <= -3.5. The mechanism must then be named and proved.
- It counts as chance if: on the 245 other bases |z| < 2 and on all 300 bases |z| < 3.
- Otherwise OPEN, with a larger range of n as the next test.
- Prediction: chance. Reason: no kernel law ties the place of d to the row q beyond the shared part, and in
  population A the shared part (equal-k) has exactly the residue probability (CRT).

### 1.4 Predictions

- G (gate): the S121 numbers reproduce on the twin bases (28 against 44.0 within rounding).
- L1: on all 300 bases, every bin (pin, below, equal, above, none) at each level and by leg is within 3 sd of the
  population-A null.
- L2: equal-k factors are exactly the shared part: on the opposite leg iff d | t, on the same leg iff d | 1 - 6t;
  0 exceptions (K82 `opposite_slot`; session-122 gcd identity).
- L3: the deficit decision of 1.3: chance.
Refutation: any bin outside 3 sd (L1); any exception (L2); the law condition of 1.3 (L3). Child if L1 fails: the bin
that departs, split by d mod 3^(k+1) and by the group of d, and its mechanism.

### 1.5 Scorecard

| # | Statement | Prediction | Result |
|---|---|---|---|
| G | S121 gate | 28 against 44.0 | holds: 28 against 44.00, z -2.92 |
| L1 | level-map bins against the population-A null | all within 3 sd | FALSE AS STATED: other bases, below/same and below/opp z +3.02 each; adjudicated as selection of the base set (section 3.1); against the sample null every bin within 2.30 sd |
| L2 | equal-k = shared part | 0 exceptions | holds: 152 equal-k factors, 0 exceptions |
| L3 | the row deficit | chance | holds: chance (other bases z +0.84, all bases z -0.43) |

## 2. Pre-registration, part 3 (written after the unstick round, before the kernel file and the test)

The unstick round (unstick_S.md) points twelve of fourteen constraints at one idea: fix the base and read one prime d
along the levels of the tower (population B). The object: the orbit of d along one tower, the residues
Y_k = T^k(6n) mod d for k = 0, 1, 2, ...

Construction. Let u be a root of z^2 - Xz + 1 over the algebraic closure of F_d (X = 6n). Then Y_k = u^(3^k) + u^(-3^k)
(K58 `level_lucas`, `lucV_field`), and ord(u) divides d - 1 or d + 1 (K59 `order_frob`). The tower acts on u by
u -> u^3. Write the order as 3^a m' with m' prime to 3: each level removes one factor 3 until the 3-part is gone, then
cubing permutes the elements of order m'. So from level a on the orbit is periodic, with the period the order of 3 on
the 3-free part.

Statement R (the return law, for every prime d >= 5, every integer X): if d - 1 and d + 1 both divide 3^e (3^P - 1),
then d | T^(e + r + P)(X) - T^(e + r)(X) for every r >= 0. Such (e, P) with P >= 1 exist for every prime d >= 5 (take
3^e the 3-part of d^2 - 1 and P the totient of the 3-free part), and they do not depend on X.

Consequences to prove with it:
- R2 (the handed-down trace returns): if d | T^k(X) - Z with k >= e, then d | T^(k + jP)(X) - Z for every j.
- R3 (no row from the depth on): with P >= 1, d never divides T^(e + r)(X) - 1 or T^(e + r)(X) + 1. A row of level j is
  at a level below e.
- R4 (on the slot): for a level-k row with -(Y_k - 1) = q*(1 - 6t) (minus side) and a slot factor d | q* - 2 with
  k >= e_d, d | T^(k + jP)(X) - (12t - 1) for every j; the same with 1 - 12t on the plus side.

Kernel status before the session: K62 (`level_read`, `hand_value`) reads the levels of the base from k on through Z;
K59 (`gate_depth`) bounds a row's level by the 3-depth; K68 (`basin_two`) pins the tower after a row. No law in
K50-K83 gives a period of the orbit along the levels, or a statement at a fixed base for all levels at once.

Prediction for the exact check (session123b.py): for every prime 5 <= d < 3000 and every residue X mod d, with
(e_d, P_d) from the construction, Y_(e + r + P) = Y_(e + r) mod d for r = 0, 1, 2: 0 exceptions. The minimal period
(the least P' with the return from level e) divides P_d: 0 exceptions. On the session-122 table: every slot factor in
the "above" bin has e_d > k + 1 (R3 with the row's level); every factor with k >= e_d is in the bins pin, below or
none: 0 exceptions.
Refutation: any exception. Child if refuted: the exceptional (d, X) and the orbit there.

Scorecard (part 3):

| # | Statement | Prediction | Result |
|---|---|---|---|
| R | return law, every prime d >= 5, every X | PROVED in kernel; exact check 0 exceptions | PROVED (`tower_return`, `tower_period`); exact check 0 exceptions on 428 primes |
| R2 | handed-down trace returns | PROVED | PROVED (`hand_return`) |
| R3 | no row from the depth on | PROVED; 0 exceptions on the table | PROVED (`return_no_row`); 0 exceptions on 5748 factors |
| R4 | slot factor returns | PROVED | PROVED (`slot_return`, `slot_return'`) |

## 3. Results

### 3.1 Part 1: the level map of the slot factors (session123.py, session123_out.txt)

Population: the 2954 rows of the session-122 table; rows with c = 1 skipped (561 factors), d = 6n -+ 1 at twin bases
skipped (10); 5748 slot prime factors d >= 5 tested. Bins relative to the row's level k; legs same or opposite to the
row's leg. Null: population A, n mod d uniform over the allowed residues (twin bases d - 2, other bases d).

| population | factors | pin | below/same | below/opp | equal/same | equal/opp | above/same | above/opp | none | row bin (level >= 1) |
|---|---|---|---|---|---|---|---|---|---|---|
| twin, obs | 991 | 163 | 3 | 3 | 8 | 12 | 0 | 2 | 800 | 28 |
| twin, exp | | 161.13 | 6.91 | 6.91 | 13.85 | 13.85 | 1.24 | 1.24 | 785.87 | 44.00 (z -2.92) |
| other, obs | 4757 | 460 | 331 | 331 | 74 | 58 | 13 | 7 | 3483 | 220 |
| other, exp | | 502.45 | 284.16 | 284.16 | 61.70 | 61.70 | 10.25 | 10.25 | 3542.33 | 209.77 (z +0.84) |
| all, obs | 5748 | 623 | 334 | 334 | 82 | 70 | 13 | 9 | 4283 | 248 |
| all, exp | | 663.57 | 291.07 | 291.07 | 75.54 | 75.54 | 11.49 | 11.49 | 4328.21 | 253.77 (z -0.43) |

z on the other bases: pin -2.24, below/same +3.02, below/opp +3.02, none -2.61. Splits by level and by size of d are
in the output file in full.

Counterpoint (to L1's refutation): the other bases are the bases with 6n - 1 or 6n + 1 composite; small primes divide
6n -+ 1 there more often than 1/d, so the level-0 part of "below" is enriched by the choice of the set, not by the
slot. Adjudication: replace the uniform null by the sample null (the place of d over the bases n <= 300 of the same
set) and split "below" into level 0 and levels 1..k-1. Result: every bin of every population (twin, other, all; each
level) within 2.30 sd; the level-0 bins of the other bases read 301 against 302.02 and 293 against 301.99. The
departure is the selection of the base set. L1 at the sample null holds.

The deficit decision (1.3): on the 245 other bases the row bin is 220 against 209.77 (z +0.84); on all 300 bases 248
against 253.77 (z -0.43). Both inside the chance condition. The session-121 deficit is chance; at twin bases, level 2
carries it (9 against 20.63 uniform).

L2: 152 equal-k factors; each lies on the opposite leg iff d | t and on the same leg iff d | 1 - 6t: 0 exceptions.

Kernel status of part 1. In population A (bases at a fixed row) the null is decided by the kernel: `row_class`,
`crt_free`, `slot_free`, with the order counts of K58. In population B (one base, the level moving) no law of K50-K83
decided anything; part 3 supplies the first.

### 3.2 Part 2: the unstick round (unstick_S.md)

Twelve of the fourteen constraints (C1, C2, C3, C4, C6, C7, C8, C9, C11, C12, C13, C14) point at one idea: fix the base
and read one prime along the levels (population B). The other two point at the same object from the side (C5 at the
cyclotomic value of a leg, C10 at the small rows of high levels).

### 3.3 Part 3: the orbit of a prime along one tower (LineSK84Return; session123b.py, session123b_out.txt)

Mechanism. Over the algebraic closure of F_d, 6n = u + 1/u and Y_k = u^(3^k) + u^(-3^k); ord(u) divides d - 1 or
d + 1. The tower cubes u. Write ord(u) = 3^a m' with 3 not dividing m'. Each level takes one factor 3 out of the order
until a levels have passed; from then on cubing permutes the elements of order m', and it returns after P levels as
soon as 3^P = +-1 mod m'. The pair (depth, period) is fixed by the prime: the depth is at most e_d = v_3(d^2 - 1) and
the period divides P_d = totient((d^2 - 1)/3^e_d). Nothing in it depends on the base.

Kernel (LineSK84Return, 10 theorems, built clean, audit 0 errors):
- `tower_return`: d - 1 and d + 1 dividing 3^e (3^P - 1) give d | T^(e+r+P)(X) - T^(e+r)(X) for every integer X and
  every r.
- `tower_period`: every prime d >= 5 has such (e, P) with P >= 1.
- `hand_return`: a residue held at level e + r is held at every level e + r + jP.
- `return_no_row`: with P >= 1, d divides neither T^(e+r)(X) - 1 nor T^(e+r)(X) + 1: a prime is a row of no level at
  or above its depth, at any base.
- `slot_return`, `slot_return'`: a divisor d of the slot q* - 2 of a row at level k = e + r divides
  T^(k+jP)(X) - (12t - 1) (minus side), T^(k+jP)(X) - (1 - 12t) (plus side), for every j.
- `tc_iter_one`, `tc_iter_neg_one`, `tc_iter_two`, `tc_iter_neg_two`: T^(i+1)(1) = -2, T^(i+1)(-1) = 2, and +-2 are
  fixed.

Exact check (all residues X mod d, the whole graph of T mod d, primes 5 <= d < 3000, 428 primes):
- the return T^(e+r+P) = T^(e+r) for r = 0, 1, 2: 0 exceptions;
- the least depth e' at which every residue is on a cycle equals e_d at all 428 primes (MEASURED; the kernel proves
  e' <= e_d);
- the least period P' (lcm of the cycle lengths) is a proper divisor of P_d at all 428 primes, and equals
  lcm(ord+-(3 mod A), ord+-(3 mod B)), A and B the 3-free parts of d - 1 and d + 1, ord+- the least P with
  3^P = +-1: 0 exceptions (MEASURED). Examples: d = 17: e 2, P' 4; d = 2969: e 3, P' 780; d = 2999: e 1, P' 74900.
On the table: 5748 slot factors, 4412 with k >= e_d; every one of those is a pin, below or none; every factor in the
"above" bin (22) has e_d >= k + 2: 0 exceptions.

### 3.4 Check against C1-C14

- C1, C2: the return law is a congruence at one modulus that holds identically for every base; it selects nothing.
- C3: compatible; the place of d is still read from n mod d, and the return law says how that place repeats.
- C4: uniform in c.
- C5: not a product relation.
- C6: extends the pin along the levels (R4): the handed-down trace recurs every P levels.
- C7: sharpened: a prime meets the tower as a row only below its depth (R3).
- C8: the return is the transfer C_(3^P) acting as the identity on the cycle part.
- C9: the depth is the 3-part of d^2 - 1 (proved as a bound; MEASURED as exact).
- C10: untouched.
- C11: the return law holds at every base, so it carries no twin strength by itself.
- C12: the slot factors recur (R4).
- C13: a private factor in the "above" bin of a level-k slot has depth >= k + 2, so d >= 2 * 3^(k+2) - 1.
- C14: consistent: every residue pattern of the base is still realised.

## 4. Laws

- L84.1 (PROVED, `tower_return`, `tower_period`). The orbit of a prime d >= 5 along the levels of any tower is periodic
  from the depth e_d = v_3(d^2 - 1) with a period dividing P_d = totient((d^2 - 1)/3^e_d), the same for every base.
- L84.2 (PROVED, `return_no_row`). A prime is a row of no level at or above its depth, at any base.
- L84.3 (PROVED, `hand_return`, `slot_return`, `slot_return'`). A divisor of the slot of a row at a level >= its depth
  holds the handed-down trace again at every level k + jP.
- L84.4 (MEASURED, 428 primes, 0 exceptions). The least depth is e_d exactly; the least period is
  lcm(ord+-(3 mod A), ord+-(3 mod B)). The written argument: an element of order 3^a m' needs a levels to lose its
  3-part, a = e_d is reached in the cyclic group of order d -+ 1 that carries the 3-part, and u^(3^P) = u^(+-1) for
  every u of order dividing A (or B) iff 3^P = +-1 mod A (or B), with one sign for the whole cyclic group.
- L84.5 (MEASURED). The session-121 row deficit is chance: other bases z +0.84, all bases z -0.43.
- L84.6 (MEASURED). Against the sample null the level map of the slot factors departs from no bin (max |z| 2.30).

## 5. The converging question

Does the new object carry a relation on the private part of the slot along the levels of one tower that the residues
and sizes of the base do not already leave free?

It carries a relation along the levels: at each prime d, the residues Y_k mod d of one base repeat with period P'_d from
the depth e_d; a private factor d of a level-k slot with k >= e_d is never a row at a level >= k, and holds the
handed-down trace again at every level k + jP'_d. The relation is the same for every base: it fixes how a residue
travels along the levels, and it leaves the residue of the base itself free (C1, C14). So on the private part it
decides where a factor can sit once it divides the slot, and it does not decide which d divide the slot.

The object that stops it: the row itself moves with the level. A prime d divides the slot 2 - q* of a level-k row iff
q* = 2 mod d. The return law fixes Y_k mod d, but q* is a prime divisor of Y_k -+ 1, and its class mod d is not a
function of Y_k mod d. The exact object is the row set of level k of one base read mod a fixed d: the classes mod d of
the primes q with ord(u_q) = 3^(k+1) or 2 * 3^(k+1). What remains for the box at a base n: for unboundedly many k, a
row q* of level k with q* not = 2 mod every prime d <= sqrt(|2 - q*|), the slot itself a prime.

Next test: population B at one base. For n = 1 (and n = 2, 3), levels k = 1..10, list the rows q < 10^8 (scan q = +-1
mod 3^(k+1), test Y_k mod q by iterating T mod q), read q* mod d for d = 5..47 against the uniform share of the
admissible classes, and count prime slots per level. Pre-registered child: if the class 2 mod d is reached at the
uniform share at every level, the row set of a level is free mod d and the selection of prime slots lies in the joint
distribution of the row's classes across the small primes; if a class is avoided, the order condition on q ties q mod
d to the level, and that tie is the next object to prove.

## 6. Open items

- Closed here: the session-121 deficit (chance); the level map of the slot factors in population A (no departure from
  the sample null); the return law along the levels (PROVED).
- Measurement with no structural content: the L1 departure on the other bases (selection of the base set).
- Genuinely open: the row set of a level of one base read mod a fixed prime (section 5), and the exact least depth and
  period (L84.4) as kernel statements.

## 7. Files

- session123.py, session123_out.txt (part 1); session123b.py, session123b_out.txt (part 3 check).
- unstick_S.md (part 2).
- C:/dev/primes/proofs/LineSK84Return.lean, built by `Set-Location C:\dev\primes\proofs; lake env lean --threads=1 -o
  .lake/build/lib/lean/LineSK84Return.olean LineSK84Return.lean`: the first run printed one error (an arithmetic
  identity in `return_no_row`, second case, with the wrong sign combination); after the fix the second run printed
  nothing, exit 0.
- session123_axioms.txt: 1057 lines through K84, 0 errors, no sorryAx; K84's 10 theorems on the standard axioms (4 on
  propext and Quot.sound only).
