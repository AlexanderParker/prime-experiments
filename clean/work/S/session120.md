# Session 120, line S: the line as one construction; the duality of the two readings; the constraint list

Parent: session 119 (the split mod d, the power law, K80). The brief came from primes-ce; primes-e8 is not listed,
so the report goes to the sender. The construction document is `line_S_construction.md`, in this folder.

## 1. Pre-registration (written before any computation)

Theory.
(1) The duality. Let q be a prime >= 5 and u the tower root of X mod q (u + 1/u = X in the algebraic closure of
    ZMod q).
    - Order part, for any q: q is a row of X at some level i with 1 <= i <= j iff u^(2 * 3^(j+1)) = 1 and u^6 != 1.
      This follows from the K58 order law: the levels i <= j are the orders 3^(i+1) and 2 * 3^(i+1). These are
      exactly the divisors of 2 * 3^(j+1) that do not divide 6.
    - u^6 = 1 iff q | (X^2 - 4)(X^2 - 1) (orders 1, 2, 3, 6).
    - Member part. Let q = 6n' + e (e = +-1) and n' = 3^j * c. The group of order q - e = c * 2 * 3^(j+1) that holds
      u is F_q* (e = +1) or the norm-one torus (e = -1). u^(2 * 3^(j+1)) = 1 iff u is a c-th power there, which is
      K70 `power_image` with d = c (`inImage q e c X`).
    Together, for both members (`twin_duality`): q is a row of X at a level 1..j iff inImage q e c X and
    q does not divide (X^2 - 4)(X^2 - 1). For X = 6n with n < n' the second condition always holds (`edge_power`).
    The converse and the torus member, which S119 left written, are closed by this.
(2) The construction document. Every step of line S as a chain of objects, each labelled KERNEL (theorem, file),
    WRITTEN or MEASURED, with the open statement boxed in leg-side form and its proved equivalents beside it.
(3) The constraint list, and the shape of a law on the split.
    - Every reading of the open statement proved in K50-K81 is a re-expression of one set: the rows of the tower of n
      that are twin members above R.
    - A law that forces a member of this set must:
      - act at the row primes themselves (K79 `row_class`, K80 `edge_class`), not at a fixed modulus (K80
        `target_split_mod`);
      - be uniform in the index c;
      - carry at least the strength of unbounded twin bases (K68 `succ_unbounded`).
    - The shape such a law would have: a statement about the second layer of the leg tree (the step targets of the
      rows = the divisors of their mirror slots, K66 `step_iff_dvd`) that produces a row with a trivial second layer
      (K77 `mirror_prime_steps`).
    - The kernel has the layer (K66 `creach`, K67 `leg_step_iff`). It has no relation that ties the second layer of a
      row to its first-layer data other than the mirror map q* -> 2 - q*. That relation is the missing object.

What the kernel already decides (read first).
- K61 `gate_iff_pow`: rows at levels >= 1 iff u^(2 * 3^e) = 1, under non-pin hypotheses and a 3-depth hypothesis, with
  no upper level bound.
- K69 `basin_pow`, `pow_basin`: rows or pins give u^(2 * 3^(a+1)) = 1, and the converse.
- K70 `power_image`: the c-th power reading for both members.
- K80 `power_level`: the forward direction for the F_q* member.
- Not stated: the exact two-sided level-bounded duality, the order-6 test in integers, their combination for both
  members, and the edge form.

Predictions.
- P1 kernel: `power_duality`, `six_iff`, `twin_duality`, `edge_power`.
- P2 check (`session120.py`): for every twin member q < 3000 with 3 | n' and every residue X mod q, (rows at levels
  1..j) iff (X in the image V_c of the group traces, and X not in {+-1, +-2}). Here the group traces are the y with
  y^2 - 4 a square (e = +1), a non-square (e = -1), or zero. Prediction: 0 exceptions.
- P3: the construction document lists every object from the base to the edge with a label. Every KERNEL label names
  a theorem that exists in the named file (checked by grep in `session120b.py`). Prediction: 0 missing names.

Refutation. P2: one exception refutes the duality as stated (or the script). P3: a missing name is a defect in the
document, fixed before the report.

Next child, fixed in advance. The mirror-layer map, as an object in its own coordinate: x -> {step targets of x} =
divisors of 1 + 6x, for the rows x of a level. Is there a relation between the first layer (rows, fixed by n mod q)
and the second layer (divisors of the mirror slots) that is not a congruence at a fixed modulus? Pre-register the
baseline: the second layer is the divisor set of 2 - q*, related to the first only through the mirror map.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | four kernel laws | `power_duality`, `six_iff`, `twin_duality`, `edge_power` in LineSK81Dual; audit 1016 blocks, 0 sorryAx | PROVED |
| P2 | full residue sweep, 0 exceptions | 48 twin members q < 3000, 60,984 residues, 0 exceptions | MEASURED |
| P3 | every KERNEL label resolves, 0 missing | 114 labels, 86 distinct names, 0 missing (`session120b_out.txt`) | MEASURED |

## 2. Results (2026-12-11)

Kernel, `C:/dev/primes/proofs/LineSK81Dual.lean`, imports LineSK80Split. Four theorems, each on
[propext, Classical.choice, Quot.sound]; audit in `session120_axioms.txt` (1016 blocks, 0 sorryAx).

- L81.1 `power_duality`. For q prime >= 5 and u + 1/u = X: (some level 1 <= i <= j has q | T^i X -+ 1)
  iff u^(2 * 3^(j+1)) = 1 and u^6 != 1. Both directions, from K58 `order_law_N`, `order_law_N'`.
  - Forward: the order 2 * 3^(i+1) or 3^(i+1) divides 2 * 3^(j+1) and is >= 9, so it does not divide 6.
  - Backward: the order divides 2 * 3^(j+1), so it is 3^a or 2 * 3^a. The case a <= 1 divides 6, so a >= 2 and
    i = a - 1 is the level.
- L81.2 `six_iff`. u^6 = 1 iff q | (X^2 - 4)(X^2 - 1). The identity used is
  ((u + 1/u)^2 - 4)((u + 1/u)^2 - 1) = (u^2 - 1)(u^6 - 1)/u^4.
- L81.3 `twin_duality`. For q = 6n' + e (e = +-1), n' = 3^j c, c > 0: (row at a level 1..j) iff
  `inImage q e c X` and q does not divide (X^2 - 4)(X^2 - 1).
  - Both members. The proof is L81.1 + L81.2 + K70 `power_image` with N = q - e = c * 2 * 3^(j+1)
    (K69 `gear_torus`).
  - The hypothesis 3 not dividing c is not needed. With 3 | c the statement still holds: j is then any 3-power
    split, and the image reading uses the matching c.
- L81.4 `edge_power`. For X = 6n with 1 <= n < n': the edge reading at levels 1..j iff `inImage q e c (6n)`.
  - The non-pin condition is automatic: q > 6n + 2, so q divides none of 6n -+ 1, 6n -+ 2.
  - This closes the converse and the torus member left written in S119.

## 3. The edge-residue count (WRITTEN)

At a member q = 6n' + e with n' = 3^j c, the residues X mod q with a row at a level 1..j number exactly 3^(j+1) - 3,
for every c.
- By L81.3 they are the traces of the c-th powers, minus the traces +-1, +-2.
- The group of order q - e = c * 2 * 3^(j+1) is cyclic (F_q* for e = +1, the norm-one torus for e = -1). Its c-th
  powers form the unique subgroup H of order 2 * 3^(j+1).
- The elements of H with u^6 = 1 are the 6 roots of unity of order dividing 6. Their traces are 2, -2, -1, 1.
- The other 2 * 3^(j+1) - 6 elements are not self-inverse (only +-1 are). They pair as {u, 1/u}, and distinct pairs
  have distinct traces (K70 `trace_eq`). So there are (2 * 3^(j+1) - 6)/2 = 3^(j+1) - 3 traces.

MEASURED: every row of `session120_out.txt` (6, 24, 78 for j = 1, 2, 3).

The count is free of c. The density of edge residues at q is (3^(j+1) - 3)/q, and q grows with c. A law on the
split must therefore act uniformly in c (C4 of the construction).

## 4. Reading 5 of the box (WRITTEN assembly)

mirrorPrime n iff there is a twin base n' > n, n' = 3^j c with j >= 1, and a member q, such that `inImage q e c (6n)`.
- Forward:
  - mirrorPrime n gives an edge n -> n' (`chain_bd`), at a level k >= 1 with member q.
  - `edge_three` gives 3^k | n'. Write n' = 3^j c with 3 not dividing c; then 1 <= k <= j.
  - `edge_power` (backward use of the edge at level k) gives `inImage q e c (6n)`.
- Backward: `edge_power` gives a row at a level 1..j. That is an edge n -> n' (`succEdge`), and `chain_bd` gives
  mirrorPrime n.

The kernel holds each step. The assembly is three lines, written here.

## 5. The converging question

- The shape a law on the split needs, read off the constraint list (`line_S_construction.md` section 14):
  - It acts on the rows of the tower of n read at the rows themselves (C3), not at a fixed modulus (C1, C2).
  - It is uniform in c (C4).
  - It produces a row whose mirror slot is prime. By `mirror_prime_steps` that is a row whose second layer in the
    leg tree (its step targets = divisors of 1 + 6x) is trivial.
- Objects in K50-K81 that act on the second layer:
  - `mirror_step` (every x steps to -x);
  - the pins (`hand_pin_*`, `mirror_pin_*`, `carry_*`, `target_leg_*`, `target_gate_*`);
  - the alignments (`row_align_*`, `same_target`, `cross_target`).
- Every pin and alignment holds for every divisor d of a mirror slot (an identity in d). It ties the divisor to the
  row's cofactor t but does not select which d occur. It constrains the tower only when d is shared with another
  object of the tower (a second row, an earlier leg, A or B).
- Answer: no object in K50-K81 has the needed shape. The missing object is a selecting relation on the mirror-layer
  map x -> {divisors of 1 + 6x}, across the rows x of one level: a relation that restricts which divisors the mirror
  slots of a level's rows can have. It must not be a congruence at a fixed modulus, a product relation or a pin
  identity.
- Its first measurable form is the mirror layer of one level as an object in its own coordinate. For each row
  x of level k: the factor multiset of 1 + 6x, and the positions of those factors relative to the tower (shared with
  a later leg, with another row's slot, with A or B, or private).
  - S117 measured that private targets are almost never reached (543 of 544).
  - The next test asks whether the private divisors of the slots carry a structure in the tower's own coordinate
    (their u-orders mod d, read from the base) that is not free.

## 6. Counterpoints and adjudication

- Counterpoint to L81.3: it reads the edge at a single member q with n' fixed. So it says nothing about which n'
  exist.
  Adjudication: correct, and that is its content. It moves the open statement entirely onto the supply of members
  whose c-th power image holds 6n. Its use is to fix the form a law must take (uniform in c, count 3^(j+1) - 3 per
  member).
- Counterpoint to section 5: the pins do select when d is shared (S116, S117).
  Adjudication: correct for shared d. The box needs a prime slot, i.e. no divisor at all besides the slot itself.
  The shared-d selection removes candidates; it never produces one.

## 7. Open items

- OPEN: the box (`mirrorPrime n` for every twin base n). Next test: the mirror layer of one level in its own
  coordinate. For levels 1 and 2 of the twin bases n <= 300: the factor multiset of every row's mirror slot, each
  factor's u-order mod the factor (computed from the base), and the fraction that is private. Pre-register the
  baseline: private factors' u-orders distributed as for random residues.
- PROVED here: the duality, both directions, both members (L81.1-L81.4).
- WRITTEN here: the edge-residue count 3^(j+1) - 3 and the reading-5 assembly.

Files:
- `session120.py` / `_out.txt` (P2);
- `session120b.py` / `_out.txt` (P3);
- `session120_axioms.txt`;
- `line_S_construction.md`;
- `C:/dev/primes/proofs/LineSK81Dual.lean`.
