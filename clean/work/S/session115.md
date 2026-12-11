# Session 115, line S: carrying the mirror-slot avoidance from one level's rows to the next

Parent: session 114 (the equivalence chain, K75). Spawned by its next test: the column y = 3^k w of a row as an
object, and whether the avoidance of -1/6 by y mod l is carried from the rows of level k to those of level k + 1.
Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 0. Correction to session 114 (FALSE AS STATED)

Statement in S114: "433 rows of levels 1, 2; 136 prime mirror slots; 56 edges at 34 of 55 bases; 21 bases with no
edge at levels 1, 2".
- Counterpoint (primes-ce): with the level-2 legs fully factored there are 522 rows, 144 prime mirror slots, and
  64 edges at 37 bases. The 8 extra edges are all level 2 with rows above 10^6:
  (72, 3152251), (77, 1177739), (95, 923681501), (248, 49519241), (268, 14302331), (270, 3106781),
  (283, 22824306399391771067), (287, 5456053).
  The 18 bases with no edge at levels 1, 2 are 18, 30, 38, 70, 87, 103, 110, 137, 138, 143, 170, 172, 182, 192, 213,
  217, 238, 247.
- Adjudication: the S114 level-2 reading was capped. It used trial division by the admissible gears below 10^6 plus the
  cofactor when prime. The setup said so, but the counts were reported as if complete. The counts are replaced by
  primes-ce's complete counts, which this session recomputes (P3). The structural laws (column, class, pins) are
  unaffected: they hold for every row.
- From this session on, every factorization is complete or its cap is printed in the output and the report.

## 1. Pre-registration (written before any computation)

Coordinates as in S114.
- Level-k value: Y_k = T^k(6n).
- A row of a leg has signed value ps = 1 - 6y and signed cofactor c = 1 - 6t:
  - minus leg: -(Y_k - 1) = ps * c;
  - plus leg: Y_k + 1 = ps * c.
- Mirror slot: ps - 2 up to sign, i.e. p* = 2 - ps.

Theory.
(1) What level k + 1 inherits.
  - Columns mod 3^(k+2): every row of level k + 1 has 3^(k+1) | y' (K75 at k + 1).
  - Mod a row r of level <= k: Y_(k+1) = -+2 mod r (K65 `gate_later`).
  - Mod the neighbours: Y_(k+1) = -2 mod A, +2 mod B (K62).
  - A row of level k divides no leg of level k + 1 (K74 `gear_one_leg`). It enters the level-(k+1) legs as a factor of
    P = ps * c. With Y_k = 1 - P (minus leg): T(Y_k) - 1 = -P^3 + 3P^2 - 3 and T(Y_k) + 1 = -P^3 + 3P^2 - 1. With
    Y_k = P - 1 (plus leg): T(Y_k) - 1 = P^3 - 3P^2 + 1 and T(Y_k) + 1 = P^3 - 3P^2 + 3.
(2) The carry (hand-down).
  - A prime d dividing the mirror slot of a level-k row sees the level-k value at the row's hand:
    Y_k = 12t - 1 mod d (minus leg) or 1 - 12t (plus leg) (K62 `hand_value`).
  - So Y_(k+j) = T^j(12t - 1) or T^j(1 - 12t) mod d for every j (K62 `hand_level`). The prime d is a pin of every later
    level with pin value delta_j = T^j(+-(12t - 1)).
  - By the pin law (K75), d divides the mirror slot of a level-(k+j) row with cofactor column t' iff:
    - 12t' = delta_j + 1 mod d (minus-leg row);
    - 12t' = 1 - delta_j mod d (plus-leg row).
  - At j = 0 this is the alignment of two rows of one level: d divides the mirror slots of two rows of the same leg iff
    t' = t mod d; of the two legs iff 12(t + t') = 2 mod d.
(3) Where freedom re-enters. The carry fixes, mod each such d, the forbidden residue of the next cofactor column t'.
  It fixes nothing about t' itself: t' is set by how the level-(k+j) leg splits into row times cofactor. When the leg
  is prime (cofactor 1, t' = 0) everything is fixed: d divides the next mirror iff d | delta_j + 1 (minus) or
  d | 1 - delta_j (plus). This is the tower carry of S112. Freedom re-enters at the split of a composite leg.
(4) The converging question. The carry passes forbidden residues forward; it never forces a residue to be avoided. So
  it does not force a level with a prime mirror slot above R. The blocking object is the cofactor column t' of the rows
  of each level (the split of each composite leg), on which no law in K50-K76 acts beyond the forbidden residues.

What the kernel already decides (read first).
- (1): K75 `row_column_y` (columns), K65 `gate_later` (rows pinned), K62 `tc_iter_plus_two` / `tc_iter_minus_two`
  (neighbours), K74 `gear_one_leg`. The polynomial form of the next legs in P is not stated (K37 `T_sub_one`,
  `T_add_one` give it in Y).
- (2): K62 `hand_value`, `hand_level` and K75 `mirror_pin_L` / `mirror_pin_R` give each piece; the composed carry is
  not stated.
- (3), (4): not decided.

Predictions.
- P1 kernel: `next_leg_L`, `next_leg_R`, `hand_pin_L`, `hand_pin_R`, `carry_LL`, `carry_LR`, `carry_RL`, `carry_RR`
  (any j >= 0, any X).
- P2 data, the 55 bases n <= 300, rows of level 1 (legs fully factored), every prime d >= 5 of their mirror slots
  (fully factored), and the rows of levels 1 (j = 0) and 2 (j = 1, legs fully factored): the carry law gives
  0 exceptions.
- P3 with full factoring at levels 1, 2: 522 rows, 144 prime mirror slots, 64 edges above R at 37 bases (primes-ce's
  counts).
- P4 the 18 bases with no edge at levels 1, 2, at level 3 (factored as far as the cap allows, cap printed): at least 4
  of the 18 gain an edge at level 3.

Refutation. P2: one exception refutes the law or the script. P3: a different count means one of the two scripts is
wrong; both are reconciled. P4: fewer than 4 refutes the reading that level 3 adds edges at the rate levels 1, 2 did.

Next child, fixed in advance. If P2 holds and (4) stands: the cofactor columns t of the rows of one level are the
object. Open the split of a leg into row times cofactor in its own coordinate, through the tree walks (K66) from the
leg column to its rows. The question: what fixes the set of cofactor columns of one leg, and whether the alignment
12(t + t') = 2 mod d between the two legs (j = 0) is a mirror walk that can be forced or excluded.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | eight kernel laws | 10 theorems (K76), the eight plus `row_align_same`, `row_align_cross` | holds |
| P2 | carry law 0 exceptions (j = 0, 1) | 0 of 3342 checks (228 divisions) | holds |
| P3 | 522 / 144 / 64 / 37 | 522 / 144 / 64 / 37, the same 18 bases without | holds |
| P4 | at least 4 of 18 bases gain a level-3 edge | 7 of 18 among rows found (cap: 20 composite cofactors) | holds |

## 2. Setup

The kernel file is `proofs/LineSK76Carry.lean` (imports LineSK75Chain). The script is `session115.py`, with output
`session115_out.txt`.
- Levels 1 and 2: every leg is fully factored (sympy factorint, no limit), for all 55 bases n <= 300.
- Carry check: every prime d >= 5 of the mirror slot of every level-1 row (mirror slots fully factored), against every
  other row of level 1 (j = 0) and every row of level 2 (j = 1). Rows whose cofactor d divides are skipped.
- Level 3, for the 18 bases with no edge at levels 1, 2: `factorint(leg, limit = 10^7)`.
  - CAP: 20 composite cofactors are left unfactored, 49 to 86 digits. Each is printed in the output as "composite
    cofactor" with its digit count.
  - Bases with caps: 38 (1), 70 (2), 87 (1), 103 (1), 110 (2), 137 (1), 138 (2), 143 (1), 170 (1), 182 (1), 192 (1),
    213 (2), 217 (2), 238 (1), 247 (1).
  - Bases whose level 3 is fully factored: 18, 30, 172.

## 3. Results

The next legs from a row (PROVED, `next_leg_L`, `next_leg_R`). With P = ps * c the signed product of a row and its
cofactor:
- minus leg (Y = 1 - P): T(Y) - 1 = -P^3 + 3P^2 - 3 and T(Y) + 1 = -P^3 + 3P^2 - 1;
- plus leg (Y = P - 1): T(Y) - 1 = P^3 - 3P^2 + 1 and T(Y) + 1 = P^3 - 3P^2 + 3.

A row of level k enters the next legs only through this product. It divides neither of them (K74).

The hand pin (PROVED, `hand_pin_L`, `hand_pin_R`). A divisor d of the mirror slot of a row with cofactor column t has
Y = 12t - 1 mod d (minus leg) or Y = 1 - 12t mod d (plus leg).

The carry (PROVED, `carry_LL`, `carry_LR`, `carry_RL`, `carry_RR`). Such a d is a pin of every later level T^j(Y), with
pin value h_j = T^j(12t - 1) (minus-leg origin) or T^j(1 - 12t) (plus-leg origin). For a row (ps', t') of the leg
T^j(Y) -+ 1, with d coprime to its cofactor:
- on a minus leg, d | ps' - 2 iff d | 12t' - (h_j + 1);
- on a plus leg, d | ps' - 2 iff d | (h_j - 1) + 12t'.
Check: 3342 checks (level-1 mirror primes against rows of levels 1 and 2), d divides in 228, 0 exceptions.

The alignment of two rows of one level (PROVED, `row_align_same`, `row_align_cross`, the case j = 0). Let d divide the
mirror slot of a minus-leg row with cofactor column t. Then:
- d divides the mirror slot of another row of the same leg iff d | 12(t' - t);
- d divides the mirror slot of a plus-leg row of the same level iff d | 12(t + t') - 2.

Full counts at levels 1, 2 (P3 held): 522 rows, 144 prime mirror slots, 64 edges above R at 37 bases. The 18 bases
without an edge are 18, 30, 38, 70, 87, 103, 110, 137, 138, 143, 170, 172, 182, 192, 213, 217, 238, 247. Both scripts
agree.

Level 3 of those 18 bases, among the rows found under the cap:
- 7 bases gain an edge, 10 edges as (n, row):
  (18, 72253), (18, 4051), (103, 807639013), (143, 187009397), (182, 5021), (192, 2269), (192, 1621), (217, 1619),
  (238, 21061), (238, 2411207).
- Every row found has 27 | y (column law at level 3, 0 exceptions).
- No edge found in range for 11 bases: 30, 38, 70, 87, 110, 137, 138, 170, 172, 213, 247.
  - Level 3 is complete for 30 and 172. Base 172's level 3 is 971 times an 82-digit and a 79-digit prime.
  - At n = 247 the level-3 plus leg is itself an 86-digit prime, and its mirror is the minus leg, which is composite.
  - The other 9 bases have caps; an edge can sit in their unfactored cofactors.

The small level-3 gears recur across bases: 163, 487, 647, 1621, 2269 (= +-1 mod 81). Their teeth are the level-3
tooth sets of S113.

## 4. Mechanism

What level k + 1 inherits from level k, mod a prime d:
- If d is a row of level <= k, or divides A or B: Y_(k+1) = -+2 (fixed pin).
- If d divides the mirror slot of a level-k row with cofactor column t: Y_(k+1) = T(+-(12t - 1)) (the carry, a pin
  whose value is set by t).
- Otherwise: Y_(k+1) = T(Y_k) mod d, fixed by the orbit and nothing else.

In every case the value of the next leg mod d is fixed. What is not fixed is how that leg splits into row times
cofactor. The mirror slot of a row of level k + 1 is divisible by d iff its cofactor column t' hits the one residue
the value forbids. So the carry passes forward, mod every prime d, which residue of the next cofactor column is
forbidden. It does not pass forward an avoidance: the next cofactor column is set by the factorization of the next
leg, and that is where freedom re-enters.

The one case with no freedom: a leg that is prime has cofactor 1 (t' = 0). Then d divides its mirror slot iff
d | h_j + 1 (minus) or d | 1 - h_j (plus), fixed by the earlier level. The mirror slot of a whole leg is the other
leg. This is the tower carry of S112 again: the only full carry is along whole legs.

The converging question.
- The carry does not force a level with a prime mirror slot above R.
- The blocking object is the set of cofactor columns {t'} of the rows of each composite leg, the split of the leg.
- No law in K50-K76 acts on it beyond the forbidden residues.

The owner's alignment appears exactly at j = 0. A prime divides the mirror slots of a left-leg row and a right-leg row
of one level iff 12(t + t') = 2 mod d: a fixed offset between the two cofactor columns. That law governs when a
composite factor is shared; it does not force a prime mirror slot.

Prior art: elementary congruences on the factorization T(Y) -+ 1 = row * cofactor.

## 5. Laws

Kernel file `proofs/LineSK76Carry.lean` (imports LineSK75Chain): 10 theorems.
- Built alone on one thread; the first build was clean. Olean written.
- Audit `session115_axioms.txt`: 993 theorems in 79 files, 0 sorryAx. All 10 new theorems rest on propext,
  Classical.choice and Quot.sound.

The laws:
- L76.1 `next_leg_L`, `next_leg_R` PROVED. The next legs as polynomials in P = ps * c.
- L76.2 `hand_pin_L`, `hand_pin_R` PROVED. d | ps - 2 gives Y = 12t - 1 or 1 - 12t mod d.
- L76.3 `carry_LL`, `carry_LR`, `carry_RL`, `carry_RR` PROVED, for every j >= 0 and every integer Y. The hypotheses
  are: d | ps - 2 for a row of the leg of Y, and d coprime to the later cofactor. The conclusion is the
  divisibility of the later mirror slot as in section 3.
- L76.4 `row_align_same`, `row_align_cross` PROVED. The j = 0 forms.
- L76.5 Freedom re-enters at the split. No law in K50-K76 constrains the cofactor columns of the rows of a composite
  leg beyond one forbidden residue per pin or carried prime. This is a statement about the kernel. The carry check is
  MEASURED with 0 exceptions on 3342.

## 6. Counterpoints and adjudications

- S114's counts are FALSE AS STATED. The adjudication is in section 0; P3 confirms the complete counts.
- The carry fixes every forbidden residue at every level, which looks like a full carry.
  - Counterpoint: a forbidden residue is not an avoided residue. Whether the next row's cofactor column hits it is
    decided by the next leg's factorization.
  - Adjudication: the carry is real and PROVED. It carries the obstruction's location, not its absence.
- P4 held: 7 of 18 bases gained a level-3 edge.
  - Counterpoint: 9 of the remaining 11 bases have unfactored cofactors, so "no edge at level 3" is not established
    for them.
  - Adjudication: the cap is printed. Only 30 and 172 are complete at level 3 with no edge.

## 7. Where the line stands

The open statement (mirrorPrime for every twin base) stands on one free object: the split of each composite leg into
row times cofactor, read as the set of cofactor columns t of its rows.
- Every value mod every prime is fixed by the orbit, the pins and the carry (K62, K65, K75, K76).
- The split is not fixed.
- In range: 37 + 7 = 44 of 55 bases have an edge at levels 1..3 among the rows found.

Open items.
- OPEN: every twin base has a row of some level k >= 1 whose mirror slot is prime and above R.
  Next test, fixed at registration: the split of a leg as an object, through the tree walks from the leg column to its
  rows (K66 `creach`, `step_iff_dvd`; K64 `leg_bridge_N`). What fixes the set of cofactor columns of one leg? And is
  the cross alignment 12(t + t') = 2 mod d a mirror walk (K56 `mirror_walk`) that can be forced or excluded between the
  two legs?
- OPEN, measurement: the 9 capped bases at level 3 (38, 70, 87, 110, 137, 138, 170, 213, 247), and level 4 for 30 and
  172. Next test: ECM on the printed cofactors, with the cap reported.