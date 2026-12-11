# Session 101, line S: a law that ties the power test at two different twin pairs

Parent: session 100 (the gate law in the twin pair's own column; K61). Spawned by the open item of session 100: each
member of a twin pair tests a base n by one power condition, and no law of K52 to K61 ties the power conditions at
two different pairs. This session looks for that law.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, Y_k = T^k(X), N_k = Y_k - 1, N'_k = Y_k + 1, L = X - 1, R = X + 1. A prime row p >= 5 has
signed form p* = 1 - 6 k_p (p* = p or -p, whichever is 1 mod 6); its mirror slot is p* - 2 (for p = 6M - 1 this is
-(6M + 1), for p = 6M + 1 it is 6M - 1). The arrow p -> r means r is a prime >= 5 dividing p* - 2. A hold of p on n at
level k, side N, is a split -N_k = p* (1 - 6t) (K55: the level pair's column is m_k = cplus(k_p, t)); t is the
cofactor column. On side N' the split is N'_k = p* (1 - 6t). Power test of n at a prime q above R: u_n^(2 * 3^E) = 1
for any E >= v3(q^2 - 1) (K61 `gate_iff_pow`, whose hypothesis is only v3(q^2 - 1) <= E).

Where a tie can come from. Three places: (a) a relation between the two primes q, q'; (b) a relation between the
bases (n and a base tied to n); (c) a property of the integer n beyond its residues.

T0 (no tie without a relation). For two primes q != q' above R with no relation between them, the gate classes of 6n
at q and at q' are independent: every combination of pass and fail occurs for some residue of n mod qq'. Kernel
decides? No; it is the Chinese remainder theorem with K61 (each member has 3^e - 3 >= 6 gate classes and non-gate
classes). Prediction: holds; a congruence law on n mod qq' tying two unrelated members is FALSE AS STATED, with an
instance from the data (two twin members and two twin bases with crossed outcomes). Counterpoint expected: the tie
must carry a relation between q and q', and the arrow is one.

T1 (one member, tied bases). For a member q and a coprime transfer a (gcd(a, 6M) = 1), n passes at q iff n_a passes;
if n passes at q then every level pair m_k passes. Kernel decides: yes (K60 `tree_undo`, `layer_shift`, `tree_orbit`;
K61 `cyclic_dpow`). Not recomputed.

T2 (the hand-down along an arrow, new). Let -N_k = p* (1 - 6t) (p a row of n at level k on side N). Identity:
Y_k - (12t - 1) = -(p* - 2)(1 - 6t). So for every divisor d of the mirror slot p* - 2 and every j >= 0:
d | N_(k+j) iff d | T^j(12t - 1) - 1, and d | N'_(k+j) iff d | T^j(12t - 1) + 1.
On side N' (N'_k = p* (1 - 6t)) the same holds with the trace 1 - 12t. The mirror slot of a row reads every level of n
from level k on as the levels of one integer, the handed-down trace Z = 12t - 1 (Z - 1 = -2(1 - 6t), Z + 1 = 12t).
Kernel decides? Only the slice j = 0, opposite side (K58 `cross_arrow_N`, K54 `partner_tooth_N`). Prediction: PROVED
(kernel); 0 exceptions on the check.

T3 (the levels below k). With r prime, r | p* - 2, r not dividing X + 2 (resp. X - 2):
r | 12t + 1 iff r divides N_j for some j < k; r | 12t - 3 iff r divides N'_j for some j < k.
Mechanism: T(y) + 2 = (y + 2)(y - 1)^2 and T(y) - 2 = (y - 2)(y + 1)^2, so T^k(X) + 2 = (X + 2) prod_(j<k) N_j^2 and
T^k(X) - 2 = (X - 2) prod_(j<k) N'_j^2, and Y_k + 2 = 12t + 1, Y_k - 2 = 12t - 3 modulo r. Kernel decides? No.
Prediction: PROVED (kernel); 0 exceptions.

T4 (column form). Modulo r | p* - 2, the split map x -> cplus(k_p, x) = k_p + p* x is x -> -1/6 + 2x: the row p acts
on the cofactor column by doubling. So 6 m_k = 12t - 1 mod r: the handed-down trace is the level pair's trace read at
r, and the level pair m_k is the base tied to n by the level walk (u_(m_k) = u_n^(3^k)). Kernel decides? It follows
from K55 `cplus_spec` and T2; written.

T5 (the tie at two pairs). If p is a member of the pair A and r a member of a different pair B (p* - 2 composite), then
r passes the power test for n iff r divides the integer
P_(E-k)(t) = (12t + 1)(12t - 3) prod_(0<=j<E-k) (T^j(12t-1) - 1)(T^j(12t-1) + 1), E >= max(k, v3(r^2 - 1)),
above R. So the power test at pair B is a power test on the cofactor column of pair A. Kernel: T2 and T3 are the steps;
the assembly with K61 is WRITTEN. Prediction: 0 exceptions on the check.

T6 (walks). Along a walk p -> r -> r' the hand-down composes: if r holds n at level k' >= k with cofactor column t',
then r' reads n through 12t' - 1. Written.

Measurement predictions (checks of T2 to T5, and one record of where the arrows land).
- C1: for twin bases n <= 300 (k = 1) and n <= 40 (k = 2), every row p >= 5 of N_k or N'_k, every prime r >= 5 dividing
  p* - 2 with r not dividing X^2 - 4: the gate status of n at r (level and side, from the order of u_n) equals the
  status read from t by T2 and T3. Prediction: 0 exceptions.
- C2: the hand-down hits (arrows p -> r with r a row of n) occur, and on fewer than 5% of the arrows; prediction for
  the hits whose r is a twin member above R: at most a handful. If a hit at a twin member above R exists, the base is
  held through an arrow; record each.
- C3 (T0 instance): two twin members above R and two twin bases with crossed outcomes. Prediction: found.

What would refute: one exception in C1 refutes T2/T3 as written (an algebra error; the identity is checked by ring).
Child to open if C2 shows hits at twin members only at specific t classes: the t classes as a structure.

Scorecard.

| Item | Prediction | Result |
|---|---|---|
| T0 no congruence tie between unrelated members | holds; instance found | WRITTEN (Chinese remainder theorem with K61); instance (19, 197) |
| T1 tied bases | decided by K60 | decided by K60, not recomputed |
| T2 hand-down identity and every level | PROVED, 0 exceptions | PROVED (`hand_value`, `hand_value'`, `level_read`, `hand_level`, `hand_level'`); 0 exceptions on 459 arrows |
| T3 levels below k | PROVED, 0 exceptions | PROVED (`tc_iter_plus_two`, `tc_iter_minus_two`, `low_levels`, `hand_low`, `hand_low'`); 0 exceptions |
| T4 doubling on the column | written | PROVED as an identity (`hand_column`); the doubling reading WRITTEN |
| T5 the tie at two pairs | written, 0 exceptions | PROVED in integer form (`hand_gate`); the power-test assembly WRITTEN; 0 exceptions |
| C2 hits | under 5% of arrows, few at twin members | FALSE AS STATED: 88 of 459 (19.2%); counterpoint and adjudication in section 3 |
| (added after C2) the mirror slot is the other leg displaced by 12t | not pre-registered | PROVED (`mirror_offset`, `mirror_offset'`) |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK62Hand.lean`, importing `LineSK61Sign`; 17 theorems, built alone on one thread,
  exit 0, empty log (after replacing a deprecated name and fixing one coefficient in `mirror_offset'`). Audit
  `session101_axioms.txt`: 819 theorems in 65 files, 0 sorryAx; 12 of the K62 theorems rest on propext,
  Classical.choice and Quot.sound, 5 (`tc_dvd_sub`, `tc_iter_dvd_sub`, `hand_shift`, `hand_column`, `level_read`) on
  propext and Quot.sound only.
- Script `session101.py`, output `session101_out.txt`. Ranges: twin bases n <= 300 at level k = 1 and n <= 40 at
  k = 2; every row p >= 5 of N_k and N'_k; every prime r >= 5 of the mirror slot p* - 2 with r not dividing
  X^2 - 4 or X^2 - 1 (459 arrows). The gate status of n at r is taken from the order of u_n mod r (session 100's
  routine) and compared with the status read from t alone.

## 3. Results

### The law (kernel, K62): the hand-down along an arrow

Statement. Let p be a row of the base n at level k on side N, written as the split -N_k = p* (1 - 6t) (t the cofactor
column; K55: m_k = cplus(k_p, t)). Then
- `hand_value`: T^k(X) - (12t - 1) = -(p* - 2)(1 - 6t). Every divisor d of the mirror slot p* - 2 sees the level value
  Y_k as the integer Z = 12t - 1, the handed-down trace.
- `level_read`, `hand_level`: for every j >= 0, d | N_(k+j) iff d | T^j(Z) - 1 and d | N'_(k+j) iff d | T^j(Z) + 1.
- `tc_iter_plus_two`, `tc_iter_minus_two`: T^k(y) + 2 = (y + 2) prod_(j<k) (T^j(y) - 1)^2 and
  T^k(y) - 2 = (y - 2) prod_(j<k) (T^j(y) + 1)^2.
- `low_levels`, `hand_low`: for a prime r of the mirror slot not dividing X -+ 2: r | 12t + 1 iff r divides some N_j,
  j < k; r | 12t - 3 iff r divides some N'_j, j < k.
- `hand_gate`: with r not dividing X -+ 1, X -+ 2, r is a row of n at some level >= 1 iff r divides Z + 2, Z - 2, or
  T^j(Z) -+ 1 for some j. The whole gate status of n at r is read from the one integer t.
- Side N' (N'_k = p* (1 - 6t)): the same with Z = 1 - 12t (`hand_value'`, `hand_level'`, `hand_low'`).
- `hand_column`: in columns, 6 cplus(k_p, t) - (12t - 1) = -(p* - 2)(1 - 6t). Modulo the mirror slot, p* = 2 and
  k_p = -1/6, and the split map x -> cplus(k_p, x) = k_p + p* x is x -> -1/6 + 2x: the row acts on the cofactor column
  by doubling.
- `mirror_offset`, `mirror_offset'` (found while reading the hits): (1 - 6t)(p* - 2) = 12t - N'_k on side N, and
  (1 - 6t)(p* - 2) = N_k + 12t on side N'. The mirror slot of a row on one leg, times its cofactor, is the other leg
  displaced by the offset 12t. When t = 0 (the row is the whole level number) the mirror slot is exactly the other leg.

Mechanism. The mirror slot of p is where p* = 2. Read there, the split -N_k = p* c becomes -N_k = 2c: the row p is
replaced by 2, so the level value Y_k = 1 - p* c reads as 1 - 2c = 12t - 1. The level walk is a polynomial map
(Y_(k+j) = T^j(Y_k)), so the whole tower above level k is read as the tower of 12t - 1; the factorisations of
T^k + 2 and T^k - 2 carry the levels below k to Z + 2 and Z - 2. The integer t has size about |N_k| / (6p): the
larger the row, the smaller the integer that carries the whole test at its mirror slot.

The tie at two pairs (T5, written). Let p be a member of the twin pair A (column M_A) and r a prime of p's mirror slot
in a different pair B (this happens exactly when the mirror slot p* - 2 is composite). Above R, with
E >= max(k, v3(r^2 - 1)), K61 `gate_iff_pow` and `hand_gate` give: r passes the power test for n iff r divides
P(t) = (12t + 1)(12t - 3) prod_(0<=j<E-k) (T^j(12t - 1) - 1)(T^j(12t - 1) + 1) (side N; side N' with 1 - 12t). The power
test at pair B is a power test on the cofactor column of pair A. This is the law the brief asked for: it ties two
different pairs, and it ties them through the arrow (a relation between p and r) and the level pair m_k (the base tied
to n by the level walk: 12t - 1 = 6 m_k modulo the mirror slot).

Walks (T6, written). If r is itself a row of n at level k' >= k with cofactor column t', the next arrow r -> r' reads n
through 12t' - 1. A walk is a chain of hand-downs, each step carrying the test on one cofactor column.

Checks (C1). 459 arrows; the status read from t alone (level and side) agrees with the order of u_n at r on all 459:
0 exceptions.

### Where the arrows land (C2)

| Hits (r a row of n at level >= 1) by class | Count |
|---|---|
| t = 0 (the row is the whole level number), level k, opposite side | 69 |
| t != 0, level k, opposite side (r divides t; K58 `cross_arrow`) | 10 |
| t != 0, level k, same side (r divides the cofactor 1 - 6t) | 7 |
| t != 0, level k + 1, opposite side (beyond the cross arrow) | 2 |
| read through the levels below k | 0 |
| total | 88 of 459 arrows |

Pre-registered: hits on fewer than 5% of the arrows. FALSE AS STATED: 88 of 459 (19.2%).
Counterpoint: 69 of the 88 are arrows from a row with t = 0, where the row is the whole level number (N_k or N'_k is
prime up to sign) and `mirror_offset` makes the mirror slot exactly the other leg, so every prime of the slot is a row
by construction. On the 390 arrows with t != 0 the rate is 19 of 390 (4.9%).
Adjudication: the statement fails as written because the t = 0 class was not separated. That class is structural: the
two legs of one level are each other's mirror slots, with offset 0. The prediction holds on the arrows with t != 0.

Hits at a twin member above R in a different pair: 12, all with t = 0 (for example base 2: N'_1 = 1693 is prime, its
mirror slot is N_1 = 1691 = 19 * 89, and 19 is the upper member of the pair (17, 19)). With t != 0: 0 in this range.
The t = 0 hits are the left leg aligned with the right leg at offset 0; the bases they hold are already held directly
through the other leg.

### T0: no congruence tie between unrelated members (written)

For two primes q != q' above R with no relation between them, the residues of 6n mod q and mod q' are independent
(Chinese remainder theorem), and each member has 3^e - 3 gate classes and non-gate classes (K61). So no congruence law
on n alone ties the two tests. Instance: q = 19 (pair 17, 19) and q' = 197 (pair 197, 199): base 2 passes at 19 and not
at 197, base 1 passes at 197 and not at 19.
Counterpoint: the tie exists as soon as q' is related to q; the arrow (q' | q* - 2) is such a relation, and K62 is
the tie it carries.
Adjudication: a law tying the power tests at two pairs is relational: it must use a relation between the two primes.
K62 is that law for the arrow relation; T1 (K60) covers the tie between bases at one member.

## 4. Mechanism in one paragraph

A row p of n at level k on the left leg splits the level number as -N_k = p* (1 - 6t). At the mirror slot of p
(where p* = 2) the split reads as -N_k = 2(1 - 6t), so the level value of n is the small integer 12t - 1, and the whole
level tower of n, from level k up and through Z -+ 2 below k, is the tower of that integer. Every prime r of the mirror
slot, which is a member of some other twin pair when the slot is composite, therefore tests n by testing t. Times the
cofactor, the mirror slot is the right leg displaced by 12t: for t = 0 the left leg's mirror slot is the right leg
itself, and the arrow lands on rows by construction. For t != 0 the displacement 12t is the alignment defect between
the left leg's mirror walk and the right leg.

## 5. The statement left. OPEN

Statement (the climb in hand-down form). For every twin base n there is a row p of n (level k >= 1, cofactor column
t != 0) and a prime r of the mirror slot p* - 2 that is a twin member above R with r | P(t); or a row of n that is
itself a twin member above R. Equivalently, by `mirror_offset`: some twin member above R divides both
N'_k - 12t (the right leg displaced by 12t) and P(t).

Where it stopped: the hand-down reduces every step of a walk to a congruence on one cofactor column, and the
displacement 12t measures how far the left leg's mirror slot sits from the right leg. No law yet forces a twin member
of the displaced leg N'_k - 12t to divide P(t).

Next test (proposal). The offset 12t as an object: for the rows p of N_k with small |t| (p near |N_k|), the displaced
leg N'_k - 12t differs from the right leg N'_k by 12t, and the cross arrow says r | t picks exactly the right-leg rows.
Kernel the composition of two hand-downs (a walk of length 2 as one offset on N'_k), and measure, on the 314 twin
bases, at which (k, t) the displaced leg carries a twin member above R that divides P(t).

## 6. Ledger

| Statement | Status |
|---|---|
| mirror slot reads Y_k as 12t - 1 (side N), 1 - 12t (side N') | PROVED (`hand_value`, `hand_value'`) |
| every level from k up is read as the level tower of the handed-down trace | PROVED (`level_read`, `hand_level`, `hand_level'`) |
| levels below k are read through 12t + 1 and 12t - 3 | PROVED (`low_levels`, `hand_low`, `hand_low'`, `tc_iter_plus_two`, `tc_iter_minus_two`) |
| the whole gate status at a prime of the mirror slot is read from t | PROVED (`hand_gate`) |
| the mirror slot times the cofactor is the other leg displaced by 12t | PROVED (`mirror_offset`, `mirror_offset'`) |
| the row doubles the cofactor column at its mirror slot | PROVED as identity (`hand_column`); reading WRITTEN |
| the power test at pair B is a power test on pair A's cofactor column | WRITTEN (K61 with `hand_gate`) |
| no congruence law ties two unrelated members | WRITTEN (Chinese remainder theorem); instance (19, 197) |
| one member across tied bases | PROVED earlier (K60) |
| hits on fewer than 5% of arrows | FALSE AS STATED (88 of 459); holds on t != 0 (19 of 390) |
| the climb in hand-down form | OPEN (section 5) |

Prior art: the Chinese remainder theorem; Chebyshev and Dickson polynomials (T^k + 2 and T^k - 2 factorisations).
