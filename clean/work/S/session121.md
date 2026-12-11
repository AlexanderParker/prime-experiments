# Session 121, line S: the mirror layer in its own coordinate

Parent: session 120 (the line as one construction, the duality K81, the constraint list C1-C11, the missing object:
a selecting relation on the mirror-layer map x -> {divisors of 1 + 6x}). The brief came from primes-ce; primes-e8
is not listed, so the report goes to the sender.

## 1. Pre-registration (written before any computation)

Objects. Take a twin base n (55 of them with n <= 300), X = 6n, and a level k in {1, 2}.
- A row q of level k (prime q >= 5 dividing Y_k - 1 or Y_k + 1) has signed form q* = +-q = 1 mod 6.
- Its mirror slot is s = 2 - q* (= 1 + 6x for the row column x).
- For each prime factor d of s (all d >= 5, since s = 1 mod 6):
  - the group G_d holding u_n mod d: F_d* if (X^2 - 4 | d) = 1, the norm-one torus if it is -1, order N = d - 1 or
    d + 1 (K69 `half_torus`, `gear_torus`);
  - the order o = ord u_n mod d, with its 3-depth v3(o) and the index N / o;
  - the 3-depth e = v3(N) of the group.
- Class of d, in this priority order:
  - pin: d | AB;
  - leg: d is a row of n at a level 0..2 (o = 3^a or 2 * 3^a with 1 <= a <= 3);
  - later: d is a row at a level >= 3;
  - slot: d divides the slot of another row of n at levels 1, 2;
  - private: none of these.

What the kernel already decides.
- The slot is a function of q alone.
- Mod d the tower of n depends only on n mod d (K79 `row_class`; K60 `lucV_sub_dvd` for every Lucas value).
- q is a row of n by n mod q (`row_class`).
- For coprime q, d the two residues are free together (K80 `crt_free`).
- So at a fixed row q, the K50-K81 laws do not decide the order of u_n mod a divisor d of the slot. They also leave
  every residue of n mod d open (assembled as one law in section 4).
- The class of the slot is decided: s = 1 mod 2 * 3^(k+1) (K75 `mirror_slot_class`).
- The group of u at the row q itself is decided: (X^2 - 4 | q) = 1 iff q = 1 mod 3 (K61 `gate_character`).

Theory. The mirror layer carries no information on the tower of n mod d beyond the class of the slot. The
mechanism:
- the slot is fixed by q;
- n enters mod q (row) and mod d (order) separately;
- CRT frees the pair.

Baseline, stated before computing. For each factor d, u_n is uniform in G_d (up to O(1/N): +-1 are excluded once the
pins are removed). Then P(o = m) = phi(m)/N for m | N. Hence:
- the 3-deficit delta = e - v3(o): P(delta = 0) = 2/3 when e >= 1; P(delta = i) = 2/3^(i+1) for 0 < i < e;
  P(delta = e) = 3^(-e) (and delta = 0 surely when e = 0);
- the index i = N / o: P(i) = phi(N/i)/N. Binned: i = 1, 2, 3, 4, 6, other, each with its expected count summed over
  the factors;
- the probability that d is a row of n at some level: sum of phi(m)/N over m = 3^a, 2 * 3^a dividing N, a >= 1;
- the group depth e. One of d -+ 1 is divisible by 3. The group is F_d* or the torus with probability 1/2 each,
  independent of d mod 3. So P(e = 0) = 1/2 and P(e = m) = 3^(-m) for m >= 1, for factors with no forced class.

Expected departures fixed by the construction, predicted in advance.
- D1, the prime slots. When s is prime, d = |s| and s = 1 mod 2 * 3^(k+1). If s is positive then d = 1 mod 3 and
  the split group has e >= k + 1. If s is negative then d = 2 mod 3 and the torus has 3 | d + 1. The group depth of
  prime slots departs from the e-baseline in the forced direction. The order baseline given e still holds.
- D2, the partner of a twin column (prime slot): is it a row of n? Baseline: the probability above, about 1/(2c)
  when n' = 3^j c. Prediction: no excess.

Predictions.
- P1: for all non-prime-slot factors, every bin of delta and of the index is within 3 standard deviations of the
  baseline count. This holds per level (1, 2), per group (split, torus) and per class (private, all).
- P2: the e-distribution of the non-prime-slot factors is within 3 sd of {1/2, 1/3, 1/9, ...}.
- P3: the prime slots show D1 exactly (every one in the forced class), and their order bins match the baseline given
  e.
- P4: the class counts. Pins and leg rows among slot factors are rare (expected counts from the baseline sum); slot
  sharing between rows happens only at small d.

Refutation. Any bin of P1 or P2 outside 4 sd is a departure. Its mechanism is then named from the construction,
stated as a relation, and proved.

Next child, fixed in advance.
- If no departure appears: the blocking object is the additive shift q* -> 2 - q*, which no multiplicative object of
  the tower sees. The next child is the shift itself, as an object in the tower's coordinate. The question is what
  the tower fixes about q* mod d for the divisors d of 2 - q*, i.e. q* = 2 mod d. That is a residue condition on the
  row at the modulus d. In the tower's coordinate it reads as "the prime q lies in the class 2 mod d". Then: does the
  tower of n constrain the classes of its own rows modulo the small primes d?
- If a departure appears: its mechanism, as a relation proved in the kernel.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | order bins within 3 sd, every split | uniform-in-group baseline: rows of n among slot factors 120 against 62.9 (z +11.91); index 4: 45 against 74.6 (z -3.78) | FALSE AS STATED; departure, mechanism L82.1 (section 3) |
| P1, exact null | (added after the departure, section 4) | 991 factors with c != 1: every e, deficit and index bin within 2.3 sd; the row bin is 28 against 44.0 (z -2.92; level 2: -3.05) | MEASURED; below the 4 sd refutation line |
| P2 | group depth baseline | uniform baseline: e = 1 z -4.44, e >= 3 z +6.66; exact null given d: all bins within 1.75 sd | FALSE AS STATED for the baseline that ignores d's class; holds under the exact null |
| P3 | prime slots forced class | 144 prime slots, 0 exceptions | MEASURED |
| P4 | pins and sharing as expected | pins 163 against 161.1 (exact null); slot sharing only at d <= 127 (15 primes) | MEASURED |

## 2. Results (2026-12-11)

Scripts:
- `session121.py` / `_out.txt`: the full table (522 rows, 1105 slot factors, every factorization complete with
  python-flint, no cap) and the uniform-in-group baseline;
- `session121b.py` / `_out.txt`: the decomposition and the opposite-leg law;
- `session121c.py` / `_out.txt`: the exact null.

The table, in brief (the full table is in `session121_out.txt`, 1,105 factor lines under 522 rows):
- Classes of the slot factors: pin 163, row of n at a level 0..2 ("leg") 142, row at a level >= 3 none, a factor of
  another row's slot 183, private 617.
- Pins: 15 distinct d (5 ... 107).
- Rows of n: 90 distinct d.
- Shared with another slot: 15 distinct d, all <= 127.

The departure (P1). Against the uniform-in-group baseline, slot factors are rows of n 120 times against 62.9
expected (z +11.91). Decomposition (`session121b_out.txt`):

| position of d relative to the row q | t = 0 (the leg is q) | t != 0 |
|---|---|---|
| row of the opposite leg, same level | 104 | 12 |
| row of the same leg, same level | 0 | 8 |
| row at another level | 0 | 18 (level 0: 10, level 1 for q at level 2: 6, level 2 for q at level 1: 2) |
| pin | 0 | 163 |
| not a row | 0 | 800 |

- 104 of the 120 come from the 44 rows whose leg is the row itself (cofactor c = 1, cofactor column t = 0).
- With them removed, rows of n are 24 against 35.6 expected: no excess.

## 3. Mechanism and laws (kernel, `C:/dev/primes/proofs/LineSK82Slot.lean`, imports LineSK81Dual)

The two signed legs of a level sum to 2: (1 - Y) + (Y + 1) = 2. A row q* of the minus leg has cofactor
1 - 6t: 1 - Y = q*(1 - 6t). Then:

    2 - q* = (Y + 1) - 6 t q*.

The mirror slot of a row is the opposite leg, shifted by 6t times the row. In columns this is the cplus relation
m = x + t q* read at the mirror (K77 `cofactor_unique`), with offset t q* from the leg column m.

- L82.1 `slot_shift`, `slot_shift'`: the slot is the opposite leg minus 6 t q*, for both legs.
- L82.2 `opposite_slot`, `opposite_slot'`: a divisor d of the opposite leg, coprime to 6q*, divides the slot iff
  d | t.
  - Checked on every pair (row q, row d of the opposite leg at the same level): 1,264 pairs, 0 exceptions; 116 pairs
    with d | slot.
  - This is the whole excess: the opposite leg's rows are in the slot exactly through the cofactor column.
- L82.3 `slot_prime_leg`: if t = 0 the slot is the opposite leg, and the slot is prime iff the opposite leg is
  prime.
  - This is the only case in which the relation produces a prime slot from the tower: both legs prime, the K68
    `leg_succ` edge.
  - The 44 rows with t = 0 (44 prime legs: 28 at level 1, 16 at level 2) and their 104 factors are this case.
- L82.4 `slot_free`: take a fixed row q at level k and a modulus d coprime to q. For every residue r there is a base
  n = n0 mod q with q still a row at level k (same slot). The tower of n mod d, and every Lucas value V_m(6n) mod d
  (hence the order of u_n mod d), is that of r.
  - This is the independence step. The slot is fixed by q, the row is fixed by n mod q, and the order at d is fixed
    by n mod d (K79 `row_class`, K60 `lucV_sub_dvd`, K80 `crt_free`).

Audit `session121_axioms.txt`: 1022 blocks, the 6 new theorems on [propext, Classical.choice, Quot.sound],
0 sorryAx.

## 4. The rest of the mirror layer against the exact null

The null, conditioned on d itself (`session121c.py`):
- n mod d is uniform over the d - 2 residues allowed for a twin base (X != +-1 mod d when d is not 6n -+ 1);
- each trace of order m > 2 in a group of order N carries phi(m)/2 residues;
- X = +-2 are the pins.

It is tested on the 991 factors outside L82.3, leaving out the d = 6n -+ 1 (10).

| set | pin obs/exp | row obs/exp (z) | e bins max abs z | deficit bins max abs z | index bins max abs z |
|---|---|---|---|---|---|
| all (991) | 163 / 161.1 | 28 / 44.0 (-2.92) | 0.95 | 1.07 | 1.27 |
| level 1 (332) | 71 / 64.5 | 19 / 23.4 (-1.11) | 1.75 | 0.85 | 1.23 |
| level 2 (659) | 92 / 96.6 | 9 / 20.6 (-3.05) | 0.49 | 1.39 | 1.90 |
| d < 1000 (701) | 163 / 161.0 | 28 / 43.5 (-2.86) | 0.99 | 0.53 | 1.32 |
| d >= 1000 (290) | 0 / 0.1 | 0 / 0.5 (-0.70) | 0.55 | 0.94 | 2.28 |

- Outside L82.1-L82.3, the divisors of the slots follow the exact null in the group, the group depth, the 3-deficit
  and the index of u_n mod d. The u-orders of the private factors are those of a random base residue.
- The row bin is low (z -2.92 overall, -3.05 at level 2), below the registered 4 sd line. No mechanism is named for
  it; it is an open item (section 7).
- D1: all 144 prime slots lie in the forced class: s = 1 mod 2 * 3^(k+1), with d = 1 mod 3 for s > 0 and d = 2 mod 3
  for s < 0. The order bins of the prime slots match the baseline given e (largest z +2.95, level-1 deficit 0).
- The naive e-baseline failed only because it ignored that d's class mod 3 is fixed by d. The exact null conditions
  on d and holds.

## 5. The converging question

- Does a relation act on the mirror layer uniformly in c and in the level, in the shape S120 named? Yes, one:
  L82.1/L82.2.
  - It is an identity at every level, for every row, with no hypothesis on c.
  - It selects: among the divisors of the opposite leg, it removes every one not dividing t and keeps every one
    dividing t.
  - It produces a prime slot only at t = 0, where the slot is the opposite leg (L82.3). That is the prime-leg edge
    K68 `leg_succ`.
- In the owner's terms: the mirror walk of a left-leg row lands at the right leg, offset by 6 t q*. The alignment
  with the right leg is exact when the cofactor column is 0, and partial (the common divisors are those of t)
  otherwise. Nothing in the construction blocks the alignment at t = 0, and nothing forces t = 0.
- The blocking object. For t != 0 the slot is L_opp - 6 t q*.
  - Its divisors that do not divide the tower are free of the base (L82.4; measured on 991 factors under the exact
    null).
  - What remains is the integer pair (q*, t) itself: the factorisation of the leg into the row and its cofactor.
  - A prime slot with t != 0 means L_opp - 6 t q* is prime, where L_opp = 2 - q*(1 - 6t). So the slot is a value
    of the fixed form 2 - q* read at a row q* whose cofactor is 1 - 6t.
  - The missing object, exactly: a relation between the cofactor column t of a row and the primality of the shifted
    opposite leg L_opp - 6 t q*, over the rows of one leg. The relation must not be a congruence mod any divisor of
    the tower (L82.4 frees those).
  - The S120 missing object narrows to this: the selecting relation is L82.2 on the tower's own divisors. The
    remaining selection is on the factorisation (q*, t) of a leg.

## 6. Counterpoints and adjudication

- P1 refuted. Counterpoint: the uniform-in-group baseline was the wrong null. It ignored that d's class is fixed by
  d, and that the twin condition removes X = +-1.
  Adjudication: correct for the e-bins and a share of the rows. The row excess (z +11.91) is not a null artefact:
  104 of its 120 are L82.3, a law proved in the kernel. Under the exact null and with L82.3 removed, the rows are
  low, not high.
- Counterpoint to L82.1 as new: it is the cplus relation (K77 `cofactor_unique`, constraint C5) rewritten.
  Adjudication: as an identity, yes. Its content for the mirror layer is new: the slot is the opposite leg at offset
  6tq*, so the opposite leg's rows are exactly the slot's divisors that divide t (L82.2). C5 read "product relations
  fix no single factor". L82.2 corrects that for the slot: the product relation fixes which tower divisors the slot
  has.
- Counterpoint to section 5: L82.3 produces only what K68 `leg_succ` already gives.
  Adjudication: correct. It places `leg_succ` inside the mirror layer as the t = 0 case of one law. It also shows that
  the t != 0 slots are the same object at a nonzero offset.

## 7. Open items

- OPEN, the box: mirrorPrime n for every twin base n.
  Next test: the slots at nonzero offset as one object. For each leg, the family {L_opp - 6 t_i q_i*} over its rows
  q_i, with t_i the cofactor columns. These are the values 2 - q_i*.
  - Pre-register: is there a row whose t_i shares no prime with L_opp - 6 t_i q_i*, beyond the exact null?
  - In columns, x_i = m - t_i q_i*: the row columns are the leg column minus the cofactor offsets. The question is
    what the tower fixes about the offsets t_i q_i* as integers, not residues.
- OPEN, the row deficit under the exact null (28 against 44.0, z -2.92). Next test: split by the level of d against
  the level of q, and by d's leg. Candidate: K74 `legs_disjoint`, read at the slot (a row d at level i fixes
  Y_k = -+2 mod d for k > i).
- PROVED here: L82.1-L82.4.
- MEASURED here: the opposite-leg law on 1,264 pairs (0 exceptions); the exact null on 991 factors; D1 on 144 prime
  slots (0 exceptions).
