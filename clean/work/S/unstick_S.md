# Unstick protocol on line S (session 123): the fourteen constraints C1-C14

Line S stands at the box F2 (`levelFree n`, LineSK83Free): for every base n >= 1 and every bound K there are a level
k >= K and a column y with 1 - 6y and 1 + 6y both prime and 1 - 6y dividing a leg Y_k -+ 1 of the tower of n
(Y_k = T^k(6n), T(x) = x^3 - 3x). The constraints C1-C14 (line_S_construction.md section 14) are the bricks: each is a
kernel fact that every candidate law has had to respect. Sessions are numbered by their kernel file: LineSK(m) was
built in session m + 39.

## 1. The wall in one statement

Fix the base. At level k the tower offers its rows: the primes q with q | Y_k - 1 or q | Y_k + 1, each written as a
signed row q* = 1 - 6y with leg L = q*(1 - 6t). The wall:

  W(n, k): some row q* of level k has its slot 2 - q* = 1 + 6y prime, for unboundedly many k.

The slot splits into a shared part (its divisors that are level-k rows of n: those of t on the opposite leg, those of
1 - 6t on the same leg) and a private part (the rest). Every law proved so far reads residues of the base at a modulus
(C1-C4, C9, C12), product relations (C5), the shared part (C6, C12) or sizes (C13). The private part is read by none.

| # | constraint, in one line | object it was aimed at | last law |
|---|---|---|---|
| C1 | the split is free mod a fixed d | the split of a leg as a congruence | `split_mod_free`, K80 (S119) |
| C2 | per-row classes leave residues free | the class of a row and its mirror | `crt_free`, K80 (S119) |
| C3 | a row is fixed by n mod the row | the base read at a row prime | `row_class`, K79 (S118) |
| C4 | edge residues number 3^(j+1) - 3, uniform in c | the edge as a power image | `power_duality`, K81 (S120) |
| C5 | product relations fix no single factor | the products of the legs | `cross_sum`, K77 (S116) |
| C6 | pins and carry act on shared targets | the cofactor through the pins | `carry_*`, K76 (S115) |
| C7 | a gear divides at most one leg, at one level | the tower's divisors | `gear_one_leg`, K74 (S113) |
| C8 | Lucas images are not twin | the transfers C_a(6n) | `image_not_twin`, K74 (S113) |
| C9 | 3-depth of rows and edges | the 3-part of q -+ 1 and of n' | `gate_depth`, K59 (S98); `edge_three`, K75 (S114) |
| C10 | prime legs are edges | the legs as whole numbers | `leg_succ`, K68 (S107) |
| C11 | the box implies unbounded twin bases | the strength of the box | `level_unbounded`, K83 (S122) |
| C12 | slot = opposite leg at offset 6tq* | the slot of a row | `slot_shift`, `slot_free`, K82 (S121) |
| C13 | size floor and alignment sizes | the sizes of (q*, t) | `col_floor`, `align_*`, K83 (S122) |
| C14 | every prime 6n' -+ 1 with 3 | n' is a level-1 row at every size | the realisation of a row | `row_exists`, K83 (S122) |

## 2. Per constraint: object, approaches, what it shows, shadow, ideas

### C1. The split is free mod a fixed d

Object: the split of a leg (q*, 1 - 6t) read as residues mod one fixed gear d.
Approaches:
- S116 (K77): step sets of a row column; the split as targets mod d. Proved every leg has a split mod d with a target.
- S119 (K80): `mod_step_total`, `split_mod_free`, `target_split_mod`: the split is total and free mod every d.
What it shows: no congruence on leg values at one modulus selects or excludes a target. Untouched: what happens to one
d when the level moves at a fixed base (the residue Y_k mod d as a sequence in k).
Shadow: the orbit of the residue Y_k mod d along the levels of one tower.
Ideas:
- 1a. Quantifier switch: fix n and d, let k run. Realisations: (i) prove that Y_k mod d is periodic in k from a depth
  fixed by d, with a period fixed by d alone; counts if proved for every prime d >= 5 and every X. (ii) compute the
  period and depth for all primes d < 10^4 and all residues X mod d; counts if 0 exceptions to the predicted period.
- 1b. Composition with C7: a gear d reaches the tower at one level at most; ask which levels the residue cycle of d
  visits relative to its one row level. Realisations: (i) prove that after its row level d is pinned at -+2 for ever,
  and that before it the cycle never repeats a row value; counts as a kernel statement. (ii) tabulate the orbit type
  (row / pin / cycle) of each slot factor of the session-122 table; counts if every factor fits one type.

### C2. Per-row classes leave residues free

Object: the class of a row q* (1 mod 2 * 3^(k+1), the 4AB character) and what it says about its mirror.
Approaches:
- S100 (K61): `gate_character`, the sign character of the gate.
- S114 (K75): `mirror_slot_class`, the class of the mirror slot.
- S119 (K80): `crt_free`, the classes leave residues mod every other d free.
What it shows: mirror primality is not derived from the row's class. Untouched: classes of the slot read along one
tower (the slot of a level-k row read at level k + i).
Shadow: the slot's residue at levels above its row.
Ideas:
- 2a. Read the slot at higher levels through the handed-down trace Z = 12t -+ 1 (K62). Realisations: (i) prove that a
  slot factor d of a row at level k >= depth(d) recurs: d | Y_(k + jP) - Z for every j; counts as a kernel statement.
  (ii) measure, for the slot factors of the table, at which later levels Y mod d returns to Z; counts if the first
  return is at k + P_d exactly.
- 2b. Complement: the classes a slot avoids. Realisations: (i) list the residues mod 3^(k+1) that a prime slot of a
  level-k row can take: the slot is 1 + 6y with 3^k | y (C13), so 2 - q* = 1 mod 2 * 3^(k+1); find the further class
  conditions mod 3^(k+2) and mod the small primes. (ii) check the classes on every prime slot of the table.

### C3. A row is fixed by the base mod the row

Object: the base n read at a row prime q.
Approaches:
- S118 (K79): `row_class`; S119 (K80): `edge_of_residue`, `edge_class`.
What it shows: the row set of level k is a union of residue classes of n, one modulus per row. Untouched: the same
prime q at all levels of one base: in which level it sits, as a function of the order of the root u_q.
Shadow: the level map d -> level of d in the tower of n, read through ord(u_d).
Ideas:
- 3a. The order coordinate: ord(u_d) = 3^a m' with m' prime to 3. Realisations: (i) prove: d is a row of n iff
  m' in {1, 2}, at level a - 1, and otherwise the tower mod d cycles with period ord of 3 on (Z/m')*/{+-1}; counts as
  a kernel statement uniform in n. (ii) tabulate (a, m') for the slot factors of the table; counts if the level column
  agrees with a - 1 in every case.
- 3b. Transpose: fix the prime q and let n run over residues (population A) against fixing n and letting q run over
  the rows of successive levels (population B). Realisations: (i) the exact null in population B at one base: the
  share of primes q < B with 3^(k+1) | q -+ 1 that are rows at level k; (ii) compare it with population A's 3^k/q.

### C4. Edge residues number 3^(j+1) - 3, uniform in c

Object: the edge n -> n' as a power image, 6n = trace of a c-th power mod q = 6n' -+ 1.
Approaches: S109 (K70): `power_image`; S120 (K81): `power_duality`, `twin_duality`, `edge_power`; residue count WRITTEN.
What it shows: the count is uniform in c, so no law can prefer one c. Untouched: the power structure at a fixed base
with the level growing (the c-part of ord(u) along the tower).
Shadow: the part m' of ord(u_q) prime to 3, the part the tower never changes.
Ideas:
- 4a. The tower acts on u by u -> u^3: it removes the 3-part of the order one step per level and permutes the m'-part.
  Realisations: (i) prove the depth (number of levels to remove the 3-part) and the return (3^P = 1 mod m'); (ii) show
  the edge count 3^(j+1) - 3 is the count of u with m' in {1, 2} and a <= j + 1.
- 4b. A different scale: the edge at depth j as the q-adic lift. Realisations: (i) Hensel lift of a row q to q^2;
  (ii) count rows with q^2 | leg in the table.

### C5. Product relations fix no single factor

Object: the products of the legs (cplus, the two-leg sum 2, the next-leg polynomials).
Approaches: S94 (K55): `cplus_spec`; S115 (K76): `next_leg_L/R`; S116 (K77): `row_exchange`, `cross_sum`.
What it shows: relations among products do not fix one factor. Untouched: the logarithmic coordinate (sums of
exponents) and products read mod a fixed prime along levels.
Shadow: the multiplicative group of the residues of the legs mod d.
Ideas:
- 5a. Characters: read L_k mod d as an element of the group generated by u; the next-leg polynomials act as
  u -> u^3 on it. Realisations: (i) prove the leg L+_k = Y_k + 1 is u^(-3^k) Phi_3(u^(3^k)), one cyclotomic value per
  level; (ii) check the factor counts of the table against the divisors of 3^(k+1).
- 5b. Composition with C12: the slot is the opposite leg shifted by 6tq*: the product L_opp * slot. Realisations:
  (i) the product (2 - q*)(1 - 6t) = L_opp - 12t, the slot times the cofactor as the opposite leg at offset 12t;
  (ii) measure gcd(slot, L_opp - 12t) on the table.

### C6. Pins and carry act on shared targets

Object: the level value Y mod a target of the slot, fixed by the cofactor.
Approaches: S101 (K62): `hand_value`, `level_read` (Y = 12t - 1 mod every slot divisor); S114 (K75):
`mirror_pin_L/R`; S115 (K76): `hand_pin_L/R`, `carry_*`, `row_align_*`.
What it shows: the pin is an identity in d; it constrains the tower only at shared targets. Untouched: the pin read
at later levels (the pin travels: level k + i of the tower mod d is level i of Z).
Shadow: the handed-down trace Z = 12t - 1 as a point of the orbit mod d.
Ideas:
- 6a. The pin along the levels: Z's orbit mod d decides d's place from level k on (K62); the period of that orbit is
  fixed by d. Realisations: (i) prove Z recurs at level k + P_d; (ii) count slot factors whose Z orbit hits +-1 (rows
  above) and check against 3^(a) depth.
- 6b. Inverse: from a target d and a level k, the cofactors t that pin there. Realisations: (i) t = (Y_k + 1)/12 mod d
  is one class: d | slot iff t is that class (C12 read backwards); (ii) count slot factors per class of t.

### C7. A gear divides at most one leg, at one level

Object: the tower's divisors, each gear at one level.
Approaches: S113 (K74): `legs_disjoint`, `gear_one_leg`; S118 (K79): `private_tower`; S107 (K68): `basin_two`.
What it shows: the tower of n meets each gear at most once. Untouched: the gears that the tower never meets as rows:
their orbit mod d is a cycle that avoids +-1 and +-2.
Shadow: the cycle of a non-row prime along one tower.
Ideas:
- 7a. Classify every prime d at one base into three orbit types: row (once, then pinned at -+2), pin (from level 0),
  cycle (never +-1). Realisations: (i) kernel: a prime is never a row at a level >= its depth; (ii) count types among
  the slot factors of the table; counts if "above" factors all have depth > k.
- 7b. Composition with C13: the size floor of a row of level k is 2 * 3^(k+1) - 1, the depth of d is at most
  2 log_3 d. Realisations: (i) prove: a prime of depth e is a row of no level >= e at any base; (ii) list for each
  slot factor its depth against k.

### C8. Lucas images are not twin

Object: the transfers C_a(6n) as candidate twin values.
Approaches: S99 (K60): `level_transfer`, `gate_transfer`; S113 (K74): `image_not_twin`.
What it shows: a transfer value is never itself a twin member. Untouched: the transfers mod d (C_a acts on u by
u -> u^a; the tower is C_3).
Shadow: the group of exponents a acting on u.
Ideas:
- 8a. The return of the tower is a transfer: T^(k+P) = C_(3^P) T^k, and C_(3^P) acts as the identity on u when
  3^P = 1 mod ord(u). Realisations: (i) prove the return law through lucV (K58); (ii) check C_(3^P)(x) = x mod d on all
  residues for d < 10^4.
- 8b. Different object: transfers that fix the slot. Realisations: (i) a for which C_a(Z) = Z mod d for every slot
  factor; (ii) measure.

### C9. 3-depth of rows and edges

Object: the 3-part of q -+ 1 and of n'.
Approaches: S98 (K59): `gate_depth`; S114 (K75): `edge_three`; S122 (K83): `tower_three`, `cofactor_depth`.
What it shows: the level of a row is bounded by the 3-depth. Untouched: the 3-depth as the length of the transient
of the orbit mod d, and the 3-free part as its period.
Shadow: the decomposition ord(u) = 3^a m'.
Ideas:
- 9a. Depth and period of one prime, base free. Realisations: (i) kernel: for e with q -+ 1 | 3^e (3^P - 1), the
  tower mod q returns at period P from level e, for every X; (ii) compute minimal (e, P) per prime and compare with
  v_3(q^2 - 1) and ord of 3 mod the 3-free part.
- 9b. The 3-adic scale: lift the depth to 3^(k+1) | q* - 1 and read the slot class mod 3^(k+1). Realisations:
  (i) prove 2 - q* = 1 mod 2 * 3^(k+1) on the minus side; (ii) check.

### C10. Prime legs are edges

Object: the legs as whole numbers.
Approaches: S106 (K67): `top_tree`; S107 (K68): `leg_succ`.
What it shows: a prime leg gives an edge; the box cannot assume prime legs. Untouched: legs at high level are huge and
composite; their small prime factors (rows) are the object.
Shadow: the small rows of high levels.
Ideas:
- 10a. Population B: small rows of high levels at one base, found by scanning primes q = +-1 mod 3^(k+1). Realisations:
  (i) for n = 1, levels k = 1..12, list rows q < 10^7 and their slots; (ii) count prime slots per level against the
  exact share.
- 10b. Inverse: from a twin pair (q*, 2 - q*), the bases at which q* is a row of level k (C3, C14). Realisations:
  (i) for each twin pair with 3^(k+1) | q -+ 1 the class of n; (ii) the density of bases reached.

### C11. The box implies unbounded twin bases

Object: the strength of the box.
Approaches: S107 (K68): `succ_unbounded`; S122 (K83): `level_unbounded`, `mirror_unbounded`.
What it shows: any law that gives the box gives unbounded twin bases with 3 | n'. Untouched: weaker statements that
still act at one base (one prime slot per period of levels).
Shadow: the periodic structure in k of a fixed base.
Ideas:
- 11a. A periodic weakening: a statement about all levels k in one residue class mod P_d. Realisations: (i) prove that
  the place of d relative to the tower is the same at levels k and k + P_d from depth e on; (ii) measure.
- 11b. Strength audit of the return law: it holds at every base and every prime, so it carries no twin strength by
  itself; it fixes residues, not primality. Realisations: (i) write that check; (ii) list what it would need added.

### C12. Slot = opposite leg at offset 6tq*

Object: the slot of a row.
Approaches: S121 (K82): `slot_shift`, `opposite_slot`, `slot_free`; S122: gcd identity (WRITTEN, MEASURED 2954
rows, 0 exceptions).
What it shows: at a fixed row the base mod any other d is free; the selection must act on (q*, t). Untouched: the
slot's factors read along the levels of the same base.
Shadow: the private part of the slot along the tower.
Ideas:
- 12a. The private part along levels: each private factor d is either a row of a lower level, a row of a higher
  level, a pin, or a cycle prime. Realisations: (i) the level map of part 1 (session 123); (ii) prove the higher-level
  case needs 3^(k+2) | d -+ 1.
- 12b. The slot times the cofactor, (2 - q*)(1 - 6t) = L_opp - 12t: a different object (the mirror leg).
  Realisations: (i) prove it (K62 has it as `mirror_offset`); (ii) read its factors on the table.

### C13. Size floor and alignment sizes

Object: the sizes of (q*, t).
Approaches: S122 (K83): `col_floor`, `leg_floor`, `align_opp_size`, `align_same_size`; size bins MEASURED.
What it shows: rows of level k are at least 2 * 3^(k+1) - 1; aligned slots are small against the leg. Untouched:
the size of the private factors relative to their depth.
Shadow: the depth of a private factor against the level.
Ideas:
- 13a. A private factor of a level-k slot that is a row above k has depth >= k + 2, so it is at least 2 * 3^(k+2) - 1.
  Realisations: (i) prove it from gate_depth; (ii) check on the table (the "above" bin).
- 13b. Different scale: read sizes in 3-adic digits of y (y = 3^k w). Realisations: (i) the slot 1 + 6 * 3^k w and
  its class mod 3^(k+1); (ii) the distribution of w.

### C14. Every prime 6n' -+ 1 with 3 | n' is a level-1 row at every size

Object: the realisation of a row by bases of every size.
Approaches: S122 (K83): `row_exists` (through `power_duality` and `crt_free`).
What it shows: a size condition on large legs at a fixed row cannot select prime slots. Untouched: a fixed base with
the level growing (the row is then forced to grow: |q*| >= 2 * 3^(k+1) - 1).
Shadow: population B, the levels of one base.
Ideas:
- 14a. Population B is the box itself: what holds at one base along the levels? Realisations: (i) the return law
  (the residues of one base along the levels are periodic at every prime, base free); (ii) the small rows of high
  levels of one base (10a).
- 14b. Inverse of row_exists: at a fixed base, which primes q are rows of some level: those with ord(u_q) in
  {3^a, 2 * 3^a}. Realisations: (i) prove the characterisation; (ii) count them below a bound at n = 1.

## 3. Read together: what recurs

The ideas cluster in three groups.
- The quantifier switch to one base with the level moving, read at a fixed prime d (population B): 1a, 1b, 2a, 3a,
  4a, 6a, 7a, 8a, 9a, 11a, 12a, 14a. Twelve of the fourteen constraints point at it. Its first object is the orbit of a
  prime along one tower: the residues Y_k mod d for k = 0, 1, 2, ...; its first law is a return law: the orbit is
  periodic from a depth e_d with a period P_d, both fixed by d alone, for every base.
- The order coordinate ord(u_d) = 3^a m' (3a, 4a, 9a): the depth is the 3-part, the period is the order of 3 on the
  3-free part. This is the same object seen from the group.
- Small rows of high levels at one base (10a, 14a): the computational side of population B.

The idea most constraints point at: the orbit of a prime along the levels of one tower, and its return law. It is
opened in session 123 part 3 (LineSK84Return).

Constraints each new idea must respect: C1, C2 (a return law is a congruence at one modulus d; it must hold for
every base, so it cannot select a target; it does, it is uniform in X); C7 (a prime is a row once); C9 (depth); C11
(a statement at every base carries no twin strength by itself); C14 (every residue pattern of a row is realised).
