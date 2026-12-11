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

# Part 2 (session 127): the regime, C15-C18 and the stop objects of sessions 124-126

The box stands in five forms, with the kernel holding the implications among them (session 122 onward): mirrorPrime,
levelFree n, baseFree, certFree n, windowFree. Sessions 124 to 126 each proved an equivalence or an implication. None
proved that an open column, a prime slot or a regime row exists.

The existence steps the kernel has, by name:
- (E1) a number above 1 has a prime factor (rows exist; `level_unbounded`);
- (E2) size: below the floor squared a leg divisor or a gear-free number is prime (`regime_prime`, `gear_free_prime`);
- (E3) roots of unity in a field (`deep_row`, `row_exists`);
- (E4) the Chinese remainder step (`crt_free`, `edge_of_residue`).

Notation: N_j = 6 * 3^j, F_j = N_j - 1, column w of scale j (y = 3^j w), members N_j w -+ 1. The ray of w is the
column w followed across the scales j.

## 4. Per constraint and stop object

### C15. The return law (K84)

- **Object**: the residues Y_k mod d of one tower along its levels.
- **Approaches**:
  - S123 (K84): `tower_return`, `tower_period`, `hand_return`, `return_no_row`. The residues are periodic from a
    depth fixed by d. A prime is a row of no level at or above its depth. Measured on 428 primes: depth exact, least
    period lcm(ord+-(3 mod A), ord+-(3 mod B)).
  - S125: tooth return against the K84 period on 229 gears: 201 unrelated.
- **Reason it stopped**: a return law is a congruence at one modulus. It is uniform in the base and says nothing about
  size. Untouched: which rows of a level are small.
- **Shadow**: the row set of one level read by size; the deep primes (= +-1 mod N_j) below F_j^2.
- **Ideas**:
  - 15a. *Different coordinate: the ray.* Fix the column w, not the base, and let the scale move; read each gear's
    strike as a class of j mod ord(3 mod p) (`tooth_return`).
    - (i) Prove a finite gear set whose scale classes cover every j for the rays of one class mod the product of the
      set. Counts as a kernel theorem.
    - (ii) For w <= 15, search for covering sets of each closed ray. Counts if the closed rays are exactly the
      covered ones.
    - If it held: no existence. It gives the exact set of rays that are blocked by construction. Existence of an
      open column would need the complement, with E4 placing the teeth.
  - 15b. *Inverse object: the deep primes by size.* Fix the level, take the identity class mod N_j, ask which of its
    primes lie below F_j^2.
    - (i) Prove that every leg pair of level j is a column of scale j whose members have only deep prime factors.
    - (ii) Measure the least deep prime above F_j for j <= 30 against F_j^2.
    - If it held: a regime row (one member), through E2 with E1. One member only, the Proth-type question.

### C16. The certificate regime (K85)

- **Object**: the divisors of a level-k leg below F_k^2, which are prime.
- **Approaches**:
  - S124 (K85): `regime_prime`, `twin_cert`, `leg_column`, `deep_row`, `regime_twin_iff`, `cert_iff`. Measured: 708
    columns with 0 exceptions; regime prime-slot rows at levels 1, 2, 5, 6, 11 for n <= 3.
- **Reason it stopped**: size is the only supplier of primality, and the tower supplies only divisibility.
  Untouched: the leg divisors above F_k^2, and the sizes of the least prime factors of legs.
- **Shadow**: the least prime factor of a leg; the monoid of numbers whose prime factors are all deep.
- **Ideas**:
  - 16a. *Different scale.* Replace F_k^2 by F_k^3. A gear-free number is then a prime or two deep primes
    (`three_free`, `small_factor`); ask what separates them on the tower side.
    - (i) Prove that a product of two deep primes divides a level-k leg of some base (E3 + E4). If it does, the tower
      cannot separate.
    - (ii) Measure, among the members below F_k^3, how many two-deep-prime members divide a leg of a given base.
    - If it held: only another form of the box.
  - 16b. *Return to the construction: the legs are fixed-point columns.* Every leg pair of level j is a column of
    scale j whose members factor only in the identity class (`tower_three`, `six_tower`, `prime_floor`). So the tower
    fills the fixed point at every scale.
    - (i) Prove it in the kernel.
    - (ii) Measure the least fixed-point column at scales 1..6 against the window bound.
    - If it held, with the least fixed-point column in the window: an open column, through E2 (`identity_trivial`,
      `bridge`). The legs give E1 existence of fixed-point columns. The gap is size.

### C17. The bridge and the window (K86)

- **Object**: the window W_j = 1..F_j - 2 and its open columns; open iff witnessed.
- **Approaches**:
  - S125 (K86): `bridge`, `window_eq`, `window_carry`, `three_free`, `tooth_return`, `offset_tooth`. Measured: fields
    j = 1..5; open 6, 8, 14, 26, 61; the scale step with 0 exceptions.
- **Reason it stopped**: the bridge is an equivalence. The strike side and the witness side are one condition, so
  neither supplies existence to the other. Untouched: columns beyond the window, and the base of the witnesses.
- **Shadow**: the fixed-point columns beyond the window; the witness base.
- **Ideas**:
  - 17a. *Different quantifier: one base for both members.* S1 below: twin iff one congruence
    (M^2 - 1) | T^k(X) - M, with X = 6n for one base n whose left leg holds M - 1 and right leg holds M + 1.
    - (i) Prove S1 in the kernel.
    - (ii) For the twin columns of scales 1..5, find the bases n mod (M^2 - 1) that align both members. Ask whether a
      fixed base aligns at two scales.
    - If it held: certRow at one base, another form of the box. The existence step would be E4 (`crt_free` joins the
      two legs) after E3 (`deep_member`).
  - 17b. *Composition with C15: the carry along a ray.* An open column with 3 | w carries (`window_carry`), so the
    ray of w and the ray of 3w are one sequence. Read windowFree as: at unboundedly many j, some ray w <= F_j - 2 is
    open at j.
    - (i) Prove that every fixed w lies in W_j for all j >= j0(w): the window grows past every ray.
    - (ii) Measure for w <= 15 the open scales to j = 40.
    - If it held, an open ray at each scale is windowFree itself (another form). Its content is which rays can be
      blocked (15a).

### C18. The maps on strikes (K87)

- **Object**: the strikes p * m = N w - s and the maps P1 to P4 among them.
- **Approaches**:
  - S126 (K87): `strike_p1`..`p4`, `cell_whole`, `cut_origin`, `identity_trivial`, `floor_cell`, `cert_window`,
    `window_base`. Measured: cells 1, 4, 13; whole orbits 8, 26, 70.
- **Reason it stopped**: the maps preserve the class pair, so they carry closed members to closed members and open
  members to the fixed point. They never decide a column. Untouched: the residue of w mod p, the coordinate of the
  teeth.
- **Shadow**: the two coprime coordinates (class mod N_j for the cells, residue mod p for the teeth); the fixed point
  e = 0.
- **Ideas**:
  - 18a. *The other coordinate alone: the ray.* Read only the residue mod p and move the scale, as in 15a.
    - (i) Covering sets.
    - (ii) The blind gears: p never strikes the ray of w when 6w is not in +-<3> mod p.
    - If it held: the blocked rays exactly; existence would need the complement (E4).
  - 18b. *The fixed point as the object.* The identity class holds only trivial factorizations inside the window;
    beyond it, the fixed-point columns are the twins of the monoid of deep numbers, and the tower legs are among
    them (16b).
    - (i) Prove that a column aligned at some X (`(M^2 - 1) | T^j(X) - M`) has only deep prime factors at every
      size (K59 `gate_depth`).
    - (ii) Measure the fixed-point columns in 1 <= w <= 9 F_j.
    - If it held, with a small fixed-point column: an open column through E2.

### Stop object of session 124: the tooth pairs of the gears below F_j on w = y / 3^j

- **Object**: for each gear p, the two residues +-N_j^(-1) mod p on the column coordinate.
- **Approaches**:
  - S125: the fields j = 1..5, the tooth step by 3^(-1), the return after ord+-(3 mod p) scales.
- **Reason it stopped**: the teeth describe the covering exactly. They do not say whether a segment is covered.
  Untouched: the teeth of one column across scales.
- **Shadow**: the ray; the scale classes of a gear on one column.
- **Ideas**:
  - 124a. *Different quantifier: fix w, move j (the ray).* Same as 15a.
    - (i) Covering sets.
    - (ii) Blind gears.
    - If it held: the blocked rays.
  - 124b. *Different scale: the doubled scale.* An open column at j makes the square column 6w^2 at scale 2j a
    product of exactly two deep primes (`double_member`, `double_open`).
    - (i) Prove the converse: a square column of scale 2j whose left member has exactly two prime factors, both
      +-1 mod N_j, gives an open column at j.
    - (ii) Measure the square columns of scales 2..8 by their factor count.
    - If it held: an open column, through E2. The square column's factor count is again a covering question:
      another form.

### Stop object of session 125: the inverse-class pairing a <-> -+a^(-1) mod N_j

- **Object**: a closed member is p m = -+1 mod N_j; the gear class pairs with the cofactor class.
- **Approaches**:
  - S126: the maps P1 to P4; the classes form Z/3^j with generator 7; cells (3^j - 1)/2; the floor cell.
- **Reason it stopped**: the pairing is the multiplication table of (Z/N_j)*. It carries no size. Untouched: which
  class pairs reach small members.
- **Shadow**: the fixed point e = 0; the grade filtration (depth).
- **Ideas**:
  - 125a. *The fixed point by size* (16b, 18b).
    - (i) Leg columns are fixed-point columns.
    - (ii) The least fixed-point column per scale.
    - If it held: an open column (E2).
  - 125b. *Different scale: the grade filtration across scales.* The cell over the identity at j + 1 is the floor
    cell. Ask whether the grades of the cells that close the new columns of scale j + 1 are forced.
    - (i) Prove the grade of each cell lift.
    - (ii) Measure the columns closed only by grade >= 1 at j = 4, 5.
    - If it held: no existence (a closure description).

### Stop object of session 126: the complement in 1..F_j - 2 of the tooth progressions of the cells' factors

- **Object**: the columns of the window missed by every cell progression.
- **Approaches**:
  - S126: cells, cut orbits, the fixed point. Proved: no map of P1 to P4 decides a column.
- **Reason it stopped**: the cells run mod N_j, the progressions mod p, and the maps never link the two. Untouched:
  the residue coordinate on its own across scales.
- **Shadow**: the ray; the covering set of a ray.
- **Ideas**:
  - 126a. *The ray and its covering sets* (15a, 18a, 124a).
    - (i) Construct a covering set.
    - (ii) Test whether every ray closed to scale 40 is covered.
    - If it held: the exact blocked rays.
  - 126b. *Complement: the uncovered rays.* A ray no finite gear set covers is one that cannot be blocked by
    construction.
    - (i) Characterize the uncovered rays by the subgroups +-<3> mod p (the blind gears).
    - (ii) Measure, at each scale, whether the window holds an uncovered ray that is open.
    - If it held, with an uncovered ray open at every large scale: windowFree. That is another form of the box
      unless a step forces an uncovered ray open; the existence step would have to be new.

## 5. S1: the one-congruence form of the regime (decided in session 127)

- **Statement.** For y = 3^k w in the regime and M = 6 * 3^k * w, there is an integer X with
  (M^2 - 1) | T^k(X) - M exactly when M - 1 and M + 1 are both prime.
- **Decided: PROVED** (`aligned_iff`, LineSK88Ray).
  - Forward: M - 1 | T^k(X) - 1 and M + 1 | T^k(X) + 1. With 6n = X mod each member, `tc_iter_dvd_sub` and
    `regime_prime` give primality.
  - Back: `deep_member` gives each member on a leg; the sign is fixed by `tc_iter_neg`; `crt_free` joins the two
    into one X. Since M^2 - 1 is coprime to 6, X can be taken as 6n: one base n whose left leg holds M - 1 and whose
    right leg holds M + 1.
- **What it makes of windowFree.** windowFree is: at unboundedly many scales j, some M = N_j w with w <= F_j - 2 is a
  value of T^j modulo M^2 - 1. Equivalently, at that scale one base has the two members on its two legs. It is
  another form of the box: the existence step is still the open column. The new feature is that the alignment of
  both members at one base costs nothing beyond twin primality in the regime.
- **Prior art.** It is a congruence characterisation of a twin pair, in the family of Clement's theorem (1949), with
  the tower in place of the factorial.

## 6. Read together (C1-C18)

The ideas fall into three groups.

- **The ray (fixed column, moving scale), read at a fixed gear as a class of j mod ord(3 mod p).** In this part: 15a,
  17b, 18a, 124a, 126a, 126b. It is population B of section 3 carried onto the window. Section 3 found twelve of
  C1-C14 pointing at "one object fixed, the level moving, read at a fixed prime" (1a, 2a, 3a, 4a, 6a, 7a, 8a, 9a,
  11a, 12a, 14a). The ray is that quantifier with the column fixed instead of the base. Count: twelve of C1-C14,
  and C15, C17, C18 with the stop objects of 124 and 126.
- **The fixed point filled by the tower** (the monoid of deep numbers and its twins; the legs as fixed-point
  columns): 15b, 16b, 18b, 125a. Count: C15, C16, C18, stop object 125.
- **Alignment at one base and the doubled scale**: 17a, 124b, 16a. Each gives another form of the box.

**The one idea most constraints point at: the ray, with its covering sets and its blind gears.** It is opened in
session 127 part 3.

Constraints the ray must respect:
- C1, C2: a congruence at one modulus is free; a covering is a finite set of congruences, so it can only block.
- C7: a gear meets a tower at one level. A gear meets a ray at a periodic set of scales, so this is the other
  quantifier.
- C9 / C16: a gear below F_j is shallow, so it strikes, never witnesses.
- C11: a statement at every base carries no twin strength.
- C13 / C17: the ray enters the window at j0(w) and stays.
- C18: the maps preserve closed and open, so a ray law must come from the residues mod p.
- The prior art for covering sets (Sierpinski, Riesel) is a construction for one member. The twin form needs one of
  two members per scale.
