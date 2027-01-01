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

# Part 3 (session 141): C19-C32 and the stop objects of sessions 128-140

Since Part 2 the box stands in seven forms. `windowFree`, `baseFree`, `levelFree n`, `certFree n`, `locFree n`
(K91), `floorFree n` and `highSink n` (K97) feed the twin statement `twinUnb`. Sessions 128 to 134 worked the
regime and the ray. Sessions 135 to 140 built the walk:
- a strike is a step down the reach graph, and every walk ends at a twin column (K96);
- floor walks end at a twin column or a floor stop (K97);
- the slot of a tower prime is the other member of its column (K100);
- the level of a column is the depth of its members, and inside the window the walk only descends (K101).

Each session ended at a reading of one object. Session 135 read the four fences K92 to K95 together; this part reads
all of them, from C19 on.

Notation:
- N_j = 2 * 3^(j+1) and F_j = N_j - 1 = 6 * 3^j - 1.
- The column x has members 1 -+ 6x and level v_3(x).
- The depth d(a) is the largest j with a = +-1 mod N_j.
- The tag after each idea names its family for section 8:
  - [L] the level read from a given object;
  - [A] two members or two legs carried by one base (the alignment and the mirror);
  - [T] the teeth of a fixed prime (the reverse walk and the ray);
  - [M] incidence and linear algebra;
  - [C] characters of fixed numbers;
  - [S] size and scale.

## 7. Per constraint and stop object

### C19 (K88, session 127): one congruence, and the covering of a ray

- **Object**: a twin column of the regime, read as one congruence (M^2 - 1) | T^k(X) - M at one base, together with
  the rays that a finite gear set blocks.
- **Approaches**:
  - S127 `aligned_iff`: in the regime, twin iff aligned (Hensel at simple roots, joined by CRT).
  - S127 `ray_cover`: {5, 7, 13, 73} blocks every w = 401 mod 33215.
- **What it shows**: alignment costs nothing beyond twin primality, so it is another form of the box, and a covering
  only blocks. Untouched: for one base, which twin columns are aligned with it; the rays that no finite set covers.
- **Shadow**: A(n), the twin columns aligned with a fixed base n, ordered by level; the uncovered rays.
- **Ideas**:
  - 19a. *Quantifier: fix the base, read A(n) across levels* [A].
    - (i) Lemma: M is in A(n) at level k iff both members are window rows of n at level k with opposite legs
      (`window_order` at each member, `tc_iter_neg` for the sign). Counts as a kernel statement.
    - (ii) For n <= 12 and k <= 2, read A(n) from the complete leg factorizations (`session141b_out.txt`). Counts as
      a table: which bases have an aligned twin column at a small level.
  - 19b. *Complement: the uncovered rays* [T].
    - (i) Lemma: every finite list misses a class mod 3 of rays at every scale. Prior: `ray_zero_free` (K92) gives
      the zero class.
    - (ii) Compute the uncovered w <= 10^4 under the gears below 100 and read them as a set of classes. Counts if the
      set is a finite union of classes.

### C20 (K89, session 128) and its stop object: the fibre of a window center modulo M^2 - 1

- **Object**: the deep twins that the tower fills at every level. Stop object: the fibre of a window center M,
  {X : (M^2 - 1) | T^j(X) - M}, since exact tower values reach the window only at scale 1.
- **Approaches**:
  - S128 (K89): `tower_deep`, `window_deep`, `window_tower`, `member_deep`, `congr_deep`.
  - Measured: the exact tower values in the window are 18 and 198.
- **What it shows**: depth is supplied at every prime; the coupling of the two members is not. Untouched: the fibre,
  and where its least element lies.
- **Shadow**: the fibre over M read from the base side, that is the set A(n) of 19a; the first step of the walk from
  the leg column, which keeps the level for free.
- **Ideas**:
  - 20a. *Composition with C27: the leg column's first step keeps the level* [L].
    - (i) Lemma: every prime factor of a level-k leg has its column on the lattice of level >= k (`tower_deep`,
      `gear_level`). WRITTEN here; the kernel holds both pieces.
    - (ii) Measure the keep tree of the leg column (session 141, section 9). Counts if the level survives a second
      step anywhere.
  - 20b. *Scale: the least element of the fibre* [S].
    - (i) Lemma: the fibre is a union of (2 * 3^j)^2 classes mod M^2 - 1 (`deep_root` at each member). Counts as a
      count.
    - (ii) Compute the least |X| in the fibre for the window twins with j <= 4. Counts if it is below M^2 by a
      structural factor.
  - 128s. *Inverse: the base's image, not the center's fibre* [A].
    - (i) Give the set of (j, M) whose fibre holds a fixed n; it is A(n) (19a).
    - (ii) As 19a (ii).

### C21 (K90, session 129) and its stop object: W_j(n)

- **Object**: one base carrying finitely many twin columns (CRT), against one base for every level. Stop object:
  W_j(n), the prime factors of the leg pair of n at level j in [F_j, F_j^2).
- **Approaches**:
  - S129 (K90): `row_once`, `finite_rows`, `window_finite`, `cert_finite`. A row depends only on n mod p, and the
    rows join freely.
- **What it shows**: the CRT step decides every finite stage and no infinite one. Untouched: W_j(n) at one fixed n as
  j moves.
- **Shadow**: the order of the quantifiers ("for every r a base" against "a base for every r"); the set of levels at
  which a fixed base has a window row.
- **Ideas**:
  - 21a. *Quantifier: fixed n, moving j: the window rows as a sequence* [L].
    - (i) Lemma: W_j(n) is nonempty iff the point of 6n has a primitive prime divisor below F_j^2 at index 3^(j+1)
      (C22). Another form; counts only as a bridge.
    - (ii) Measure |W_j(n)| for n <= 12 and j <= 4 from the legs. Counts if nonzero at every (n, j).
  - 21b. *Mirror: the two legs of n as one column* [A].
    - (i) Lemma: the leg column is a column of level k + v_3(n) with both members deep at k (`tower_deep`), so its
      rows and their slots stay on lattices >= k (K101).
    - (ii) Read the leg columns of n <= 12 through the keep tree (section 9). Counts as the first test.
  - 129s. *Set algebra: W_j(n) over all n as a fibre bundle over the primes* [M].
    - (i) For each prime p in [F_j, F_j^2) the bases with p in W_j(n) are 2 * 3^j classes mod p (`window_order`).
      Lemma: the union over p covers every n mod every finite product. That is `crt_free`; prior art.
    - (ii) Compute the incidence matrix (bases mod P against primes p) and its rank. Counts if it has a kernel
      vector, a base class avoided by every window prime.

### C22 (K91, session 130) and its stop object: the located statement Loc(n)

- **Object**: a window row of n at level j is a prime p < F_j^2 at which the point of 6n has order 3^(j+1) or
  2 * 3^(j+1). Stop object: Loc(n), small primitive divisors of the Lucas sequence of 3n + sqrt(9n^2 - 1) along the
  indices 3^e and 2 * 3^e.
- **Approaches**:
  - S130 (K91): `window_order`, `floor_cap`, `floor_side`, `floor_window`, `cert_row_win`, `cert_loc`.
  - Floor primes serve one side each.
- **What it shows**: a law for the located part must place the order of one point at primes below F_j^2 at
  unboundedly many levels. Untouched: how primitive divisors at index 3^(j+1) sit relative to F_j^2.
- **Shadow**: the primitive part of the Lucas value at index 3^(j+1) and its least prime; the floor primes as the
  first candidates.
- **Ideas**:
  - 22a. *The level of the primitive divisors* [L].
    - (i) Lemma: every primitive prime divisor at index 3^(j+1) has depth >= j. This is `tower_deep` read through
      `window_order`; WRITTEN here.
    - (ii) Measure the least primitive divisor against F_j^2 for n <= 12 and j <= 3. Counts as a table only.
  - 22b. *Composition with C28: the floor primes are the floor numbers* [T].
    - (i) The floor primes 6 * 3^j -+ 1 are the members of the column 3^j (`floor_col`, K101). Lemma: the column
      3^j is a window row column of n at level k iff n is in the 2 * 3^k classes of `window_order` at both members.
    - (ii) For j <= 30, list the j with the column 3^j twin (C1 of session 140: (5, 7), (17, 19) only up to j = 2,
      then none to j = 30 in LT). Counts as the ray of w = 1.
  - 130s. *Characters and roots of unity: the Lucas index as a 3-adic order* [C].
    - (i) The point u of 6n in the torus has order 3^(j+1) at p iff u^(3^j) is a primitive cube root of unity mod p.
      Lemma: then p splits the cubic field Q(zeta_9 + zeta_9^(-1)) at the level's index. Prior art (cyclotomic
      splitting).
    - (ii) No computation; recorded as prior art.

### C23 (K92, session 131) and its stop object: the blocked sets of infinitely many gears

- **Object**: centers blocked by finite gear lists. Stop object: the four stop objects C19-C22 negated are sets
  blocked by infinitely many gears from a range that grows with the center.
- **Approaches**:
  - S131 (K92): `line_escape`, `line_unblocked`, `tower_unblocked`, `ray_blocked_iff`, `blocker_outside`.
  - S135 (fence K92): E92.1, the strike as a step, became K96.
- **What it shows**: every finite-gear law is shared by a blocked set (local indistinguishability). Depth is the one
  growing-range law. Untouched: a growing range other than depth.
- **Shadow**: a gear range indexed by the object itself: the members' own factors (the walk) or the level (depth).
- **Ideas**:
  - 23a. *The walk as the growing range* [L].
    - (i) Done in K96: `strike_descends`, `twin_sink`. The end is forced, so the walk is a growing-range law of its
      own. PROVED (prior).
    - (ii) Combine with depth: the keep tree (section 9).
  - 23b. *Complement: the twin centers as the unblocked set of a growing range* [T].
    - (i) Lemma: a center is twin iff no gear q with q^2 <= M + 1 strikes it (`twin_iff_gears`). PROVED (prior).
    - (ii) Not taken: it is the definition.
  - 131s. *Order theory: the blocked sets ordered by inclusion of gear ranges* [M].
    - (i) Lemma: the blocked set of the range [5, B] is periodic mod the primorial, and the unblocked set has a
      least element above any bound (`nat_escape`). PROVED (prior).
    - (ii) Not taken.

### C24 (K93, session 132) and its stop object: the incidence m | leg(X) and the aligned center

- **Object**: all-gears laws, the side law and the stacked side law. Stop object: the incidence m | leg(X), and the
  aligned center (both members on one base), the one incidence not read from m.
- **Approaches**:
  - S132 (K93): `d_blocked`, `d_classes`, `twin_iff_gears`, `side_clear`, `basin_clear`, `stack_iff`.
  - S133 (K94): the aligned center, `aligned_iff_deep`.
- **What it shows**: fixed-modulus reads cannot separate the line from the line without its twin centers (A1). The
  stack of the side law on a member is its primality. Untouched: the incidence read along one base's levels.
- **Shadow**: the bipartite incidence graph (members, legs); its connected pieces at one base.
- **Ideas**:
  - 24a. *Linear algebra: the incidence matrix at one base, levels as columns* [M].
    - (i) Lemma: the incidence of the gears below F_k with the legs of n at levels 1..k has one 1 per gear
      (`gear_one_leg`, C7): a matching, rank = number of gears met. PROVED (prior).
    - (ii) Not taken.
  - 24b. *The aligned center as the walk's end at one base* [A].
    - (i) Lemma: an end of a kept walk from the leg column of n is a twin column aligned at level k (both members
      deep at k), carried by some base (`aligned_iff_deep`). WRITTEN here.
    - (ii) Check at the trees whether the carrying base can be n itself. At (n, k) = (2, 1) the end (17, 19) has 19
      on the left leg of n = 2 and 17 on no leg of n = 2; the pair is carried on both legs by n = 8 (19 | 110,447,
      17 | 110,449). Counts as instances.
  - 132s. *Bitwise: the stacked side law as a mask over the gears* [M].
    - (i) For a member m, the side-law mask is the bit string of the gears q <= sqrt(m) with (q | m)-type
      conditions. Lemma: the AND of the two members' masks is zero iff twin. A restatement of `twin_iff_gears`.
    - (ii) Not taken: a restatement.

### C25 (K94, session 133) and its stop object: the ray support

- **Object**: alignment as a property of the support of M^2 - 1, and the steps M -> c(M). Stop object: the ray
  support law (positions i < j share only the primes of 9^(j-i) - 1).
- **Approaches**:
  - S133 (K94): `aligned_iff_deep`, `poly_support`, `poly_inherit`, `fresh_twin`, `tower_drop`, `ray_drop`,
    `double_deep`, `double_not_prime`.
  - S134 (K95): `dist_law`, `dist_back`.
- **What it shows**: a polynomial step that carries a twin center either inherits a member (never twin) or has a
  fresh support (M read modulo a fixed integer). Untouched: steps that are not polynomial, such as the walk (a
  divisor step) and its inverse.
- **Shadow**: the divisor step, which inherits by construction, so the walk is the inheriting step; the doubling
  M -> M^2 run backwards.
- **Ideas**:
  - 25a. *Inverse: the walk is the inheriting step run downward* [L].
    - (i) The doubling column -6x^2 has the members of x inside its member (`member_prod`, K101). Lemma: the walk from
      36x^2 + 1 ends at x when x is twin. PROVED (K101 plus K96).
    - (ii) Measure, for twin x of level e, the least level-raising inheriting step whose tower prime is prime (the
      shapes, session 140). Counts as instances only.
  - 25b. *Mirror: the alignment of -M* [A].
    - (i) Lemma: M aligned at X iff -M aligned at -X (`tc_iter_neg`). PROVED (prior, `aligned_neg`).
    - (ii) Not taken.
  - 133s. *Scale: the ray support across positions* [T].
    - (i) The support of position j meets that of i only in 9^(j-i) - 1 (`dist_law`). PROVED (prior).
    - (ii) Not taken; carried into C26.

### C26 (K95, session 134) and its stop object: the carried covering of a ray

- **Object**: a gear's strikes on a ray are one class mod its period P_q (the order of 9), fresh against
  recurring. Stop object: RC, which w leave infinitely many positions free of carried gears.
- **Approaches**:
  - S134 (K95): `strike_class`, `meets_iff_orbit`, `first_iff`, `recur_iff`, `period_le_half`, `cleared_exists`,
    `twin_blocks`.
  - S135 (fence K95): E95.1 (RC) and E95.2 (the fresh gear as the next column).
- **What it shows**: the fresh gears at a window position are the line's two-class teeth at scale j. A law on a ray
  reaches them only through w mod q. Untouched: the fresh gear's own column (E95.2).
- **Shadow**: the step from the position to the column of the fresh gear, which is the walk again.
- **Ideas**:
  - 26a. *The reverse walk is the tooth* [T].
    - (i) The columns that step to a column with prime member p are the strikes of p. On the lattice of level k they
      are 3^k w with w = -+(N_k)^(-1) mod p, the ray tooth of p at scale k. This is K86 `offset_tooth` with K96
      `strike_descends`. PROVED (prior); recorded as a re-reading, not new.
    - (ii) Not taken.
  - 26b. *The level of the fresh gear* [L].
    - (i) Lemma: a fresh gear q at position j of a ray has depth < j when q < F_j (`class_floor`). PROVED (K97).
    - (ii) Read the depth of fresh gears above F_j at window positions. Counts as a table.
  - 134s. *Set algebra: the carried covering as the history integer* [S].
    - (i) The carried gears at position j divide one fixed integer prod_{d <= j} (9^d - 1). Lemma: the
      carried-free positions are the positions coprime to it. A restatement of `recur_iff`.
    - (ii) Not taken.

### C27 (K96, session 135) and its stop objects: the wall St(M) and the sink height

- **Object**: a strike is a step down the reach graph; the walk ends at a twin column, the only end points. Stop
  objects: St(M) (the gears q | M^2 - 1 with q^2 <= M + 1, the out-steps of one column) and the sink height of a row.
- **Approaches**:
  - S135 (K96): `strike_descends`, `down_step`, `twin_sink`, `twin_sink_lt`, `leg_sink`.
  - S136: SH became F3, inside the floor walk.
- **What it shows**: the end is forced and no gear can stop the walk, only lower it. Untouched: the height of the
  end.
- **Shadow**: the height of the end as a function of the start: its level (session 140) or its size (floor, K97).
- **Ideas**:
  - 27a. *Coordinate: height by level, not by size* [L].
    - (i) The end's level is the depth of its members (`member_level`, K101), and a step changes the level by the
      gear's depth (`gear_level`). PROVED (K101).
    - (ii) Measure the greatest end level H from given objects (rows of a base; session 141b prints H).
  - 27b. *Restriction: walks that keep the level* [L].
    - (i) Lemma: a kept step costs a factor F_k (`keep_step`, this session).
    - (ii) The keep tree test (section 9).
  - 135s. *Mirror: the two members' out-steps as a pair* [A].
    - (i) St(M) splits into the gears of M - 1 and of M + 1. Lemma: the two sets are disjoint (gcd 2). PROVED,
      trivial.
    - (ii) Not taken.

### C28 (K97, session 136) and its stop object: the floor stop

- **Object**: floor walks end at a twin column or a floor stop, and floorSink fails iff every maximal floor walk
  from the leg ends at a floor stop. Stop object: the floor stop, a smooth slot of a tower prime (gears below F_k,
  product 1 mod N_k).
- **Approaches**:
  - S136 (K97): `floor_end`, `floor_dichotomy`, `leg_not_stop`, `slot_no_deep`, `deep_slot`, `class_floor`.
  - S137: LW FALSE AS STATED (six trees); floorSink fails at (1, 34), (1, 2600), (2, 11).
- **What it shows**: the floor is carried by class at the first step and by size after. Untouched: the floor read by
  level instead of size.
- **Shadow**: the depth profile of the slot (session 139); the level-keeping subtree.
- **Ideas**:
  - 28a. *Coordinate: the floor by level (keep tree inside the floor tree)* [L].
    - (i) Lemma: a gear of depth >= k is >= F_k (`keep_gear`), so the keep tree lies inside the floor tree. PROVED
      (this session).
    - (ii) KS1: compare keepSink and floorSink at the trees (section 10).
  - 28b. *Complement: where floorSink fails* [S].
    - (i) Lemma: at a failing tree every row's slot is composite with all floor gears leading to floor stops.
      Definition.
    - (ii) Read the three failing trees by depth (section 10: H = 0 at (1, 34) and (1, 2600), 1 at (2, 11)).
  - 136s. *Set algebra: the floor stop's slot as a product of two classes* [M].
    - (i) A two-gear floor stop is an inverse pair g h = sigma mod N_k (`inv_unique`, K100). PROVED (K100).
    - (ii) Not taken.

### C29 (K98, session 137) and its stop object: the open gear

- **Object**: the tower keeps X + 2 and X - 2 up to squares, and every row reads their characters by its leg. Stop
  object: the open gear, a gear below F_k outside X^2 - 4, whose characters the tower does not fix.
- **Approaches**:
  - S137 (K98): `leg_plus`, `leg_minus`, `side_law`, `slot_ls`, `side_cell`, `plus_cell`, `minus_cell`.
  - Measured: 177 rows, 0 exceptions; closed cells (3, 5, +), (11, 17, -).
- **What it shows**: a fixed number per base gives at most three closed cells. Untouched: numbers that grow with the
  level.
- **Shadow**: characters of numbers that grow with the level (session 138: the shadow, the 3-power characters).
- **Ideas**:
  - 29a. *Scale: characters of growing numbers* [C]. Done in S138 (K99); the shadow is new at each level.
    Recorded.
  - 29b. *Inverse: the gears that the slot law closes, read by depth* [L].
    - (i) Lemma: a closed gear g of X^2 - 4 lies below F_k only at levels with F_k > g, and has depth < k there.
      WRITTEN.
    - (ii) Not taken.
  - 137s. *Characters: the open gear's character as a function of the level* [C].
    - (i) (g | r) = (r* | g) = ((2 - s) | g): read from the slot modulo g (session 139, record point 2).
    - (ii) Not taken.

### C30 (K99, session 138) and its stop object: the odd part of a fixed square

- **Object**: every character the tower fixes is one identity N = c y^d read at a row. Stop object: the odd part of a
  fixed square (the gears of odd exponent of X + 2, X - 2 and the shadow), J.
- **Approaches**:
  - S138 (K99): `pow_class`, `sq_plus_add`, `shadow_plus`, `cube_plus`, `pow_level`, `root_depth`, `slot_pow`.
  - S139: SL decided (level 1 only).
- **What it shows**: the laws reach the slot only jointly over J; order 3 does not reach the slot. Untouched: none on
  the slot's own gears.
- **Shadow**: the slot's own factorization (session 139: the floor split).
- **Ideas**:
  - 30a. *Not a character: the slot's gears by depth* [L]. Taken in S139 and S140 (the depth law).
  - 30b. *Roots of unity: the 3-power characters at the slot through its depth* [C].
    - (i) A slot gear of depth d has 3-power residue symbols of order up to 3^(d+1). Lemma: their product over the
      slot is fixed by s mod N_k. WRITTEN; follows from the multiplicativity of the residue symbol.
    - (ii) Not taken.
  - 138s. *Set algebra: J as a set of gears met by the slot* [C].
    - (i) The direct reading: each law is a condition on s mod the gears of J (session 139 record point).
    - (ii) Not taken.

### C31 (K100, session 139) and its stop object: the depth profile of the floor-stop slot

- **Object**: the slot of a tower prime is the other member of its lattice column; floor stop iff above the floor,
  not twin, and every gear below F_k. Stop object: the depth profile of the floor-stop slot.
- **Approaches**:
  - S139 (K100): `slot_member`, `stop_iff`, `inv_unique`, `cell_stop`, `twin_slot_gear`.
  - S140 (K101): `depth_pair`, `least_twice`, `two_depth`, `step_down`.
- **What it shows**: the least depth pairs, and below F_k^2 every gear is shallow. Untouched: slots above F_k^2,
  which can hold a gear of the slot's own depth.
- **Shadow**: the deep part of a slot (its gears of depth >= k), and its cofactor.
- **Ideas**:
  - 31a. *Split by depth: shallow part times deep part* [L].
    - (i) Lemma: a slot of depth >= k is A * B with B the product of its gears of depth >= k. Then A = +-1 mod N_k
      (`pm_prod`, `pm_cancel`), and A, B are each +-1 or >= F_k (`keep_gear`). WRITTEN from the kernel pieces.
    - (ii) Read B at the rows of the trees: the kept steps (section 10).
  - 31b. *Mirror: the floor stop's two members* [A].
    - (i) `stop_neg` (K100): the floor stop is mirror-symmetric. PROVED (prior).
    - (ii) Not taken.
  - 139s. *Order theory: the depth profile as a multiset ordered by dominance* [L].
    - (i) D1: the least element occurs twice unless it equals the slot depth. PROVED (K101).
    - (ii) Not taken further.

### C32 (K101, session 140) and its stop object: the twin columns of the lattice of level e as walk ends

- **Object**: the level of a column is the depth of its members; inside the window a step goes strictly down.
  Stop object: the twin columns of level e as the ends of walks from a given object (record point: from itself,
  this is `twinUnb`; content needs a given object).
- **Approaches**:
  - S140 (K101): `member_level`, `gear_level`, `step_down`, `member_prod`, `floor_col`, `cell_walk`.
  - Shapes: 560, 0 exceptions.
  - primes-ce: k = 5..9, 0 window walks end at level k or above.
- **What it shows**: in the window a walk cannot keep its level, and from a shape the end level is set by a twin
  member column. Untouched: walks from objects above F_k^2, above all the legs.
- **Shadow**: the leg column of one base as the given object; its kept walks.
- **Ideas**:
  - 32a. *Given object: the leg column of one base* [L].
    - (i) Lemma: keepFree n => highSink n, and levelFree n => keepFree n (section 9). WRITTEN.
    - (ii) The keep tree test (section 10).
  - 32b. *Reverse: the predecessors of a twin column at level k* [T].
    - (i) Lemma: the tower primes r of level >= k whose slot holds the member p are the primes in one class mod
      p * N_k (r = 1 mod N_k, r = 2 mod p). By Dirichlet (`Nat.forall_exists_prime_gt_and_zmodEq`) there are
      infinitely many, at every k. WRITTEN; kernel-ready.
    - (ii) Not taken: they are tower primes of some base, never of a given one (C21).
  - 140s. *Scale: the window's descent against the leg's size* [S].
    - (i) A kept walk from a row r has at most log|r| / log F_k steps (`keep_step`). PROVED (this session).
    - (ii) Not taken.

## 8. Read together (C19-C32 and the stop objects 128-140)

The ideas fall into six families. A section is one constraint with the stop object of its session (C19 has none of
its own; the ray of session 127 was Part 2's selection), so there are 14 sections and 27 objects. Counts are the
sections that carry at least one idea of the family.

- **[L] The level read from a given object.** Ideas 20a, 21a, 22a, 23a, 25a, 26b, 27a, 27b, 28a, 29b, 30a, 31a, 32a,
  139s. **12 of 14 sections**: C20 to C23 and C25 to C32. Among the stop objects, the sink height (135), the floor
  stop (136), the depth profile (139) and the walk ends (140) are themselves level objects.
  - Its law has a modulus that grows with the level (N_k), and its first object is the leg column, which the tower
    fills at depth k for free (C20).
  - It is the population B of Part 1 (one object fixed, the level moving). Part 2 read it through the column (the
    ray); here it is read through the walk.
- **[A] Two members or two legs carried by one base.** 19a, 128s, 21b, 24b, 25b, 135s, 31b; also the owner's
  direction (left and right mirror walks aligning). **7 sections**: C19, C20, C21, C24, C25, C27, C31.
- **[T] The teeth of a fixed prime.** 19b, 22b, 23b, 133s, 26a, 32b. **6 sections**: C19, C22, C23, C25, C26, C32.
  26a shows that the reverse walk is the strike set, the ray tooth of Part 2 (K86 offset_tooth with K96). It is a
  re-reading and is closed in one line.
- **[S] Size and scale.** 20b, 134s, 28b, 140s. **4 sections**.
- **[M] Incidence and linear algebra.** 129s, 131s, 24a, 132s, 136s. **4 sections**; each is a restatement of a
  proved law.
- **[C] Characters of fixed numbers.** 130s, 29a, 137s, 30b, 138s. **3 sections**. They read fixed numbers per base
  and reach finitely many cells (C29, C30).

The weak point: **[L], the level read from a given object.**
- Twelve of the fourteen sections point at it.
- Its modulus N_k grows with the level, and its first step is supplied by the tower (the rows of a level-k leg are
  deep at k).
- [A] is its companion: a kept end is a twin column aligned at level k (`aligned_iff_deep`).

## 9. The selection: the keep tree of a base

**Object, in its own coordinate.** Fix a base n and a level k.
- The leg column y = T^k(6n) / 6 lies on the lattice of level k + v_3(n). Its members are the two legs.
- A row is a prime factor of a composite leg; it has depth >= k.
- A kept step goes from a prime p of depth >= k to a gear g of the slot 2 - p* with d(g) >= k.
- The keep tree K_k(n) is everything reached from the rows by kept steps.
- keepSink n k: K_k(n) holds a prime with a prime slot, that is a twin column of level >= k. Each member of that
  column is >= F_k (`keep_gear`).
- keepFree n: keepSink n k at unboundedly many k.

**The structural law it rests on** (`LineSK102Keep`, PROVED):
- `keep_gear`: a gear of depth >= k is >= F_k.
- `keep_both`: in a slot of depth >= k, a gear of depth >= k leaves a cofactor of depth >= k.
- `keep_step`: F_k * |g| <= |s|, so a kept step costs a factor F_k.

Hence:
- a kept walk from r has at most log|r| / log F_k steps;
- it can continue only from primes >= F_k^2 - 2 (`step_down`);
- its end is a twin column of level >= k, aligned at k (`aligned_iff_deep`), so some base carries it on both legs.

**What it would give, if keepFree n held:**
- `twinUnb`, with twins of every level from one base;
- `highSink n` (a kept end is above the floor);
- the twin statement.

It is implied by `levelFree n` (a row with a prime slot is a kept walk of length 1). It adds nothing to `baseFree`
and does not touch `windowFree`. It is a form of the box whose existence step is "some kept walk ends" in place of
"some row's slot is prime".

**Constraints it must respect:**
- C21: the base is fixed, so this is the infinite form.
- C23: the kept step reads depth, the growing-range law.
- C27, C28: the keep tree lies inside the floor tree, so keepSink fails wherever floorSink fails; the statement is
  for unboundedly many k.
- C31, C32: a kept step needs a slot >= F_k^2; a level-k leg's rows are not bounded by F_k^2.
- C20: the first kept step is free.
- C25: the end is aligned at k, but not necessarily with n.

## 10. The first test (pre-registered in `session141.md` section 2; script `session141b.py`)

Trees: n = 1..12 at k = 1, 2, plus (34, 1) and (2600, 1): 26 trees. Every factorization is complete (no cap). The
largest number factored is the leg 51,908,474,528,769,673 (n = 12, k = 2), which is prime.

| id | prediction | result | verdict |
|---|---|---|---|
| KS0 | floorSink false at (2, 11), (1, 34), (1, 2600), true at the other 23 | as predicted | gate passed |
| KS1 | keepSink != floorSink at some tree | 5 trees, all at k = 2: n = 1, 2, 7, 8, 9 (floorSink true, keepSink false) | as predicted |
| KS2 | some tree with keepSink and no row of a prime slot | none: keepSink <=> rowTwin at all 26 trees | FALSE AS STATED |
| KS3 | F_k * g <= |s| at every kept step with a cofactor | 10 kept steps, 0 exceptions | as predicted |

Instances:
- (1, 1): both legs are prime (197, 199), so the leg column is itself twin.
- (4, 1): rows 17 and 809 have prime slots, giving kept ends (17, 19) at level 1 and (809, 811) at level 3. H = 3.
- (5, 2): the one kept walk of length 2. Row 1,831,640,689 has slot 1,831,640,687 = 109 * 1,277 * 13,159.
  - The gear 109 has depth 2 and its slot 107 is prime, so the walk ends at (107, 109), level 2.
  - The cofactor 1,277 * 13,159 = 16,804,043 is -1 mod 54. Its two gears have depth 0 and pair by D1, and it is far
    above F_2 = 53 (`keep_step`).
  - The same tree has a row with a prime slot (28,372,247), so KS2 does not count it.
- (1, 2), (2, 2), (7, 2), (8, 2), (9, 2): floorSink true, keepSink false. The floor ends there have level 0 or 1 with
  members above F_2 = 53, so the floor is kept by size, not by level.
- H (greatest end level of any walk from the rows): 3 at (4, 1), (3, 2), (12, 2); 0 at (1, 2), (34, 1), (2600, 1).

**Decision.**
- KS1 holds: the level is a finer object than the floor. Five of the 23 floor-sink trees keep the floor only by
  size.
- KS2 is FALSE AS STATED: at every tree with keepSink, some row has a prime slot. At these sizes keepSink is the
  one-step statement, the prime slot of a row (the box itself). A kept walk of length 2 occurs once ((5, 2)), never
  alone.
- As pre-registered, the next object is the prime slot of a row (levelFree), read by depth. Section 11 of
  `session141.md` gives the next test.

# Part 4 (session 143): the chain by strength, the blocked-model filter, C33 and the stop object of session 142

Parts 1 to 3 read the constraints one at a time. Part 4 does three things first: it orders every open statement of
the line by strength (section 11), it writes a filter that says in advance whether a converging use can work
(section 12), and it reads C33 with the stop object of session 142 (section 13). Then it selects one idea and runs
its first test (sections 14 and 15). The record is `session143.md`; scripts `session143a.py` and `session143b.py`.

## 11. The chain by strength

### 11.1 The statements

Notation: base n >= 1, X = 6n, T(x) = x^3 - 3x, legs T^k(X) -+ 1, leg column m_k = T^k(X) / 6, N_k = 2 * 3^(k+1),
F_k = N_k - 1. A column y has members 1 - 6y and 1 + 6y; `sinkCol y`: y != 0 and both members prime (K96).

| statement | definition | kernel name |
|---|---|---|
| certFree n | for every K some k >= K with certRow n k: y != 0, both members of y below (6 * 3^k - 1)^2, 1 - 6y divides a level-k leg of n, 1 + 6y divides a level-k leg of some base | `certFree`, `certRow` (K85) |
| windowFree | for every J some j >= J and y != 0 with 3^j \| y, both members below F_j^2, the column open (`colOpen`) | `windowFree` (K87) |
| baseFree | for every N some n >= 1, k >= 1 and y with \|y\| > N, both members prime, 1 - 6y dividing a level-k leg of n | `baseFree` (K83) |
| locFree n | for every J some j >= J with a prime p < F_j^2 dividing a level-j leg of n | `locFree`, `winRow` (K91) |
| levelFree n | for every K some k >= K, k >= 1, with slotRow n k: a twin column whose member 1 - 6y divides T^k(6n) -+ 1 | `levelFree`, `slotRow` (K83) |
| floorFree n | for every K some k >= K with floorSink n k: the leg column reaches a twin column above the floor 3^k by prime steps and mirrors (`freach`) | `floorFree`, `floorSink` (K97) |
| keepFree n | keepSink n k for unboundedly many k: the keep tree (rows, kept steps to primes of depth >= k) holds a twin column | written, `session141.md` section 1 |
| deepFree n | deepSink n k for unboundedly many k: the full reach tree R_k(n) of the leg column m_k holds a twin column y with 3^k \| y (no window, no prime walk, no kept step) | `deepFree`, `deepSink` (K105, session 144) |
| highSink n | for every N some k, the leg column m_k and a twin column y with creach m_k y and \|y\| > N | `highSink` (K97) |
| reach form of highSink n | for every N some k and x != 0 with creach m_k x such that every twin column reached from x has size > N | `high_reach` (K104, this session) |
| twinUnb | for every N a twin column y with \|y\| > N | `twinUnb` (K97) |
| reach form of twinUnb | for every N some x != 0 all of whose reached twin columns have size >= N | `twin_iff_reach` (K97) |

### 11.2 The arrows and their reverses

| arrow | status | reverse | status of the reverse |
|---|---|---|---|
| certFree n -> levelFree n | `cert_level` (K85) | levelFree n -> certFree n | FALSE AS STATED at one level: (5, 2) has slotRow (row 28,372,247 with a prime slot) and no certRow (no row-twin below 53^2 = 2809; the twin columns reached are z = 18 by a length-2 walk and z = 4728708) |
| certFree n -> windowFree | `cert_window` (K87) | windowFree -> certFree n | OPEN (C21: the window twins belong to some base, `window_finite` and `cert_finite` fix the order of quantifiers) |
| windowFree -> baseFree | `window_base` (K87) | baseFree -> windowFree | OPEN |
| certFree n -> locFree n | `cert_loc` (K91) | locFree n -> certFree n | FALSE AS STATED at one level: (1, 2), legs 7761797 = 53 * 146449 and 7761799 prime; 53 < 2809 is a window row; no certRow |
| levelFree n -> baseFree | `level_base` (K83) | baseFree -> levelFree n | OPEN for a given n |
| baseFree <-> unbounded twin bases n' with 3 \| n' | `base_three`, `three_base` (K83) | - | both directions PROVED |
| levelFree n -> floorFree n | `level_floor` (K97) | floorFree n -> levelFree n | FALSE AS STATED at one level: (1, 2), floorSink true, no slotRow |
| floorFree n -> highSink n | `floor_high` (K97) | highSink n -> floorFree n | FALSE AS STATED at one level: (34, 1), floorSink false; `leg_sink` gives a twin column in the tree, below the floor |
| levelFree n -> highSink n | `level_high` (K97) | - | through the two above |
| levelFree n -> keepFree n | written (session 141: a row with a prime slot is a kept walk of length 1) | keepFree n -> levelFree n | FALSE AS STATED at one level: (35, 1), keep-only base (session 142) |
| keepFree n -> highSink n | written (session 141: a kept end has members >= F_k, `keep_gear`) | highSink n -> keepFree n | FALSE AS STATED at one level: (1, 2), floorSink true, keepSink false |
| keepFree n -> deepFree n | written (session 144: a kept walk is a creach walk, and a kept end is a prime of depth >= k, so its column has level >= k, `member_level`) | deepFree n -> keepFree n | FALSE AS STATED at one level: (34, 1), deepSink true (twin columns 3 and 12 of level 1), keepSink false (session 143) |
| levelFree n -> deepFree n | `level_deep` (K105) | - | through `int_row_column` (K83) and `leg_rows_reach` (K66) |
| deepFree n -> highSink n | `deep_high` (K105): a twin column y of level >= k has \|y\| >= 3^k (`deep_size`) | highSink n -> deepFree n | FALSE AS STATED at one level: (1, 2), R_2(1) holds the twin column 17 (101, 103), size 17 >= 3^2, and no twin column of level >= 2 (session 143) |
| highSink n <-> its reach form | `high_reach` (K104) | - | PROVED both ways |
| highSink n -> twinUnb | `high_twin` (K97) | twinUnb -> highSink n | OPEN |
| twinUnb <-> reach form | `twin_iff_reach` (K97) | - | PROVED both ways |
| baseFree -> twinUnb | from `base_three` (a twin base n' gives the twin column n') | twinUnb -> baseFree | OPEN (needs twin columns with 3 \| y, C11) |
| (all n) mirrorPrime n <-> levelFree n | `mirror_iff_level` (K83) | - | PROVED both ways |

"FALSE AS STATED at one level" refutes the per-level reverse at that (n, k) only; the reverse arrow between the
"unboundedly many k" statements is OPEN in each of these rows.

### 11.3 The weakest statement that still reads the tower of one base

It is **highSink n** (equivalently its reach form, `high_reach`, K104).
- It asks for: one base n; twin columns of unbounded size; each reached by creach (any divisor, any number of steps,
  mirrors) from a leg column m_k at some level k.
- It does not ask for: depth of the end, the level k of the end, an end inside any window, one-step reach, prime
  steps, the end above the floor 3^k, alignment of the two legs, or any size of the twin column relative to k.
- Every one-base statement of the chain implies it (`level_high`, `floor_high`, session 141's keepFree), and it
  implies `twinUnb` (`high_twin`).
- One rung sits between keepFree n and highSink n (record point of session 144): **deepFree n**, deep twin columns
  (level >= k) in the full reach tree R_k(n) at unboundedly many k. It asks for no window, no prime walk and no kept
  step. The chain: levelFree n => keepFree n => deepFree n => highSink n => twinUnb, with levelFree n => deepFree n
  also in the kernel (`level_deep`, K105) and deepFree n => highSink n by `deep_high` (K105). Session 143 section 7's
  "own-window deep ends at unboundedly many levels from one base" is deepFree n with the window added.

A weaker one-base statement is written: **highSinkV n**, the same with the leg columns replaced by the columns
V_m(6n) / 6 for every odd m (V_m the Lucas value, `lucV`, K58; V_m(6n) is a multiple of 6 for odd m). highSink n gives
highSinkV n (m = 3^k, `level_lucas`); highSinkV n gives `twinUnb` (`high_twin` with the column V_m / 6). It reads the
base's Lucas sequence, not only its tower; it is written, not in the kernel.

## 12. The blocked-model filter (from C23 and C24)

### 12.1 The blocked model

BM_N: the line with every twin center above N removed (`dSet`, K93). The record gives it these properties:
- every center above N is struck (`d_blocked`, K93);
- it keeps every class modulo any fixed Q, with one member prime where the class allows (`d_classes`, `d_prime`,
  K93);
- its strikers come from no finite list (`blocker_outside`, K92).

### 12.2 Inputs the blocked model shares with the line

- Sh1. Residues modulo a fixed modulus Q.
- Sh2. Depth classes modulo a fixed N_j; and depth at a growing j with no size ceiling (`tower_deep`, K89: deep
  composite centers at every size; check F-b below).
- Sh3. Characters of fixed numbers (C29, C30).
- Sh4. Polynomial identities, products and pins (C5, C6).
- Sh5. Existence of a single prime (E1, E3, E4; `twin_sink` ends of size <= N).
- Sh6. Size labels on objects whose existence comes from Sh1 to Sh5 (`keep_gear` on an end, `aboveFloor`).

### 12.3 The pass condition

A law passes when it names an input outside Sh1 to Sh6 and uses it in the step that produces the twin pair, that is,
the step that keeps every gear up to the square root out of both members.

- P1. Depth at j read with both members below F_j^2: the window certificate (`prime_floor`, `regime_prime`,
  `regime_twin_iff`, K85). C23 names depth in the window as the one growing-range law.
- P2. An input that is not a residue at all.

On the record the only input of kind P1 or P2 is the window certificate. It acts as a Pocklington certificate whose
unit comes from the tower; to certify the partner member, the partner must also be all-deep, so it must divide a
tower leg of some base. Hence every route to highSink n that passes the filter has window strength: its ends are
window twins.

### 12.4 Pre-registered verdicts and the check

| constraint | converging use | verdict | why |
|---|---|---|---|
| C27 | the walk end: every column reaches a twin column | reject | Sh5: the end exists in BM_N, of size <= N |
| C28 | floorFree n gives highSink n | reject | Sh6: the floor is a size label |
| C29 | closed cells at the gears of X^2 - 4 | reject | Sh3 |
| C30 | order 2 and 3^j characters at the rows | reject | Sh3 |
| C31 | the floor split s = sigma A B | reject | Sh2 and Sh4 |
| C32 | walk ends of every level give twinUnb | reject | Sh2 (no ceiling) |
| C33 | keepFree n gives highSink n with ends >= F_k | reject | Sh2 and Sh6 |
| control C16/C17 | deep at j and below F_j^2 is prime | pass | P1 |
| control C23 | a law modulo a finite gear list | reject | Sh1 |

The check fails if the filter passes one of C27 to C33 or rejects the C16/C17 control. Result: as pre-registered.
Computations (`session143a.py`, `session143a_out.txt`):
- F-a. j = 1..5, every column y >= 1 with 3^j | y and 6y + 1 < F_j^2: both members all-deep at j iff both prime,
  0 exceptions (twin columns 6, 8, 14, 26, 61 at j = 1..5, listed in full). Decided by `prime_floor` and
  `regime_prime` (K85).
- F-b. Non-twin all-deep centers above F_k^2 exist: 386 rows for k = 1 and 20 for k = 2 with M < 10^5 (for example
  M = 360: 359 prime, 361 = 19^2; k = 2: M = 17442, 17441 = 107 * 163, 17443 prime). Depth without its ceiling is
  shared.

## 13. C33 and the stop object of session 142

### C33 (K102, K103, sessions 141 and 142) and its stop object: which primes divide a leg

- **Object**: the keep tree of one base: rows of a level-k leg, kept steps to primes of depth >= k in the slot, ends
  at twin columns of level >= k with members >= F_k. Stop object: which primes divide a leg. The base fixes the leg
  modulo every prime q; it does not fix which q divide it.
- **Approaches**:
  - S141: KS1 (keepSink differs from floorSink at five level-2 trees), KS2 FALSE AS STATED (keepSink iff a row has a
    prime slot at all 26 trees), KS3 (`keep_step`, 0 exceptions).
  - S142 (K103): KW1 (a kept step exists iff D != 1; `pow_keep`, `shallow_single`, `slot_single`), KW2 (209 of 230
    level-1 bases by a walk of length 1), `slot_tooth` (two teeth per deep twin column), the cross-leg step (K82).
- **What it shows**: the keep tree is the split of the leg read at two residues (the row's column on the teeth of a
  deep twin column; the depth class of the slot's gears). Untouched: divisors of members that are not prime, and
  walks through primes of depth < k.
- **Shadow**: the full reach tree R_k(n) of the leg column, the tree of highSink n itself.
- **Ideas** (none from [L], [A] or [T]):
  - 33a. *Complement: the blocked basin* [set algebra].
    - (i) B_N: the primes whose closure under steps holds no twin column above N. highSink n fails iff every leg
      prime of every level lies in one B_N. B_N is computable by recursion on size (`creach_col_le`, K66). Instances:
      F_6 = 4373 (slot 4375 = 5^4 * 7) lies in B_1 under prime steps only, but not under all divisors
      (625 -> 623 = 7 * 89 -> 89 -> 91 -> 13 -> (11, 13)); 853 and 23 lie in B_1.
    - (ii) Read B_N as a set: closed under prime factors of slots; its complement holds every window twin's
      predecessors.
  - 33b. *Different object: the full reach tree with every divisor* [subset products, bitwise masks].
    - (i) From a member M the tree steps to the column of every divisor d > 1 of M: 2^omega subproducts of its rows,
      each a bit mask on the prime factors. The keep tree takes one factor of depth >= k at a time.
    - (ii) Read the deep ends of R_k(n) by the window certificate at the end's own level (P1). This is the selection
      (section 14).
  - 33c. *Quantifier: all odd transfers of the base* [characters, Lucas sequence].
    - (i) highSinkV n (section 11.3): the columns V_m(6n) / 6 for odd m in place of the tower. WRITTEN.
    - (ii) Not taken: it widens the base's objects and passes the filter only through P1, as 33b does.
  - 33d. *Order theory: the leg trees across levels* [order].
    - (i) Is R_k(n) contained in R_(k+1)(n)? The legs of (n, k + 1) are the legs of (n', k) with 6n' = T(6n), so
      the question is the tree of n against the tree of n'. Not taken.
    - (ii) Not taken.

### 13.1 The session 142 verdict on the keep tree as a route: counterpoint and adjudication

- The verdict (`session142.md` section 7): keepFree n asks for the split of T^k(6n) -+ 1 with two further residue
  conditions, so its remaining gap is the root question restated.
- Counterpoint: the verdict reads the keep tree only. highSink n reads every divisor of every member reached, and the
  divisors of a member are not the split of the leg: a composite subproduct of a slot's shallow gears lands on a new
  column whose other member has its own split. If R_k(n) reaches deep twin columns that the keep tree does not, the
  gap of highSink n read by depth is not the split of the leg.
- Adjudication: the verdict stands for keepFree n as stated; its gap is the same object as levelFree n. It does not
  transfer to highSink n read by depth: FT (section 15) is FALSE AS STATED, with 157 of 169 level-1 bases without
  keepSink holding a twin column of level >= 1 in R_1(n), and 5 of the 6 level-2 trees in hand. The route moves to
  R_k(n). Its gap is OPEN with the next test of `session143.md` section 8.

## 14. The selection: the full reach tree read by the window certificate

**Object, in its own coordinate.** Fix n and k. R_k(n) is every column x with creach m_k x (K66). In member terms it
is the least set of pairs {a, 2 - a} (a = 1 mod 6) holding the leg pair and, with each pair, the pair {d*, 2 - d*} of
every divisor d > 1 of a member (d* = +-d, d* = 1 mod 6). deepSink n k: R_k(n) holds a twin column of level >= k.
A twin column of level v is in its own window when both members are below F_v^2; then depth alone certifies both
members (P1).

**Input the blocked model does not share**: P1, the window certificate, read at the end's own level v, not at the
leg's level k.

**What it gives.**
- For the weakest statement: own-window deep ends of R_k(n) at unboundedly many levels give highSink n (sizes
  >= 3^v) and windowFree (`regime_twin_iff`).
- For levelFree n: nothing directly; levelFree n is the case of an end one step from a row.
- For twinUnb: through `high_twin`.

**Constraints and how it respects each.**
- C21: one base, levels unbounded: the infinite form.
- C23 and the filter: the twin-producing step is P1.
- C27, C28: an end exists always (`twin_sink`); the selection asks for its level and window, not its existence.
- C32: in the window a step descends (`step_down`); the deep ends are reached from above the window.
- C33: R_k(n) contains the keep tree; FT measures what it adds.

## 15. The first test (pre-registered in `session143.md` section 2.3; script `session143b.py`)

FT, "deepSink n k implies keepSink n k", is FALSE AS STATED.
- Trees in hand: 7 of 8 break: (34, 1), (2600, 1), (2, 2), (7, 2), (8, 2), (9, 2), (11, 2); (1, 2) has no twin
  column of level >= 2 in R_2(1) (16 columns).
- Wide check, level 1, n = 1..3000: 169 bases without keepSink; 157 have deepSink. 12 have no deep end at all: 23,
  69, 184, 377, 422, 550, 630, 737, 856, 1078, 2353, 2675.
- Wide check, shortest paths to the 777 deep ends (base, column): 0 prime-kept, 89 composite without a detour, 604 composite
  with a detour, 84 detour through prime steps.
- Wide check, levels of the deep ends: 541 at level 1, 192 at 2, 42 at 3, 1 at 4 (n = 1422, column 422172), 1 at 7 (n = 1660,
  column 30618, (183707, 183709), in its own window). 561 of the 777 are in their own window.

The two kinds, at the smallest instances:
- Composite: (2600, 1), column 12 (71, 73). The leg row 10470763 sits at column 1745127; its other member is
  -10470761 = -(7^6 * 89). The divisor 7^6 = 117649 is 1 mod 18 (7 has depth 0; 7^3 = 1 mod 18, `shallow_single`),
  so its column 19608 has level 1; that column's other member is -117647 = -(71 * 1657), and 71 ends the walk.
- Detour: (34, 1), column 12 (71, 73). The leg row 21383 (column 3564, level 4) has slot 21385 = 5 * 7 * 13 * 47,
  every gear of depth 0 (D = 1; the keep tree stops). The divisor 3055 = 5 * 13 * 47 has depth 0; its column 509 has
  level 0, and its other member is -3053 = -(43 * 71).

In both, a subproduct d of a member's gears lands on a column whose other member 2 - d* carries a deep twin member.
The keep tree takes no subproduct and no column of level < k.

# Part 5 (session 147): the filter first, the landings read by the certificate, the shadow and the selection

Session 147 (`session147.md`) is a child of S146. Record point applied there:
- ST and RZ are WRITTEN.
- RT is FALSE AS STATED.
- The filter rejects RZ (Sh2, Sh4, Sh5).
- The partner-chain test reads classes modulo a fixed N_k (Sh2) and is not run.

## 16. Filter table: the open items of sessions 143 to 146

"Reaches the step" means the item's converging use reaches the step that keeps every gear up to the square root out
of both members of the end.

| item | converging use, one line | inputs | reaches the step? | verdict |
|---|---|---|---|---|
| deepSink / deepFree through R_k(n) (S144) | a twin column of level >= k in R_k(n) at unboundedly many k gives highSink n | Sh4 (divisibility), Sh5 (the end exists), Sh2 (level, no ceiling) | no: the tree reaches the end; its twin-ness comes from the line | reject (Sh2, Sh4, Sh5) |
| covering, part (b) (S145) | B_k(n) > t_k at unboundedly many k | Sh6 (B is a size), Sh5 | no: covering reaches columns and makes no pair | reject (Sh5, Sh6) |
| return law RZ (S146) | re-entry to level >= k through a class-0 divisor, forced at >= 3^k factors | Sh2, Sh4, Sh5 | no: the return lands on a deep column, twin or not | reject (Sh2, Sh4, Sh5) |
| partner chain (S146 proposal) | the final run continues through class-0 divisors of partners | Sh2 | no: it is read at the fixed level k | reject (Sh2) |
| ST (S146) | a stop's members are minimal zero-sum class sequences | Sh2, Sh4 (Davenport on a fixed group) | no: a stop is a non-twin end | reject (Sh2) |
| section 14 selection | own-window deep ends at unboundedly many levels give highSink n and windowFree | P1 | yes, in its statement; sessions 143 to 146 never used P1 in a step (every end was factored, not certified) | pass as stated, unused |
| ST read at the end's own level v, inside its window | a deep column below F_v^2 has no deep step (`step_down`); its members are prime iff each is under a leg (`regime_prime`) | P1 | yes | pass |

## 17. The landings read by regime_twin_iff at the end's own level v

**Each member.**
- For a member q of a landing y of level v, S+(q) and S-(q) are the classes r mod q with T^v(6r) = +1 and -1 mod q.
- Law BS (WRITTEN, `session147.md` section 7): for a prime q >= 5 with q = +-1 mod 3^(v+1), each set has exactly 3^v
  classes. In the coordinate u (6r = u + 1/u) they are the elements of order 2 * 3^(v+1) and of order 3^(v+1),
  taken up to inversion.
- At all 14 members of the 10 landings (3, 12, 18, 45, 72, 1860, 688902 and their bases; table in `session147.md`
  6.2), the sizes are 3 at level 1 and 9 at level 2.

**The answer: "neither" for every member.**
- No member's base set contains the tree's own base n.
- The return column has level < k <= v, so it is never a level-v tower point (`level_six`, K54).
- No walk column of level >= v other than the leg column is a level-v tower point.
- The leg column carries no member of its landing.

**What puts the second member under a leg once the first is there, in the construction's terms.**
- S(p-) is non-empty iff p- is prime, and S(p+) iff p+ is prime (window: `regime_prime`; above it: `leg_class`, BS).
- The two sets are residues modulo two different primes.
- One tower point carries both members only on y's double tooth, m' = +-y mod 36y^2 - 1 (`tooth_law`, K64). The walk
  does not reach that tooth.
- The two members are joined only by the shared centre 6y.
- The walk lands through one member (the return divisor d) and supplies no input for the other.
- So the second member is under a leg iff it is prime: the open statement read at one column.

## 18. Shadow: the neighbour map against the tower

**The object the blocker outlines.**
- The tower carries a deep prime p on a leg, through 3^v base classes mod p.
- It carries nothing that moves from p to p + 2.
- The pair is certified only when both members are under legs, and their two base sets are independent residues.

**Idea 16a. The shared centre: one factored number certifies both members.**
- Both members sit around 6y, and P1 already uses the factor 2 * 3^(v+1) of 6y for both: a Pocklington certificate
  on p+ - 1 and a Lucas certificate on p- + 1, from one tower element.
- The input is the factored part of the centre against the size of the members. That is an archimedean comparison,
  not a residue.
- (i) The cube-root window (Brillhart-Lehmer-Selfridge).
  - Both members are certified when F = 2 * 3^(v+1) > (6y)^(1/3), plus one side test on each member written in base F.
  - Counts if the side test reads as a law on y's offset from the window edge, giving a certified band past F_v^2.
- (ii) The centre's full split.
  - The walk factors every member it passes.
  - Counts if the cofactor j of 6y = 2 * 3^(v+1) * j is split by the walk, with an element of the right order for
    each of its primes. Then both members are certified at any size.

**Idea 16b. The archimedean coordinate of the tower.**
- A tower value is 2cosh(3^v theta). A column is a level-v tower point iff arccosh(3y) / 3^v is the angle of an
  integer base: a position, not a residue.
- (i) For each landing, the real base x_y with T^v(x_y) = 6y, and its offset from the nearest multiple of 6.
  - Counts if a rule of the dynamics fixes the offsets.
  - Fails if they spread like any column's.
- (ii) The least tower point on y's double tooth, read as a real number against y.
  - Counts if its distance from y is bounded in the tower coordinate.

Neither idea is in the families [L], [A] or [T] of section 8.

## 19. Selection: the window landing certified at its own level

**Object.**
- A column y of R_k(n) with level v >= k and both members below F_v^2. It is certified when each member divides a
  level-v leg of some base; then y is a twin column (`twin_cert`, `regime_twin_iff`, K85).
- Inside the window a deep column has no deep step (`step_down`), so the object is a twin column or a stop.

**Input outside Sh1 to Sh6:** P1, used in the step that makes y twin.

**What it gives.**
- At unboundedly many k it gives deepSink n k, then deepFree n, highSink n, twinUnb and windowFree.
- For levelFree n it gives the case of distance 1 only.

**Constraints and how it respects them.**
- C16, C17: the certificate is read at its own level.
- C21: one base.
- C23 and the filter: P1.
- C27, C28: it asks for the window and the certificate, not for existence.
- C32: `step_down` inside the window.
- C33: any divisor may be used.
- S144 6.2: it needs landings of growing level.

## 20. Test (pre-registered in `session147.md` section 5; scripts `session147a.py`, `session147b.py`)

| id | statement | result |
|---|---|---|
| WS | a column of level >= k with both members below F_k^2 has no step to level >= k | 0 exceptions (98 gate columns, 31,368 wide); PROVED (`step_down`, K101) |
| LNC | no member of a landing is carried by the tree's own base or by a walk column | neither, at all 14 members; MEASURED |
| OWL | a nearest deep twin of R_k(n) lies in its own window, where D_k(n) holds none | holds at the 14 gate bases; FALSE AS STATED at k = 1: n = 232, 354, 2209, 2628 of the 97 wide bases |
| OWL- | R_k(n) holds an own-window deep twin whenever it holds a deep twin | FALSE AS STATED at n = 232: R_1(232) has 13 columns, its one deep twin 192 (1151, 1153) is above 289 |

**The out-of-window walks.**
- All share the shape leg column -> level >= 1 -> level 0 -> landing.
- The landing member is the large deep cofactor of a member of the level-0 column: 275089 = 239 * 1151;
  18355 = 5 * 3671; 290203 = 29 * 10007; 3379260479 = 7 * 43 * 11226779; 397487 = 83 * 4789.
- The walk does not bound its size.

**Decision.**
- The selection keeps P1 but cannot rest on the window as stated.
- The certificate has to reach past F_v^2. Next test: idea 16a(i), the cube-root window on the shared centre, at the
  out-of-window landings 192, 612, 798, 1668, 1860, 688902 and 1871130. Its law is not decided by K50 to K106.
## 21. Session 148: the shadow, sharpened (`session148.md`)

Idea 16a was tested with the factored part of the centre read from the walk. Result:
- The cube-root certificate in the tower's coordinate is PROVED in its core: K107 `regime_two` (a divisor of a
  level-k leg below F_k^3 is prime or a product of two leg primes).
- Its side law TT reads compositeness as teeth of w = y / 3^v: p+ at abN + e(a + b), p- at abN + (b - a), with
  origin abN and the members' teeth 2a apart.
- The walk does not supply the witness the certificate needs. CW is FALSE AS STATED at all seven out-of-window
  landings and at 93 of 140 wide pairs; where it holds, the named base is a residue coincidence.

The blocker's outline, now sharper:
- Every step of a walk is a level-0 certificate, d dividing T^0(6x) -+ 1. It supplies the factor 6 for the member it
  enters through, and nothing for the other member.
- The landing needs a level-v certificate for each member: a base in S(p). The tower turns a level-0 relation into a
  level-v one only at a level-v tower point on the member's tooth, and the walk passes none.
- So the object outlined is **the level-v tower point on the second member's tooth**, or, for both members at once,
  the tower point on y's double tooth (K64), whose bases are S(p-) x S(p+) modulo p- p+.

Ideas:
- 16b(ii), as pre-registered: the least base carrying both members, read as a real number against the walk's objects.
- 21a. The lift of a level-0 certificate. Find the base x' with T^v(6x') = 6x mod d for a walk column x. This is the
  inverse image of the walk's column under the tower, modulo the member. Read whether the lift for d also lifts for
  the partner 2 - d* through the centre.
  - Realisations: (i) for each landing, the set of x' mod d against the set mod p', as sets in u-coordinates;
    (ii) the same at the double tooth.
  - Counts if the two lifts are related by a fixed map of the u-coordinate.

## 22. Session 149: the double tooth is the two depths, glued (`session149.md`)

Idea 16b(ii) was tested: the least base on y's double tooth, read as an integer against the walk's objects. Result:
- K108 `tooth_glue_iff` (PROVED): a level-v tower point on y's double tooth exists iff 1 + 6y divides a level-v right
  leg and 1 - 6y a level-v left leg, at any two bases. With T odd: iff both members are all-deep at v.
- The least double-tooth base is a function of y alone, fixed by the Chinese remainder theorem on S(p-) x S(p+). DTO
  (one offset from a walk object, common to the landings of a level) is FALSE AS STATED at levels 1, 2 and 3. Walk
  objects lie on the double tooth only at y = 3, 18, 33, as residues; at 33 through the tower point of base 1 (t = 0).
- The alignment of one tower point's left leg with its right leg at y is forced at every deep column of every level.
  It holds at columns with a composite member as well: 60 (361 = 19^2), 105, 282 = T(12)/6 (1691 = 19 * 89), and
  seven more in the level-1 band.

The blocker's outline, now:
- The second member's base of session 148 and the double-tooth base are one object, and it exists at every twin
  landing. The alignment carries the depth of the two members and the certificate's witness.
- What it leaves to be supplied is the certificate's conclusion: both aligned members prime. In the band that reads:
  w off the teeth of both members (TT). Inside the window it is automatic.
- In the band the gears that can strike an aligned member are deep gears only (a non-deep gear would make the member
  not all-deep). Their strikes are the teeth: offsets +-(a + b) and b - a from the origins a b N. So the object
  outlined is **the aligned columns of level v in the band, against the deep teeth**: the columns no non-deep gear
  strikes, read against the located strikes of the deep gears.

Ideas:
- 22a. The tower's own aligned columns (t = 0). Every tower point y_b = T^v(6b)/6 is aligned by construction: its
  members are the legs of b. Its own level L = v_3(y_b) can exceed v: for v = 1 and b = 3^e b', L = 1 + e, and the
  legs 216 b^3 -+ 1 lie below F_L^3 iff b' <= 2. So b = 3^e and b = 2 * 3^e give aligned columns in the band of their
  own level at every e.
  - (i) For b = 3^e and 2 * 3^e, read whether the legs are all-deep at level 1 + e (each prime +-1 mod 2 * 3^(2+e)),
    and where w sits against the teeth. Counts if depth at level 1 + e is forced by b's 3-adic size (at e = 1, b = 3:
    5777 = 53 * 109 and 5779, all +-1 mod 54).
  - (ii) The same at v = 2 with the band F_L^3, L = v_3(T^2(6b)/6): the b for which the level-2 legs lie in their own
    band.
- 22b. The two kinds of gears in the band. Non-deep gears strike a member as residues of w (Sh1); deep gears strike
  as teeth with an origin (a position). An aligned column is exactly a column no non-deep gear strikes (K108).
  - (i) The deep teeth as a field: rows a = 1, 2, ..., columns w; the tooth of p+ at a b N +- (a + b), of p- at
    a b N + (b - a); the two members' teeth from one (a, b) sit 2a apart. Read the rule of their gaps from the origin.
  - (ii) The aligned columns of level v in the band (from 22a and K108) read against those teeth: a law placing an
    aligned column off every tooth would be a twin column by construction.

# Part 6

## 23. Session 150: the partner's depth at the landing's own level (`session150.md`)

**The object.** At a landing y of level v entered through the member d, the partner p' is all-deep at v (S(p')
non-empty). For a prime partner it holds (p' = +-1 mod N_v); the walk supplies it for neither member, and the
sessions 147 to 149 each ended on it. K108: the double tooth is the two depths glued.

**The vectors used.**
- S146: residues and the partner chain; ST as zero-sum class sequences. Sh2, Sh4.
- S147: the window landing; base sets; LNC. P1 in statement, unused.
- S148: the shared centre, F(y), witnesses; the band (K107) and teeth (TT). P1 extended; W1c hits Sh1.
- S149: the double tooth, CRT, the real angle. Sh1 + Sh6.
- S149 idea 22a(i), the tower's own aligned columns: FALSE AS STATED at b = 6 (46547 = 89 * 523 not deep at level
  2). Mechanism: b's 3-adic size fixes 6b modulo 3-powers, not u's place in its torus. Sh2.

**The reason for failure.** Every vector reads the partner's depth as classes of its primes modulo N_v, and the walk
fixes classes modulo other numbers.

**The shadow.** The partner's depth is the existence of an element of norm p' in the tower's field
K_v = Q(zeta_(3^(v+1)))^+ (all-deep iff norm, up to inert cubes; class number 1 at v = 1, 2). The legs are norms of
linear elements: T^v(X) +- 1 = N(X -+ theta). So depth is a global object of the ring, and the blocker outlines **the
pair of elements carrying the two members**, xi and eta with N(xi) = p+, N(eta) = p-.

**Ideas (session numbers, since 22a, 23a name ideas of section 7).**
- 150a. The norm form of the tower's field (selected). (i) The aligned cone A_v = {X : N(X - theta) - N(X + theta) =
  2}; at v = 1 it is Q(X) = -6ab + 3ac - 3b^2 + 3c^2 = 0, a cone over a conic, each line an odd cubic
  6y = A m^3 + B m with both members norms. (ii) The partner's element from the landed member's: eta = xi + 2 theta
  up to units. Input: an element of the ring and its embedding sizes; with the window, P1 with both depths supplied.
- 150b. The centre matrix C_y in SL2(Z) and its 3^v-th roots in the tori of the partner's primes. (i) The 3-Sylow
  module; (ii) the global root (the tower point). Sh2. Rejected.
- 150c. The word of the walk: the mirror start x' = c_w - s S y (K64 `mirror_center`). (i) x' a tower point;
  (ii) x' in the tree. Sh1, Sh6, family [A]. Rejected.
- 150d. The tooth field as a Lambert series. (i) Vanishing coefficients; (ii) non-deep teeth beside deep ones. Sh4,
  Sh5; a re-indexing of factorization. Rejected.

**The test (pre-registered in `session150.md` section 6).**
- EM: every level-1 twin landing lies on A_1. FALSE AS STATED at 192 and at 798, 1668, 1860, 688902, 1871130, 7140,
  12873, 38577, 122682 (no X with the embeddings of X - theta in [10^-12, p * 10^24]). Holds at 3, 12, 30, 33, 147,
  27717.
- What survives: the cone itself. Each line of A_1 is a twisted tower 6y = A(s, t) m^3 + B(s, t) m, B = 3(s^2 - st +
  t^2), A = N(D(s, t)) a binary sextic, and along each line both members are deep at level 1 for every m. The
  integer tower is one line (A = 1, B = -3); the line 1 - theta^2 gives 6y = 3m^3 - 3m, all-deep at m = 2..12, twin
  at m = 2, 3, 4, 10.

**What remains of the shadow.** The twins off the cone have member elements xi, eta that differ by no 2 theta. The
object now outlined is **the unit relating the two member elements**: eta - xi = 2 epsilon for some unit epsilon
(EMU), the union of the cones A_1^epsilon over the units.
- Idea 23-i. EMU at level 1. (i) At 192 and the other nine refuting landings, search for epsilon with the two member
  elements 2 epsilon apart (a unit equation in two unknown units). (ii) The cones A_1^epsilon as quadratic forms
  Q_epsilon, read as a family over the unit lattice: which cone holds which twin.
- Idea 23-ii. The cone at level 2. (i) A_2 in K_2 (degree 9): its quadratic-type condition and its twisted towers
  of degree 9. (ii) The levels of the cone's values: a line of A_1 whose values y have level >= 2 (y = 495 on the
  line 1 - theta^2 has level 2), read for depth at the higher level.

## 24. Session 151: the aligned set at level 2 and the window cone law (`session151.md`)

**What changed.** The cone of S150 has its law at the window: EW (<=) is PROVED (K109 `deep_window_twin` with the
splitting of primes in K_v), and EW (=>) is MEASURED at v = 1 and 2: every twin column of level >= v below F_v^2 is a
point of A_v (6 columns at v = 1, 8 at v = 2, 0 exceptions). A second tower through every level: S(x) = 3x^3 - 3x,
S^v(m) -+ 1 = N(m theta W_v -+ theta) (S3T, written).

**The shadow, restated.** With EW in both directions at a level, "a window twin of level >= v" and "a window point of
A_v prime to 3" are the same object. The blocker is now outlined as **a pair (alpha, 2 - alpha) of O_v with both norms
below F_v^2**: both elements close to the unit lattice in every one of the 3^v embeddings at once.
- Idea 24-i. The unit lattice as the coordinate. (i) Log-embedding picture: the two small-norm ideals of the members,
  their generators as points of R^(3^v) modulo the unit lattice; the condition "2 apart" as a covering of one fundamental
  domain by the translates of the other, measured at v = 1, 2. (ii) The window points at v = 2 read by their unit
  exponents: which units carry the 18-point to the 45-point, and whether the eight window points are one orbit of a
  transformation of A_2.
- Idea 24-ii. Towers as the source. (i) Every window point of A_v as a specialisation of a curve on A_v (not a line
  through 0): affine lines Z_0 + m V with D constant, at v = 2. (ii) The compositions T^a S^b (both map Z to Z): a
  mixed tower of level a + b and its values, with both depths supplied by the norm form at level a + b.
- Constraints: C23 (the size step at growing v), K85, K107 (the certificate at its level), K109, S150's EM refutation
  (the alignment fails outside the window at level 1).

## 25. Session 152: lines inside A_v through the window points (`session152.md`)

**The object.** A line inside A_v through a window point X_0: a direction D with X_0 + mD in A_v for every m, whose
members c(m) -+ 1 are then both deep for every m, offset from X_0. In its own coordinate: two elements r and
s = r - 2/V of K_v whose characteristic polynomials agree except in the constant term (LCR).

**The vectors used.** S152: exact search of directions through level-2 window points (96 points, V in [-2, 2]^9; 8
points, V in [-3, 3]^9; gate on the towers passed). The relative norm K_2 -> K_1 (manager). The level map T on O_1
(LMAP). The level-1 rulings (LA1).

**The reason for failure.** At level 1 the aligned set is a quadric cone and every point has its ruling; at level 2 a
line through a point needs eight equations on eight free directions, and the window points have none in the boxes. The
level map T and the relative norm move the towers and miss the window.

**The shadow.** The window points of A_2 sit on A_2 with no linear family through them. The object outlined is **the
lowest-degree curve inside A_2 through a window point**, or else a family not inside A_2 but carried by a map between
levels: the 7-line of level 1 (3m(m^2 - 7)) reaches 18, 45, 333 of the level-2 window.
- Idea 25-i. Conics inside A_2. (i) Z_0 + mV + m^2 U with D constant in m: 16 conditions on 18 coordinates, a family of
  conics through each point over C; search U, V in a box through one point per column. (ii) Twisted cubic curves of
  the form Z(m) = P(m) theta-linear in the towers' W, i.e. curves through the window points that pass through a tower
  point, read as a deformation of T^2 or S^2.
- Idea 25-ii. Rulings of A_1 read at level 2. (i) The rulings of A_1 whose cubic has level >= 2 columns (9 | c(m)/6 at
  m in fixed classes mod 9, as for the 7-line at m = 0, +-4): the members are then +-1 mod 27, split in K_2; read the
  level-2 points of those columns and whether they form a family on A_2 (a map from A_1 to A_2 on those classes).
  (ii) The ruling through each level-1 point of 135 and 333 and the classes m mod 9 where it climbs to level 2.
- Constraints: LA1 (lines free only at level 1), LMAP (the level map keeps T-images only), L20, C23, K109.
## 26. Session 153: conics inside A_v through the window points (`session153.md`)

**The object.** A curve of degree 2 inside A_v through a window point, Z_0 + mV + m^2 U, whose members c(m) -+ 1 are
then norms for every m. In its own coordinate: two roots rho_+, rho_- of m^2 + (V/U) m + q_+- in quadratic extensions
of K_v, q_+ - q_- = 2/U, with equal characteristic polynomials except the constant (CQR).

**The vectors used.** S153: the Eisenstein form of A_1 (CE1, CR1, CP1) and its conics; exact pair search through
level-2 window points (96 points with the values at m = +-1 in Z_0 + [-2, 2]^9, 8 points in Z_0 + [-3, 3]^9; tower gate
and a positive gate at level 1 passed); the parabola rule along the tower axes certified false mod 2 (reduced system)
at one window point of every column.

**The reason for failure.** A_1 is a rational cone, the square map of Z[omega] scaled by d: lines and conics are its
coordinate lines, and the parabola rule counts 3 conditions on 3 unknowns. A_2 is a degree-8 hypersurface: the
parabola rule counts 15 on 9 (certified false at eight points), and the free conics (16 on 18) have no rational member
in the boxes. The level-1 mirror (trace-free sign, T <-> S) leaves A_2.

**The shadow.** The level-1 window is the value set of one polynomial, c = A d^3 - 3 N(beta) d with A read from beta^3
(CR1): a parametrization of A_1 by a norm form, of which lines and conics are only the coordinate lines. The object
outlined at level 2 is **a parametrization of A_2 (or of its window points) by the isotypic parts of K_2 =
Q + Q(omega) + Q(zeta_9)**, of which low-degree curves through a point would again be only coordinate lines, possibly
of higher degree in m.
- Idea 26-i. The level-2 analog of CE1. (i) Compute E exactly in isotypic coordinates (z_0; alpha in the K_1 trace-free
  part, a Q(omega)-line; gamma in the relative-trace-zero part, a Q(zeta_9)-line) and read which invariants it is a
  polynomial in (N(alpha), Re-forms of alpha^3, N_(Q(zeta_9)/Q(omega))(gamma), mixed traces). (ii) Read the 2698 window
  points in these coordinates: their z_0, N(alpha), and the relative norm of gamma, column by column, and whether the
  members factor through them as c = A d^3 - 3 N d does at level 1.
- Idea 26-ii. Curves carried by the level map instead of lying on a level. (i) The relative norm X -> N_(K2/K1)(X -+
  theta_2) sends a level-2 point to a pair of level-1 elements; for 18, 45, 135, 333 (on A_1) find the level-2 points
  whose relative norms lie on the CP1 parabolas through the column's A_1 point (a fibre over a level-1 conic).
  (ii) Cubic curves Z_0 + mV + m^2 U + m^3 W inside A_2 (24 conditions on 27 coordinates) by a triple search through
  window points, with the same gates.
- Constraints: CPR (false at v = 2, certified), CW2 (boxes), LA1, LMAP, L20, CR1, C23, K109.
## 27. Session 154: the slice of A_2 with no K_1 part, as a norm form (`session154.md`)

**The object.** The points of A_2 with alpha = 0 (z in K_1 rational), read through the relative norm K_2 -> K_1:
N_(K2/K1)(1 +- Z) = sigma +- delta (RN), the members N_1(sigma +- delta).

**The vectors used.** S154: the relative norm identity in the Kummer coordinate g = g_0 + g_1 omega of gamma (p = -3N(g),
q = Tr(eta g^3)); the relative cone and the unit cone (sigma = 1, sigma a unit of norm 1), on which A_v reduces to
A_(v-1) with the same members; the gate on the 108 slice rows and on all 2698 window points of the S151 box.

**The reason for failure.** On the slice, sigma = 1 + 3(z_0^2 - N(g)) is never a unit: N_1(sigma) = 127, -53, 9433,
289, 13789, -2969 on the six orbits. The slice fixes the wrong coordinate (z rational) for the norm form; the norm form
lives where sigma is a unit, which the slice rows miss.

**The shadow.** The reduction map Z -> delta/sigma from A_v ∩ UCN_v to A_(v-1), which keeps the twin pair. Its image
in the box: the A_1 points of 18, 45, 135 and the T-ruling point of 1297, 1299 (68 unit points). The 18 points with
sigma = 1 are one orbit at beta = 1, d = theta_1 - 1: the column-18 point of A_1 is 3u - lambda u^3, lambda = 2 - theta_1
the prime above 3. The blocker outlined: **the lift set**, the points of A_(v-1) that are delta/sigma of a point of
UCN_v, and its growth with v.
- Idea 27-i. The relative rulings at level 2. (i) For beta = 1 and the ten values A = 2 -+ c_k (k = 0, 1, 2, 4, 3), find
  the units d of O_1 (powers of the two fundamental units, exponents in a box) with 3d - A d^3 in A_1; pre-register
  that A = lambda carries d = theta_1 - 1 and its conjugates only. (ii) The same with beta of relative norm 7, 19
  (the N(beta) of the 45 and 135 points), d in O_1 small.
- Idea 27-ii. The unit cone twisted. (i) For the 50 unit points with sigma != 1, test whether sigma = u^2 v^-1 type
  shifts of z (z -> z + t, gamma fixed) bring sigma to 1 on the same orbit. (ii) Starting from each A_1 window point w,
  solve for (u, z, g) with sigma = u, delta = u w directly (three equations in K_1 for z, N(g), Tr(eta g^3), then the
  Kummer condition for g), and record which w lift.
- Constraints: SNF, SNF', RCW, MAP (FALSE AS STATED, S154), CE1, CR1, CPR, CW2, K109.
## 28. Session 155: the lift set at beta = 1 (`session155.md`)

**The object.** L = {d in O_1 : 3d - lambda d^3 in A_1}, lambda = 2 - theta_1: the d for which the relative S-ruling
point (z = d, g = d eps) lies in A_2, with members N_1(1 -+ F(d)).

**The vectors used.** S155: the Dickson coordinate (F is the cube map in x, mu d = x - x^-1, mu^2 = -lambda); exact
search of L, its conjugates and the T-type sets in [-8, 8]^3; lines and conics through u = theta_1 - 1.

**The reason for failure.** At beta = 1 the S-type lift set is thin: the tower Z(1 + theta) (members S(S(m)) -+ 1,
beyond the window), the sine ratios (trivial pair) and +-u (column 18); no line or conic through u in the boxes; 45
and 135 are not reached. The T-type set is larger (a non-unit point at N = 37) but carries no twin in the box.

**The shadow.** The one window point is a cross-point: u lies in L and is a sine ratio of the conjugate set L'. The
outlined object is **the cross-point at every level**, d = 1 - lambda_v = theta_(v-1) - 1 (twin of level v at v = 1, 2:
17, 19 and 107, 109), and, beyond beta = 1, the lift sets of beta of relative norm 7 and 19, which carry 45 and 135.
- Idea 28-i. The cross-point law LXP. (i) Prove F_v(theta_(v-1) - 1) in A_(v-1) for every v from the Dickson coordinate
  (u_v = mu_v/(zeta - zeta^-1), F_v(u_v) = (x^3 - x^-3)/mu_v), reading A_(v-1) through UCN one level further down.
  (ii) Compute the v = 3 instance (an element of O_2, its image in A_2 and its members) when the level rule allows it.
- Idea 28-ii. Lift sets with beta != 1. (i) L_beta = {d : -(A d^3 - 3N(beta) d) in A_1} for beta of relative norm 7, 19
  (the S154 beta of 45 and 135), in its own Dickson coordinate (A = |beta^3 -+ eta-bar beta-bar^3|^2), with the same
  tower and cross-point reading. (ii) The unit-sigma lifts of S154 with sigma != 1 as twisted lift sets (sigma = u fixed).
- Constraints: LCU for L_T and LCU-b for L_T (FALSE AS STATED), LCU_S and LCUR (MEASURED), SNF, RCW, MAP, CE1, CR1, K109.
## 29. Session 156: the lift to the level-3 columns (`session156.md`)

**The object.** The A_2 points of the level-3 window twins 135, 270, 378, 432 (254 rows of the S151 box) and their
lifts along UCN to A_3: (sigma, z, g) with sigma = 1 + 3(z^2 - N(g)) a unit of norm 1 and delta = sigma w.

**The vectors used.** S156: the lift equation (reality, square of the relative discriminant T in O_2, a cube in
Q(zeta_27)), gated at v = 2 on the S154 lifts; sigma = 1 with z in [-2, 2]^9 on one row per column; 129 units sigma with
z in [-1, 1]^9 on every row; the forward route at beta a root of unity, d in [-2, 2]^9.

**The reason for failure.** No (sigma, z) in the boxes makes T a square in O_2 (0 exact squares among about 6 * 10^8
pairs); the forward families at beta a root of unity carry only trivial pairs and the 3-divisible pairs (487, 489),
(3889, 3891). The square condition costs 9 conditions on 9 coordinates at v = 3; solutions lie on the RCR1 families,
not in boxes of z.

**The shadow.** The image of the RCR1 families w = 3N(beta) d - A_beta d^3 (and their twists by sigma) inside A_2, at
the points of the level-3 columns. Beside it, the tower now stands at every v (LTW: Q s^(v+1) in A_v, members
S^(v)(k) -+ 1, level >= v), and LXP is dead at v = 3.
- Idea 29-i. The families forwards. (i) beta generating the primes of Q(zeta_27) of small norm (above 19, 37, 73,
  109) and their unit multiples, d in a box of O_2: w = 3N(beta) d - A_beta d^3, test w in A_2 with a level-3 pair.
  (ii) The same with sigma a unit: z = d N(beta) shifted so that sigma = 1 + 3(z^2 - N(g)) is the unit (the S154
  twisted lifts read in these coordinates first, at v = 2).
- Idea 29-ii. The tower as a source. (i) The A_v points near the tower line: Z = k s^(v+1) + (small) with the members
  read as S^(v)(k) + (correction), looking for a deformation that brings the members down to the window. (ii) The
  sub-towers: the beta = root-of-unity rulings through the tower points (d = k s^(v) times a unit), their members as
  polynomials in k.
- Constraints: LXP (FALSE AS STATED at v = 3), LTW (PROVED, every v), LEQ, LCU_S, CPR, K109.
## 30. Session 157: window points of A_3 by the pair of primes (`session157.md`)

**The object.** Z in O_3 with N(1 - Z) = -+p, N(1 + Z) = +-(p + 2) for the window twins of level >= 3: 1 - Z in the coset
{pi in P : pi = 2 mod Q} of PQ, P above p, Q above p + 2.

**The vectors used.** Complete enumeration of the 27 cosets per pair up to T2(1 - Z) <= 300 (LLL and Fincke-Pohst),
gated at level 2 on the S152 rows (smallest T2 63 and 144 reproduced, every row in P found).

**What it found.** Window points of A_3 for 809, 811 and 1619, 1621 (T2 = 243, six entries +-1); none for 2267, 2269
and 2591, 2593 with T2 <= 300. Neither found point is a UCN lift: sigma has norm -53 * 4159 and 109 * 757.

**The shadow.** S156's blocker (no lift in the unit-sigma boxes) was the restriction to the unit fibre: A_3 maps by the
relative norm onto the homogeneous form H_2 (N_2(sigma - delta) + N_2(sigma + delta) = 2, sigma = 1 mod 3), and the
window points sit over non-unit sigma.
- Idea 30-i. The H_2 fibre of a window pair. (i) Enumerate H_2 points of 135 (sigma = 1 mod 3, sigma +- delta of norms
  -809, 811: the pairs of generators of a prime above 809 and of a prime above 811 in K_2 with sum 2 sigma) and run LEQ
  without the unit condition on each. (ii) Read sigma's prime factors (53 and 109 split in K_2) against the pair: whether
  sigma's primes are forced by p, p + 2 and the level.
- Idea 30-ii. The short form. (i) Both points are six-term +-1 vectors, Z = s_12 s_1 + s_32 s_2 and s_9(s_37 - s_7) in
  s_k = zeta_81^k - zeta_81^-k; test the level-2 window points for the same form (sums of two products s_a s_b of
  K_2's sines). (ii) If the form holds at levels 2 and 3, build the level-3 points from level-2 ones by the map
  s_k -> s_k (1 + theta)-type relative rulings (as LTW does), and read which pairs it reaches.
- Constraints: LHN (identity), UCN-3 FALSE AS STATED, LTW, LEQ, K109.
## 31. Session 158: the short form across levels (`session158.md`)

**The object.** Window points of A_v that are signed sums of a few cosines on the full index set of Q(zeta_(3^(v+1))).

**The vectors used.**
- Every four-term form (v = 1 .. 4).
- Every signed sum of at most six cosines, for every window twin of level >= v (v = 1 .. 4). This is complete for each
  pair by meet in the middle on the coset condition of S157.
- Every product (c_i - c_j)(c_k + c_l) (v = 1 .. 4).

**What it found.**
- Window points at v = 1, 2, 3; at v = 3 they reach 7 of the 14 window twins of level >= 3 (378 and 432 among them).
- None at v = 4 in any of the three families, on any of the 26 level-4 window twins.
- The five four-term points are the tower (v = 1), two triple products s_a s_b c_c with a sine of 3-power index (v = 2;
  270), and two sums of two sine products (135, 837).

**The reason for failure.** A member below F_v^2 bounds the mean of log|1 -+ Z_J| by 2 log F_v / 3^v (0.15 at v = 4).
A sparse sum has its embeddings spread over a fixed width, and a family of polynomial size in 3^v cannot hold the mean
there. The best six-term form for 1620 misses by e^28.5.

**The shadow.** A multiplicative window form: 1 - Z and 1 + Z both near units at almost every embedding, that is, unit
times a short prime generator, for P and for Q together.
- Idea 31-i. Unit steering.
  - (i) At v = 4 for 1620, take a short generator pi of a prime above 9719 (LLL on the P-lattice). Choose a cyclotomic
    unit eps by the closest vector in the log-embedding lattice so that log|2 - eps pi_J| is small at every J, and test
    N(2 - eps pi) = +-9721.
  - (ii) The same at v = 3 on the seven columns with no point yet (675, 1620, 2322, 2727, 2943, 3483, 3510), as the
    gate of the method.
- Idea 31-ii. Products with a 3-power sine.
  - (i) The triple products of v = 2 and 270 carry s_(3^(v-1)). Read the family Z = s_(3^(v-1)) * W with W a short
    product of level-v sines and cosines, and test it at v = 4 in a bounded family; s_27 W keeps the lambda-valuation
    in step with the level.
  - (ii) Relate the 3-power sine to the tower s^(v) (LTW) and to the H_(v-1) image (LHN). Test whether the triple
    products are relative rulings over an A_(v-1) or H_(v-1) point.
- Constraints: LSF6 (FALSE AS STATED at v = 4), the four-term and product forms empty at v = 4, LHN, LTW, LEQ, K109.
## 32. Session 159: unit steering (`session159.md`)

**The object.** Window points x = eps pi: pi a generator of a prime above p, eps a cyclotomic unit, x = 2 mod Q.

**The vectors used.**
- Sparse generators from the S158 coset search.
- Babai on the LLL-reduced log lattice of the n - 1 units s_a/s_1 toward the constant target log(p)/n, plus 50
  perturbed targets.
- Every move of at most two reduced steps, both signs.
- The congruence by discrete logarithms at every root.

**What it found.**
- At v = 3, window points for 135, 270, 378, 432 and 837.
- At v = 4 for 1620, three generators of norm +-9719 (P principal) and no window point; the smallest cofactor is
  k = 4.68 * 10^21.

**The reason for failure.** The per-embedding Babai error of the log-unit lattice is 1.82 at v = 3 and 3.11 at v = 4,
against window mean-log caps of 0.376 and 0.153. The window points are not near-unit at every embedding: their logs
cancel. A unit chosen by distance to a target does not steer that cancellation.

**The shadow.** The cancellation pattern of a window point's embeddings, as a function to minimise over the unit
lattice: f(eps) = Sum log|2 - eps pi_J| with Sum log|eps pi_J| = log p fixed.
- Idea 32-i. Descent on f.
  - (i) Greedy and then beam descent on f over the reduced unit steps from each generator. Test the congruent
    neighbours of each local minimum. Gate it at v = 3 on 1188 and 1755, which the distance steering missed.
  - (ii) Descend on f in the relative units of K_4/K_3 (rank 54, norm 1 to K_3). These keep N_(4/3)(x) fixed, so they
    move x within a fibre over a level-3 element. Seed them with the H_3 image of an A_3 point.
- Idea 32-ii. The near-misses with cofactor 3.
  - (i) At 675, 1188 and 2727 the steering reached N(2 - x) = +-3(p + 2). Read 2 - x = lambda * (generator of Q) and
    test the moves that cancel lambda: multiply x by the units that carry lambda^2-type factors (s_(3^v)-type sines).
  - (ii) Read the cofactors 3, 27, 163, 489, 1941 as primes of K_v that are small and split. A window point is a
    near-miss whose extra prime is removed by one sine factor: test it on the near-miss elements at v = 3.
- Constraints: LST and LST3 (FALSE AS STATED for the distance-steered family), LSF6, LHN, K109.
## 33. Session 160: descent on the cancellation sum (`session160.md`)

**The object.** Paths in the unit lattice from a generator pi of P along decreasing f = log|N(2 - eps pi)|. A window
point is a crossing of the level log(p + 2) at which x = 2 mod Q.

**The vectors used.** A beam descent (W 64, T 60, and W 256, T 150) over the LLL-reduced cyclotomic unit steps, with
both signs and the congruence tested by discrete logarithms at every state.

**What it found.**
- At v = 3 the descent reaches window points for every column it was run on: 675, 1188, 1755, 1620, 2322, 2727
  (wider beam), 2943, 3483 and 3510. With S157-S158, **EW => at v = 3 holds for all 14 window twins of level >= 3.**
- At v = 4 for 1620 there is a floor f = 23.65 > log 9721 = 9.18. The smallest congruent cofactor is
  -20899 * 14127254549, and every cofactor prime is 3 or = +-1 mod 243.

**The reason for failure at v = 4.** The unit steps are twice as long, and the three generators sit in a basin whose
floor lies above the window level, so the level is never crossed.

**The shadow.** The window level must be crossed. At v = 3 the paths run from P's generators to elements whose
complement 2 - x is a unit, and they cross every level on the way.
- Idea 33-i. The two-sided descent (the left leg and its mirror).
  - (i) Descend alternately on x = eps pi (toward small N(2 - x)) and on y = eps' rho (rho a generator of Q, toward
    small N(2 - y)). x and 2 - x are mirrors about 1. Test whether the two descents meet.
  - (ii) Start from the end of the path: elements u0 with 2 - u0 a unit, built from cyclotomic units, and walk back up
    toward norm p in P. At v = 3, read the units 2 - x at the path ends first, and test whether they have a level-free
    form.
- Idea 33-ii. Leave the basin.
  - (i) More starts at v = 4: generators from the coset search with other halves, and Babai seeds toward perturbed
    targets.
  - (ii) Shorter moves: quotients eta_b / eta_c with short log vectors (enumerated in the log lattice), and the
    relative units of K_4/K_3. Test whether the floor drops below 9.18.
- Constraints: LDS4 (FALSE AS STATED for both bounds), LST, LSF6, K109, and EW => at v = 3 (all 14, exact).
## 34. Session 161: the relative-norm image across levels (`session161.md`)

**The object.** The image (a, b) = (N_rel(1 - Z), N_rel(1 + Z)) of a window point of A_v, read against the points of
A_(v-1) of the same pair.

**The vectors used.** Exact images of the 2698 level-2 rows and the 43 level-3 points on file. Each image is given a
class d = t_Q / t_P in (Z/3^v)*/+-1, together with the Galois pair (tau, tau') and the unit pair (eps, eps') in the
cyclotomic basis.

**What it found.**
- LCD: the image's prime pair is the point's prime pair, restricted; its class is the point's class mod 3^v (PROVED;
  1377 of 1377).
- LPP is FALSE AS STATED for the points on file.
  - The level-2 points of (107, 109) and (269, 271) take all nine classes, so their images take all three, while the A_1
    points on file take one.
  - At step 3 -> 2 the class matches at 135, 270, 432 and fails at 378.
- Where the classes match, a = eps tau(a'), b = eps' tau(b'), with eps = eps' exactly when sigma is a unit.

**The reason for failure.** The relative norm keeps the class. A map to A_(v-1) needs the lower level to carry points in
the reduced class. On file it does not, and whether off-file points do is a covering question.

**The shadow.** The class set C_v(p) of a pair: which pairs of primes above (p, p + 2) carry points of A_v, and how these
sets sit over each other across v.
- Idea 34-i. The class set itself.
  - (i) Decide C_1(p) exactly for 107 and 269 from CE1/CR1 (a finite equation in (d, beta)), and compare it with the
    reduction of C_2(p), which is all nine classes.
  - (ii) Read whether the class of a window point is fixed by a residue in the machine's own coordinate: the residue
    2 mod Q against the global units mod Q, read in (O/Q)* / (units).
- Idea 34-ii. The lift over a class.
  - (i) For a lower point in class d, the three classes d + k 3^v above it. Read at 135, 270, 432 which k carries the
    level-3 point on file, and whether k is fixed by the lower point (for example by eps'/eps mod Q).
  - (ii) Write the lift equation LEQ with sigma = (eps tau(a') + eps' tau(b'))/2 and the unit pair as the unknown. Test
    the relative-discriminant and Kummer conditions at the three matched columns.
- Constraints: LCD, UCN-3 (FALSE AS STATED), LHN, EW => at v = 3 (all 14), LDS4 (FALSE AS STATED for both bounds).
# Part 7 (session 162): the shadows of sessions 148 to 161 read together

## 35. Read together (sections 21 to 34)

**The families** (counted by sections carrying at least one idea; details in `session162.md` section 2):
- [P] The prime pair and its two generators two apart: 11 of 14 (21, 22, 23, 24, 27, 29, 30, 31, 32, 33, 34).
- [F] Families inside A_v (curves, towers, parametrizations): 7.
- [U] Across levels (relative norm, lift, class): 7.
- [E] Units and the log lattice: 5.
- [T] Teeth and size in the band: 2.

**Pair in or pair out.** Every construction since S157 takes the twin pair, or its two primes, as input. The producers
either land beyond the window (towers, lines, conics: [F]) or need a lower point of the same pair (lifts: [U]).

**The link** (the manager's candidate, PROVED for every v, `session162.md` section 1). For a window point Z with
1 - Z in P = ker(theta -> r1) and 1 + Z in Q = ker(theta -> r2), the base X = r1 mod m1, X = -r2 mod m2 lies on y's
double tooth, and its Galois orbit is the class of S161 (3^v of the 9^v double-tooth residues). So the double tooth of
sections 17, 21 and 22 and the prime pair of sections 23 to 34 are one object.

**The weak point: [P].** The two halves of the record (bases and teeth, elements of O_v) meet in it.

**Never run:**
- 21a;
- 22b;
- 23-ii(ii);
- 24-i(ii), 24-ii(ii);
- 25-ii;
- 26-i, 26-ii(ii);
- 27-i(ii), 27-ii;
- 28-ii;
- 29-i, 29-ii;
- 30-i(i);
- 31-ii;
- 32-i(ii), 32-ii;
- 33-i, 33-ii;
- 34-i, 34-ii.

The filter (`session162.md` section 3) passes in statement only the items that use P1 at the step and produce a pair:
22b (band), 26-i, the lifts (LEQ, the lift over a class), the short forms. Every item that takes the pair as input is
rejected as a converging use (Sh5).

## 36. Selection: the window base orbit, with the double-tooth factorization

**Object.** For a window point Z of A_v, its orbit of double-tooth base residues mod m1 m2.

**The law it rests on:**
- K64 and K108;
- the link;
- TSB (LCD in base form: the tower step n -> 36n^3 - 3n carries the orbit to the image class's orbit);
- LDF: X/theta = Z + (1 - Z^2) mu, T^v(X) + 1 = N(1 - Z) N(1 - (1 + Z) mu), T^v(X) - 1 = -N(1 + Z) N(1 + (1 - Z) mu).
  One element mu carries both legs' cofactors; the right cofactor is the mirror (Z, mu) -> (-Z, -mu) of the left.

**What it gives.** The tower supplies the prime pair ((m1, 6n - theta), (m2, 6n + theta)) at every level and every deep
column. A window point is a generator pair of it with sum 2, a two-unit equation u pi + u' rho = 2. The converging
statement, read in this coordinate: at unboundedly many v the tower's prime pair on some window column carries such a
generator pair. Through K109 this is windowFree.

**Filter.** P1 at the step; the existence of the generator pair is P2 (the unit group). Pass in statement.

**Constraints:**
- LPP, LDS4, LSF6, LST, UCN-3, LXP, EM, DTO, CW;
- K107-K109.

## 37. Test (pre-registered in `session162.md` section 6; script `session162a.py`)

| id | result |
|---|---|
| LINK | 2008 of 2008 window points on file (51 at v = 1, 1918 at v = 2, 39 at v = 3); PROVED |
| LDF | 2008 of 2008, exact; PROVED |
| TSB | 1957 of 1957; PROVED |

**The shadow after the test.** The obstruction left is the two-unit equation in the tower's prime pair.
- Its congruence part: 2/pi mod Q must lie in the unit image in F_(p+2)*.
- Its size part: the cofactor norm, equivalently N(2 - u pi) = +-(p + 2).

- Idea 37-i. The congruence part (UQS).
  - (i) For every window member at v = 1, 2, 3, the index of the cyclotomic-unit image in F_q*. If it is 1 everywhere,
    the congruence never obstructs. Otherwise the classes split by a residue character.
  - (ii) The same for the pair jointly: the image of the units in F_p* x F_q*. Test whether it is all of it, or a
    subgroup cut out by a character of the double tooth.
- Idea 37-ii. The size part through the shared mu.
  - (i) For the bases X of a class (X + k m1 m2, k >= 0), the cofactor elements 1 - (1 + Z) mu_k with
    mu_k = mu_0 + k m1 m2 / (theta (1 - Z^2)). Test whether the cofactor's norm sequence in k has a tower form (a
    polynomial of degree 3^v in k with fixed shape across levels).
  - (ii) 22b in this coordinate: an aligned column in the band whose two cofactors carry no deep gear.
## 38. Session 163: the level-2 analog of the level-1 closed form, idea 26-i (`session163.md`)

**The object.** The points of A_2 written in the relative-norm coordinates Z = z + gbar zeta + g zeta^-1 (z in O_1,
g in Z[zeta_9], KCI), as a fibration over the image (sigma, delta) on V = {N_1(sigma)(1 + e_2(delta/sigma)) = 1} (A2E).

**The vectors used.** S163 did four things.
- It reproduced the gate exactly on 1918 of 1918 rows: 656 images, carrying 556 / 90 / 10 images with 1 / 2 / 3 z.
- It read the 412 images of (107, 109) and (269, 271) in full.
- It tried four producer forms on the 1334 reading rows, each with its blocking row:
  - T1, the relative CE1 template: 18 rows;
  - T2, the unit template: 60;
  - T3, the image from A_1 with Galois and unit twists, lifted as a function of the image: 804;
  - T4, the square shape g = lambda beta^2: 176.
- It computed the chord and tangent relations among the multi-point fibres: 232 chords.

**The reason for failure.** Over one image the points form the integral points of a genus-1 curve C_(sigma,delta)
(FG1, PROVED for every level).
- At level 1 the fibres over delta are genus 1 too. The closed form there is the rationality of the whole surface,
  the cone kappa = 0, under unique factorization.
- At level 2 the condition couples sigma and delta, the cone is gone, and no free-parameter form reaches the fibre
  points. What was left untouched is the total space: whether A_2 carries a rational multisection of this fibration.

**The shadow.** A rational multisection W of A_2 -> V: a rational family mapping to both, compatibly, meeting the
fibres that carry twin rows. At level 1, W is the (d, beta) plane of CE1.

- Idea 38-i. The model at level 1.
  - (i) On the level-1 table: for the A_1 points that share a pair (the same delta), pre-register that they are
    related on C_delta by the parabola relation (a chord or a tangent, e = +-2).
  - (ii) Write CE1 as a map (d, beta) -> (delta, P in C_delta) and identify it with a group-law map on the fibre (a
    multiplication or an isogeny).
- Idea 38-ii. The tangent family at level 2.
  - (i) The six images with N_1(sigma) = -53 carry z = +-3 (rational) and a tangent partner. Find the locus of images
    over which a rational z = c is a point: the z-rational slice of S154, where the constant z is a section over the
    slice.
  - (ii) Push that section along the chord-tangent law and test whether its multiples stay integral.
- Idea 38-iii. The sigma-slice.
  - (i) With sigma fixed, (z, g) runs over the rational quadric z^2 - N_rel(g) = kappa, and A_2 is the single quadratic
    condition Tr_1(sigma delta#) = 1 - N_1(sigma) in delta. Look for rational curves on that intersection.
  - (ii) Read the reading rows by sigma: the deltas over one sigma and the isotropic directions of the form.

**Constraints:**
- SNF, SNF', RCW, MAP, LXP, UCN-3, LPP, CPR, CW2;
- FG1: no producer that factors through the image picks fibre points by a rational map from a rational fibre;
- K107-K109.

## 39. Session 164: the level-1 producer read in the genus-1 fibres, idea 38-i (`session164.md`)

**The object.** The fibration of A_v over the image (sigma, delta), with fibres C (genus 1, FG1). It is read through
the one level where a producer crosses the fibres (level 1, CE1), and through the chords of a fibre.

**The vectors used.** S164 did the following.
- Level 1:
  - gate on 51 of 51 rows;
  - the fibre of (17, 19) over delta = +-18 completed through the closed form, N(beta) <= 100000: the 15 points on
    file, nothing new;
  - the rulings: the lines d Z_beta, fibres of w = u/z^3 (RUL, CEF);
  - CH1: 60 of 60 third points lift, 20 integral in the fibre, 0 of 12 ruling chords return the third point.
- Level 2:
  - CHL / CHL+ PROVED by Weil reciprocity;
  - 1268 of 1268 third points lift on the reading pairs: 28 integral, 16 new points of A_2;
  - the pre-registered test on the 584 rows: 504 of 504 lift, none integral.

**The reason for failure.** The chords stay in one fibre. The level-1 producer crosses fibres along the cone's lines,
which are the fibres of a degree-3 function w of norm 1 on every C_delta. At level 2 the norm-one function u^2/n^3 has
degree 6 (PN6). It is a square of a degree-3 function only on kappa = 0, the relative cone. Left untouched: whether
some family of curves in A_2 meets the fibres along the pencil of u^2/n^3.

**The shadow.** A family of curves in A_2 that meets each fibre C_(sigma,delta) in a fibre of u^2/n^3: a "degree-6
ruling" crossing the images as d crosses delta at level 1.

- Idea 39-i. The pencil of u^2/n^3 inside one fibre.
  - (i) Through every point on file, the fibre of u^2/n^3 is the z-roots of q^2 - 2n^3(1 + Re w_0) (degree 6 over
    K_1). Pre-register that it holds no second integral point of the same image beyond the Galois and mirror images;
    break it with one.
  - (ii) Compare with level 1, where the same fibre is a ruling and its mirror (three integral points on the (7, 3)
    line).
- Idea 39-ii. Families that cross images.
  - (i) On the relative cone (kappa = 0), the lines d Z of RCR1 are the rulings. Write them as trisections of A_2 over
    V on that slice and measure how far off the slice a deformation of them survives (the first-order condition in
    kappa).
  - (ii) The level-1 group structure x + <R_0>, -2x of the (17, 19) fibre: test whether R_0 (the point z = delta/3,
    m = 0 at level 1) has a level-2 analog. These are the roots z of F with m = 0, so the question is whether F has a
    root in K_1 on twin images.

**Constraints:**
- SNF, SNF', RCW, MAP, LXP, UCN-3, LPP, CPR, CW2, FG1;
- CHL: chords keep the image, so no new pair;
- PN6;
- K107-K109.

## 40. Session 165: the planes of w = u/ubar, idea 39-i, and the unit plane (`session165.md`)

**The object.** The norm-one function w = u/ubar = u^2/n^3, read across the images (its level sets) and inside one
image (its fibres). A_2 is read on its simplest level set, the unit plane.

**The vectors used.**
- PLN, PROVED at every level.
  - The level set of w through g = beta is the plane P_beta = {z + t Y_beta : z, t in K_(v-1)}.
  - The members are a = Phi(1 - z, t) and b = Phi(1 + z, -t), with Phi(X, T) = X^3 - 3B X T^2 - Q T^3.
  - kappa = z^2 - B t^2.
  - The plane maps to the images with degree 6.
  - At level 1 the plane section is the ruling with its mirror ruling.
- PRL, PROVED: a root in K_(v-1) of the 39-i polynomial is a point on the same plane over the same image, and is
  integral when the root is.
- 39-i(i), pre-registered, held: 248 test points and 518 reading points, with no second root of P in K_1.
- The classes are planes.
  - 17 classes have more than one point.
  - TPB ("two pairs only where B is a square") is FALSE AS STATED: class 14 has N_1(B) = 127 and one g for both pairs.
- The unit plane.
  - A_2 is one equation in (z, t). The cone slice x y = 0 carries the S- and T-towers, and the columns' conjugate is
    the T-tower.
  - Off the cone, the hyperbolas x y = kappa are the level sets of sigma.
  - UHY, pre-registered, held: at most one twin point per hyperbola up to the mirror, on file (9 planes) and in
    [-5, 5]^6 (26 twin points).

**The reason for failure.**
- Inside an image the plane holds one point (39-i(i)), and inside a level set of sigma it holds one point up to the
  mirror (UHY).
- The only cross-image lines known in a plane are its cone lines, which exist only when B is a square.
- Left untouched: the horizontal lines {z + Y_g} (g fixed), where class 14 holds two pairs with one g.

**The shadow.** A curve in P_beta off the cone along which A_2 holds identically (N_1(a) + N_1(b) = 2 for every
parameter value): a ruling for B not a square.

- Idea 40-i. The horizontal lines.
  - (i) Through the two points of class 14 with one g, take z(lambda) = (1, -1, -3) + lambda (1, -1, 2). Pre-register
    that N_1(a) + N_1(b) - 2 is not identically 0 in lambda. Break it with the identity.
  - (ii) On file, every pair of rows with the same g up to omega: the line through their z's, the same test.
- Idea 40-ii. The plane's cubic form.
  - (i) Phi(X, T) = N_rel(X - T Y_beta) is a norm form. A_2 on P_beta is N_1 Phi(1 - z, t) + N_1 Phi(1 + z, -t) = 2.
    Ask for the substitutions (z, t) -> (z', t') of the plane that preserve that sum: the automorphisms of the pair
    of forms. They would be the cross-image maps.
  - (ii) On the unit plane, read the 26 twin points in x, y: are x and y units times powers of the prime over 3, as on
    the two examples of the brief? Pre-register before reading.

**Constraints:**
- FG1, CHL, PN6;
- PLN: a level set is a plane;
- PRL and 39-i(i): one point per image in a plane;
- UHY: one point per sigma on the unit plane;
- LCU (S155): the cone slices are L and L_T;
- TPB;
- K107-K109.

## 41. Session 166: the goal test, window points of A_v against the lattice O_v (`session166.md`)

**The object.** The window region W_v = {x in R^(3^v) : |N(1 - x)|, |N(1 + x)| <= F_v^2} and its part on A_v, read
against the lattice O_v of covolume 3^((3^v(2v + 1) - 1)/4): how many window points a lattice of that covolume holds,
level by level.

**The vectors used.**
- DSC (PROVED, conductor-discriminant) for the covolume.
- The Mellin identity: Integral |a|^-s |b|^-t dx = m(s, t)^n, with m a sum of three beta functions.
- WCV (PROVED inequality, Rankin): Vol(W_v) <= F_v^(4s) m(s, s)^n.
- The saddle point of the inverse Laplace transform of m^n, for the density on A_v. At level 1 the density was also
  computed exactly on the cone.
- The local factors at 2 and 3 from exact norms mod 16 * 3^(v+2), with the gear factor below F_v.
- The complete level-1 count from CE1 / CR1 at two box sizes.

**What it found.**
- Level 1: 19 window points up to Galois and mirror, 10 of them twin points, the same at N(beta) <= 10^4 and 10^6. The
  gate passed (estimate / count 1.15 on the total, 8.4 on the twin mean).
- The estimate is many points at v = 1, 2, 3 (no contradiction with EW (=>)), about one window point in all at v = 4,
  and 2 * 10^-53 per window twin at v = 5.
- Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5. The sum over v >= 5 is below 10^-45. The per-embedding sizes cross at
  v* = 4.07.
- The per-twin local factors overcount (n^2 and the 3-adic class are one congruence at a twin of level >= v). This
  does not reach the bound at v = 5, which uses no local factor.

**The reason for failure** (of the converging statement as a generic expectation).
- A window point needs the mean of log |1 -+ Z_J| below 2 ln F_v / 3^v at every embedding. The configurations that
  satisfy this have per-embedding size at most 12.30.
- The lattice spacing per embedding is 3^((2v+1)/4), because the prime above 3 is wildly ramified, with a different
  exponent that grows with the level.
- What the test leaves untouched:
  - the structured points of O_v, that is the cyclotomic configurations (Z = 0, the tower point k = 1, members +-1
    and +-3), which sit in the window at every level;
  - windowFree, whose window twin counts 6, 8, 14, 26, 61 grow.

**The shadow.** Two objects.
- (a) The cyclotomic window points: the lattice points of W_v that the volume does not see. Their conjugates follow
  the arcsine measure on [-2, 2], with log-potential 0 at +-1. A twin window point at v >= 5 would be one of them
  deformed to prime members.
- (b) The alignment free of the window: the two legs align at every deep column (K108), and the band certificate
  (K107 with TT) reaches F_v^3 with located teeth. This is the owner's third direction, and it needs no point of A_v.

- Idea 41-i. The cyclotomic window points.
  - (i) At v = 1, 2, 3, list every window point of A_v with members in {+-1, +-3} from the files and the level-1 table.
    Read them as sums of roots of unity (which cosines, which signs) and as an orbit of the units. Pre-register that
    they form finitely many unit-orbit families that are the same at every level (break it with a family present at
    one level only).
  - (ii) For one family, write the first-order deformation that moves a member from 1 to a prime: the change of
    N(1 - Z) along a lattice direction, against the mean-log budget 2 ln F_v / 3^v. Measure at v = 1, 2, 3 whether the
    budget is met by any lattice direction.
- Idea 41-ii. The band, read through the teeth (22b, never run; the next statement bandOpen).
  - (i) The goal test first: the twin columns of level >= v in the band (F_v^2, F_v^3) at v = 1..5, counted. The
    estimate is about 2 C_2 F_v^3 / (3^v (ln F_v^3)^2), roughly 30 at v = 1 and 3.5 * 10^4 at v = 5.
  - (ii) DT2: no aligned band column has both members on a tooth. Pre-register it with its breaking instance (both
    members products of two leg primes) and test at v = 1..5. If it holds, read why two teeth of different pairs (a, b)
    cannot meet one column: their origins abN and offsets e(a + b), b - a against y's double tooth.
- Constraints:
  - WCV: no step may need a twin window point of A_v at v >= 5 found by size;
  - DSC;
  - FG1, CHL, PN6, PLN, PRL, UHY, TPB;
  - LTW, C20 (the towers leave the window);
  - LSF6, LST, LDS4;
  - C16, C17, C23-C25;
  - K107-K109.

## 42. Session 167: the band step in the kernel, K110 (`session167.md`)

**The object.** The band (F_v^2, F_v^3) of level v read through the teeth: an aligned column y = 3^v w (both members
all-deep at v), and the positions w where a deep gear can make an aligned member composite.

**The vectors used.**
- K110 (PROVED, `LineSK110Tooth`):
  - the all-deep two-factor form (`deep_two`);
  - TT in both directions (`toothP_comp`, `toothP_of_deep`, `toothM_comp`, `toothM_of_deep`);
  - the band certificate and its converse (`band_cert`, `band_conv`);
  - the strips of the teeth (`tooth_strip`, `zone_twin`);
  - `bandOpen`, `band_open_iff`, `band_twin_unb`.
- The manager's band table at v = 1..5 and the four DT2 columns, regated at v = 1.
- DSO on the double strikes (written).
- The goal test of ZAL (aligned columns in the zone segments, against Hardy-Littlewood).

**What it found.**
- bandOpen stands on kernel laws only. bandOpen v is exactly a twin column of level >= v with both members in the band
  (`band_open_iff`). At unboundedly many v it gives twinUnb (`band_twin_unb`).
- TZF: every tooth lies within o + 1 of its origin o N. Between two strips no deep gear can strike, so an aligned
  column there is a twin column by construction (`zone_twin`).
- DT2 is FALSE AS STATED at v = 1, 2, 3. DSO: the two origins of a double strike are equal or adjacent. Equal origins
  are integer right triangles (hypotenuse the offset, area the origin), two positions per triangle at every level,
  oN + h and its mirror oN - h (mirror added in S168 on the manager's check).
- ZAL's goal test passes. The zone segments o <= N/8 hold 5, 21, 148, 860, 5135 aligned columns at v = 1..5, all of
  them twin columns, within a factor 1.2 of the estimate.

**The reason it stops** (no failure: the band step is complete).
- After K110 the certificate side of bandOpen is closed. What is left is the producer: an aligned column of level v in
  the band, off the teeth, or anywhere in a zone segment.
- What the session leaves untouched: why alignments land between the strips at every level. Alignment is depth: no
  non-deep gear of any size divides either member. That is a residue condition at every modulus, and the record
  supplies no law for where it holds.

**The shadow.** The aligned set in the coordinates (o, f) of the band, read against the strips.
- (a) The gaps of the aligned set inside a zone segment: what makes a run of columns between two strips carry no
  alignment.
- (b) The producer behind it: a tower point on y's double tooth (K108), with y = 3^v w and w in a zone segment.

- Idea 42-i. ZAL (selected; pre-registered in `session167.md` section 6a).
  - (i) The test: at v = 3, 4, 5, every zone segment o <= N/8 holds an aligned column. Predicted: 0 empty segments.
  - (ii) If a segment is empty, read its columns' non-deep strikers as residues against the origin o N. Check whether
    a fixed small set of non-deep gears covers it; that would be a local block, and its pattern repeats with the
    origin.
- Idea 42-ii. The double-tooth base of a zone column.
  - (i) For each aligned zone column at v = 1, 2, 3, take the least base n of K108 (n with
    (36y^2 - 1) | T^v(6n) - 6y). Read it against the segment's origin o and offset f: is n a function of (o, f) with
    a fixed form across levels?
  - (ii) The same for the mirror column -y and for the reflected column 2oN - w about the origin.
- Constraints:
  - K110 (all), K107-K109, C16, C17, C23-C25;
  - `band_open_iff`: a producer of bandOpen produces twins with 6 * 3^v | p + 1 in the band;
  - DSO: double strikes exist at every level (the triangle positions); no step may assume one member of an aligned band
    column is prime;
  - WCV (no twin window point of A_v at v >= 5 found by size);
  - the section 12 filter (P1 in statement for ZAL).

## 43. Session 168: the producer tested against the band (`session168.md`)

**The object.** Every construction on the record that yields a column with both members all-deep by construction, read
by its size against the floor of the level where the depth is supplied: rho = ln(6y)/ln F_d.

**The vectors used.**
- K111 (PROVED, `LineSK111TowerBand`): `band_tower`, `band_twist`, the band analog of `window_tower` for both towers.
- The closed forms of the towers (Chebyshev conjugacy, written).
- The own-level law (written): the column T^d(X)/6 has own level v_3(X) + d - 1.
- The three named rulings of A_1 (T, S, the 7-line) read at the own level L = 1..5, factored completely.
- WCV with F_v^3 in place of F_v^2.

**What it found.**
- Outcome B: no construction on the record has depth at a growing level with bounded rho.
  - The towers have rho_d -> infinity and no band column from level 3 on.
  - The A_1 constructions have depth at level 1 only.
  - LMAP gives no point beyond the integer tower.
  - Lifts, chords, planes, short forms and the glue take the pair.
- The own-level reading of the A_1 rulings fits the size at every level: T(3^L u), u in {1, 2, 4, 5}, sits below
  F_L^3 at every L. But the depth at L is reached at the rate of chance (7, 2, 2, 0 at L = 2..5), and each ruling gives
  a bounded number of candidates per level.
- WCV covers F^3 as written: e^-93.4 at v = 5.

**The reason it stops.** The record's depth is a norm of degree 3^d. A linear element with rational coefficient has
norm a 3^d-th power, so its size passes any fixed power of F_d. Where the size fits (the A_1 cone read at its own
level), the depth sits at level 1.

**The shadow.** The depth lift from level 1 to the own level: what makes both members of an A_1 column of 3-adic
valuation L prime, or two-prime teeth -+1 mod N_L (corrected in S169: a prime member of such a column is deep at L by
`prime_deep`, so the splitting in K_L is automatic for it).
- (a) A point of A_L with the same members (OLE).
- (b) Struck in S169: one tower base of level L carrying both members exists for every all-deep column (K94
  `aligned_iff_deep`, K108 `tooth_glue_iff`, `iter_modEq`).
- (c) A relative-norm chain from A_L down to the column's A_1 point (LHN, UCN).

- Idea 43-i. OLE (selected; pre-registered in `session168.md` section 8.5).
  - (i) The coset enumeration of S157 on the six open own-level columns (2970, 128520 at L = 2; 1259388, 3776868 at
    L = 3; 12991752, 1592622 at L = 4). Predicted: points at L = 2; none for at least one column at L = 3, 4 within
    B_L. Not run; as written it cannot return FALSE AS STATED (S169 record point 5). A test that can fail: the
    complete solution of the two-unit equation (`session169.md` 7.4, 7.5).
  - (ii) Struck in S169 (decided by the kernel): one base n with T^L(6n) - 1 = (6y - 1)(1 + (6y + 1) j) and
    T^L(6n) + 1 = (6y + 1)(1 + (6y - 1) j) exists for every all-deep column.
- Idea 43-ii. The A_1 cone near its axes.
  - (i) The d = 1 points of A_1 with |A - 3N(beta)| < F_L^3 lie at lattice points beta near fixed rays.
  - (ii) Run (manager's check of S168 and S169 section 2.3): own-level band columns 17, 27, 31, 39, 36 at L = 1..5,
    all-deep at the own level 8, 5, 5, 1 at L = 2..5; the counts do not follow sqrt3^L (growth 1.59, 1.15, 1.26,
    0.92 per level).
- Constraints:
  - C36 (new: the towers leave the band from level 3, K111), C35, C20;
  - WCV at F^2 and F^3;
  - LSF6, LST, LDS4;
  - 22a(i) FALSE AS STATED at b = 6;
  - DSO;
  - the section 12 filter (OLE passes in statement: the generator pair is P2).

## 44. Session 169: the coupling of the two members, read across the devices (`session169.md`)

**The object.** The coupling of the two members of a column: what on the record ties the primality (depth) of 6y - 1
to that of 6y + 1, device by device (C20: depth is supplied at every prime, the coupling is not).

**The vectors used.**
- The gate of the manager's points 4, 6, 7 (`session169a.py`): the double tooth at one base for every all-deep column
  (K94, K108, `iter_modEq`; 7 instances); own-level depth as primality or a two-prime tooth (K110); the A_1 cone
  counted in the S150 coordinates at four boxes.
- The table of eight devices: one element and two norms; one base and both legs; the slot; edges and duality; the
  mirror; across levels; the link and LDF; the product.
- Three new ideas with their goal tests (`session169b.py`): FBD, PRD with DGB, MIR.
- The unit index at the members (`session169b.py` part 2, `session169c.py`).

**What it found.**
- DTA (PROVED from kernel names): every all-deep column of level L has a base n with both factorizations, one j.
- OLD (PROVED from K110): for v_3(y) = L, all-deep at L below F_L^3 iff each member is prime or a two-prime tooth.
- The cone count does not follow sqrt C or sqrt3^L: 13, 43, 113, 292, 720 below 10^3..10^7; 17, 27, 31, 39, 36
  at the own level, L = 1..5; all-deep at the own level 8, 5, 5, 1 at L = 2..5 [MEASURED].
- FBD: at one fixed base the expected number of double-tooth levels converges (about 0.59/k^2 per level, 0.079 per
  base beyond k = 5; COMPUTED 15, 3, 1, 0, 0 hits over n <= 200 against 12.47, 3.50, 0.71, 0.05, 0.03). One
  divisibility with the other member's primality diverges like log K (about 3.2/k per level). (S170 record: the
  one-divisibility table counts events 270, 183, 112, 58, 46 at k = 1..5, with 28, 8, 2, 0, 0 columns carrying two;
  the reading is unchanged.)
- DGB (WRITTEN, Bauer): a polynomial whose value prime divisors are all deep at v has every irreducible factor of
  degree divisible by 3^v. The towers are the least case.
- MIR (PROVED from `deep_natAbs`): the right-deep set is the reflection w -> -w of the left-deep set; the aligned set
  is L_v cap (-L_v); each non-deep gear strikes it at the two classes +-N^(-1). Its band count is bandOpen.
- The cyclotomic units map onto F_m* at all eleven prime members of the six open OLE columns (S170 record: eleven,
  not ten; the composite 1259387 = 971 * 1297 carries no index); at L = 1, 65 of 76
  members; at L = 2, 375 of 376 (COMPUTED).

**The reason it stops.** No idea passes. A coupling that is produced (polynomial, norm, base) has degree 3^v (DGB)
and leaves the band, or is automatic given depth (DTA), or is composite (products). A coupling whose count diverges
(slot, edges, mirror) is the primality of the second member: the open statement in another coordinate. What the
session leaves untouched: the two-unit equation u pi + u' rho = 2 of a point of A_v, the one coupling on the record
with no residue in it; its congruence part is empty at the members tested and its size part is open.

**The shadow.** The primality of both members, read at one of three objects.
- (a) A point of A_L with the same members: a solution of the two-unit equation (OLE, OLE2).
- (c) A relative-norm chain from A_L down to the column's A_1 point (LHN, UCN).
- (d) The cyclotomic window points (41-i): lattice points WCV does not see, deformed to prime members.

- Idea 44-i. FBD (recorded with its count, not selected).
  - (i) A fixed base: the levels at which it carries a double tooth. Converges (about 0.59/k^2).
  - (ii) A base bounded by the level: diverges, with the twin column as input (Sh5).
- Idea 44-ii. PRD (not selected; DGB kept as C37).
  - (i) Polynomial producers of the one number M^2 - 1: degree >= 3^v (DGB).
  - (ii) Products of deep numbers: teeth and Pell, composite members, 0 twins beyond the input.
- Idea 44-iii. MIR (not selected: bandOpen in the mirror coordinate, produced by the sieve).
  - (i) The aligned set as pairs {w, -w} of L_v, two struck classes per non-deep gear.
  - (ii) The mirror walk of the legs: T^k(-6n) = -T^k(6n); a left walk and a right walk meet at one base (K108),
    automatic given depth.
- Next statement: OLE2, OLE at 2970 and 128520 by the complete solution of u pi + u' rho = 2 in Q(zeta_27)^+ (Baker-Gyory
  bound, LLL reduction, complete enumeration); pre-registered in `session169.md` 7.5, not run.
- Constraints:
  - C37 (new, DGB): no polynomial family of degree below 3^v produces depth at v;
  - C38 (new, DTA): the base carrying both members of an all-deep column exists; it adds nothing beyond depth;
  - C36, C35, C20; WCV at F^2 and F^3; LSF6, LST, LDS4; 22a(i) FALSE AS STATED at b = 6; DSO;
  - the section 12 filter (OLE2 passes in statement: the unit group is P2).

**Never run, updated** (the list of section 35):
- Struck since section 35: 22b (S167), 26-i (S163), 36 (S162), 38-i (S164), 39-i (S165), 40-i (manager), 41-ii (S167),
  42-i (manager), 43-ii(ii) (manager and S169), 43-i(ii) (decided by the kernel).
- Run in part: 34-i(ii) = 37-i(i) (unit index at levels 1, 2 and at the six OLE columns, S169).
- Still never run: 21a; 23-ii(ii); 24-i(ii), 24-ii(ii); 25-ii; 26-ii(ii); 27-i(ii), 27-ii; 28-ii; 29-i, 29-ii; 30-i(i);
  31-ii; 32-i(ii), 32-ii; 33-i, 33-ii; 34-i(i), 34-ii; 37-i(ii), 37-ii; 38-ii, 38-iii; 39-ii; 40-ii; 41-i; 42-ii;
  43-i(i). The ones that bear on the coupling: 33-i, 33-ii (the mirror), 37-i(ii), 37-ii (the two-unit equation), 41-i
  (cyclotomic points), 42-ii (the base's form); the table in `session169.md` section 4 gives each.
- S170 record: 41-i and 42-ii were run by the manager (COMPUTED) and are struck from this list (`session169.md`
  section 11). 42-ii: the least K108 base sits where a random residue would (Kolmogorov distance 0.067, 0.021, 0.011 at
  v = 2, 3, 4 against 5% lines 0.099, 0.042, 0.018); no form. 41-i: 875 shapes, no point of A_v at v = 3..5; slowest
  growth 0.340 per conjugate against the band's 0.229 (v = 4) and 0.090 (v = 5).

## 45. Session 170: what tells a prime member from a two-prime tooth member (`session170.md`)

**The object.** The separation of the two kinds of all-deep member below F_L^3 at the own level: a prime against a
two-prime tooth (aN + e1)(bN + e2). The test set: the 19 core columns (16 twin, 3 tooth) and the own-level all-deep
columns below F^3 at L = 2 (147: 128 twin, 19 tooth) and L = 3 (744: 708, 36).

**The vectors used.**
- The gate: the hold-out recounted by a sieve, the manager's counts and tooth list reproduced; the square condition
  (BLS Theorem 5) at every member, 0 exceptions (`session170a.py` parts 1 to 3).
- The table: 20 objects from the record, each with a rule written before computing (`session170a.py` part 4).
- Blindness by class: class S (depth and gears that do not strike), class O (counts multiplicative over distinct
  primes), digit parity, fixed witnesses.
- K112 in the kernel: the gear mirror offset (`gear_strike`) and the gear of every band tooth (`band_gear_P`,
  `band_gear_M`).
- The goal tests at L = 1..5: the tooth gears G_L, their strike mass, the tooth share, the tooth set (`session170b.py`).

**What it found.**
- GMS (PROVED, K112): a gear a N + e strikes N w + s iff w = s e a mod (a N + e). Its strikes are the walks from the
  window column a and its mirror -a. A band tooth carries such a gear with a <= A_L ~ sqrt(N_L).
- CLS (PROVED): an object built from depth and from gears below F_L or not deep at L is constant on the test set.
  Depth, alignment, the mirror, the DTA base's existence, the towers' depth, the sieve of the non-deep gears: blind.
- ROW (PROVED): root counts, edge counts and DTA class counts are 3^(k omega(m)). They miss exactly the square teeth
  (1 at L = 2, 4 at L = 3).
- BDN (PROVED): B in base N_L is +1 at a tooth iff both factors are = +1 mod N_L (13 of 19 and 21 of 36 teeth missed).
- FWD (WRITTEN): fixed witnesses pass at 4 of 58 tooth columns, because depth puts N_L in the gcd of each factor's
  group order and 6y.
- UIB (COMPUTED): the unit index is 1 at all 57 hold-out tooth members for every Galois twist; blind.
- TSC (PROVED): the strike mass of G_L is at most 4(1 + ln A_L)/(N_L - 1), summable over L: 0.315, 0.107, 0.033,
  0.0115, 0.0039. TSH (MEASURED): the tooth share is about 1.3 * 3^-L (10/31, 19/143, 36/732, 64/3969, 143/26195).
- SIGHTED, 0 exceptions: the square condition (= the strikes of G_L) and CK through the factored 6y.

**The reason it stops.** None passes its goal test. The sighted objects read the strikes of G_L from the member
given (as digits, a group, roots or divisors) and produce no column. The producers on the record supply depth (class
S), which a tooth has too: the towers' band columns at L = 2, 5778 and 17442, are tooth columns. What the session
leaves untouched: a producer whose outputs avoid the strikes of G_L by construction. The one avoidance on the record is
by position: no tooth lies in a zone (`tooth_strip`), and there depth is primality (`zone_twin`).

**The shadow.** A producer of depth below F_L^3 at growing L that lands in a zone. The tooth side needs no sighting
there; it converges (TSC) and is confined to the strips.
- (a) The zones read with the record's producers (A_1 cone, rulings, glue): which zone segments they reach.
- (b) A producer that avoids the walks of G_L by construction: a CRT condition on the finite list G_L (4, 7, 11, 14,
  21 gears).
- (c) The base's legs read in the zones: one divisibility and the partner's depth suffice there.

- Idea 45-i. ZLO, ZAL at the own level by segment (selected as the next statement).
  - (i) For each segment 1 <= o <= N/8 at L = 3, 4, 5: the own-level aligned columns, their count and least column.
  - (ii) The segments read against the strike classes +-N^(-1) of the non-deep gears (MIR): which gears empty a
    segment, if one is empty.
- Idea 45-ii. The walks of G_L as the coordinate of the band's composites.
  - (i) The tooth set as the union of 4 |G_L| arithmetic walks from +-a; its complement in each zone is the full zone.
  - (ii) The mirror pairs: the walk from a and the walk from -a meet the left and right members of one column; a
    double tooth (88182, 105840) is a meeting of a left walk and a right walk.
- Idea 45-iii. Sighting without factoring (not selected: each candidate decides only).
  - (i) A witness set chosen against depth: witnesses whose order is prime to 3 at each deep factor.
  - (ii) The square condition read in the zones: in a zone it has no solution for any (o, f) (`tooth_strip`).
- Next statement: ZLO(L) for L = 3, 4, 5, pre-registered in `session170.md` 7.3. Breaking instance: an empty segment
  at L = 4 or 5. (S171 record: run by the manager, COMPUTED, holds: 20, 60, 182 segments, 0 empty, least counts 2, 2,
  7; the twin side is `zone_twin`. ZLO at unboundedly many L: OPEN. The manager checked K112, the audit and the
  goal-test numbers independently; `session170.md` section 11 has the list and the endpoint convention.)
- Constraints:
  - C39 (new, GMS): on the aligned set of the band, a tooth is a strike of a gear of G_L at its mirror offset; no
    separation without reading these strikes;
  - C40 (new, CLS): objects built from depth and the gears that do not strike are constant on the test set;
  - C41 (new, TSC): the tooth side's strike mass converges; the teeth are not a growing share;
  - C36, C37, C38, C20; WCV at F^2 and F^3; DSO; ZAL; the section 12 filter.

**Never run, updated:**
- Struck: 41-i, 42-ii (manager, S169 record).
- Decided in S170: 45-iii(ii), by `tooth_strip`. 45-i(ii) is the child of ZLO if it breaks.
- Still never run: 21a; 23-ii(ii); 24-i(ii), 24-ii(ii); 25-ii; 26-ii(ii); 27-i(ii), 27-ii; 28-ii; 29-i, 29-ii; 30-i(i);
  31-ii; 32-i(ii), 32-ii; 33-i, 33-ii; 34-i(i), 34-ii; 37-i(ii), 37-ii; 38-ii, 38-iii; 39-ii; 40-ii; 43-i(i); 44-i(ii);
  44-iii(ii); 45-i, 45-ii, 45-iii(i).

## 46. Session 171: the side bound of one leg member, and statement (b) (`session171.md`)

**The object.** The side bound B(L): the least column the tree of the proper divisors of one leg member L misses, and
through it (b), B_k(n) > t_k at unboundedly many k at one base.

**The vectors used.**
- The gate in own code (a walk on numbers): B_2(23) = 389, B_2(69) = 1536, B_1(23) = 2, B_1(34) = 10, and the four
  level-3 rows, all exact.
- PW and WU: the side tree as the closure of L's proper divisors under divisors and the partner map psi(d) = d +- 2;
  one web per maximal divisor L/q.
- SL1 (the top web carries B), SL2 (the prime webs carry B), SL3 (coverage size) at the 14 sides of the seven trees,
  the four level-3 sides and the 4991 composite sides at level 1.
- WB, the web bound against the size of its number (53 webs).
- Level-4 bounded walks at n = 1, 2, 7 (subset walks, lower bounds).
- K113 (`LineSK113DeepLine`): deepFree n iff (a) and the reach half (b'); (a) gives twinUnb; bandOpen unbounded gives (a).

**What it found.**
- PW (PROVED): the side tree is the mirror walk of numbers: step from d to its mirror psi(d) across 6 col(d), then
  split. Twin pairs are its fixed ends. WU (PROVED): one web per maximal divisor.
- SL2 FALSE AS STATED at every side with Omega >= 3 (12 of 12; 2531 of 2676 at level 1). The leg's primes step to
  numbers of their own size; the maximal divisors L/q step to fresh numbers of the size of L/q, which carry the run.
- SL1 FALSE AS STATED at 5 of 14 sides, 2 of 4 at level 3 and 1978 of 4991 at level 1, more often as omega grows. The
  carrier is read from the split of the fresh partner L/q +- 2.
- SL3 (MEASURED): B ln B / |R| in 0.355 to 0.483 at 17 trees and sides. WB (MEASURED): log B(W(d)) / log d is about
  0.14 (31 webs, d of 16 to 29 digits).
- (b) at level 3: B_3 > t_3 at n = 1, 2, 7. At level 4: B_4(1) >= 89319 > t_4 = 1620 (bounded walk); B_4(2) >= 80007,
  B_4(7) >= 89453.
- K113 (PROVED in the kernel; audit 1464 lines, 0 sorryAx): `deep_iff`, `line_twin`, `deep_transfer`, `band_line`,
  `band_deep`, `cover_half`.

**The reason it stops.** The split of L gives no law for B(L): the bound is set by the splits of the fresh partners
L/q +- 2 and of every partner below them. Reading those splits from the split of L is reading the split of d +- 2 from
the split of d: the coupling of the two members of one column, at every node of the web. And (b) carries no twin
content: deepFree n iff (a) and (b'), and (a) alone gives twinUnb (K113). What the session leaves untouched: (a), twin
columns in the class 0 mod 3^j, the open statement restated.

**The shadow.** The open part is (a). The tree carries depth and reach; it does not supply the twin pair.
- (a) The band: bandOpen at unboundedly many v gives (a) (`band_line`), so the zones of S170 are (a)'s coordinate.
- (b) The fixed ends of the mirror walk: a twin column of level >= k is a column of level >= k where the walk stops
  at both members. A deep prime p of a leg sits in a column of level >= k, and it is a fixed end iff p +- 2 is prime.
- (c) The thin webs: a web is thin exactly when its fresh partners are prime. The low tail of WB is a detector of
  prime partners, the inverse use of the tree.

- Idea 46-i. ZLO(6) (selected as the next statement).
  - (i) The 546 zone segments at L = 6, each with its own-level aligned columns (pre-registered, `session171.md` 8.2).
  - (ii) The segments read against the strike classes +-N^-1 of the non-deep gears, if one is empty.
- Idea 46-ii. The fixed ends of the leg's first layer.
  - (i) For each level k <= 4 and base n <= 10, the prime factors p of both leg members with p +- 2 prime: the first-
    layer deep ends, against the expectation c/k.
  - (ii) The same read as a mirror alignment: p | T^k(6n) - 1 and p + 2 prime is a left-leg factor whose mirror is a
    prime of the line, the owner's alignment at one prime.
- Idea 46-iii. WB as a law (not selected: it is a rate, and (b) has no twin content).
  - (i) The web exponent at fixed size classes of d, against a model of random splits.
  - (ii) The thin webs: whether every web with log B / log d < 0.1 has a prime fresh partner at its top.
- Next statement: ZLO(6), pre-registered in `session171.md` 8.2, not run. Breaking instance: an empty segment.
  (S172 record: ZLO(6) not run, OPEN; it is an instance at one level and decides no general step. The manager checked
  K113, the audit, the two carrier sides, the endpoint factorizations and the ZLO(6) sizes independently, and ran the
  goal test of the residue part of (b): the layers <= 4 reach 28, 58, 21, 10, 27 at the five trees, below t_k at all
  five, so the residue route to (b) fails (COMPUTED). "Prime webs" above is the union of W(q) over the primes of L.
  `session171.md` section 12.)
- Constraints:
  - C42 (new, K113): deepFree n iff (a) and (b'); (a) gives twinUnb. No law may count a tree's reach as twin content.
  - C43 (new, PW, SL1, SL2): the side tree is the mirror walk of numbers, and its bound is set by the splits of the fresh
    partners L/q +- 2, not by the split of L. No law may read B(L) from the split of L alone.
  - C36 to C41; WCV at F^2 and F^3; DSO; ZAL; the section 12 filter.

**Never run, updated:**
- Struck: 45-i(i) (ZLO at L = 3, 4, 5, run by the manager; S171 record).
- Still never run: 21a; 23-ii(ii); 24-i(ii), 24-ii(ii); 25-ii; 26-ii(ii); 27-i(ii), 27-ii; 28-ii; 29-i, 29-ii; 30-i(i);
  31-ii; 32-i(ii), 32-ii; 33-i, 33-ii; 34-i(i), 34-ii; 37-i(ii), 37-ii; 38-ii, 38-iii; 39-ii; 40-ii; 43-i(i); 44-i(ii);
  44-iii(ii); 45-i(ii), 45-ii, 45-iii(i); 46-i, 46-ii, 46-iii.

## 47. Session 172: the unstick protocol on deepLine, across lines R, Y and S (`session172.md`)

The box is deepLine (K113): for every j a twin column y with 3^j | y. Each line's stop is read on it. The common
coordinate is the ray y = 3^j w: a gear p >= 5 strikes it at the mirror pair w = +-(6 * 3^j)^-1 mod p, the line's
two-tooth machine with separation 3^-(j+1) in place of 3^-1 (C44, written).

### 47.R Line R (`work/R1/skeleton.md` sections 4, 5; `session47.md`)

**The object.** W: the rows 5..rung, each striking two classes, do not cover a segment of columns. On deepLine: the
segment is the ray window {w : 6 * 3^j w -+ 1 in (q, q^2]} at a gear range q.

**The vectors used.** The CRT brick (a squared vector is the phase vector of some origin, so a residue statement is a
whole-family statement); the quotient profile and the separation depth SE; FW (the longest struck run J(q) against the
window W(q), measured to q = 67) with JL, LC, the merge law and E4 (line F's one lemma outside its kernel).

**The reason it stops, read on deepLine.** At a named origin (the stretch after g^2) the family statement is lost and
a proof must separate the real vector by size, which no residue does. deepLine names no origin: 3^j is a unit mod every
gear, so the ray of level j is the line's machine with the separations rescaled, and its window is position-free. The
brick's stop does not apply (the owner's S47 correction, carried to the ray). What stops is the run bound itself:
J_j(q) < W_j(q) is not proved at any growing range.

**The shadow.** The longest struck run of the two-tooth machine with separation vector (3^-(j+1) mod p)_p, at a gear
range q free of the level.

- Idea 47-R-i. RFW, the ray form of FW, with q free (selected as the next statement).
  - (i) J_1(q), J_2(q) over full periods at q = 5..29 against J(q) and W_j(q) (T172, `session172.md` 5.4); counts if
    |J_j - J| <= 0.25 J and J_1(29) < 45.
  - (ii) The run as a function of the separation vector: J_j(q) depends on j mod lcm of the orders of 9 mod p; tabulate
    J_j(q) over one period of j at q <= 19 and read whether the line's separation (j = 0) is extremal; counts if one
    separation class is always the longest.
  - (iii) JL and the merge law (line F's `TwoTeeth.kill_spacing`, `MergeLaw.interior_gap_mod`) restated with the
    separation 3^-(j+1); counts if the kill spacing law holds with 2u' replaced by the ray's offsets.
- Idea 47-R-ii. One range per level (liminf, not every q).
  - (i) deepLine needs J_j(q) < W_j(q) at one q per j: the statement liminf over q of J_j(q) / q^2 < 1/(6 * 3^j). Read
    the cards' J(q) / q^2 (0.040 to 0.082 at q = 5..29, 0.048 and 0.047 at q = 61, 67) for its trend at j = 0; counts if it falls below 1/18 at a q on
    the cards.
  - (ii) The attainment identity F(M + q') = max(F_2(M), ...) read on the ray: a bound of J_j(q') by J_j(q) at the next
    gear; counts if the increment law of the line holds on the ray at the six steps 11 -> 13 .. 29 -> 31.

### 47.Y Line Y (`work/Y/session45.md`, "Where line Y stands")

**The object.** The two-sided requirement: (S) both members free of the rows up to the cube root, and (P) lambda = -1
at both. On deepLine: the members 6 * 3^j w -+ 1.

**The vectors used.** VF and the digit polynomial (the parity B, right at primes, wrong where h is odd); P3 (a member
free of the rows to its cube root is prime iff lambda = -1); CK, the certificate through the index 6k (N - 1 and N + 1
tests); the Capelli tower (T1 polynomial level, T2 h = 0 at every level, FALSE at 2^32 + 1 and 6^8 + 1).

**The reason it stops, read on deepLine.** Over the integers (P) has no formula, and CK decides a given column and
produces none. On deepLine the index 6y = 6 * 3^j w carries 2 * 3^(j+1) factored for free: CK's factored part is the
level, and below F_j^2 it alone certifies (K85, the window certificate). Above F_j^2 CK needs the factors of w. And (P)
is needed only for members above the square of the sieve range: with the range q free and members below q^2, (S) alone
decides (Omega = 1). So on deepLine line Y's stop is avoidable by the choice of q, and what is left is (S) on the ray:
the covering.

**The shadow.** (S) on the ray window at range q: the same object as 47.R's shadow.

- Idea 47-Y-i. (S) only: the sieve to q on members below q^2.
  - (i) RFW (as 47-R-i); counts as there.
  - (ii) The certificate range grown by the smooth part of w: with F = 6 * 3^j * s, s the q-smooth part of w, every prime
    factor of a member is +-1 mod F (CK with partial factorization), so members below F^2 are certified; count the
    columns of level j whose smooth part makes F^2 exceed the member, at j <= 6; counts if they are a positive share.
- Idea 47-Y-ii. The tower's depth as the class 0 mod 3^j (not selected).
  - (i) The tower columns T^k(6n)/6 have own level v_3 + k - 1 (S168 OWN): they supply the class at every level, and
    (T2) asks both members prime; read as a fixed-w ray across j its expected count converges (`session172.md` 7).
  - (ii) Polynomial families of degree 3^j (DGB, C37) supply depth at j with size t^(3^j); read their members against
    the ray window; counts if one family's members stay below q^2 at q ~ 3^j ln^2 q (it cannot at degree >= 3, C36).

### 47.S Line S (S85 2.5, 2.6; S86 4.3; S169; S170; S171)

**The object.** The twin pair on the ray, read through the line's devices: the sign margin (S85, S86), the coupling of
the two members (S169), prime against tooth (S170), the splits of d and d +- 2 (S171).

**The vectors used.** The identity 2T = |U| + sum sigma - 2 S2 on members in (c, c^3) and the sign statement mean_U
sigma > 2 S2/|U| - 1 (S85); the carry, the comb law and the four steps of the log-Chowla argument, with the Elliott
hypothesis not read (S86); the eight coupling devices, FBD, DGB, MIR (S169); twenty separating objects, GMS, CLS, TSC
(S170); PW, WU, SL1-SL3, WB, K113 (S171).

**The reason it stops, read on deepLine.**
- S85/S86: the margin is 2T/|U|, so its positivity is the target. On members in (q, q^2) under the sieve to q,
  S1 = S2 = 0 and T = |U|: the sign identity reduces to the covering, and the sign sum carries nothing there.
- S169: every coupling whose count diverges is the primality of the second member. On the ray the coupling count is the
  ray's twin count, which diverges at every j (`session172.md` 3.2); at a fixed w across j it converges.
- S170: the sighted objects read the strikes of G_L and produce none. The teeth are the two-prime members of the band
  (F^2, F^3) at the fixed range F_L; at a free range q with members below q^2 there are none.
- S171: no law reads B from the split; (b) has no twin content (C42). deepLine has no tree; the coupling of d and
  d + 2 (C43) is, at one gear, the ray's mirror pair: a gear strikes at most one member of a column.

**The shadow.** The covering of the ray window, at a range q free of the level, by mirror pairs of teeth through the
origin.

- Idea 47-S-i. The mirror pairs through the origin (the owner's mirror walks, read on the ray).
  - (i) Each gear's left walk w = c_p + p i and right walk w = -c_p + p i (c_p = (6 * 3^j)^-1 mod p) are reflections
    through w = 0, so the struck set of the ray is symmetric about the origin column y = 0. The first open ray column is
    t_j / 3^j (1, 2, 5, 20, 29, 32, 14, 12, 4, 105 at j = 1..10), and t_j / 3^j - 1 is the struck run from the origin;
    tabulate, at j <= 6, which gear is the sole striker of each column of that run; counts if the run's strikers are the
    gears with the smallest offsets c_p.
  - (ii) The offset c_p as the least w with p | 6 * 3^j w -+ 1 (Bezout: c_p * 6 * 3^j = 1 + k p): the gears with small
    offset are the factors of the first ray members; read the run from the origin as a least-excluded value over the
    walks; counts if a closed form for the first open w follows from the offsets of the gears below sqrt(6 t_j).
- Idea 47-S-ii. The sign margin on the ray at the cube-root range (not selected: the margin is T).
  - (i) S85's table at q = 1009 restricted to the ray of j = 1, 2: |U_j|, T_j, S1_j, S2_j, mean sigma; counts if the
    shares are 3^-j of the line's (no ray effect).
  - (ii) The Elliott and log-Chowla statements for a progression of modulus 3^j at the column level: a reading of the
    published hypotheses only; counts if they apply to members in a progression mod 6 * 3^j (they say nothing on T).
- Idea 47-S-iii. The band route, ZLO at unboundedly many L (kept OPEN, not selected).
  - (i) ZLO(6) (pre-registered, `session171.md` 8.2): an instance.
  - (ii) The segments read against the strike classes +-N^-1 of the non-deep gears, if one is empty.

### 47.W Read as a whole

- The idea most lines point at: the covering of the ray window by the gears 5..q with q free of the level (47-R-i,
  47-Y-i, 47-S-i's coordinate). Line R supplies its form (FW is residue-only and position-free), line Y says it needs
  no parity (members below q^2), line S says the sign, tooth and tree objects drop out there. Selected: RFW.
- The second: the mirror pairs through the origin (47-S-i), the same machine read from w = 0.
- What deepLine adds over the boxes before it: windowFree fixes q = F_j and the band fixes F_j with members to F_j^3;
  deepLine leaves q free. The goal test of RFW at q = F_j fails (worst-case run 1.5 to 28 times the window at
  j = 1..10); at q ~ 3^j ln^2 q it passes.
- Next statement: RFW, pre-registered in `session172.md` 5, with T172 (5.4). Breaking instances: |J_j(q) - J(q)| >
  0.25 J(q) at some q = 11..29, j = 1, 2; or J_1(29) >= 45.
- Constraints:
  - C44 (new, written): deepLine at level j is the twin statement on the ray y = 3^j w; each gear p >= 5 strikes it at
    the mirror pair +-(6 * 3^j)^-1 mod p; the ray depends on j only through 9^j mod p;
  - C42, C43; C35 to C41 (band only); C17, C18, C20, C21, C23, C24, C26; the section 12 filter (RFW passes by P1).

**Never run, updated:**
- Struck: none run this session (goal tests only).
- Still never run: 21a; 23-ii(ii); 24-i(ii), 24-ii(ii); 25-ii; 26-ii(ii); 27-i(ii), 27-ii; 28-ii; 29-i, 29-ii; 30-i(i);
  31-ii; 32-i(ii), 32-ii; 33-i, 33-ii; 34-i(i), 34-ii; 37-i(ii), 37-ii; 38-ii, 38-iii; 39-ii; 40-ii; 43-i(i); 44-i(ii);
  44-iii(ii); 45-i(ii), 45-ii, 45-iii(i); 46-i, 46-ii, 46-iii; 47-R-i, 47-R-ii, 47-Y-i(ii), 47-Y-ii, 47-S-i, 47-S-ii,
  47-S-iii(ii).

**Record (S173).** The manager checked session 172 independently (`session172.md` section 10: the level counts, the
shares, t_1 .. t_8, w_j at j = 1..10, C44 at p = 5..59 with 0 exceptions, W_j(q) at three points). RFW (47-R-i) stays
pre-registered and OPEN, and T172 is not run. T172 is a full-period scan that decides no general step. RFW's open part
is a run bound below the order of the known bound (q^2), and RFW(0) at every q is FW, which already gives the twin
statement (line F, `LadderMaxGap.lean`). A worst-case run bound below the window is the known run-bound route; it is
not aimed at.

## 48. Session 173: the shadow step on the origin object (`session173.md`)

The node: the object the mirror pairs through the origin make on the ray, at every gear at once (idea 47-S-i). No
statement built on it passed (`session173.md` section 4), so the protocol's extra step for a closed interaction node
is run: what object is the blocker the shadow of?

**The object.** The origin object:
- on the u-line (u = 6y) every gear strikes u = +-1 mod p, and level j is the sublattice 6 * 3^j Z through the open
  origin;
- the level-j ray is the level-0 ray dilated by 3^-j;
- the gears' offsets are (1 + m p)/N_j with m = -p^-1 mod N_j, and they move by the division map;
- the object is periodic in j with period L_q at a range q;
- the struck set is symmetric about the open origin (C45).

**The vectors used.** Seven statements built on it (`session173.md` section 3):
- FOLD and ORUN: deepLine restated;
- LIFT: the lifted member exceeds q^2;
- HOME: 18 M_z + 1 > z^2;
- COL: the expected count converges;
- ORB: a run bound below the known order;
- ORL: a required range per level.

**The reason it stops.** Each construction controls a gear set that the construction itself fixes:
- none, for the fold;
- the gears of 9^k - 1, for the lift;
- the gears of M, for the images of home;
- the gears <= q, for the runs.

The twin column needs every gear up to the square root of its member. What it leaves untouched is the gears between
the two, the carry (S75's stop).

**The shadow.** The carry at the origin. On the runs from the origin at j <= 6 it is seen as columns open to every gear
<= 29 and closed by one gear just below the member's square root, a two-prime tooth. There are 8 such columns:
1457 = 31 * 47, 4859 = 43 * 113, 6319 = 71 * 89, 1457 again at level 5, 20413 = 137 * 149, 23329 = 41 * 569,
37909 = 167 * 227 and 52487 = 73 * 719.

- Idea 48-i. The teeth of the carry at the origin, read by class.
  - (i) For each tooth p r = N_j w -+ 1 of a run from the origin at j <= 6, the classes of p and r mod N_j. They are
    inverse up to sign by the class law. Counts if the closing gears of the carry occupy a set of classes fixed by the
    gears' offsets, not by size.
  - (ii) S170's tooth objects (TSC, CLS) read at a free range q with members above q^2, on the runs from the origin.
    Counts if the tooth side's mass, which converges at the band's fixed range (C41), still converges at a free range.
- Idea 48-ii. The carry above a lift.
  - (i) A twin column y lifted to 3^k y is open to the gears of 9^k - 1 except its own members. Read which gears above
    that set strike 3^k y as k runs over one period of a gear (S127's fixed-y ray, C19, C26). Counts if a gear above the
    set must strike at some k, by its order.
  - (ii) The lift composed with a home image, w in M Z at level j + k. Read whether the two controlled sets, the gears
    of M and the gears of 9^k - 1, can together reach the square root of the member. Counts if their union covers
    every gear below sqrt(18 * 3^k M). LIFT and HOME say each alone does not.

**Read as a whole.** Every idea of 48 points at one place: the carry, and on the origin's runs the single two-prime
teeth just below the square root. This is the S170 object (prime against two-prime tooth), now met at a free range.
Constraints: C45 (new, written); C17, C18, C19, C26, C39 to C41, C44.

**Never run, updated:**
- Struck: 47-S-i ((i) the sole strikers of the run from the origin, `session173a.py` part 2; (ii) the offsets as a
  least-excluded value: the Bezout form and class law, part 3).
- Still never run: as after 47, without 47-S-i; and 48-i, 48-ii.

**Record (S174).** The manager checked session 173 independently (`session174.md` section 1, `session173.md`
section 9); not checked: the COL and ORL sums, the ORB values, HOME beyond z = 5, the division-map and mirror counts.
The leg-prime law of the origin object is written with the strict distance: a level-j leg prime divides no member at
0 < w < p - (p +- 1)/N_j other than at its own column, and at w = p - (p +- 1)/N_j it divides the other member.
Sessions since the kernel last moved: two (172, 173); session 174 moves it (K114).

## 49. Session 174: the goal tests of 48-i and 48-ii, and the cap (`session174.md`)

The goal tests of the four realisations, written before any build. All four fail.

| idea | what the goal test decides | test and label | verdict | decided by |
|---|---|---|---|---|
| 48-i(i) | whether the carry's closing gears occupy a set of classes mod N_j fixed by the offsets | WRITTEN: on the runs from the origin (w < N_j) a real striker is below N_j, so its class is the gear itself; COMPUTED: the 8 teeth's classes are the primes (31, 47), ..., (73, 719); MEASURED: the classes at w <= 1000 fall below a uniform spread (49 of 162 at j = 4), by size | fails: the class reading is the Bezout form and the tooth equation restated | S173 class law, K112 `gear_strike` |
| 48-i(ii) | whether the tooth side's mass converges at a free range | WRITTEN (Mertens): the mass is 2 ln(ln sqrt M / ln q) + O(1/ln q), unbounded at fixed q; COMPUTED at q = 29: 0.664 to 1.531 on levels 1..6, 2.708 at M = 10^12; band range q < p <= q^1.5 tends to 0.811 | fails: it converges only with the band's fixed range (C41) or at the window | no kernel law (a check) |
| 48-ii(i) | whether a gear above the lift's set must strike the lift orbit, by its order | WRITTEN from K95: yes when <3> and -<3> cover (Z/p)* (16 of 23 gears 5..97; 0 exceptions of the law at y = 3, 18, 135); COMPUTED: 3 * 3^4 is the tooth 1457 = 31 * 47, with 31 outside 9^4 - 1 = 2^5 * 5 * 41 | fails: the law blocks the orbit; the open side converges (COL, C26) | K95 `meets_pm`; K114 `cap_lift` |
| 48-ii(ii) | whether the gears of M and of 9^k - 1 together reach sqrt(member) | PROVED: K = M (9^k - 1) < member^2; COMPUTED: 30 instances at levels <= 6, z = 5, 7, all K < member^2, least uncontrolled gear 7, 11 or 13 | fails at every member >= 361 | K114 `cap_union` |

**The cap (K114, PROVED).** For M >= 361 and 0 < K < M^2, some gear p (p^2 <= M) does not divide K (`cap`). The proof
gives (floor(sqrt M) + 1)^4 <= K whenever every gear up to sqrt M divides K (`cap_four`, Bertrand halving). It needs
only that the gears divide one positive integer. C46 records it.

**Read as a whole.** Section 48's ideas all ran into the carry. The cap now closes, by one law, every way of
controlling the carry by the divisors of one integer below the square of the member. Three kinds of control are left:
- the residue-avoiding run: the window, the run-bound route, not aimed at;
- the class-controlled member: every prime divisor forced into a class (K58, K85); CAP does not reach it;
- primality: restated.

The class-controlled member is the one not yet read against the cap. Constraints: C46 (new, PROVED); C19, C26, C39 to
C41, C44, C45.

**Never run, updated:**
- Struck: 48-i(i), 48-i(ii), 48-ii(i), 48-ii(ii) (their goal tests, `session174a.py` Part B).
- Still never run: as after 48, without 48-i and 48-ii.

**Record (S175).** The manager checked session 174 independently (`session175.md` section 1, `session174.md`
section 8). Not checked: the class spread 49/162, the band-range limit 0.811, the 30 instances of 48-ii(ii), the text of
section 13 and the STATE.md edits. The tower size test is the kernel law K89 `window_tower` (only 18 and 198). The class
lemma is PROVED (`session175.md` 2.0, C47). Sessions since the kernel last moved: 0 before session 175.

## 50. Session 175: the class door, and the protocol on C46's three ways (`session175.md`)

**The goal tests of the class door, written first.**

| door | what the goal test decides | test and label | verdict | decided by |
|---|---|---|---|---|
| (a) the towers | whether a tower value, class-controlled at N_k, certifies a column by class and size at unboundedly many k | PROVED: T^j(X) + 1 < F_j^2 iff j = 1, X = 3 or 6; COMPUTED: the hits 18, 198 at X <= 3000; HEURISTIC: the class strike mass on one tower grows like k ln 3 (exact root count 3^k per class prime), so one tower's twin count converges (tail after k = 4 below 0.005) | fails; at a fixed k over X it is a polynomial-values twin statement, stronger than deepLine | K89 `window_tower`, K111 `band_tower`, K58 |
| (b) the A_v window points | the volume: the converging statement; the column count: windowFree | PROVED inequality (WCV) with the generic count E_v = 21.9, 1870, 4.65 * 10^5, 1.22, 4 * 10^-56; COMPUTED: window twins 6, 8, 14, 26, 61, 127 at v = 1..6 | fails as a route: they meet through EW (=>), with tension from v = 4 (26 against 1.22); if EW (=>) holds the door is windowFree restated, if it fails the door's expectation converges | no kernel law; EW (<=) is K109 |
| (c) a class modulus Q > N_j at level j | whether a class finer than the level's certifies above F_j^2 | PROVED (CL): class control at Q forces Q \| u, so v_3(Q) <= j + 1 and the certificate is u + 1 < (Q - 1)^2, the window at Q; COMPUTED: 515 cases, Q <= 120, 0 exceptions | none on record; a larger Q buys the window at Q | K94 `aligned_three` at the 3-power part; CL (written) |

**The protocol on the three ways.**
- The residue-avoiding run.
  - Shadow: the carry.
  - Ideas:
    - 1-i, the carry in the class coordinate: deepLine restated;
    - 1-ii, the mirror-symmetric covering: the run bound restated;
    - 1-iii, the run transported by CL to other moduli: windowFree restated.
- The class-controlled member.
  - Shadow: the class gears above F_j.
  - Ideas:
    - 2-i, the tooth complex at every order: deepLine restated as bandOpen at order r; the order-3 tooth law is kept
      as open on the part;
    - 2-ii, a modulus with r >= 5 (the Dickson-r tower): fails by size;
    - 2-iii, the class-index zero-sum law: a tautology of the level;
    - 2-iv, the ladder of moduli Q | u: windowFree restated to primality.
- The primality of both members.
  - Shadow: the certificate below sqrt M.
  - Ideas:
    - 3-i, the owner's alignment of the two legs' walks (K108, DTA): it certifies the class, and reaches primality
      only through the window;
    - 3-ii, the composites at their factors' walks: the sieve restated.

**Read as a whole.** The idea that recurs is to move the carry into the class coordinate (1-i, 2-i, 3-i, 3-ii). After
C46 and C47 the gears none of the three ways controls without restating deepLine are the level's own class gears in
(F_j, sqrt M], p = N_j a + e. Each is the prime member of its own column a and strikes the level at +-a mod p, first at
a and then at the mirror p - a (C39, C45). The shared shadow is the self-strike field of the level: the level striking
itself. On an aligned column it is the whole striking set. No statement is selected. Constraints: C47 (new, PROVED,
written); C19, C20, C25, C35 to C41, C44, C45, C46.

**Never run, updated:**
- Struck: 49's open object (the class-controlled member against C46).
- Still never run: as after 49; 2-i(a) and (b), the tooth complex of order 3; 2-ii(a); the self-strike field built in
  its own coordinate.
