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
