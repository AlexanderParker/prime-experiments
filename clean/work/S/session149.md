# Session 149, line S: the base on y's double tooth, read against the walk

Child of S148 (`session148.md`, sections 3 and 11; idea 16b(ii) of `session147.md` section 3). Date: 2026-12-14.

Notation (as in S148):
- A landing is y = 3^v * w with v = v_3(y) (level v); N = N_v = 2 * 3^(v+1); F_v = N - 1.
- Members p+ = 6y + 1, p- = 6y - 1; Q(y) = p- p+ = 36y^2 - 1.
- S+(q), S-(q): the classes r mod q with T^v(6r) = +1, -1 mod q (law BS: 3^v classes each for a prime q = +-1 mod
  3^(v+1)).
- The walk's objects at a landing (S148): the tree's own base n; every column of every shortest walk to y in R_k(n)
  (cap 400 walks; this includes the leg column, the return columns x_r and y itself); for each walk's last step, the
  return member M (the member of x_r that d divides), the landed member d, the cofactor c = M / d, and the cofactor's
  column colof(c).

## 0. Record point

`session148_axioms.txt` written with the manager's audit line (`LineS.regime_two` depends on axioms [propext,
Classical.choice, Quot.sound]); `session148.md` sections 4 and 12 say so.

## 1. The object, and the filter verdict of the reading (item 1, written before computing)

**The double tooth (K64 `tooth_column`).** For Y = 6m: (1 + 6y) | Y + 1 and (1 - 6y) | Y - 1 iff Q(y) | m - y.
- Sign +: a base n'' whose level-v tower value 6m' = T^v(6n'') has m' = y mod Q(y). Then p+ divides the right leg
  6m' + 1 and p- divides the left leg 6m' - 1.
- Sign -: m' = -y mod Q(y). The legs swap: p- divides the right leg, p+ the left leg.
- In base classes: sign + is n'' mod p+ in S-(p+) and n'' mod p- in S+(p-); sign - is n'' mod p+ in S+(p+) and
  n'' mod p- in S-(p-). Since T is odd, the sign - classes are the negatives of the sign + classes mod Q(y).
- In the walk's terms: at n'' the left leg and the right leg of one tower point both step to the column y in one
  step. It is the owner's alignment of a left-leg walk with a right-leg walk, at distance 1.
- Write n''_+(y), n''_-(y) for the least base >= 1 of each sign, and t_+- = (m' -+ y) / Q(y) for its offset.

**The reading chosen.** n'' itself, as an integer on the line of bases, read by its offset n'' - o from each named
walk object o. The real tower coordinate phi(z) = arccosh(3z) (so 6z = 2 cosh phi(z), and phi(T^v-base) =
phi(tower value) / 3^v) is tabled beside it for each object, but the law is stated on the integer.

Why the integer and not the real coordinate: the real coordinate of n'' satisfies, as an identity,
3^v phi(n'') = arccosh(3 m') with m' = +-y + t Q(y), so 3^v phi(n'') - 2 phi(y) = ln(6t) + O(1/t y^2). It carries the
same information as t, and t is fixed by the residue class of n''. Reading the real coordinate adds nothing that the
integer does not have; it is tabled as a check of that identity.

**Filter verdict (unstick_S.md section 12).**
- The class of n'' mod Q(y) is a pair from S(p-) x S(p+): Sh1. Its existence needs both members all-deep at v, a
  depth statement at a growing level with no ceiling: Sh2.
- The least representative n''_+-(y), taken alone, is a size label on an object whose existence comes from Sh1 and
  Sh2: Sh6.
- The one input of the reading outside Sh1 to Sh6 is a fixed relation between n'' and a named object of the walk: a
  relation of the dynamics that would place the double-tooth base from the walk, not from the residues. That is P2
  (an input that is not a residue).
- Verdict: the reading passes the filter if and only if the pre-registered law holds. If it fails, what remains of
  the reading is Sh1 + Sh6, and it is rejected.

## 2. Pre-registration (before computing)

| id | statement (exact hypothesis) | decided by K50-K107? | breaking instance |
|---|---|---|---|
| G | the least double-tooth bases of the brief: y = 3: 8 (-); 12: 197 (-); 18: 159 (-); 45: 650 (-); 192: 118688 (+); 798: 462146 (+); 612: 163147 (+) | a check of the script, not a law | any value different |
| DTO | for each level v in {1, 2} there is one integer delta_v such that at every landing y of level v (the seven out-of-window landings, the 19 control pairs, and wide the 140 pairs of the 97 level-1 bases) some sign s and some walk object o of that landing satisfy n''_s(y) = o + delta_v | no. K64 gives the tooth; BS (written) gives the classes; nothing in K50-K107 places the least base | two landings of one level whose offset sets Delta(y) = {n''_s(y) - o} are disjoint, or a running intersection over the landings of one level that becomes empty |
| A0 | (reading, offset 0 with any representative) some walk object o, taken as a base, is a double-tooth base of y: T^v(6o) / 6 = +-y mod Q(y) | for n, the walk columns and colof(c): decided by S148's measured W1 tables (a double-tooth base is a base for both members at once); for M, d, c: not decided | a hit at one of the seven |
| SYM | n''_-(y) = Q(y) - max DT_+(y), where DT_+(y) is the set of sign + bases in [1, Q(y)) | yes: T is odd, so T^v(-6r) = -T^v(6r) | any landing where it fails |

**Predictions** (structural; no rates):
- G reproduced exactly.
- DTO: FALSE AS STATED. Expected breaks: at level 1 two of the seven landings already have disjoint offset sets; at
  level 2 the landings 18, 45, 72 and 612 do too. Mechanism predicted: the double-tooth classes are the 2 * 9^v lifts
  of 6y through T^v modulo Q(y), glued by CRT from two independent sets, so the least one falls where the residues put
  it; the walk's relations ((1 - 6z) | (1 + 6x)) are modulo other numbers and fix no residue mod Q(y).
- A0: no hit at the seven landings. Wherever A0 holds (control, wide), it is a residue coincidence: o mod Q(y) in the
  lift set, with no relation of the walk producing it.
- SYM: holds at every landing.
- Real coordinate: 3^v phi(n''_s) - 2 phi(y) agrees with ln(6 t_s) (t_s >= 1) to within 10^-6 at every landing.
- What refutes the predictions: a common delta_v over all landings of one level (DTO holds); an A0 hit at one of the
  seven landings.
- Child if DTO is FALSE AS STATED: the alignment read from the base side. Fix a base and its tower point 6m, and ask
  when its left leg and its right leg have divisors a | 6m - 1, b | 6m + 1 with b - a = 2 (the double tooth of the
  column (a + 1) / 6), without fixing y first. This is the quantifier turned around: the alignment as a property of
  every base's two legs, which is what the owner's point asks to be forced.

**Wide (before any adjudication):** DTO and A0 at the 140 (base, landing) pairs of the 97 level-1 bases (sessions 146
to 148). S(p) by direct search over all residues (numpy, chunked); every member of the 140 pairs is below
1.2 * 10^7, so none is left out.

**Scorecard:** filled in section 4.

## 3. Kernel: K108 (`proofs/LineSK108Glue.lean`, importing `LineSK107Band`)

A general step of the argument was proved on the way (section 6): the double tooth is glued from the two members.

```
theorem iter_modEq {m x z : ℤ} (h : x ≡ z [ZMOD m]) (v : ℕ) : Tc^[v] x ≡ Tc^[v] z [ZMOD m]

theorem tooth_glue {y a b : ℤ} {v : ℕ} (ha : (1 + 6 * y) ∣ Tc^[v] (6 * a) + 1)
    (hb : (1 - 6 * y) ∣ Tc^[v] (6 * b) - 1) :
    ∃ n : ℤ, (1 + 6 * y) * (1 - 6 * y) ∣ Tc^[v] (6 * n) - 6 * y

theorem tooth_glue_iff (y : ℤ) (v : ℕ) :
    (∃ n : ℤ, (1 + 6 * y) * (1 - 6 * y) ∣ Tc^[v] (6 * n) - 6 * y) ↔
      ((∃ a : ℤ, (1 + 6 * y) ∣ Tc^[v] (6 * a) + 1) ∧ (∃ b : ℤ, (1 - 6 * y) ∣ Tc^[v] (6 * b) - 1))
```

Proof of `tooth_glue`:
- `member_coprime` (K64) gives 1 = (1 - 3y)(1 + 6y) + (-3y)(1 - 6y). Put e1 = -3y(1 - 6y) and e2 = (1 - 3y)(1 + 6y),
  and n = a e1 + b e2.
- Then 6n - 6a = 6(b - a) e2 is a multiple of 1 + 6y, and 6n - 6b = 6(a - b) e1 is a multiple of 1 - 6y.
- T^v respects congruences (`iter_modEq`, from `T_modEq`, K37), so 1 + 6y divides T^v(6n) + 1 and 1 - 6y divides
  T^v(6n) - 1.
- `tooth_law` (K64) turns the pair into (1 + 6y)(1 - 6y) | T^v(6n) - 6y.
The converse of `tooth_glue_iff` is `tooth_law` read the other way.

Sign: T is odd, so T^v(-6a) = -T^v(6a). A member under a leg of the other sign at base a is under a leg of the
needed sign at base -a. So "each member divides some level-v leg" suffices (written in one line; K108 states the
signed form).

Build: the session's own build was stopped by the host for low memory. The manager built `LineSK108Glue.lean` alone on one thread (exit 0, no warnings, olean written) and audited it: `iter_modEq`, `tooth_glue` and `tooth_glue_iff` each depend on axioms [propext, Classical.choice, Quot.sound] (`session149_axioms.txt`, the manager's audit). `LineSAxioms.lean` (import and three axiom lines added by the manager): exit 0, 1410 axiom lines, 0 sorryAx, 0 errors.

## 4. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| G | the brief's seven values | 7 of 7 match (8, 197, 159, 650, 118688, 163147, 462146, signs as given) | as predicted |
| DTO | FALSE AS STATED; disjoint offset sets at level 1 among the seven, and at level 2 | level 1: (n, y) = (232, 192) and (354, 1668) have disjoint offset sets; level 2: (354, 612) and (2, 18). Wide: level 1 (18, 3) and (34, 12); level 2 (155, 18) and (329, 45); level 3 (1498, 10017) and (2047, 270). No common offset at any level | as predicted |
| A0 | no hit at the seven; hits elsewhere are residue coincidences | none at the seven. Control: 4 of 19 pairs (y = 3 three times, y = 18 once). Wide: 16 of 140 pairs, all at y = 3, 18, 33 | as predicted |
| SYM | holds | holds at all 26 gate pairs and all 140 wide pairs | as predicted |
| real coordinate | 3^v phi(n'') - 2 phi(y) = ln(6t) within 10^-6 | within 10^-6 at the seven (largest gap 7.5 * 10^-7, at 192). FALSE AS STATED at the small control landings: gap 2.9 * 10^-3 at y = 3, 1.9 * 10^-4 at 12, 8.6 * 10^-5 at 18, 1.4 * 10^-5 at 45, 5.4 * 10^-6 at 72. At y = 33, t = 0 | the identity holds with the corrected term of section 6 |

## 5. Results (`session149a.py` -> `session149a_out.txt`, `session149a_wide.txt`; `session149b.py` -> `session149b_out.txt`)

Base sets by direct search were checked against `session147a.base_classes` at every prime q < 2000 and v = 1, 2:
602 pairs, 0 mismatches.

### 5.1 The seven landings (item 2)

Least double-tooth base of each sign, with t; then the walk's objects. phi(z) = arccosh(3z) is the real tower
coordinate (6z = 2 cosh phi(z)).

| n | y | v | n''_+ (t_+) | n''_- (t_-) | phi(n''_least) | phi(y)/3^v | real base of y |
|---|---|---|---|---|---|---|---|
| 232 | 192 | 1 | 118688 (45354282912) | 625507 (6638873484573) | 13.476013 | 2.349751 | 1.763059 |
| 354 | 612 | 2 | 163147 (1.02 * 10^46, exact in the output) | 270605 (9.69 * 10^47) | 13.794166 | 0.912055 | 0.481855 |
| 354 | 1668 | 1 | 540342 (56704051398) | 15846612 (1430267219679480) | 14.991717 | 3.070380 | 3.599416 |
| 2209 | 1871130 | 1 | 13956240877595 | 12882344606071 | 31.978638 | 5.411271 | 37.320073 |
| 2628 | 798 | 1 | 462146 (155000047620) | 605355 (348357077031) | 14.835396 | 2.824623 | 2.818986 |
| 2224 | 1860 | 1 | 7814866 (137955405477402) | 8075550 (152226564548790) | 17.663298 | 3.106697 | 3.731977 |
| 1600 | 688902 | 1 | 2011661551649 | 383078596835 | 28.463265 | 5.078205 | 26.748648 |

The walk's objects (one shortest walk at each of the seven), with their real tower coordinates:

| y | own base n [phi] | walk columns [phi] | return member M = c * d | landed d [phi] | cofactor column [phi] |
|---|---|---|---|---|---|
| 192 | 232 [7.238] | 192, 45848 [12.525], 229239 [14.134], 449537352 [21.715] | 275089 = 239 * 1151 | 1151 [8.840] | 40 [5.481] |
| 612 | 354 [7.661] | 612, 3059 [9.818], 30132567 [19.013], 1597026042 [22.983] | 18355 = 5 * 3671 | 3671 [10.000] | 1 [1.763] |
| 1668 | 354 [7.661] | 1668, 48367 [12.578], 338568 [14.524], 1597026042 [22.983] | 290203 = 29 * 10007 | 10007 [11.003] | 5 [3.400] |
| 1871130 | 2209 [9.492] | 1871130, 563210080 [21.941], 7321731042 [24.506], 388051745217 [28.476] | 3379260479 = 7 * 43 * 11226779 | 11226779 [18.026] | 50 [5.704] |
| 798 | 2628 [9.666] | 798, 66248 [12.893], 463737 [14.839], 653399169588 [28.997] | 397487 = 83 * 4789 | 4789 [10.266] | 14 [4.431] |
| 1860 | 2224 [9.499] | 1860, 705003 [15.258], 3525014 [16.867], 271426065 [21.211], 396010628592 [28.496] | 4230019 = 379 * 11161 | 11161 [11.112] | 63 [5.935] |
| 688902 | 1600 [9.170] | 688902, 25489368 [18.846], 127446841 [20.455], 1656808935 [23.020], 147455995200 [27.509] | 152936207 = 37 * 4133411 | 4133411 [17.026] | 6 [3.583] |

Every offset n''_+- - o, for every object, is printed in `session149a_out.txt`. The offset sets of two landings of
one level are disjoint at the pairs of 5.3.

### 5.2 Control: the 19 in-window pairs of the 14 gate bases

| landing y (v) | n''_+ (t_+) | n''_- (t_-) | pairs | A0 hit |
|---|---|---|---|---|
| 3 (1) | 29 (2718) | 8 (57) | bases 368, 520, 746, 851, 1451, 1600, 2224 | 851: column 418615458 (+); 1600: cofactor 59 (-); 2224: column 38775152 (-) and cofactor column 99169 (-) |
| 12 (1) | 300 (187536) | 197 (53103) | bases 34, 368, 520, 1451 | none |
| 18 (2) | 168 (1.54 * 10^22) | 159 (9.35 * 10^21) | bases 2, 7, 9 (k = 2) | 2: column 15232581 (+) |
| 45 (2) | 3686 (2.89 * 10^33) | 650 (4.77 * 10^26) | bases 9 (k = 2), 840 (k = 1) | none |
| 72 (2) | 157 (5.22 * 10^20) | 305 (2.06 * 10^23) | bases 2, 8, 11 (k = 2) | none |

The least double-tooth base is a function of y alone: every tree that lands on y gives the same value.

### 5.3 DTO

| set | level | pairs | common offset | first disjoint pair (n, y) |
|---|---|---|---|---|
| seven + control | 1 | 17 | none | (232, 192), (354, 1668) |
| seven + control | 2 | 9 | none | (354, 612), (2, 18) |
| wide | 1 | 113 | none | (18, 3), (34, 12) |
| wide | 2 | 24 | none | (155, 18), (329, 45) |
| wide | 3 | 3 | none | (1498, 10017), (2047, 270) |

The wide pairs are those of the level-1 trees of the 97 bases; their landings have levels 1, 2 and 3 (135, 270 and
10017 are of level 3). Every tree used is of level 1 or 2.

### 5.4 A0, wide

16 of 140 pairs have a walk object on y's double tooth, all at y = 3, 18 or 33:
- y = 3 (Q = 323, 18 double-tooth classes): bases 626, 851, 970, 1155, 1184, 1600, 1609, 1804, 1970, 2077, 2207,
  2224, 2448, 2893, through a walk column, a cofactor or a cofactor column.
- y = 18: base 2076, column 2154 (-).
- y = 33: base 347, cofactor column 1 (+). Here 6 * 33 = 198 = T(6): y is the level-1 tower point of base 1, so its
  least double-tooth base is 1 with t = 0 (the landing pair 197, 199 is the legs of base 1). The other trees landing
  on 33 (bases 1345, 2013, 2076, 2412) have their walk objects off the double tooth.

### 5.5 Alignment at deep columns that are not twin (`session149b_out.txt`)

Every deep non-twin column of level exactly 1 in the band (6y + 1 < 4913) has double-tooth bases of both signs,
verified exactly:

| y | p- | p+ | n''_+ (t_+) | n''_- (t_-) |
|---|---|---|---|---|
| 60 | 359 | 361 = 19^2 | 4380 (23341200) | 1757 (1506663) |
| 105 | 629 = 17 * 37 | 631 | 400 (5805) | 4645 (9090330) |
| 168 | 1007 = 19 * 53 | 1009 | 24360 (512169504) | 13906 (95277102) |
| 228 | 1367 | 1369 = 37^2 | 60132 (4182611088) | 328096 (679412206332) |
| 282 | 1691 = 19 * 89 | 1693 | 2 (0) | 40044 (807447498) |
| 345 | 2069 | 2071 = 19 * 109 | 83952 (4971129213) | 211915 (79955253900) |
| 402 | 2411 | 2413 = 19 * 127 | 194418 (45473395272) | 73044 (2411579658) |
| 507 | 3041 | 3043 = 17 * 179 | 2076473 (34830763430922) | 127394 (8043240423) |
| 627 | 3761 | 3763 = 53 * 71 | 67860 (794889051) | 1103887 (3421675385718) |
| 660 | 3959 = 37 * 107 | 3961 = 17 * 233 | 238260 (31050283440) | 129927 (5035126533) |

y = 282 = T(12)/6 is the tower point of base 2: its members are the legs of base 2, 1691 = 19 * 89 and 1693, aligned
by construction (t = 0), and 1691 is composite.

## 6. Mechanism

**What places the double-tooth base.**
- Modulo p+, 6y = -1, so the condition T^v(6n'') = 6y mod p+ reads T^v(6n'') = -1 mod p+: the set S-(p+) (sign +)
  of the member alone. Likewise modulo p-. So the double-tooth classes are the products S(p-) x S(p+), 2 * 9^v of
  them modulo Q(y), glued by the Chinese remainder theorem.
- The least representative is fixed by those classes alone. It is a function of y: the same y gives the same n''
  from every tree (5.2).
- The real coordinate is fixed by the same data: 3^v phi(n'') = arccosh(3 m') with m' = s y + t Q(y), so
  3^v phi(n'') - 2 phi(y) = ln(6t) + ln((Q(y) + s y / t) / e^(2 phi(y))), and e^(2 phi(y)) = 36 y^2 - 2 + O(y^-2).
  The last term is about 1 / (36 y^2): 7.5 * 10^-7 at 192, 2.9 * 10^-3 at 3, as measured. The real coordinate is t
  written as an angle.
- The walk's relations are (1 - 6z) | (1 + 6x) for its own columns: congruences modulo other numbers. They fix
  classes modulo those numbers, and the double tooth is a class modulo Q(y). So A0 is a residue coincidence where it
  occurs (none at the seven), and the offsets of two landings share no value (DTO).

**The general step (K108 `tooth_glue_iff`).**
- A tower point of level v on y's double tooth exists iff p+ lies under a level-v right leg and p- under a level-v left
  leg, at any two bases. The alignment of one tower point's left leg with its right leg at y is the depth of the two
  members, glued: its whole content is the two depths.
- With the sign freedom from T odd: y carries such an alignment iff both members are all-deep at v (`gate_depth`,
  `leg_class`, BS).
- So alignments at distance 1 happen at every deep column. Deep columns exist at every level (`tower_deep`, K89), and
  every tower point y = T^v(6b)/6 is one with t = 0 (its members are base b's own legs). They are forced by
  construction at every level.
- They include columns with a composite member: 10 in the level-1 band alone (5.5), among them 282, the tower point
  of base 2.

**Can the walk's alignment be forced?** The alignment the owner asks for is forced: at every deep column of every
level. The aligned pair is twin iff it is certified: both members below F_v^2 (`regime_twin_iff`), or below F_v^3
with w off both members' teeth (K107, TT). The certificate is the part the alignment leaves to be supplied, and the
window or band is where it is supplied. The walk aligns one member at level 0 (W2) and supplies the depth of neither
at level v.

Prior art: the Chinese remainder theorem (K108).

## 7. Counterpoints and adjudications

**DTO, FALSE AS STATED.**
- Counterpoint 1: at y = 33 the double-tooth base is 1, a fixed object of the construction (t = 0), and base 347 names
  it. A fixed relation does exist: n'' = T^(-v)(6y)/6.
- Adjudication: the relation holds exactly when y is itself a tower point of level v. Then n'' is y's real level-v
  base, an integer. At the other 23 landings of the gate and wide sets (t >= 1 at each) the real base is fractional (5.1: 1.763 at 192,
  2.819 at 798), and the least double-tooth base is above 10^5 at the seven. The relation is the tower's own
  alignment (t = 0); the walk reaches it at 33 through a cofactor column equal to 1. Stands.
- Counterpoint 2: the law used the least representative. Any representative might sit at a fixed offset.
- Adjudication: with any representative, offset delta at landing y is the condition o + delta in the 2 * 9^v classes
  modulo Q(y). That is a residue condition (Sh1), and at delta = 0 it is A0: none at the seven. Stands.

**The real-coordinate tolerance, FALSE AS STATED.**
- Counterpoint: the identity 3^v phi(n'') - 2 phi(y) = ln(6t) is exact up to a term I misstated.
- Adjudication: the correct term is ln((Q + s y / t) / e^(2 phi(y))), about 1 / (36 y^2) (section 6). It is below
  10^-6 for y >= 167. The reading stands: the real coordinate is t as an angle.

**A0 hits (16 of 140 wide).**
- Counterpoint: the walk sometimes reaches the double tooth.
- Adjudication: all hits are at y = 3, 18, 33, where Q(y) is 323, 11663 or 39203 and the double tooth has 18 or 162
  classes. At 33 the hit is the tower point of base 1, reached through a cofactor column equal to 1. Each hit is a
  class of a walk object modulo Q(y) (Sh1). Stands as predicted.

## 8. What it gives, and the constraints

- DTO is FALSE AS STATED, so the double-tooth reading gives no new step for deepFree n, levelFree n or twinUnb. The
  filter rejects the reading (Sh1 + Sh6).
- K108 moves the open step. The base for the second member (S148) and the double-tooth base are one object, and both
  exist iff the members are all-deep at v; for a twin landing they always exist. The open step is the certificate:
  an aligned column (a deep column) of level v in its band with w off both members' teeth, or in its window.
- Owner's point, in the construction's terms: alignments of the left leg with the right leg are forced at every deep
  column, at every level, by K108 with K89. An aligned column with a composite member (60, 105, 282, ...) is a deep
  column and a non-twin; the window or band enters as the certificate that the aligned members are prime.

Constraints:
- C16, C17, K107: the certificate is read at its own level, in the window or the band.
- C23 and the filter: K108 alone is Sh2 (depth with no ceiling); with the band and the teeth it is P1.
- C27: the aligned column exists; its certificate is the question.
- S147, S148: the walk lands through one member and supplies level-v input for neither.

## 9. Laws

| law | statement | status |
|---|---|---|
| TG | a level-v tower point on y's double tooth exists iff 1 + 6y divides a level-v right leg and 1 - 6y a level-v left leg (any bases) | PROVED, K108 `tooth_glue_iff` (built and audited by the manager, section 3) |
| TG-s | with T odd: iff both members of y are all-deep at v | PROVED in one line from TG (base -a), `gate_depth` and `leg_class`; written |
| DTO | one offset delta_v, at every landing of level v, from a walk object to the least double-tooth base | FALSE AS STATED: (232, 192) and (354, 1668) at level 1; (354, 612) and (2, 18) at level 2; wide at levels 1, 2, 3 |
| A0 | a walk object on y's double tooth | MEASURED: none at the seven; 4 of 19 control pairs, 16 of 140 wide pairs, all at y = 3, 18, 33 |
| SYM | n''_-(y) = Q(y) - max DT_+(y) | PROVED (T odd); 0 exceptions at 166 pairs |
| RC | 3^v phi(n'') - 2 phi(y) = ln(6t) + ln((Q + s y / t) / e^(2 phi(y))) | PROVED (an identity of cosh); checked at 166 pairs |

## 10. Open items

- **Next test: the aligned columns in the band, read from the base side** (the child pre-registered in section 2,
  sharpened by K108).
  - Object: for a base b and level v, the aligned columns of its tower point m = T^v(6b)/6: the y with
    (6y - 1)(6y + 1) | m -+ y. By K64 `tooth_size` they satisfy 36 y^2 - 1 <= |m -+ y| unless m = y.
  - Statement to test: every tower point of level v (or every base of one tree) has an aligned column of level v in
    its band (6y + 1 < F_v^3) with w off both teeth. That would be a twin column of level v produced by the tower
    point itself.
  - First instance (unstick_S.md idea 22a(i)): at v = 1 the tower points of b = 3^e and b = 2 * 3^e have level
    1 + e and lie in the band of that level at every e. Their members are b's own legs, aligned with t = 0. Read
    whether the legs are all-deep at level 1 + e and where w sits against the teeth (at e = 1, b = 3: 5777 = 53 * 109
    and 5779, every prime +-1 mod 54).
  - Not decided by K50 to K108.
- The r-factor band (F_v^r) with its tooth sets: written as a reading (S148).
- OWL at k = 2: OPEN (S147).

## 11. Files

- `proofs/LineSK108Glue.lean` (K108: `iter_modEq`, `tooth_glue`, `tooth_glue_iff`). The session's own build was stopped by the host for low memory; the manager built it (exit 0, no warnings, olean written) and audited it (`session149_axioms.txt`, the manager's audit: [propext, Classical.choice, Quot.sound] for all three). `LineSAxioms.lean` now imports it: exit 0, 1410 axiom lines, 0 sorryAx.
- `session149a.py` with outputs `session149a_out.txt` and `session149a_wide.txt`; `session149b.py` with
  `session149b_out.txt`.
- `session148_axioms.txt` (the manager's audit of K107).
