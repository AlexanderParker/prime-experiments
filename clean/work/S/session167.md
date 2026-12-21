# Session 167, line S: the band step in the kernel (K110)

Child of S166 (`session166.md`).

S166 named bandOpen: an aligned column of level v in the band (F_v^2, F_v^3) off every deep tooth. It rested on TT,
which was written (S148 section 2.3) and not in the kernel. This session puts the band step into the kernel as K110, so
that bandOpen stands on kernel laws only, records the manager's band table and the four columns that break DT2, and
names the next structural test on aligned columns against the teeth.

Section 3 (the pre-registration) was written to this file before the Lean file and before any computation of section
6. The other sections were written after.

Scripts and their outputs:
- `session167a.py`: the gate (frame facts, the v = 1 row of the band table, the column 660, the four DT2 columns, the
  double-strike law DSO on them). Output `session167a_out.txt`.
- `session167b.py`: the goal test of the next statement (section 6). Output `session167b_out.txt`.

Kernel file: `C:/dev/primes/proofs/LineSK110Tooth.lean` (imports `LineSK109Window`, namespace `LineS`).

## 0. Where it stands

- **K110 is in the kernel** (`LineSK110Tooth.lean`, 23 theorems, built clean, audited: no `sorry`, standard axioms
  only). Every statement of the target held as written:
  - (a) `deep_two`: an all-deep number below F_v^3 is a prime or a product of two primes +-1 mod N_v;
  - (b), (c) TT: the teeth make a member composite, and every all-deep composite member below F_v^3 is on a tooth;
  - (d), (e) `band_cert`, `band_conv`: in the band an aligned column is a twin column exactly when w is off the teeth;
  - (f) `bandOpen`, `band_open_iff`, `band_twin_unb`: bandOpen at unboundedly many levels gives twinUnb.
- **Consequence** (`band_open_iff`): bandOpen v is exactly a twin column of level >= v with both members in
  (F_v^2, F_v^3). bandOpen at unboundedly many v asks more than twinUnb. It stays OPEN; it is MEASURED at v = 1..5.
- **New law TZF** (`tooth_strip`, `zone_twin`, PROVED): every tooth lies within o + 1 of its origin o N. Between the
  strips nothing can strike an aligned member, so an aligned column there is a twin column by construction.
- **DT2: FALSE AS STATED** at v = 1, 2, 3 (four columns). **DSO** (PROVED, written): the two origins of a double
  strike differ by at most 1; equal origins are integer right triangles (hypotenuse = offset, area = origin), two
  double positions per triangle at every level, w = oN + h and its mirror w = oN - h about the origin (3-4-5:
  w = 6N +- 5; 5-12-13: w = 30N +- 13, the column 14697 = 30N + 13 at v = 2). Corrected in S168 from "one double
  position per triangle" on the manager's check (section 9).
- **Next statement: ZAL**, every zone segment o <= N/8 holds an aligned column of level v, v >= 3. Its goal test passed
  (aligned zone columns 5, 21, 148, 860, 5135, all twin columns, estimate within a factor 1.2). The test at v = 3..5 is
  pre-registered for the next session.

## 1. Record points

**From the manager's check of S166** (recorded in `session166.md` section 9):
- the independent reproduction of DSC, the Mellin identity, WCV, the level-1 count (19 orbits, two boxes), J_1, the 61
  window twins, E_4 and E_5; what was not checked;
- the level-1 local factors of S166 section 4.3 are not converged (limits 6 and 3, against the sampled 5.05 and 2.56);
  with them E_1 = 30.5 and the gate ratio is 1.6; the gate still passes and WCV uses no local factor.

**bandOpen's goal test and DT2, answered by the manager** (recorded here, not rerun; the gate of section 2 reruns the
v = 1 row).
- Columns y = 3^v w with F_v^2 < 6y - 1 and 6y + 1 < F_v^3. "Aligned" means both members all-deep at v. Teeth as in TT.

| v | N | columns in the band | no prime below F_v in either member | aligned | off both teeth | on one tooth | on both teeth |
|---|---|---|---|---|---|---|---|
| 1 | 18 | 256 | 74 | 49 | 32 | 16 | 1 |
| 2 | 54 | 2704 | 418 | 207 | 180 | 25 | 2 |
| 3 | 162 | 25600 | 2477 | 1091 | 1029 | 61 | 1 |
| 4 | 486 | 234256 | 15240 | 6037 | 5934 | 103 | 0 |
| 5 | 1458 | 2119936 | 100690 | 39195 | 38967 | 228 | 0 |

- The twin columns of level >= v in the band, counted directly with no use of alignment: 32, 180, 1029, 5934, 38967.
  At every level they are exactly the aligned columns off both teeth. The S166 estimate gives 30, 154, 878, 5403,
  35193. bandOpen holds at v = 1..5 and the count grows: the goal test passes.
- TT, read in the w form (w = abN + e(a + b) for p+, w = abN + (b - a) for p-): 0 exceptions on all 46579 aligned
  columns at v = 1..5.
- DT2 is FALSE AS STATED at v = 1, 2 and 3, on four columns. It holds at v = 4 and 5 (0 of 6037 and 0 of 39195). With
  p- = (aN + 1)(bN - 1) and p+ = (aN + e)(bN + e):
  - v = 1, N = 18, y = 660, w = 220. 3959 = 37 * 107 = (2N + 1)(6N - 1), origin 12, offset 4. 3961 = 17 * 233 =
    (N - 1)(13N - 1), origin 13, offset -14.
  - v = 2, N = 54, y = 14697, w = 1633. 88181 = 109 * 809 = (2N + 1)(15N - 1), origin 30, offset 13. 88183 =
    163 * 541 = (3N + 1)(10N + 1), origin 30, offset 13.
  - v = 2, N = 54, y = 17640, w = 1960. 105839 = 109 * 971 = (2N + 1)(18N - 1), origin 36, offset 16. 105841 =
    53 * 1997 = (N - 1)(37N - 1), origin 37, offset -38.
  - v = 3, N = 162, y = 629370, w = 23310. 3776219 = 3889 * 971 = (24N + 1)(6N - 1), origin 144, offset -18.
    3776221 = 163 * 23167 = (N + 1)(143N + 1), origin 143, offset 144.
  - At each of the four, the two origins are equal or differ by 1.

## 2. Gate (`session167a.py`, after the pre-registration of section 3)

| fact | brief | computed |
|---|---|---|
| N_v = 2 * 3^(v+1) = 6 * 3^v | 18, 54, 162, 486, 1458 | same |
| F_v^3 | 4913, 148877, 4173281, 114084125, 3092990993 | same, all five |
| (aN + e)(bN + e) = N(abN + e(a + b)) + 1, e = +-1 | identity | 0 (sympy expand, both signs) |
| (aN + 1)(bN - 1) = N(abN + (b - a)) - 1 | identity | 0 |
| v = 1 row: columns, no prime below F, aligned, off both, one tooth, both teeth | 256, 74, 49, 32, 16, 1 | 256, 74, 49, 32, 16, 1 |
| v = 1 twin columns in the band (direct) | 32 | 32 |
| TT on the 98 aligned members at v = 1 (composite iff on a tooth) | 0 exceptions | 0 exceptions |
| TZF on every tooth found at v = 1 (tooth within o + 1 of oN) | (new) | 0 exceptions |
| column 660 | as in section 1 | 3959 = 37 * 107 on the p- tooth (2, 6), origin 12, offset 4; 3961 = 17 * 233 on the p+ tooth (1, 13, -1), origin 13, offset -14 |
| the other three DT2 columns | as in section 1 | the same factorizations, origins and offsets; all eight members deep, all four columns in the band |

The 49 aligned columns of v = 1 are printed in full with their factorizations and teeth in `session167a_out.txt`
section 2.

The gate passes.

## 3. Pre-registration (written before the Lean file and before section 6 was computed)

Notation. v >= 1, N = N_v = 6 * 3^v = 2 * 3^(v+1), F = F_v = N - 1. A column y >= 1 of level >= v is y = 3^v w,
w >= 1, and 6y = N w; its members are p- = N w - 1 and p+ = N w + 1. "Deep at v" is the kernel's `deep v m` (K89):
every prime factor q of m has q >= 5 and q = +-1 mod 3^(v+1). The teeth:
- toothP v w: w = a b N + e (a + b) for some integers a, b >= 1 and e = +-1;
- toothM v w: w = a b N + (b - a) for some integers a, b >= 1.

### 3.1 The statements of K110, with their exact hypotheses, and whether K50-K109 decide them

| item | statement | do K50-K109 decide it? | prediction |
|---|---|---|---|
| (a) | `deep v m`, 1 < abs(m) < F^3, m not prime: m = p c with p, c prime and N divides p -+ 1 and c -+ 1 | yes, by composition, unstated: K94 `deep_root` puts m on a leg T^v(X) - 1, K108 `iter_modEq` moves X to a multiple of 6 (6 is invertible mod m), K107 `regime_two` gives the two primes, K85 `leg_class` and oddness give the class mod N. K110 states it directly from K89 `deep_floor` and K86 `gear_free_prime` | true as written |
| (b) first half | toothP v w implies p+ = (aN + e)(bN + e), not prime | no (identity; not in the kernel) | true |
| (b) second half | w >= 1, p+ deep at v, p+ < F^3, p+ not prime: toothP v w | no; it follows from (a) and the class of a product mod N | true as written |
| (c) first half | toothM v w implies p- = (aN + 1)(bN - 1), not prime | no (identity) | true |
| (c) second half | w >= 1, p- deep at v, p- < F^3, p- not prime: toothM v w | no; from (a) | true as written |
| (d) | w >= 1, both members deep at v, p+ < F^3, w on no tooth: y = 3^v w is a twin column (`sinkCol`) | no; from (b), (c) | true as written |
| (e) | a twin column y >= 1 with 3^v dividing y has both members deep at v and w = y / 3^v on no tooth | no; a prime p with 3^(v+1) dividing p -+ 1 is deep (one line), and a tooth makes a member composite | true as written |
| (f) | `bandOpen v` as in S166 section 6; if bandOpen v holds at unboundedly many v then `twinUnb` | no; from (d), K105 `deep_size`, K83 `nat_lt_three_pow` | true as written |

Added, with the same rule (general statements only):
- **TZF, the strips of the teeth.** If w is on a tooth (toothP or toothM), then |w - o N| <= o + 1 for o = a b >= 1.
  Hence a column w with |w - o N| > o + 1 for every o >= 1 is on no tooth, and if its members are deep at v with
  p+ < F^3 it is a twin column. K50-K109 do not state it; it is one inequality, a + b <= a b + 1. Prediction: true.
- **band_open_iff (item 4's consequence).** bandOpen v holds iff there is a twin column y >= 1 with 3^v dividing y and
  F^2 < 6y - 1, 6y + 1 < F^3. Prediction: true, from (d) and (e).

What would refute: a statement among (a) to (f) that Lean rejects with no repair of its proof, or an instance from the
gate (section 2) against (b) or (c) on the v = 1 band. If one is false as written, the corrected form is proved instead.

### 3.2 The next statement and its goal test (section 6 holds the full entry)

- **ZAL (zone segments hold aligned columns).** For a level v and an origin o >= 1 the zone segment is
  Z(v, o) = {w : o N + o + 1 < w < (o + 1) N - o - 2}, the columns between the strip of origin o and the strip of
  origin o + 1. ZAL(v): for every o with 1 <= o <= floor(N / 8), Z(v, o) holds a column w whose two members N w -+ 1
  are deep at v.
- Hypothesis on the level: v >= v0, where v0 is the least level such that, at v0 and at every level above it up to 5,
  the goal test's predicted number of empty segments (Poisson, from the HEURISTIC density below) is below 0.05.
  v0 is fixed by the goal test of this session and not by the test.
- What it would prove: ZAL(v) gives bandOpen v (TZF with (d)); at unboundedly many v, twinUnb (item (f)). It proves no
  rung of the levelFree chain.
- Breaking instance: a level v >= v0 and an origin o <= N/8 whose zone segment holds no column with both members
  deep at v.
- Its goal test (run this session, `session167b.py`), and what it decides, written first:
  - The count: at v = 1..5, the aligned columns in the union of the zone segments o <= N/8, and among them the twin
    columns (TZF with (d) says the two counts are equal: a check), and the aligned columns in Z(v, 1).
  - The estimate (HEURISTIC, Hardy-Littlewood in the class 6 * 3^v dividing p + 1): an aligned column in a zone is a
    twin column, so a column w carries one with chance about 12 C_2 / (ln N w)^2 = 7.92 / (ln N w)^2. lambda(v, o) is
    the sum over Z(v, o); the predicted number of empty segments at v is the sum over o of exp(-lambda(v, o)).
  - Decides: if the zone holds no aligned column at some v <= 5, or the zone's count falls with v, or the estimate
    misses the zone's count by more than a factor 3 at v = 4 or 5, ZAL is aimed at nothing and the next session does
    not run it. Otherwise v0 is read from the predicted empties and the next session runs ZAL at v0..5.
  - The per-segment counts are not printed this session.

## 4. K110: the band step in the kernel (`proofs/LineSK110Tooth.lean`)

Every statement of the target held as written; none needed a corrected form. The file imports `LineSK109Window`, sits in
`namespace LineS`, and holds 23 theorems and 3 definitions, all general (every v). No instance and no table.

| item | kernel name | statement (N = 6 * 3^v, F = N - 1) |
|---|---|---|
| (a) | `deep_two` | `deep v m`, 1 < abs(m) < F^3, m not prime: m = p c, p and c prime, N divides p -+ 1 and c -+ 1 |
| helpers of (a) | `deep_dvd`, `deep_odd`, `deep_six` | a divisor of a deep number is deep; a deep number is odd; a deep number is +-1 mod N |
| (b) first half | `toothP_comp` | toothP v w: N w + 1 is not prime |
| (b) second half (TT+) | `toothP_of_deep` | w >= 1, N w + 1 deep at v, below F^3, not prime: toothP v w |
| (c) first half | `toothM_comp` | toothM v w: N w - 1 is not prime |
| (c) second half (TT-) | `toothM_of_deep` | w >= 1, N w - 1 deep at v, below F^3, not prime: toothM v w |
| the class of a product | `toothP_alg`, `toothM_alg`, `pm_form`, `abs_class`, `prime_abs_two`, `N_not_dvd_two`, `int_not_prime_mul`, `six_pow_ge` | two numbers +-1 mod N >= 6 with product N w + 1 have the same sign, with product N w - 1 opposite signs; the tooth equation follows |
| (d) | `band_cert` | w >= 1, both members deep at v, N w + 1 < F^3, w on no tooth: `sinkCol (3^v * w)` |
| (e) | `band_conv`, `prime_deep` | `sinkCol (3^v * w)`, w >= 1: both members deep at v and w on no tooth |
| TZF | `tooth_strip`, `zone_twin` | a tooth lies within o + 1 of its origin o N (o = a b >= 1); an aligned column below F^3 outside every strip is a twin column |
| (f) | `bandOpen`, `band_open_iff`, `band_twin_unb` | the definition as in S166 section 6; bandOpen v iff a twin column y >= 1 with 3^v dividing y and both members in (F^2, F^3); bandOpen at unboundedly many v gives `twinUnb` |

The proofs, in the machine's words:
- (a) The least prime factor q of an all-deep m is at least F (`deep_floor`, K89). If m is not prime, its cofactor c is
  above 1 and below F^3 / F = F^2, and c is all-deep, so c is prime (`gear_free_prime`, K86). Each prime factor is
  +-1 mod 3^(v+1) and odd, so +-1 mod 2 * 3^(v+1) = N.
- (b), (c) Write the two primes as a N + e1 and b N + e2 with a, b >= 1 (each is at least 2 and +-1 mod N). Their product
  is N (abN + e2 a + e1 b) + e1 e2. Against N w + 1 the signs agree (else N divides 2); against N w - 1 they differ.
  Cancelling N gives the tooth.
- (d) If p+ were composite it would sit on a p+ tooth (b), and likewise p- (c). So both are prime.
- (e) A prime member p of a twin column of level >= v has 3^(v+1) dividing p -+ 1 = 6y, so it is deep at v; a tooth
  would make it composite.
- TZF: a + b <= a b + 1 because (a - 1)(b - 1) >= 0, and |b - a| <= a b + 1.
- (f) band_open_iff is (d) one way and (e) the other. band_twin_unb: a twin column of level >= v has size >= 3^v
  (`deep_size`, K105), and 3^v exceeds every bound (`nat_lt_three_pow`, K83).

Build: one build with `lean --threads=1 -o` (LEAN_PATH read from `lake env`, the S148 build script). The first build
stopped at two `generalize` lines (the literal 6 * 3^v was read as a natural number); with `(6 : ℤ) * 3 ^ v` the
second build was clean, with no warning and no `sorry`. The audit is in section 4.1.

### 4.1 Audit

`LineSAxioms.lean` now imports `LineSK110Tooth` and prints the axioms of its 23 theorems (scratchpad script
`s167_audit.py`; output `session167_axioms.txt`, 1441 lines). 0 lines with `sorryAx`. Every K110 theorem depends on
`propext`, `Classical.choice`, `Quot.sound` at most (`deep_dvd`: `propext` only). The joint import of all line-S files
built, so no K110 name clashes with an earlier file.

## 5. The consequence (item 4)

**What bandOpen v says** (`band_open_iff`, K110). bandOpen v holds iff there is a twin column y >= 1 with 3^v dividing
y and F_v^2 < 6y - 1, 6y + 1 < F_v^3.
- Proof, one way: a w as in bandOpen v gives `sinkCol (3^v w)` by (d).
- The other way: a twin column y = 3^v w of level >= v has both members deep at v and w on no tooth by (e); the band
  bounds are the same numbers.

So in the band the aligned columns off both teeth are exactly the twin columns of level >= v, column by column. That is
the manager's table read through the kernel (32, 180, 1029, 5934, 38967 at v = 1..5 in both columns).

bandOpen v at unboundedly many v gives twinUnb (`band_twin_unb`). It asks more than twinUnb: twin pairs with
6 * 3^v dividing p + 1 and both members between F_v^2 and F_v^3, at unboundedly many v.

| statement | status before | status now |
|---|---|---|
| TT (the teeth of an all-deep member below F_v^3) | WRITTEN (S148 section 2.3), MEASURED (0 exceptions on 46579 aligned columns) | PROVED, K110 `toothP_comp`, `toothP_of_deep`, `toothM_comp`, `toothM_of_deep` |
| the band certificate | WRITTEN (S166 section 6) | PROVED, K110 `band_cert`, `band_conv` |
| TZF (teeth inside the strips; aligned and outside every strip gives a twin column) | new | PROVED, K110 `tooth_strip`, `zone_twin` |
| bandOpen v | OPEN | OPEN; MEASURED at v = 1..5 (the manager's table: 32, 180, 1029, 5934, 38967 columns) |
| bandOpen v at unboundedly many v gives twinUnb | WRITTEN (S166 section 6) | PROVED, K110 `band_twin_unb` |
| bandOpen v at unboundedly many v | OPEN | OPEN, next test: ZAL (section 6) |

Prior art, one line: in base N a band member reads N^2 o + N f +- 1, and the tooth condition is that f^2 - 4o (for p+)
or f^2 + 4o (for p-) is a square: this is the Brillhart-Lehmer-Selfridge test with a factored part N above the cube
root (1975, Theorem 5).

## 6. DT2: refutation, counterpoint, adjudication (item 5)

**DT2** (S166 section 6): no aligned column of level v in the band has both members on a tooth. **FALSE AS STATED** at
v = 1, 2, 3, on the four columns of section 1 (gate: section 2). It holds at v = 4 and 5 (0 of 6037, 0 of 39195).

**DSO, the law of the double strike** (PROVED, written here; K50-K110 do not state it). Let w be on a p+ tooth (a, b, e)
and a p- tooth (c, d), with both members in the band (F^2, F^3).
- (i) The origins differ by at most 1: |a b - c d| <= 1, and (a b - c d) N = (d - c) - e (a + b).
  - Proof. The two tooth equations give the identity. Each factor of a band member is at least F, so the other is
    below F^3 / F = F^2: from c N + 1 < F^2, c <= N - 3; from d N - 1 < F^2, d <= N - 2; so |d - c| <= N - 3. From
    (aN - 1)(bN - 1) <= p+ < N^3, a b < N + (a + b)/N, and with a + b <= a b + 1 this gives a + b <= N + 2. So the
    right side has absolute value at most 2N - 1 < 2N.
- (ii) Equal origins are right triangles. If a b = c d = o, put s = d - c = e (a + b). Then s^2 - 4o = (a - b)^2 and
  s^2 + 4o = (c + d)^2. With X = c + d and Y = |a - b|: X^2 - Y^2 = 8o and X^2 + Y^2 = 2 s^2, so (X + Y)/2 and (X - Y)/2
  are the legs of a right triangle with hypotenuse |s| and area o. Conversely every integer right triangle (legs
  l1 > l2, hypotenuse h, area o) gives a = (h - l1 + l2)/2, b = (h + l1 - l2)/2, c = (l1 + l2 - h)/2,
  d = (l1 + l2 + h)/2 with a b = c d = o and a + b = d - c = h: the column w = o N + h is on both teeth at every level.
  Its mirror about the origin, w = o N - h, is on both teeth as well (S168 correction, from the manager's check):
  (aN - 1)(bN - 1) = N(oN - h) + 1 and (dN + 1)(cN - 1) = N(oN - h) - 1. So each triangle gives two double
  positions at every level.
  - The 3-4-5 triangle: w = 6N + 5, p+ = (2N + 1)(3N + 1), p- = (N + 1)(6N - 1).
  - The 5-12-13 triangle: w = 30N + 13, p+ = (3N + 1)(10N + 1), p- = (2N + 1)(15N - 1). This is the column 14697 at
    v = 2 (109, 809, 163, 541 all prime). At v = 3, 4, 5 one of the four factors is composite (gate, section 4 of
    `session167a_out.txt`: 325 = 5^2 * 13; 973 = 7 * 139; 4375 = 5^4 * 7).
- (iii) Origins one apart: a b - c d = +-1 and (d - c) - e (a + b) = +-N. These positions depend on N (the columns 660,
  17640, 629370).
- Prior art, one line: the equal-origin case is the congruum (x^2 - n and x^2 + n both squares, n = 4o), Fibonacci.

**Counterpoint.** DT2 holds at v = 4 and 5 on every aligned column, and the manager's table shows the double strikes
falling: 1, 2, 1, 0, 0.

**Adjudication.** DT2 stays FALSE AS STATED. DSO locates every double strike: two positions per right triangle at
every level, oN + h and its mirror oN - h (equal origins; mirror added in S168), plus positions one origin apart that depend on N. A position strikes both members of an
aligned column exactly when its four factors aN +- 1, bN +- 1, cN + 1, dN - 1 are prime. These are four numbers of the
form k * 3^v +- 1; nothing in the machine keeps them from being prime together (v = 2 has one such family). So DT2
holding at v = 4, 5 is the rarity of four primes at once, and no law. DT2 is a step of no rung: `band_cert` and
`zone_twin` read the teeth one member at a time. What a law excluding double strikes would need: a reason why the four
factors of a triangle position cannot all be prime; none is on the record, and v = 2 refutes it for the 5-12-13
triangle.

## 6a. The next statement (item 6)

(Section 3.2 numbered it section 6; it is here. Section 3.2 wrote the name as ZSA; it was renamed ZAL after the
register check, because ZS is a law on the record (C34). The statement is unchanged.)

**ZAL (zone segments hold aligned columns).** N = 6 * 3^v. Zone segment Z(v, o) = {w : oN + o + 1 < w < (o + 1)N - o - 2}.
For every v >= v0 and every o with 1 <= o <= floor(N/8): Z(v, o) holds a column w whose two members N w -+ 1 are deep at
v. v0 = 3, fixed by the goal test below as pre-registered.

- What it is, in the machine's words. The teeth of the band are confined to the strips |w - oN| <= o + 1 around the
  origins (TZF, K110). Between two strips the deep gears cannot strike an aligned member, and the non-deep gears are
  excluded by alignment. So an aligned column in a zone segment is a twin column by construction (`zone_twin`). ZAL says
  the alignment lands in every zone segment of the first eighth of the band. This is the owner's frame: an alignment of
  the two legs (K108: a tower point on y's double tooth) at a place where nothing can block it.
- Chain rung or exact statement it would prove: ZAL(v) gives bandOpen v (`zone_twin`, `band_open_iff`); at unboundedly
  many v, twinUnb (`band_twin_unb`). It proves no rung of the levelFree chain.
- Kernel laws that bear on it: K110 `zone_twin`, `tooth_strip`, `band_cert`, `band_open_iff`, `band_twin_unb`; K108
  `tooth_glue_iff` (aligned iff a tower point on the double tooth); K94 `aligned_iff_deep`, `aligned_three`; K85
  `prime_floor`. K50-K110 do not decide it.
- Filter verdict (section 12): **P1, pass in statement.** The step that produces the pair is depth read below F_v^3 with
  the position off the strips (`zone_twin`): the window certificate, extended by K107 and K110. The existence of an
  aligned column in each segment is the open input; no input on the record supplies it.
- Why this test, read from the record:
  - 22b(i) asked for the rule of the teeth's gaps from the origin: TZF answers it (offsets +-(a + b), +-(b - a) from oN,
    inside |f| <= o + 1, and the same at every level in the coordinates (o, f)).
  - 22b(ii) asked for a law placing an aligned column off every tooth: the zone segments are where that holds by
    construction.
  - 37-ii(ii) asked for an aligned band column whose cofactors carry no deep gear: in a zone segment no aligned member
    has a two-factor form.
  - 41-ii(ii), DT2: answered (section 6; DSO). 22a(i): the tower's own columns do not carry depth at the higher level
    (FALSE AS STATED at b = 6), so ZAL reads the aligned columns of every base, not the tower points alone.
- **Its goal test** (run, `session167b.py`; pre-registered in section 3.2). What it decides, first: the zone holds
  aligned columns at every v = 1..5, every one of them is a twin column (0 exceptions, the TZF check), the count grows
  (5, 21, 148, 860, 5135), and the estimate matches it within a factor 1.2 at every level. So ZAL is aimed at something,
  and v0 = 3.

| v | N | segments (o <= N/8) | zone columns | aligned in zone | twin in zone | aligned, not twin | aligned in Z(v, 1) | Z(v, 1) columns | estimate in zone | measured / estimate | min lambda | predicted empty segments |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 18 | 2 | 22 | 5 | 5 | 0 | 2 | 12 | 4.3 | 1.17 | 1.77 | 0.251 |
| 2 | 54 | 6 | 258 | 21 | 21 | 0 | 6 | 48 | 24.3 | 0.86 | 3.10 | 0.134 |
| 3 | 162 | 20 | 2740 | 148 | 148 | 0 | 12 | 156 | 144.8 | 1.02 | 5.37 | 0.0302 |
| 4 | 486 | 60 | 25260 | 860 | 860 | 0 | 19 | 480 | 842.9 | 1.02 | 10.57 | 0.000301 |
| 5 | 1458 | 182 | 231322 | 5135 | 5135 | 0 | 48 | 1452 | 5263.5 | 0.98 | 22.08 | 4.8 * 10^(-9) |

- The estimate is HEURISTIC (Hardy-Littlewood, 12 C_2 / (ln N w)^2 per column); its smallest segment mean grows from 1.8
  at v = 1 to 22 at v = 5, so the predicted empty segments fall from 0.25 to 5 * 10^(-9).
- **The structural test, pre-registered for the next session** (not run here): ZAL at v = 3, 4, 5, every o <= N/8.
  Prediction: 0 empty segments at each of the three levels. Breaking instance: a level v in 3..5 and an origin
  o <= N/8 whose segment Z(v, o) holds no column with both members deep at v. If it breaks, the child is the empty
  segment itself: its columns' non-deep strikers, read as residues against the origin o N.

## 7. Mechanism, constraints, shadow

**Mechanism.**
- An all-deep member m = N w +- 1 below F^3 has prime factors +-1 mod N, each at least F. Three of them would exceed
  F^3, so m is a prime or a product of two (K110 (a)).
- In base N a product of two reads N^2 o + N f + e1 e2 with origin o = a b and offset f = e2 a + e1 b; |f| <= o + 1.
  So composites can sit only in the strips around the origins, at the offsets +-(a + b), +-(b - a), and those offsets
  are the same at every level (the divisor pattern of o).
- Alignment removes every non-deep gear of every size. Outside the strips no deep gear can strike. So an aligned
  column outside the strips is a twin column (`zone_twin`); inside a strip it is a twin column exactly when w misses the
  offsets of its origin with prime factors (`band_cert`).
- A double strike is a position on two teeth: by DSO its origins are equal (a right triangle with hypotenuse the offset
  and area the origin, at every level) or one apart.

**Constraints the next statement must respect.**
- K110 (all of it), K107 to K109, C16, C17, C23 to C25.
- `band_open_iff`: a producer of bandOpen produces twin pairs with 6 * 3^v dividing p + 1 between F_v^2 and F_v^3.
- DSO: double strikes exist at every level (the triangle positions); no step may assume one member of an aligned band
  column is prime.
- WCV (S166): no step may need a twin window point of A_v at v >= 5 found by size.
- The section 12 filter.

**The shadow.** The aligned set read in the coordinates (o, f) of the band, against the strips: where the alignments
land between the strips, and what makes a run of columns between two strips carry no alignment. Behind it, the
producer: a tower point on y's double tooth (K108) with y in a zone segment.

## 8. Laws and scorecard

| name | statement | status |
|---|---|---|
| K110 (a)-(f) | section 4 | PROVED, kernel `LineSK110Tooth` |
| TZF | teeth inside the strips; aligned outside every strip gives a twin column | PROVED, K110 `tooth_strip`, `zone_twin`; check: 0 exceptions on 6169 aligned zone columns at v = 1..5 |
| DSO | double strikes: origins within 1 in the band; equal origins are right triangles (two positions per triangle at every level, oN +- h; mirror added in S168) | PROVED (written, section 6) |
| DT2 | no aligned band column has both members on a tooth | FALSE AS STATED at v = 1, 2, 3 (four columns); holds at v = 4, 5 on the manager's table |
| bandOpen at unboundedly many v | as in S166 section 6 | OPEN; MEASURED at v = 1..5; next test ZAL |
| ZAL | every zone segment o <= N/8 holds an aligned column of level v, v >= 3 | OPEN; goal test passed; the pre-registered test held at v = 3, 4, 5 on the manager's check (section 9) |

| pre-registered | outcome |
|---|---|
| (a) to (f) true as written | held: all proved as written, no corrected form needed |
| TZF true | held: proved; 0 exceptions on the gate's teeth at v = 1 and on the 6169 aligned zone columns |
| band_open_iff true | held: proved |
| ZAL goal test: aimed at something unless the zone is empty, falls, or the estimate is off by a factor 3 at v = 4, 5 | held: counts 5, 21, 148, 860, 5135; ratios 0.98 to 1.17; v0 = 3 |

## 9. Record (S168): the manager's independent check of S167

What the manager checked independently:
- S167 is committed and pushed (e3f0756).
- `proofs/LineSK110Tooth.lean` rebuilt alone on one thread: exit 0, empty log; the olean written from that build.
- The manager's own audit of the 23 names: propext, Classical.choice and Quot.sound at most (`deep_dvd`: propext
  only). `LineSAxioms.lean` rebuilt: 1441 lines, 0 sorryAx, identical to `session167_axioms.txt`.
- Every statement of the file read: (a) to (f) are the statements of the brief; `tooth_strip` and `zone_twin` are as
  reported.
- The manager's own script reproduces:
  - DSO (i) on every band position lying on a p+ tooth and a p- tooth (formal factors, primality not asked): 4, 9 and
    23 positions at v = 1, 2, 3. The origins never differ by more than 1 (equal on 2, 6, 18 pairs of teeth; one apart
    on 2, 3, 5). No tooth lies outside its strip.
  - The zone table: zone columns 22, 258, 2740, 25260, 231322; aligned 5, 21, 148, 860, 5135, all twin columns;
    aligned in Z(v, 1): 2, 6, 12, 19, 48; the estimates 4.3, 24.3, 144.8, 842.9, 5263.5. Every zone column lies
    outside the strip of every origin.
  - The 5-12-13 position at v = 1..5: all four factors prime at v = 2 only.

What the manager did not check: the predicted numbers of empty segments, the two scripts line by line, and the proof
of DSO beyond reading it.

ZAL's pre-registered test (section 6a), answered by the manager's check and not rerun here:
- Empty segments at v = 1..5: 0, 0, 0, 0, 0, on 2, 6, 20, 60 and 182 segments.
- Aligned columns per segment, fewest and most: 2 and 3; 2 and 6; 4 and 12; 6 and 28; 15 and 49.
- At v = 3, per segment o = 1..20: 12, 11, 11, 7, 5, 10, 6, 8, 4, 11, 5, 7, 7, 5, 5, 4, 7, 5, 7, 11.
- ZAL held at v = 3, 4, 5 as pre-registered (0 empty segments). ZAL stays OPEN for every v.

The mirror-position correction to DSO (ii) (applied in sections 0, 6 and 8):
- A right triangle gives two double positions at every level, w = oN + h and its mirror about the origin, w = oN - h.
  With a, b, c, d as in section 6: (aN - 1)(bN - 1) = N(oN - h) + 1 and (dN + 1)(cN - 1) = N(oN - h) - 1.
- The manager checked the four identities for the triangles 3-4-5, 5-12-13, 8-15-17, 7-24-25, 20-21-29 and 12-35-37.
- At v = 1..5 the positions 6N + 5, 6N - 5 and 30N - 13 have a composite factor at every level; 30N + 13 has four
  prime factors at v = 2 only.
