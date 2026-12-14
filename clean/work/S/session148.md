# Session 148, line S: the shared centre 6y, with the factored part read from the walk

Child of S147 (`session147.md`, idea 16a). Date: 2026-12-14.

Notation:
- A landing is y = 3^v * w with v = v_3(y) (level v); w is prime to 3.
- N = N_v = 2 * 3^(v+1) is the tower factor; F_v = N - 1.
- The members are p+ = 6y + 1 = N w + 1 and p- = 6y - 1 = N w - 1. Their shared centre is 6y = N w.
- A member is all-deep at v when every prime factor of it is +-1 mod N. A divisor of a level-v leg is all-deep at v:
  each of its primes divides the leg (`gate_depth`, K59; `prime_floor`, K85).

## 1. The certificate, stated (item 1)

**N - 1 form, for p+.** Write p+ - 1 = 6y = F R, with F fully factored.
- Pocklington witnesses: for each prime q of F, an a_q with a_q^(p+ - 1) = 1 mod p+ and
  gcd(a_q^((p+ - 1)/q) - 1, p+) = 1. Then every prime factor of p+ is 1 mod F.
- Cube-root form: if moreover F^3 > p+, write p+ = c2 F^2 + c1 F + 1 (base F). Then p+ is prime iff c1^2 - 4 c2 is not
  a square.

**N + 1 form, for p-.** Write p- + 1 = 6y = F R.
- Lucas witnesses: for each prime q of F, a Lucas sequence (P, Q) with discriminant D, (D / p-) = -1,
  U_(p- + 1) = 0 mod p- and gcd(U_((p- + 1)/q), p-) = 1. Then every prime factor r of p- is (D / r) mod F.
- Cube-root form: the same digit test with the sign of the linear term read from the factor classes.

**What the tower supplies, and the form used here.**
- At a base n' with the member dividing T^v(6n') -+ 1, put x = 6n' mod the member, and let alpha be a root of
  X^2 - x X + 1. Then alpha^(3^v) + alpha^(-3^v) = T^v(x) = +-1.
- So alpha has exact order 2 * 3^(v+1) (value +1) or 3^(v+1) (value -1) modulo every prime factor of the member:
  - Let m be the order. The order of alpha^(3^v) is 6 or 3, and it equals m / gcd(m, 3^v).
  - That forces m = 2 * 3^(v+1) or m = 3^(v+1).
- alpha is one Lucas element, and it serves both members at once.
- It certifies F = N only, and only up to sign: every prime factor is +-1 mod N, and alpha lies in F_r or in the
  norm-1 subgroup of F_{r^2} depending on the factor r. This is the mixed N^2 - 1 form.
- The cube-root test for a member all-deep at v therefore reads (derived in section 2.3):
  - (TT+) p+ = N w + 1, all-deep, below F_v^3: composite iff w = a b N + e (a + b) for some a, b >= 1, e = +-1.
  - (TT-) p- = N w - 1, all-deep, below F_v^3: composite iff w = a b N + (b - a) for some a, b >= 1.
  - Read as offsets from the origin a b N: p+ is struck at the offsets +-(a + b), p- at the offsets +-(b - a). For
    one pair (a, b), the two members' teeth sit 2a apart, the mirror of one factor b N + e to b N - e.

Prior art: Brillhart, Lehmer and Selfridge 1975 (the N - 1 and N + 1 cube-root theorems, and their combined N^2 - 1
form).

## 2. The factored part the walk supplies (item 2), defined before computing

### 2.1 F(y)

F(y) = N * F_W(y).
- N = 2 * 3^(v+1) is supplied by the tower: the element alpha at a base n' whose level-v leg the member divides.
- F_W(y) is the product of the full powers q^(v_q(w)) over the odd primes q of w that divide a member 6x -+ 1 of some
  column x on a shortest walk to y (union over all shortest walks, cap 400). This is the brief's reading of "what the
  walk reads".
- The 2-part of w beyond 2^1 is not in F(y): no member is even, and alpha's order holds 2^1 only.

### 2.2 Witnesses (item 3)

A witness counts as supplied when the construction forces its order, not when it is found by search. Any element
mod a prime serves by chance; that is a search, not a supply. Sources named:
- (W1) The tower element alpha at a base n' in S+(p) or S-(p) (BS, S147). Forced order 2 * 3^(v+1) or 3^(v+1). It
  supplies N. The base is named by the walk when n' is:
  - (W1a) the tree's own base n;
  - (W1b) the base of a level-v tower point on the walk (S147 readings);
  - (W1c) CHANGE OF READING, flagged: a column x of a shortest walk, taken itself as a base, i.e. x mod p in
    S+(p) or S-(p);
  - (W1d) CHANGE OF READING, flagged: the column of the return member's cofactor c = M / d (M the return column's
    member that d divides), taken as a base.
- (W2) The step element. The walk enters y through d, where d divides 6 x_r -+ 1 at the return column x_r. Then
  6 x_r = +-1 mod d, so the root of X^2 - 6 x_r X + 1 mod d has forced order 6 or 3. It supplies 6 only. It is the
  level-0 leg: d divides T^0(6 x_r) -+ 1.
  - For the other member p', 6 x_r mod p' is not forced; read whether it is +-1.
- (W3) For an odd prime q of F_W(y): the walk reads q as a factor of a different integer (a member of a walk column).
  That gives no residue modulo the landing member. Supplied: none, unless a source above has order divisible by q.

The landing member d (the one the walk enters through) and the other member p' are read separately.

### 2.3 The general step behind the cube-root form

CR2 (to be put in the kernel as `regime_two`): a divisor m of a level-k leg with 1 < |m| < F_k^3 that is not prime
is a product p * c of two primes, each dividing the leg.

Proof:
- Take a prime factor p of m. Then |p| >= F_k (`prime_floor`), so |c| = |m| / |p| < F_k^2.
- c divides the leg, and |c| > 1, since otherwise m = +-p would be prime.
- So c is prime (`regime_prime`).

TT+ and TT- follow:
- Each prime is +-1 mod 3^(v+1) (`leg_class`) and odd, so it is +-1 mod N.
- In the band, an all-deep composite member has exactly two prime factors, since three would be >= F_v^3. Write
  them aN + e and bN + e' with a, b >= 1.
- p+ = 1 mod N forces e' = e; p- = -1 mod N forces e' = -e. Expand.

## 3. Pre-registration (before computing)

| id | statement (exact hypothesis) | decided by K50-K106? | breaking instance |
|---|---|---|---|
| CR2 | k >= 0; m divides T^k(6n) - 1 or T^k(6n) + 1; 1 < \|m\| < F_k^3; m not prime. Then m = p c with p, c prime, each dividing the same leg | no; K85 has the case \|m\| < F_k^2 only. Proved here as K107 `regime_two` | a leg divisor below F_k^3 with three prime factors, or with a non-prime cofactor |
| TT | v = 1, 2; y = 3^v w > 0; member p = N w +- 1 all-deep at v, below F_v^3. Then p is composite iff w lies on its teeth (TT+ for p+, TT- for p-) | the leg-divisor form from K107 with `leg_class`; the all-deep form is written (section 2.3) | an all-deep member in the band that is prime with w on its teeth, or composite with w off them |
| FW | at a landing y of a shortest walk, every odd prime of w divides a member of a column on a shortest walk to y | no | a landing with an odd prime of w on no walk member. Prediction: FALSE AS STATED (the brief's data: 612 has 17) |
| CW | for a landing y of level v of R_k(n) reached by a shortest walk, both members are certified by the cube-root test with F(y) and supplied witnesses: (i) each member has a W1 base named by the walk (W1a to W1d); (ii) each member lies below F_v^3 (the band of the forced factor N; the W3 primes add nothing without a witness); (iii) w is off both members' teeth | (i) not decided; (ii), (iii) are arithmetic on y | a landing where some member has no named W1 base, or lies above F_v^3 |

**Predictions** (structural; no rates):
- CR2: PROVED in the kernel; the check finds 0 exceptions.
- TT: 0 exceptions on every column of level exactly 1 with y <= 818 and of level exactly 2 with y <= 24812. These are
  the bands F_1^3 = 4913 and F_2^3 = 148877.
- FW: FALSE AS STATED at 612 (17), as the brief computes.
- CW: FALSE AS STATED. Expected breaks:
  - (ii) fails at the four landings above the band: 1668, 1860, 688902, 1871130.
  - (i) fails at some landing in the band: no law puts a walk column in S(p).
  - Where W1c or W1d does name a base, it is a residue coincidence x mod p in S(p) (Sh1), not forced.
  - W2 supplies 6 at d and nothing at p'.
- Control: in-window landings of the 14 gate trees, where P1 already certifies. The same reading is predicted: the
  witness is the base in S(p), and the walk names it only by coincidence.
- What refutes the predictions:
  - one exception to CR2 or TT;
  - CW holding at every landing of the seven and the control.
- Child if CW is FALSE AS STATED as predicted: the second member's base, sought as a tower object tied to the first
  member's base n'_1 through the centre. The question is whether S(p+) and S(p-) are related by a map of the tower
  coordinate, x -> x' with T^v(x') reading the neighbour.

**Wide (before any adjudication):**
- CW and FW at the nearest landings of the 97 level-1 bases of S146 and S147.
- TT over the band.

**Scorecard:** filled in section 5.

## 4. Kernel: K107 `regime_two` (`proofs/LineSK107Band.lean`, importing `LineSK106Cover`)

```
theorem regime_two {m n : ℤ} {k : ℕ} (hm : m ∣ Tc^[k] (6 * n) - 1 ∨ m ∣ Tc^[k] (6 * n) + 1)
    (h1 : 1 < |m|) (h3 : |m| < (6 * 3 ^ k - 1) ^ 3) (hnp : ¬ Prime m) :
    ∃ p c : ℤ, m = p * c ∧ Prime p ∧ Prime c ∧
      (p ∣ Tc^[k] (6 * n) - 1 ∨ p ∣ Tc^[k] (6 * n) + 1) ∧
      (c ∣ Tc^[k] (6 * n) - 1 ∨ c ∣ Tc^[k] (6 * n) + 1)
```

The proof is the one in section 2.3: `Nat.minFac`, `prime_floor`, a size step, then `regime_prime` on the cofactor.
- Build: `lake env lean --threads=1 LineSK107Band.lean`, exit 0, one deprecation warning (`push_neg`).
- Axiom line added to `LineSAxioms.lean`. The session's own audit was stopped by the host for low memory.
- The manager's audit (recorded in `session148_axioms.txt`): `LineS.regime_two` depends on axioms [propext,
  Classical.choice, Quot.sound]. `LineSAxioms.lean` rebuilt: exit 0, 1407 axiom lines, 0 sorryAx, 0 errors.

## 5. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| CR2 | proved; 0 exceptions | K107 `regime_two` built. Check: every composite all-deep member of the band has exactly two prime factors (31 at level 1, 78 at level 2) | PROVED |
| TT | 0 exceptions | 173 all-deep members at level 1 (y <= 818) and 1097 at level 2 (y <= 24812): 0 exceptions. Every composite lies on exactly one tooth (`session148a_tt.txt`, in full) | as predicted |
| FW | FALSE AS STATED at 612 | FALSE at 612 (17), 1668 (139), 1871130 (5, 97, 643), 798 (19), 1860 (31), 688902 (19, 6043); holds only at 192 (w = 64). Wide: holds at 120 of 140 (base, landing) pairs, FALSE at 20 | as predicted |
| CW | FALSE AS STATED; (ii) fails above the band; (i) fails at a band landing | FALSE at all 7 landings. (ii) fails at 1668, 1860, 688902, 1871130. (i) fails at 192 and 798 (no named base for either member) and at 612 (3673 has none). Control: holds at 8 of 19 in-window pairs. Wide: holds at 47 of 140 pairs, FALSE at 93 | as predicted |
| control | witness = a base in S(p), named by the walk only by coincidence | as predicted (section 6.3) | as predicted |

## 6. Results (`session148a.py` -> `session148a_out.txt`, `session148a_tt.txt`, `session148a_wide.txt`)

Every factorization complete (sympy factorint, no cap).

### 6.1 The seven landings

| n | y | v | w | odd primes of w (on a walk member) | F(y) | members in band F_v^3 | d (landed) | other | named W1 base |
|---|---|---|---|---|---|---|---|---|---|
| 232 | 192 | 1 | 64 | none | 18 | yes, yes | 1151 | 1153 | none, none |
| 354 | 612 | 2 | 68 | 17 (no) | 54 | yes, yes | 3671 | 3673 | 3671: W1c column 30132567; 3673: none |
| 354 | 1668 | 1 | 556 | 139 (no) | 18 | no, no | 10007 | 10009 | none, none |
| 2209 | 1871130 | 1 | 623710 | 5, 97, 643 (no) | 18 | no, no | 11226779 | 11226781 | none, none |
| 2628 | 798 | 1 | 266 | 7 (yes), 19 (no) | 126 | yes, yes | 4789 | 4787 | none, none |
| 2224 | 1860 | 1 | 620 | 5 (yes), 31 (no) | 90 | no, no | 11161 | 11159 | none, none |
| 1600 | 688902 | 1 | 229634 | 19, 6043 (no) | 18 | no, no | 4133411 | 4133413 | none, none |

Further readings:
- W2 at d: 6 x_r = +-1 mod d at every walk, by construction (d divides 6 x_r -+ 1). The forced order is 6 or 3, so
  the step supplies the factor 6 and nothing more.
- W2 at the other member: 6 x_r mod p' is never +-1, at any walk read, gate or control.
- W1d (the cofactor column c = M / d): none at the seven. The cofactors are 239, 5, 29, 7 * 43, 83, 379 and 37.
- In the band, F(y) = N alone already satisfies N^3 > p (192, 612, 798), and TT holds: none of the six members
  lies on its teeth.
- Above the band, F(y) = 90 at 1860 would satisfy F(y)^3 > 11161, but its prime 5 has no supplied witness (W3).

### 6.2 Where each witness comes from

| prime of F(y) | member d (entered through) | the other member p' |
|---|---|---|
| 2, 3 at the exponents of 6 | W2, the step element (level-0 leg of the return column) | none |
| 2 * 3^(v+1) (the tower factor N) | W1, a base in S(d): named at 3671 only (W1c, a walk column), otherwise none | W1, a base in S(p'): none named at the seven |
| odd q of F_W (7 at 798, 5 at 1860) | none (W3) | none (W3) |
| the 2-part of w beyond 2 | none | none |

### 6.3 Control: the in-window landings of the 14 gate bases (19 (base, landing) pairs)

P1 already certifies here, since every member is below F_v^2. Its witness is a base in S(p).
- The walk names one for both members at 8 pairs:
  - (2, 2) at 18: W1c column 15232581 for 107 and 109.
  - (368, 1) at 3 and at 12; (746, 1) at 3; (851, 1) at 3; (1451, 1) at 3; (1600, 1) at 3; (2224, 1) at 3.
- At the other 11 pairs it names a base for one member or for neither.
- Every named base is W1c or W1d: a walk column x (or a cofactor column) with x mod p in S(p).
- W1a (the own base) and W1b (a level-v tower point on the walk) never occur.

### 6.4 Wide, level 1 (the 97 bases; 140 (base, landing) pairs; `session148a_wide.txt` in full)

- CW holds at 47 pairs: y = 3 (42), 12 (2), 18, 33, 45. It is FALSE at 93.
- A named W1 base, for either member, occurs only at the landings 3, 12, 18, 33, 45, 135, 270 and 612. The largest
  member carried is 3671.
- No member of a landing above 612 has a named base.
- FW holds at 120 pairs, FALSE at 20. Where it holds, w has no odd prime at all (y = 3, 12, 18 have w = 1, 4, 2) or
  only primes that divide a walk member.

## 7. Mechanism

**The band.**
- In its band, a member all-deep at v is prime or a product of exactly two primes, each +-1 mod N (CR2, K107).
- Writing the factors aN + e and bN + e' turns compositeness into a tooth of w:
  - p+ is struck at abN + e(a + b);
  - p- is struck at abN + (b - a).
- The origin is abN. The two members' teeth from one pair (a, b) sit 2a apart: the factor bN + e mirrored to bN - e.
- So in the band the certificate is "all-deep, and w off its teeth". The window is the case where no tooth exists,
  since every tooth gives a member >= F_v^2.
- This is the cube-root test of BLS read in the tower's coordinate, with the tower element as the one witness.

**Where the walk's certificates come from.**
- Every step of R_k(n) is a divisibility d | 6x -+ 1, that is, d divides a level-0 leg T^0(6x) -+ 1 of the base x.
  So the walk is a chain of level-0 certificates. Each supplies the factor 6, and only for the member it enters
  through.
- The landing needs level-v certificates: each member dividing T^v(6n') -+ 1 for some n'.
- The tower turns a level-0 relation into a level-v one only at a level-v tower point: 6x = T^v(6n') makes
  d | 6x -+ 1 into d | T^v(6n') -+ 1.
- The walk passes no level-v tower point that carries a landing member (S147, W1b: none here either).
- Where a walk column x is itself a base for p (W1c), the event is x mod p in S(p). That is a residue of x modulo the
  member, and no relation of the walk ties x to p: the walk's relations (1 - 6z) | (1 + 6x) are modulo other numbers.
  It is Sh1.
- The odd primes the walk reads (F_W) are factors of other integers. They give no element modulo the landing member,
  so no witness (W3).

So the factored part of the centre that the construction forces is N, and its witness is a base in S(p) for each
member separately. The walk supplies that base for neither member except by residue coincidence. The second
member's base, the step that matters, is supplied nowhere.

## 8. Counterpoints and adjudications

**CW, FALSE AS STATED.**
- Counterpoint: wide, both members have walk-named bases at 47 pairs. So the walk does at times supply the
  certificate.
- Adjudication:
  - Every one of these bases is W1c or W1d, a residue x mod p in S(p) (section 7).
  - They occur only at the landings 3, 12, 18, 33, 45, 135, 270 and 612, members up to 3671, and not at the larger
    landings.
  - The statement asks the walk to supply the certificate at every landing. It does not at 192, 798, 612 (for 3673)
    or the four landings above the band.
- Stands.

**FW, FALSE AS STATED.**
- Counterpoint: in the band F_W is not needed; N alone gives N^3 > p at 192, 612 and 798.
- Adjudication: agreed, and recorded as the band law (TT). F_W matters only above the band, where its primes have no
  supplied witness (W3). FW stands FALSE AS STATED as a statement about the walk; it is not a step of the
  certificate.

**The band as a size condition.**
- Counterpoint: the band F_v^3 is again a size condition, and the route must not require one.
- Adjudication: the band is the reach of one certificate, not a requirement of the route. CR2 extends in the same way
  to F_v^r with at most r - 1 factors and a tooth set for each factor pattern. The open step is the same at every r:
  each member must be all-deep, that is, under a level-v leg.

## 9. What it gives, and the constraints

If CW held at unboundedly many k, it would give deepSink n k with ends certified in the band, then deepFree n,
highSink n and twinUnb, without the window. levelFree n would follow only in the distance-1 case.

It does not hold:
- The kernel gains the band, K107: P1 now reaches F_v^3 with the two-factor side law TT.
- The selection's open step is unchanged and located more sharply: a base in S(p') for the second member, at level v,
  which neither the walk nor the step supplies.

Constraints:
- C16, C17: K107 is the certificate's band.
- C23 and the filter: the band law passes as P1 extended. The W1c hits are Sh1.
- C27: an end exists; the certificate is the question.
- C33: any divisor may be used.
- S147: the return column is never a level-v tower point.

## 10. Laws

| law | statement | status |
|---|---|---|
| CR2 | a divisor of a level-k leg with 1 < \|m\| < F_k^3 that is not prime is a product of two primes, each dividing the leg | PROVED, K107 `regime_two` |
| TT | in the band F_v^3, an all-deep member p+ = Nw + 1 is composite iff w = abN + e(a + b); p- = Nw - 1 iff w = abN + (b - a) (a, b >= 1, e = +-1) | WRITTEN from CR2 and `leg_class`; checked on 1270 all-deep members, 0 exceptions |
| W2 | the walk's entering step supplies, at the landed member d only, an element of forced order 6 or 3 (the level-0 leg of the return column) | PROVED (d divides 6 x_r -+ 1, so 6 x_r = +-1 mod d); at the other member 6 x_r is not +-1 at any walk read (MEASURED) |
| FW | every odd prime of w divides a member of a walk column | FALSE AS STATED: 612 (17) and 5 more of the seven; 20 of 140 wide pairs |
| CW | both members of a landing certified by the cube-root test with F(y) and walk-supplied witnesses | FALSE AS STATED: all seven landings; 93 of 140 wide pairs |

## 11. Open items

- **Next test, the child pre-registered in section 3: the base that carries both members.**
  - A level-v tower point carries both members of y exactly on y's double tooth (K64). Its base classes are the pairs
    of S(p-) x S(p+) modulo p- p+.
  - Read the least such base n'' as a real number against the walk's objects (idea 16b(ii)): the own base n, the
    columns, the return member.
  - Counts if n'' sits at a fixed offset from one of them.
  - Not decided by K50 to K107.
- The r-factor band (F_v^r): the extension of K107 with its tooth sets. It is written as a reading only.
- OWL at k = 2: OPEN (S147).

## 12. Files

- `proofs/LineSK107Band.lean` (K107 `regime_two`), with its olean. `LineSAxioms.lean`: import and axiom line added.
  Audit: the manager's, in `session148_axioms.txt` (the session's own run was stopped for low memory).
- `session148a.py` with outputs `session148a_out.txt` (25 kB), `session148a_tt.txt` (8 kB) and
  `session148a_wide.txt` (10 kB).