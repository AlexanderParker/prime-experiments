# Session 125, line S: the window of the regime as the machine's fields

Parent: session 124 (the certificate regime, K85; stop object: the tooth pairs of the gears below F_j on the column
coordinate w = y / 3^j). The brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 0. Points for the record from the session-124 check

- D4 as first written is FALSE AS STATED. The intended statement ("divides a leg of level j") is D4', which is
  `regime_twin_iff` (K85).
- Two statements in session124.md 2.4 are not proved in either direction:
  - "F2 does not give certFree";
  - "F3 does not give the base-free regime form".
  The row 21944359 at n = 1, k = 6 shows only that that row is not a regime row. It does not show a base where F2 holds
  and certFree fails. Both are recorded here as OPEN in both directions, and session124.md is corrected the same way.

## 1. Pre-registration (written before the kernel file and before any computation)

Notation:
- N_j = 6 * 3^j, the modulus of the column at scale j. F_j = N_j - 1. For y = 3^j w the members are
  |1 - 6y| = N_j w - 1 (the left member, 5 mod 6) and 1 + 6y = N_j w + 1 (the right member).
- W_j: the columns w >= 1 with 6y + 1 < F_j^2.
- A gear is a prime p with 5 <= p < F_j.
- The column w is open at scale j if no gear divides either member.

### 1.1 Theory

- The window. 6y + 1 = N_j w + 1 < (N_j - 1)^2 iff N_j w < N_j (N_j - 2) iff w < N_j - 2. So W_j = {1, ..., F_j - 2},
  exactly. The window has F_j - 2 columns, and the gears run up to F_j - 1. It is a segment sieved by gears up to its
  own length.
- B1 (the bridge).
  - If w is open, every prime factor of either member is >= F_j, since 2 and 3 never divide a member. A member is
    below F_j^2, so it is prime.
  - Conversely, a prime member is at least F_j (K83 `col_floor`), so no gear divides it.
  - Together with K85 `regime_twin_iff`: open iff both members divide legs of level j of some bases.
- B3 (the phase law).
  - Gear p strikes the left member at w = N_j^(-1) mod p and the right member at w = -N_j^(-1) mod p. This is a tooth
    pair symmetric about the origin w = 0; the mirror w -> -w exchanges the members.
  - From scale j to j + 1, N_(j+1) = 3 N_j, so the pair is multiplied by 3^(-1) mod p.
  - The pair returns (as a set) after s scales iff 3^s = +-1 mod p. With 3^s = -1 the two teeth exchange members.
    The pair with its member labels returns iff 3^s = 1 mod p, at the latest after p - 1 scales (Fermat).
  - Against K84: the K84 return is the order of 3 acting on exponents mod d -+ 1 (on the 3-free parts A, B), the tower
    acting on u. The tooth return is the order of 3 acting on residues mod p, in (Z/p)*/{+-1}. Different groups;
    neither period divides the other in general (d = 17: K84 least period 4; tooth pair period 8, since 3^8 = -1 mod
    17).
- B2 (the scale step).
  - The column w of scale j + 1 is the column 3w of scale j, the same y.
  - F_(j+1) = 3 F_j + 2, so W_(j+1) = {1, ..., 3 F_j}. In scale-j coordinates this is the multiples of 3 in
    [3, 9 F_j], a window about nine times W_j, read on every third column.
  - The gears p < F_j are already in place: their teeth at scale j + 1 are their scale-j teeth pulled back by w -> 3w.
    The joining gears are F_j <= p < 3 F_j + 2.
  - The old gears miss a column of scale j + 1 iff every prime factor of both members is >= F_j. A member is below
    F_(j+1)^2 = (3 F_j + 2)^2 <= F_j^3 (for F_j >= 11). So it is then prime or a product of exactly two primes >= F_j.
    The joining gears close exactly the second kind.
  - An open column of scale j with 3 | w is open at scale j + 1 as w / 3 (carried; the same twin pair). An open column
    of scale j + 1 with 3w <= F_j - 2 is a carried column. Every other open column of scale j + 1 is new: 3w lies
    beyond the old window.

### 1.2 Statements, with the kernel status first

- B1. Kernel status: not decided by K50-K85 (K85 has the witness side, `regime_twin_iff`; the strike side, "no gear
  below F_j divides", does not appear). Prediction: holds; to be PROVED (`bridge`).
- B2.
  - Kernel status: not decided.
  - Prediction, to be PROVED: the window `window_eq` (6 * 3^j w + 1 < F_j^2 iff w < F_j - 1); `floor_succ`
    (F_(j+1) = 3 F_j + 2); `strike_step` (gear p strikes w at scale j + 1 iff it strikes 3w at scale j); `three_free`
    (a number below (3F + 2)^2, F >= 11, with every prime factor >= F has no factorization into three factors >= 2).
- B3.
  - Kernel status: not decided.
  - Prediction, to be PROVED: `tooth_return` (3^s = eps mod p gives the strikes at scale j + s at w equal to the
    strikes at scale j at eps * w); `tooth_fermat` (p | 3^(p-1) - 1, so every gear's pair returns within p - 1 scales).
  - The exact least return ord+-(3 mod p) is MEASURED in the field output.

### 1.3 Predictions for the fields (part 2) and the scale step (part 3)

- Window: W_j = {1, ..., F_j - 2} for j = 1..5 (15, 51, 159, 483, 1455 columns).
- Open columns = twin columns of session 124: 6, 8, 14, 26 for j = 1..4. For j = 5 the number is not known in advance
  and no count is predicted.
- Scale step, exact: the open columns of scale j + 1 are the w in {1, ..., 3 F_j} such that
  (a) no old gear (p < F_j) strikes 3w at scale j, extended periodically, and
  (b) no joining gear (F_j <= p < F_(j+1)) strikes w at scale j + 1.
  Predicted 0 exceptions for j = 1..4.
- Carried open columns (open at j with 3 | w): 2, 4, 2, 9 for j -> j + 1 = 1->2, 2->3, 3->4, 4->5 (the twin columns
  with v_3(y) > j of session 124).
- New open columns: 6, 10, 24 for 2, 3, 4. Every new one has 3w > F_j - 2.
- Two-factor law: every column of scale j + 1 that the old gears leave open has both members prime or a product of
  two primes >= F_j. The columns closed only by joining gears are exactly those with such a two-prime member.
  0 exceptions.
- Refutation: any exception to the window, the open = twin identity, the scale-step identity or the two-factor law.

### 1.4 Scorecard

| # | Statement | Prediction | Result |
|---|---|---|---|
| B1 | open iff witnessed | PROVED | PROVED, `bridge` (K86); 0 exceptions on 1455 + 483 + 159 + 51 + 15 columns |
| B2 | window, floor step, strike step, three-free | PROVED | PROVED: `window_eq`, `floor_succ`, `strike_step`, `three_free`, and in addition `open_mono`, `window_carry` |
| B3 | tooth step and return; Fermat bound | PROVED; ord+- MEASURED | PROVED: `tooth_return`, `tooth_fermat`, `offset_tooth`; ord+- printed for all 229 gears below 1457, return check 0 exceptions |
| F | fields j = 1..5; open = twin; 6, 8, 14, 26 | 0 exceptions | held: 6, 8, 14, 26, and 61 at j = 5; 0 exceptions |
| S | scale step identity; carried 2, 4, 2, 9; new 6, 10, 24 | 0 exceptions | held: carried 2, 4, 2, 9; new 6, 10, 24, and 52 at j = 5; 0 exceptions |
| T | two-factor law for old-open columns | 0 exceptions | held, 0 exceptions on 16 + 24 + 45 + 90 old-open columns; now PROVED (section 3.2) |

## 2. Results

### 2.1 The kernel file, LineSK86Window (17 theorems, 1 definition, 226 lines)

It imports LineSK85Regime. The audit through K86 has 1088 lines, 0 errors, and 0 sorryAx. Ten of the new theorems
use the three standard axioms. Seven use fewer: `small_not_dvd`, `offset_tooth`, `floor_succ`, `strike_step`,
`tooth_return`, `square_column` and `floor_column`.

- `gear_free_prime`: if 1 < |m| < F^2 and every prime factor of m is at least F, then m is prime.
- `member_floor`: if 3^j | y and y != 0, both members are at least F_j in absolute value.
- `colOpen F y` (definition): no prime p with 5 <= p < F divides 1 - 6y or 1 + 6y.
- `small_not_dvd`: 2 and 3 divide neither member.
- `bridge` (B1): let y != 0, 3^j | y, with both members below F_j^2. Then colOpen F_j y holds iff both members divide
  level-j legs of some bases.
- `prime_big_not_dvd`: a prime m with |m| >= F has no prime factor below F.
- `open_mono`: a column open below F' is open below every F <= F'.
- `window_carry`: a column open at scale j with 3^(j+1) | y is open at scale j + 1.
- `offset_tooth`: a gear p = N - c divides N w - s iff it divides c w - s.
- `window_eq`: 6 * 3^j w + 1 < F_j^2 iff w < F_j - 1.
- `floor_succ`: F_(j+1) = 3 F_j + 2.
- `strike_step`: p | N_(j+1) w - s iff p | N_j (3w) - s.
- `three_free`: if F >= 11, |m| < (3F + 2)^2, and every prime factor of m is at least F, then m has no
  factorization into three factors >= 2.
- `square_column`, `square_column_not_prime`: if N_j w = M^2, the left member is (M - 1)(M + 1), and for |M| >= 3 it
  is not prime.
- `floor_column`: at scale j + 1 the column w = 2 * 3^j has left member F_j (F_j + 2).
- `tooth_return`: if p | 3^s - eps, then p strikes w at scale j + s iff it strikes eps w at scale j.
- `tooth_fermat`: p | 3^(p-1) - 1 for every gear p.

### 2.2 The fields (session125b.py, session125b_out.txt, 485 KB)

Every field is printed in full. Each gear has one row: its teeth (signed residues), ord+-(3 mod p) with its sign,
ord(3 mod p), and one character per column (`.` no strike, `L` left member, `R` right member). Each column line
gives the first gear that strikes it, the member struck, and the tooth residue r with its turn m, where
w = r + m p; or else OPEN with the twin pair.

| j | N_j | F_j | W_j | gears | open columns |
|---|---|---|---|---|---|
| 1 | 18 | 17 | 1..15 | 4 (5..13) | 6: 1, 4, 6, 10, 11, 15 |
| 2 | 54 | 53 | 1..51 | 13 (5..47) | 8: 2, 5, 8, 15, 30, 37, 42, 48 |
| 3 | 162 | 161 | 1..159 | 35 (5..157) | 14: 5, 10, 14, 16, 25, 31, 44, 60, 65, 86, 101, 109, 129, 130 |
| 4 | 486 | 485 | 1..483 | 90 (5..479) | 26: 20, 43, 55, 67, 87, 113, 118, 132, 143, 168, 188, 210, 223, 227, 230, 263, 288, 322, 350, 363, 370, 378, 427, 438, 470, 477 |
| 5 | 1458 | 1457 | 1..1455 | 229 (5..1453) | 61: 29, 44, 56, 70, 96, 121, 126, 146, 159, 239, 246, 265, 274, 324, 364, 379, 391, 415, 440, 456, 491, 496, 554, 575, 594, 595, 609, 664, 666, 730, 749, 784, 796, 811, 814, 831, 855, 874, 875, 876, 884, 919, 940, 950, 964, 974, 1094, 1100, 1139, 1140, 1156, 1170, 1266, 1309, 1314, 1331, 1349, 1360, 1379, 1400, 1416 |

The scale-1 field in full:

```
p=5  | L 2 R -2 | ord+- 2 (-1) ord 4 | .LR...LR...LR..
p=7  | L 2 R -2 | ord+- 3 (-1) ord 6 | .L..R...L..R...
p=11 | L -3 R 3 | ord+- 5 (+1) ord 5 | ..R....L.....R.
p=13 | L -5 R 5 | ord+- 3 (+1) ord 3 | ....R..L.......
open: 1 (17, 19), 4 (71, 73), 6 (107, 109), 10 (179, 181), 11 (197, 199), 15 (269, 271)
```

Checks, all with 0 exceptions:
- the window is exactly 1..F_j - 2;
- open iff both members are prime (B1);
- each tooth pair returns as a set after ord+-(3 mod p) scales, with the members exchanged when the sign is -1.

### 2.3 The scale step (session125b_out.txt, section "scale steps")

| j -> j+1 | joining gears | old-open columns | open at j + 1 | carried (w at j -> w/3) | new |
|---|---|---|---|---|---|
| 1 -> 2 | 17..47 (9) | 16 | 8 | (6, 2), (15, 5) | 8, 15, 30, 37, 42, 48 |
| 2 -> 3 | 53..157 (22) | 24 | 14 | (15, 5), (30, 10), (42, 14), (48, 16) | 25, 31, 44, 60, 65, 86, 101, 109, 129, 130 |
| 3 -> 4 | 163..479 (55) | 45 | 26 | (60, 20), (129, 43) | 24 columns |
| 4 -> 5 | 487..1453 (139) | 90 | 61 | (87, 29), (132, 44), (168, 56), (210, 70), (288, 96), (363, 121), (378, 126), (438, 146), (477, 159) | 52 columns |

The rule "the old gears miss 3w at scale j, and the joining gears miss w at scale j + 1" gives the open columns of
scale j + 1 exactly: 0 exceptions at each step. Every old-open column is listed with both member factorizations
and the joining gears that strike it. For example, at 1 -> 2:

- w = 13: 703 = 19 * 37, closed by 19 and 37;
- w = 27: 1457 = 31 * 47, closed by 31 and 47;
- w = 28: 1513 = 17 * 89, closed by 17 only, since 89 lies above F_2.

Every member of an old-open column is a prime or a product of two primes >= F_j. A column is closed by a joining
gear exactly when one of its members is such a product (0 exceptions in 175 columns).

### 2.4 B3 against K84 (session125c.py, session125c_out.txt)

For the 229 gears 5 <= p < 1457, compare the tooth pair return s = ord+-(3 mod p) with the K84 period
P = lcm(ord+-(3 mod A), ord+-(3 mod B)), where A and B are the 3-free parts of p - 1 and p + 1:

| relation | gears |
|---|---|
| s = P | 2 (13, 37) |
| s divides P | 22 |
| P divides s | 4 |
| neither divides the other | 201 |

Examples: p = 17 gives s = 8, P = 4; p = 19 gives s = 9, P = 4; p = 41 gives s = 4, P = 12.

The offset law checked on every gear, column and member for j = 1..5: 0 exceptions.

### 2.5 Scale intervals of the twin pairs (session125c_out.txt, part 3)

A twin pair 6y -+ 1 is an open column at scale j exactly for the j in [j0(y), v3(y)]. Here j0(y) is the least j with
6y + 1 < F_j^2.

Every pair open at some scale 1..5 is listed with its interval. The longest intervals:

| y | pair | scales |
|---|---|---|
| 78732 = 4 * 3^9 | 472391, 472393 | 5..9 |
| 30618 = 2 * 7 * 3^7 | 183707, 183709 | 4..7 |
| 144342 = 2 * 11 * 3^8 | 866051, 866053 | 5..8 |

## 3. Mechanism

### 3.1 The window is a segment sieved up to its own length

The window W_j is the segment 1..F_j - 2 (`window_eq`). The gears run up to F_j - 1. Gear p strikes the left member
at its tooth t_p = N_j^(-1) mod p and the right member at -t_p. The pair is symmetric about the origin w = 0, and the
mirror w -> -w exchanges the members.

By `offset_tooth`, the gear p = N_j - c strikes w exactly where p | c w -+ 1. Its teeth in 1..p - 1 are the points
(k p +- 1)/c, for the k in 0..c - 1 that make them integers. So the top gears (small c) strike on the grid of
fractions k/c of their own period. Their offsets from the grid points k p / c are +-1/c.

A column is open exactly when both members are prime (`bridge` with `regime_twin_iff`). In the regime, then, the
strike side (gears below the floor) and the witness side (legs of level j) are one condition.

### 3.2 The scale step

1. Same y. Column w of scale j + 1 is column 3w of scale j (`strike_step`). The window of scale j + 1 is 1..3 F_j
   (`floor_succ`); in scale-j coordinates it is the multiples of 3 up to 9 F_j.
2. The old gears keep their teeth: a scale-j tooth t gives the scale-(j+1) tooth t / 3 mod p. The pair returns after
   ord+-(3 mod p) scales, and every gear returns within p - 1 scales (`tooth_return`, `tooth_fermat`).
3. The carry (`window_carry`). An open column with 3 | w goes to w / 3 at scale j + 1 and stays open. Its members are
   primes at least F_(j+1) (`member_floor`), so no joining gear can strike it. The joining gears are never tied to a
   carried column.
4. Open columns of scale j + 1 inside the old window are exactly the carried ones (`open_mono`). Every other open
   column of scale j + 1 has 3w > F_j - 2: it is new.
5. What the joining gears close. Take a column of scale j + 1 that the old gears miss. Each member has all its prime
   factors >= F_j and lies below F_(j+1)^2 = (3 F_j + 2)^2. By `three_free` it is a prime or a product of two primes
   p <= p'. In the second case p^2 <= p p' < F_(j+1)^2, so F_j <= p < F_(j+1): p is a joining gear.
   So a joining gear closes an old-open column exactly when it is the smaller factor of a two-prime member. This is
   PROVED, and the measured 0-exception law of 2.3 is this statement.
6. The joining gear's offset from the new modulus is c = N_(j+1) - p, with 0 < c <= 2 N_j + 1. Its teeth are where
   p | c w -+ 1 (`offset_tooth`).
7. Forced closures, tied to the construction:
   - Square columns: N_j w = M^2 makes the left member (M - 1)(M + 1), which is never open
     (`square_column_not_prime`). There are 2, 2, 8, 8 and 26 such columns in W_1..W_5, and none is open.
   - The floor column: at scale j + 1 the column 2 * 3^j has left member F_j (F_j + 2) (`floor_column`). Its smaller
     factor is the floor itself, so it is struck by the first joining gear when F_j is prime, and by an old gear
     otherwise.

### 3.3 The tooth return against the K84 return

The two returns are actions of the same 3 on different groups:
- the tooth return is tripling of N_j mod p, in (Z/p)*/{+-1};
- K84 is cubing on the torus of order p -+ 1, which acts on exponents mod A and B.

Of the 229 gears, 2 have equal periods, 26 have one period dividing the other, and 201 have neither.

## 4. The converging question

### 4.1 No fixed column stays open at unboundedly many scales

Take a twin pair y. By `bridge` it is open at scale j iff 3^j | y and 6y + 1 < F_j^2 (with `window_carry` and
`open_mono` for the step). So its open scales are the interval [j0(y), v3(y)], which is finite. This is PROVED. The
longest measured interval is 5 scales (y = 4 * 3^9).

A law that keeps one column open at unboundedly many scales does not exist in the fixed-y coordinate. In the fixed-w
coordinate the column is a different pair at each scale (6 * 3^j w -+ 1). For a fixed w nothing is proved in either direction (corrected in session 126; the peer's scan to scale 40 finds w = 5 open at scales 2, 3 and 21).

### 4.2 What the question becomes

The converging statement is: for every j, the gears below F_j do not strike every column of W_j. By `bridge`, that
is: for every j there is a twin pair y with 3^j | y and 6y + 1 < F_j^2. Each such pair gives a certRow at level j
(K85), and the pairs are distinct because y >= 3^j.

The box at one base is then reached through K85 `cert_level` once these rows sit at one base. That is the part
still to be built: the base of the witness leg is free in `bridge`.

### 4.3 The exact object that stops it, and the next test

**The stop object.** It is the covering of the segment 1..F_j - 2 by the tooth pairs +-N_j^(-1) mod p, for the gears
5 <= p < F_j. Read on members, a column is closed exactly when a member is a product p m with 5 <= p <= m and
p m = -+1 mod N_j. So the gear class a mod N_j pairs with the cofactor class -+a^(-1) mod N_j. This inverse-class
pairing on (Z/N_j)* is the object. Left and right members are its two mirror classes, -1 and +1.

**The next test** (structural: maps, not counts).
- The scale step N_(j+1) = 3 N_j lifts each class mod N_j to three classes mod N_(j+1).
- Pre-register: the pairs (a, -+a^(-1)) that close columns at scale j + 1 are lifts of pairs that close columns of the
  nine-fold extended window at scale j. The only new pairs are those with a joining-gear member. Test this exactly
  on j = 1..4.
- Then read which lifts the construction forces, on the owner's mirror-walk view. A left-leg class and a right-leg
  class are mirror images under a -> -a. The question is whether the lifts of a pair are forced to land on both
  mirrors at the same scale.

**Prior art.** For a single member, existence in the class 1 mod N below N^2 is the least prime in an arithmetic
progression (Linnik) at exponent 2.

## 5. Counterpoints and adjudications

There were no refutations this session. Every pre-registered prediction held. Two points are adjudicated:

1. **Is the open-column rule just the sieve restated?**
   - Counterpoint: "old gears on 3w plus joining gears on w" is the definition of a sieve to F_(j+1).
   - Adjudication: the rule is definitional (PROVED by `strike_step`). The content of the step is that the joining
     gears act only as the smaller factor of a two-prime member, and never on a carried column. Both are PROVED
     (3.2 items 3 and 5).
2. **Does the finite scale interval end the converging line?**
   - Counterpoint: 4.1 says no column persists, so the converging law cannot be about columns.
   - Adjudication: it moves the law from columns to the existence of an open column at each scale (4.2). Its object
     is the inverse-class pairing (4.3), which does carry from scale to scale through the lift.

## 6. Laws (session 125)

- L86.1, the bridge: open iff witnessed at level j. PROVED, `bridge`.
- L86.2, the window: W_j = 1..F_j - 2 and F_(j+1) = 3 F_j + 2. PROVED, `window_eq`, `floor_succ`.
- L86.3, the carry: open with 3 | w implies open at the next scale; inside the old window the new open columns are
  exactly the carried ones. PROVED, `window_carry`, `open_mono`.
- L86.4, the two-factor law: old-open members are primes or products of two primes >= F_j, the smaller one a joining
  gear. PROVED, `three_free` (K86) with the last step `small_factor` (K87, session 126); 0 exceptions on 175 columns.
- L86.5, the tooth law: the teeth are +-N_j^(-1) mod p; they divide by 3 at each scale; the pair returns after
  ord+-(3 mod p) scales, at most p - 1. PROVED, `tooth_return`, `tooth_fermat`.
- L86.6, the offset law: gear N - c strikes where p | c w -+ 1. PROVED, `offset_tooth`.
- L86.7, forced closures: the square columns and the floor column. PROVED, `square_column_not_prime`,
  `floor_column`.
- L86.8, the scale interval: a twin pair is open exactly on [j0(y), v3(y)]. PROVED from L86.1.
- MEASURED: open counts 6, 8, 14, 26, 61 (j = 1..5); the tooth return against the K84 return, with 201 of 229
  unrelated.

## 7. Open items

- OPEN: the inverse-class pairing lift (4.3), pre-registered as the next test.
- OPEN: one base. `bridge` leaves the witness base free; the box needs the rows at one base (K85 `cert_level`).
- OPEN in both directions: F2 against certFree, and F3 against the base-free regime form (section 0).
- Closed here: B1, B2 and B3 as stated in the brief.

## 8. Files

- `C:/dev/primes/proofs/LineSK86Window.lean`.
- `session125_axioms.txt` (1088 lines, 0 errors).
- `session125b.py` / `session125b_out.txt` (the fields and the scale step, 485 KB).
- `session125c.py` / `session125c_out.txt` (B3 against K84, the offset check, the scale intervals).
