# Session 130, line S: the located part alone, at one base

Parent: session 129 (`session129.md`). Its stop object W_j(n) has two parts: a located part (a small prime factor of the
legs exists) and a coupling part (that factor's column partner is prime). This session works the located part by
itself, with no twin condition in it.

Notation: N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
- A **window row** of base n at level j is a prime p with p | T^j(6n) -+ 1 and p < F_j^2.
- **Loc(n)** is the set of levels j >= 1 at which n has a window row.
- The **located statement** for n: Loc(n) is unbounded.

## 0. Record points from the check of session 129

- The peer rebuilt LineSK90Base (exit 0, 175 lines, 10 theorems, 1 definition) and the audit through K90
  (1140 lines, 0 errors). The counts were reproduced, and H1 had 0 exceptions on bases 1..60, levels 0..7.
- **D1 is FALSE AS STATED.** D1: every leg pair of a base n >= 1 at a level j >= 1 has a prime factor below F_j^2.
  - Instances:
    - base 14, level 1: 592451 and 592453 are both prime, and F_1^2 = 289;
    - base 15, level 1: 728729 and 728731 are both prime;
    - base 9, level 2: 1440883 * 2701307447 and the prime 3892267978155703, with F_2^2 = 2809.
  - On bases 1..40 and levels 1..8, 80 of the 320 leg pairs have no prime factor below F_j^2.
  - Counterpoint: D1 was posed as the test of a located part that might be forced by construction; one base at one
    level missing is not the located statement failing.
  - Adjudication: D1 quantified over every level, so it is FALSE AS STATED. The located part is restated here with the
    weaker quantifier, unboundedly many levels (Loc(n) unbounded).
  - The miss rate, 1/4, matches exp(-2 ln 2) = 1/4. That figure comes from the measured 2 * 3^j row classes at each
    prime p = +-1 mod N_j below F_j^2. The figure is a check on the construction.
- **The aligned list was partial.** The pair 17, 19 at scale 1 also sits on bases 8, 9, 21, 29, 30, 46, 47, 55, 59.
- **Integer bases.** `rows_crt`, `finite_rows` and `window_finite` state an integer base n, not n >= 1. A positive base
  follows at once: shift n by a multiple of the modulus, which `row_class` allows. This session's kernel file states
  and proves the positive form (`finite_rows_pos`).

## 1. Pre-registration

### 1.1 Theory

Write 6n = u + 1/u modulo p, with u in F_p* (the split side, when 36n^2 - 4 is a square mod p) or in the norm-one
torus of F_(p^2) (the torus side).
- T^j(6n) = u^(3^j) + u^(-3^j).
- p | T^j(6n) - 1 iff ord(u) = 2 * 3^(j+1); p | T^j(6n) + 1 iff ord(u) = 3^(j+1). These are `order_law_N` and
  `order_law_N'` (K58).
- So the level at which p is a row is j = v_3(ord u) - 1, and p is a row at some level exactly when ord(u) is
  3^e or 2 * 3^e with e >= 1 (level >= 1: e >= 2; `level_row_classify`, K58).

**Count.** In a cyclic group of order p -+ 1 divisible by 3^(j+1):
- there are 2 * 3^j elements of order 3^(j+1) and 2 * 3^j of order 2 * 3^(j+1);
- u and 1/u give the same x, so that is 2 * 3^j values of x, that is, of n mod p.

**Floor primes.** Take p = N_j - 1. Then p + 1 = 2 * 3^(j+1) and p - 1 has no factor 3.
- Every u on the torus side other than +-1 has order 3^e or 2 * 3^e with 1 <= e <= j + 1. So it is a row at exactly
  one level, e - 1, in 0..j.
- On the split side the order has no factor 3, so it is never a row.
- For p = N_j + 1 the sides exchange.
- p is a window row at level k <= j iff p < F_k^2, which holds iff j <= 2k + 1.

### 1.2 Statements, with what K50-K90 decide first

| id | statement | K50-K90 | prediction |
|---|---|---|---|
| N1 | p is a window row of n at level j iff ord(u) in {3^(j+1), 2 * 3^(j+1)} and p < F_j^2; at some level iff ord(u) = 3^e or 2 * 3^e, e >= 2, and p < F_(e-1)^2 | decided: `order_law_N`, `order_law_N'`, `level_row_classify` (K58); the window bound is arithmetic | PROVED (`window_order`, a wrapper) |
| N2 | for p >= 5 with 3^(j+1) \| p -+ 1, exactly 2 * 3^j classes of n mod p make p a row at level exactly j | not as a count | holds (written: the order count above). It is a count, a check on the construction, so it is not put in the kernel as a step. Check: 0 exceptions |
| N3 | floor primes p = N_j -+ 1: which bases, at which level, at which levels a window row | the side is decided by `gate_character` (K61: for a row, 36n^2 - 4 is a square iff p = 1 mod 3); the cap on the level is `gate_depth` | PROVED: `floor_cap` (rows only at levels <= j), `floor_side` (N_j - 1 rows on the torus side only, N_j + 1 on the split side only), `floor_window` (window at level k iff j <= 2k + 1). Completeness (every torus-side class other than +-2 is a row at some level 0..j): written, and checked |
| N4 | certFree n gives Loc(n) unbounded; and Loc(n) unbounded for every n >= 1 | first half: not stated, follows from `certRow`; second half: not decided | first half PROVED (`cert_loc`). Second half OPEN, with no law in K50-K90 deciding it |

### 1.3 Computed predictions (Part 2), each able to fail

Bases n = 1..12, levels j = 1..8. The candidates tried are p = N_j * c + s, s = +-1, in [F_j, F_j^2), prime.

- **C1.** Every base 1..12 has a window row at level 1. The peer's list of bases with none at scale 1 starts at 14.
- **C2.** (n, j) = (9, 2) has none.
- **C3.** The number of pairs with none, out of 96, lies in [14, 34]. Heuristic 24.
- **C4.** When a floor prime N_j -+ 1 is a row of n at level j, it is the least window row there; N_j - 1 comes first
  when both are. This is forced by depth, so it checks the script.
- **C5.** N2 has 0 exceptions: at every prime 5 <= p < 20000 and every k <= 5 with 3^(k+1) | p -+ 1, there are exactly
  2 * 3^k classes at level exactly k.
- **C6.** N3 has 0 exceptions at every floor prime with j <= 8:
  - the row classes at levels 0..j are exactly the classes on the correct side, other than x = +-2;
  - level k holds 2 * 3^k of them;
  - the window levels are exactly j <= 2k + 1.

### 1.4 Scorecard

| id | prediction | result |
|---|---|---|
| N1 | PROVED (window_order) | PROVED, `window_order` |
| N2 | holds; 0 exceptions | holds (written); 0 exceptions in 3371 (p, k) |
| N3 | PROVED (floor_cap, floor_side, floor_window); completeness checked | PROVED as predicted; completeness 0 exceptions at all 11 floor primes with j <= 8 (9 of scales 1..8, plus 5 and 7 at scale 0) |
| N4 | cert_loc PROVED; Loc(n) unbounded OPEN | `cert_loc` PROVED; Loc(n) unbounded OPEN |
| C1 | no base 1..12 without a level-1 window row | held |
| C2 | (9, 2) none | held |
| C3 | none-count in [14, 34] | held: 21 |
| C4 | floor prime row is the least window row | held: 32 of 32 pairs (base, level); the 34 of the first record counted (base, level, prime) (correction, session 131) |
| C5 | 0 exceptions | held: 0 in 3371 |
| C6 | 0 exceptions | held: 0 at 11 floor primes (scales 0..8; 9 at scales 1..8) |

## 2. Results

### 2.1 Kernel: LineSK91Floor

The file imports LineSK90Base. It has 144 lines, 2 definitions (`winRow`, `locFree`) and 7 theorems. The first build
failed on one rewrite: `pow_mul` was used where `pow_mul'` was needed. The second build was clean. The audit through
K91 has 1147 lines, 0 errors and 0 sorryAx, and all 7 theorems use the three standard axioms.

| statement | theorems |
|---|---|
| N1 | `window_order`: q is a window row at level k iff orderOf u is 2 * 3^(k+1) or 3^(k+1), and q < F_k^2 |
| N3 | `floor_cap`: a floor prime q = 6 * 3^j + eps is a row only at levels k <= j. `floor_side`: when q is a row at some level and does not divide X^2 - 4, X^2 - 4 is a square mod q iff eps = 1, so N_j - 1 serves the torus side and N_j + 1 the split side. `floor_window`: 6 * 3^j + eps < F_k^2 iff j <= 2k + 1 |
| N4 | `cert_row_win`, `cert_loc`: certFree n gives locFree n |
| record | `finite_rows_pos`: the base of `finite_rows` can be taken >= 1 |

### 2.2 The decisions

- **N1. PROVED.** p is a window row of n at level j iff ord(u) is 3^(j+1) or 2 * 3^(j+1), and p < F_j^2.
  - At some level: iff ord(u) = 3^e or 2 * 3^e with e >= 2, and p < F_(e-1)^2. The level is e - 1.
  - In words: u lies in the {2,3}-torsion of its group with 2-part at most 2, and p lies below the window bound of the
    level that the 3-part of ord(u) names.
- **N2. Holds for every prime p >= 5 with 3^(j+1) | p -+ 1.**
  - Proof: the group holding u is cyclic of order p - 1 (split side) or p + 1 (torus side), and only one of the two is
    divisible by 3. It has 2 * 3^j elements of order 3^(j+1) and 2 * 3^j of order 2 * 3^(j+1); u and 1/u give one x.
  - So there are 3^j classes of x per leg and 2 * 3^j in all, and x = 6n is a bijection on classes mod p.
  - Check: 0 exceptions in 3371 pairs (p, k), p < 20000, k <= 5.
- **N3. Floor primes, decided.** Take p = N_j - 1 prime.
  - Every base class with 6n on the torus side, other than 6n = +-2, is a row at exactly one level k in 0..j. That
    level is v_3(ord u) - 1, and level k holds 2 * 3^k classes.
  - Split-side classes are never rows.
  - p is a window row at level k iff j <= 2k + 1. So the floor prime of scale j is a window-row candidate at levels
    ceil((j - 1)/2) .. j.
  - For p = N_j + 1 the sides exchange.
  - Kernel: `floor_cap`, `floor_side`, `floor_window`. Completeness, that every correct-side class is a row, is
    written: the torus has order 2 * 3^(j+1), so every u other than +-1 has order 3^e or 2 * 3^e. Check: 0 exceptions
    at the 11 floor primes with j <= 8. Convention: "11" counts scales 0..8 (5 and 7 are the floor primes of scale 0); the floor primes of scales 1..8 number 9, and all 9 are among them.
  - Floor primes for j = 1..12: 17, 19 (j = 1); 53; 163; 487; 1459; 4373; 13121; 39367; none at j = 9 and 10; 1062881
    (j = 11); none at j = 12.
- **N4.** certFree n gives Loc(n) unbounded: PROVED (`cert_loc`). "Loc(n) is unbounded for every n >= 1" is not
  decided by K50-K90 or K91, and it is OPEN.

### 2.3 Part 2: the least window row of bases 1..12 at levels 1..8 (session130b_out.txt, in full)

Each entry is p = N_j * c + s; "none" means no window row. Candidates: 19, 43, 107, 245, 649, 1611, 4357, 11700 primes
per level.

| n | j=1 | j=2 | j=3 | j=4 | j=5 | j=6 | j=7 | j=8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 197 = 18*11-1 | 53 = 54*1-1 | 487 = 162*3+1 | none | 4373 = 1458*3-1 | none | 39367 = 13122*3+1 | none |
| 2 | 19 = 18*1+1 | 53 = 54*1-1 | none | 487 = 486*1+1 | 1459 = 1458*1+1 | 21871 = 4374*5+1 | 13121 = 13122*1-1 | 215961877 = 39366*5486+1 |
| 3 | 53 = 18*3-1 | 2269 = 54*42+1 | none | 1459 = 486*3+1 | 1277209 = 1458*876+1 | 52489 = 4374*12+1 | none | 2716253 = 39366*69-1 |
| 4 | 17 = 18*1-1 | 109 = 54*2+1 | 163 = 162*1+1 | 487 = 486*1+1 | 2917 = 1458*2+1 | 8747 = 4374*2-1 | none | 472393 = 39366*12+1 |
| 5 | 17 = 18*1-1 | 53 = 54*1-1 | 163 = 162*1+1 | none | none | 87481 = 4374*20+1 | 13121 = 13122*1-1 | 39367 = 39366*1+1 |
| 6 | 89 = 18*5-1 | 53 = 54*1-1 | 1619 = 162*10-1 | 4373 = 486*9-1 | 2917 = 1458*2+1 | 8747 = 4374*2-1 | 144341 = 13122*11-1 | 866053 = 39366*22+1 |
| 7 | 37 = 18*2+1 | 487 = 54*9+1 | none | 91369 = 486*188+1 | 4373 = 1458*3-1 | none | 39367 = 13122*3+1 | 314927 = 39366*8-1 |
| 8 | 17 = 18*1-1 | 53 = 54*1-1 | 647 = 162*4-1 | 50543 = 486*104-1 | 1459 = 1458*1+1 | 87481 = 4374*20+1 | 13121 = 13122*1-1 | 39367 = 39366*1+1 |
| 9 | 17 = 18*1-1 | none | none | 8747 = 486*18-1 | none | 4373 = 4374*1-1 | 13121 = 13122*1-1 | 12479023 = 39366*317+1 |
| 10 | 19 = 18*1+1 | 53 = 54*1-1 | none | 487 = 486*1+1 | 2917 = 1458*2+1 | none | none | 39367 = 39366*1+1 |
| 11 | 19 = 18*1+1 | none | none | 3889 = 486*8+1 | 88937 = 1458*61-1 | 17497 = 4374*4+1 | 13121 = 13122*1-1 | 936123481 = 39366*23780+1 |
| 12 | 17 = 18*1-1 | 53 = 54*1-1 | 4861 = 162*30+1 | none | 1459 = 1458*1+1 | 8747 = 4374*2-1 | none | 46766807 = 39366*1188-1 |

- **None:** 21 of 96 pairs. By level: 0, 2, 6, 3, 2, 3, 4, 1.
- **Floor primes:**
  - Correction (session 131, from the check by the peer): in 32 pairs (base, level) a floor prime of the same scale is a row at level j, and in all 32 the least window row is a same-scale floor prime (C4). The first record said "in 34 cases ... each time it is the least"; 34 counts triples (base, level, prime), and at level 1 the bases 8 and 9 have both 17 and 19 as rows, where 19 is a row and not the least. C4 as pre-registered ("N_j - 1 comes first when both are") holds.
  - Floor primes of a higher scale also appear as least rows at lower levels, exactly in the range of `floor_window`:
    39367 (scale 8) at level 7 for bases 1 and 7; 4373 (scale 6) at level 4 for base 6 and level 5 for bases 1 and 7;
    487 (scale 4) at level 3 for base 1 and level 2 for base 7; 1459 (scale 5) at level 4 for base 3; 53 (scale 2) at level 1 for base 3 (added in session 131). As (base, level, prime, scale): (1, 3, 487, 4), (1, 5, 4373, 6), (1, 7, 39367, 8), (3, 1, 53, 2), (3, 4, 1459, 5), (6, 4, 4373, 6), (7, 2, 487, 4), (7, 5, 4373, 6), (7, 7, 39367, 8).
- **Cofactors:** the least row has c <= 3 in 47 of the 75 entries that have one.

## 3. Mechanism (Part 3)

**What supplies a window row.**
- The class of the base at the prime: n mod p must lie in the 2 * 3^j classes of N2. Equivalently, the point u of 6n
  at p lies in the {2,3}-torsion with 3-part exactly 3^(j+1).
- The cofactor c in p = N_j c + s fixes the depth of p:
  - 3 not dividing c gives depth exactly j, and level j is p's top level;
  - 3 | c gives a deeper prime, which can serve this level or higher ones.
  - c < F_j^2 / N_j keeps p in the window.
- Floor primes are c = 1. They are the smallest primes of their depth. Through `floor_window`, the floor prime of
  scale j reaches down to level ceil((j - 1)/2).

**What is absent when there is none.** At every prime p = +-1 mod N_j below F_j^2, the point u_p(6n) has either a
prime-to-6 part in its order, or a 3-part other than 3^(j+1).

**Two consecutive levels.** A window row at level j through p and at level j + 1 through p' needs:
- p != p' (H1, `row_once`);
- n mod p in R_j(p) and n mod p' in R_(j+1)(p').

These are two conditions at two different primes, and the Chinese remainder step joins any such pair. Nothing in the
construction derives the second from the first. Read through the orbit, the second is "T^j(6n) mod p' is a level-1
row point", while the first is "T^j(6n) = +-1 mod p".

## 4. The converging question (Part 4)

No law in K50-K91 puts a window row at unboundedly many levels of one base. The three routes, by statement:
- **Floor primes.**
  - Each floor prime is a row of the base at exactly one level, v_3(ord u) - 1, and only on its own side
    (`floor_side`).
  - It is a window row for that base iff that level is at least ceil((j - 1)/2).
  - This route needs infinitely many floor primes 2 * 3^(j+1) -+ 1, an open question with no law in the construction
    (prior art: primes of the form k * 3^m -+ 1, the Proth/Riesel line). Even with them, it needs the side and the
    3-part to fall right for the fixed base.
- **A map on cofactors.** A prime serves one level of a base (`row_once`). The map c -> c/3 keeps the prime and moves
  its depth, so it serves another base. No map sends a level-j row of n to a level-(j+1) row of n.
- **The return of K84.** `tower_return` fixes one prime, and window rows at growing levels need primes >= F_j.

**The exact object that stops it.**
- With 6n = eps_n + 1/eps_n, eps_n = 3n + sqrt(9n^2 - 1) is a unit of the real quadratic field Q(sqrt(9n^2 - 1)).
- Level j is in Loc(n) iff some prime p < F_j^2 sees the reduction of eps_n with order 3^(j+1) or 2 * 3^(j+1).
  Equivalently, the cyclotomic factors Phi_(3^(j+1)) and Phi_(2*3^(j+1)) of the Lucas sequence of eps_n have a prime
  factor below (2 * 3^(j+1) - 1)^2.
- So the located statement for n is: the Lucas sequence of eps_n has a primitive prime divisor of index 3^e or
  2 * 3^e below the square of the index, for infinitely many e.
- Prior art: primitive divisors of Lucas sequences (Zsigmondy, Bang, Stewart). Large primitive divisors are known; a
  small one below the index squared along a fixed index tower is the open form here.
- The coupling part of the box is then this located statement plus "that divisor's column partner is prime".

**Next test: completeness at the floor, in the kernel.**
- Statement FC: for a floor prime p = N_j - 1 (or N_j + 1) and every X with X^2 - 4 a non-square (or a nonzero
  square) mod p, p divides T^k(X) - 1 or T^k(X) + 1 for exactly one k in 0..j.
- It is written and checked here: 0 exceptions at 11 floor primes. It can fail in the kernel only through a gap in the
  torus-order argument.
- With FC, the floor route for one base reduces to two named inputs:
  - floor primes at infinitely many scales;
  - the 3-part of the order of eps_n at them, which is the cubic part of the side law.

## 5. Counterpoints and adjudications

1. **D1** (section 0): recorded FALSE AS STATED with three instances; the located part is restated with "unboundedly
   many levels".
2. **N2 outside the kernel.**
   - Counterpoint: a statement decided for every prime should be in the kernel.
   - Adjudication: N2 is a count. By the standing rule, counts are checks on a built construction and are not steps of
     the argument. Its written proof is complete and its check has 0 exceptions. The order law it rests on is in the
     kernel (K58, `window_order`).
3. **The floor route.**
   - Counterpoint: the table shows floor primes as least rows in 32 pairs (base, level), so the floor primes look like the supply.
   - Adjudication: they are the first candidates by size, which is why they lead when they serve (C4 is forced by
     depth). They serve a fixed base at one level each and exist only at some scales (none at j = 9, 10, 12). The
     route is recorded with its two open inputs, not as a law.
4. **N3 completeness.**
   - Counterpoint: completeness is written, not kernel.
   - Adjudication: it is recorded as written with its check, and it is the next test (FC), to be proved in the kernel.

## 6. Laws (session 130)

- L91.1 (N1): window row at level j iff ord(u) in {3^(j+1), 2 * 3^(j+1)} and p < F_j^2. PROVED, `window_order`.
- L91.2 (N2): 2 * 3^j classes at level exactly j, at every prime with 3^(j+1) | p -+ 1. Written; MEASURED with
  0 exceptions.
- L91.3 (N3): a floor prime of scale j is a row only at levels <= j (`floor_cap`), only on its own side (`floor_side`),
  and a window row exactly at levels k with j <= 2k + 1 (`floor_window`). PROVED. Completeness: written, MEASURED with
  0 exceptions.
- L91.4 (N4): certFree n gives locFree n. PROVED, `cert_loc`.
- L91.5: the base of `finite_rows` can be taken >= 1. PROVED, `finite_rows_pos`.
- FALSE AS STATED: D1 (base 14, level 1).

## 7. Open items

- OPEN: Loc(n) unbounded for every n >= 1 (the located statement), and the coupling part.
- OPEN: FC in the kernel (next test).
- OPEN: floor primes at infinitely many scales.

## 8. Files

- `C:/dev/primes/proofs/LineSK91Floor.lean`.
- `session130_axioms.txt` (1147 lines, 0 errors).
- `session130b.py` and `session130b_out.txt`: floor scales 1..12; the least-window-row table; C4; C5; C6. The primality
  of candidates is by sympy `isprime`, complete for these sizes.
