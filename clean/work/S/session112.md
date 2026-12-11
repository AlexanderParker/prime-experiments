# Session 112, line S: the self-class progression n' = n + (18n^2 - 2) t

Parent: session 111 (edge reciprocity, K72). Spawned by its next test: on the progression n' = n + 2AB t (AB = 9n^2 - 1)
the half and the first 2-step are fixed; which parts hold for every t, and what carries or breaks the l-th power parts.

Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 1. Pre-registration (written before any computation)

Coordinates. Base n (twin), A = 3n + 1, B = 3n - 1, AB = 9n^2 - 1, x = 6n. Progression n' = n + 2AB t, gears
q' = 6n' + eps' = q + 12AB t with q = 6n + eps' (n's member). u = u_n, u + 1/u = 6n. At q: 6n = -eps', u has order 3
(eps' = 1) or 6 (eps' = -1). Edge at q': ord(u) divides 2 * 3^(a'+1), a' = v_3(n'). Part at a prime l >= 5 of r':
l does not divide ord(u) at q'. 2-part: v_2(ord u) <= 1.

Theory.
(a) The tower lies on the progression. T(x) - x = x(x^2 - 4), so T^k(x) = x mod x^2 - 4 = 4AB for every k (and
D_m(x) = x mod x^2 - 4 for every odd m). With 3 | T^k(6n): T^k(6n) = 6(n + 2AB t_k). The tower map m_k = T^k(6n)/6
(K68) is the progression at t = t_k. At q' = T^k(6n) + eps', 6n's orbit reaches -eps' at level k, ord(u) divides
2 * 3^(k+1), and v_3(m_k) = v_3(n) + k (K68): every part of every shape holds at the tower points. This is what carries
t = 0 forward: the map T itself.
(b) Parity. n odd: AB even, every n' on the progression is odd, so r' is odd and the 2-part is empty. n even: AB odd,
every n' is even (r' even).
(c) n even, t odd: q' = q + 4 mod 8, so (2 | q') = -(2 | q), while (A | q') = (A | q) (4A divides 12AB t). Then
(R | q') = -(R | q) = -1, R = 6n + 2 is a non-square at both gears, and no gear of the progression collects 6n
(K69 `even_gear`). A block for every odd t.
(d) n even, t even: q' = q mod 8AB, so (R | q') = (R | q) = 1 and (L | q') = (L | q) = eps': the first 2-step holds at
both gears for every even t. The reading at q: R = 2 - eps', L = -(2 + eps') mod q.
(e) The Kummer parts off the tower. "u is an l^e-th power at q'" is a Frobenius condition in
F(u^(1/l)) / F, F = Q(sqrt(AB), zeta_l). The progression fixes q' modulo 12AB, which fixes the Frobenius of q' only in
the abelian field of conductor dividing 12AB. The Kummer field is non-abelian over Q. Off the tower points, nothing
fixes these parts.

What the kernel already decides (read first).
- (a): K68 `tc_three_step`, `level_three_exact`, `leg_succ` give the tower and its edge; the tower's residue class
  mod 4AB is not stated.
- (b): not stated (elementary).
- (c), (d): K72 `class_read`, `self_class` give the method; the progression statements are not stated.
- (e): not decided.

Predictions.
- P1 kernel: (a) `tower_self`, `tower_class`, the odd-m Dickson version; (b) parity; (c) the odd-t block; (d) the
  even-t first step.
- P2 on data, twin bases n <= 300, t = 1..3000, n' = n + 2AB t a twin base:
  - the half holds at both gears, 0 exceptions;
  - n even with t odd: R is a non-square at both gears and there is no edge, 0 exceptions;
  - n even with t even: the first step holds, 0 exceptions.
- P3 the tower points m_1, m_2 lie on the progression for every base n <= 300 (0 exceptions); the two S107 self-class
  edges (1 -> 33 at 197 and 199) are the tower point m_1 = T(6)/6 = 33.
- P4 off the tower, the l = 5 part (5 exactly dividing r') holds at a rate within 0.05 of 1/5; same for l = 7 (1/7).
- P5 edges on the progression off the tower points, n <= 300, t <= 3000: fewer than 20.

Refutation. P2, P3: an exception refutes the law or the script. P4 outside range: FALSE AS STATED with counterpoint.
P5: 20 or more edges refutes the reading that the off-tower progression carries no edge structure.

Next child, fixed in advance. If the tower is the only carrier: the successor statement on the progression is
"some tower point m_k is a twin base, or an off-tower point has every Kummer part" (K68 `leg_succ` covers the first);
open the tower points' twin property as the next object (6 m_k -+ 1 = T^k(6n) -+ 1, the rows of n's own orbit).

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | (a)-(d) in the kernel | `tower_self`, `dickson_self`, `tower_class`, `tower_t_one`, `self_parity`, `self_odd_block`, `self_even_step` (K73) | holds |
| P2 | 0 exceptions (half, odd-t block, even-t step) | 0, 0, 0 on 13304 gears | holds |
| P3 | tower on progression 0 exceptions; S107 self edges = m_1 | 0 of 110; 33 = T(6)/6 | holds |
| P4 | l = 5, 7 rates within 0.05 of 1/l | 0.2026 (938), 0.1388 (1246) | holds |
| P5 | fewer than 20 off-tower edges | 0 off the tower; 8 at the tower point t = 2n | holds |

## 2. Setup

Kernel file `proofs/LineSK73Tower.lean` (imports LineSK72Mirror). Script `session112.py` and its output
`session112_out.txt`:
- twin bases n <= 300 (55) and t = 1..3000;
- every twin base n' = n + 2AB t, with both gears;
- the half, the first 2-step, every prime-power part of r' and the edge;
- the tower points m_1, m_2 against the progression.

The full table of l-part rates, all primes l, is in the output file.

## 3. Results

The tower lies on the progression (PROVED, `tower_self`, `tower_class`).
- T(x) - x = x(x^2 - 4), so T^k(x) = x mod x^2 - 4 for every k. With x = 6n, x^2 - 4 = 4AB and 3 divides T^k(6n), so
  T^k(6n) = 6(n + 2AB t_k).
- The first tower point is t_1 = 2n (`tower_t_one`: T(6n)/6 = n + 2AB * 2n).
- More generally V_j(x) = x mod x^2 - 4 for odd j and = 2 for even j (`dickson_self`). Every odd-index Lucas image
  of 6n lies on the same progression.
- Check: m_1 and m_2 on the progression at all 55 bases, 0 exceptions. The S107 self-class edge 1 -> 33 is
  m_1 = T(6)/6 = 33 (t = 2).

Parity (PROVED, `self_parity`). For n odd, every n' on the progression is odd, so r' is odd and the edge has no 2-part.
For n even, AB is odd and every n' is even.

The odd-t block (PROVED, `self_odd_block`).
- For n even and t odd: q' = q + 4 mod 8 and q' = q mod 4A (q = 6n + eps'). So (2 | q') = -(2 | q) while
  (A | q') = (A | q), and (R | q') = -(R | q).
- At q, R = 2 - eps' mod q. That gives (R | q) = (1 | q) = 1 for eps' = 1, and (3 | q) = 1 for eps' = -1 (q = 11 mod 12
  for n even). Hence R is a non-square at q', and by K69 `even_gear` no gear q' with r' even holds 6n.
- Every n' here is even, so this blocks every odd t at both gears.
- Check: 3310 gears, 0 exceptions, 0 edges.

The even-t first step (PROVED, `self_even_step`).
- For n even and t even: q' = q mod 8A and mod 8B. So (2A | q') = (2A | q) = (2 - eps' | q) = 1 and
  (2B | q') = (2B | q) = (-(2 + eps') | q) = eps'.
- Concretely: (-3 | 6n + 1) = 1 and (-1 | 6n - 1) = -1 for n even.
- Check: 3210 gears, 0 exceptions.

The half: 0 exceptions on 13304 gears (K72 `self_class`). The edge equals the conjunction of its prime-power parts:
0 exceptions (K70 `basin_split`).

The Kummer parts along the progression (MEASURED). Off the tower points, each part at a prime l exactly dividing r'
holds at the rate 1/l:
- 5: 0.2026 (938 gears);
- 7: 0.1388 (1246);
- 11: 0.0974 (1098);
- 13: 0.0754 (968);
- 17: 0.0606 (726);
- larger l in the output.

Edges on the progression, t <= 3000 (13304 gears at 6652 twin bases):
- At tower points: 8 edges, all at t_1 = 2n, both gears: n = 1 (n' = 33), 32 (1179552), 100 (35999700),
  278 (773457438). These are the 4 bases where m_1 is a twin base (S107).
- Off the tower: 0 edges.

## 4. Mechanism

The point t = 0 is the base itself: at its member q, 6n = -eps', so u has order 3 or 6. The map T carries that point
along the progression. T(x) = x mod x^2 - 4 keeps T^k(6n) in the class of 6n modulo the neighbors' product, and
u -> u^(3^k) keeps the order of u at T^k(6n) + eps' inside 2 * 3^(k+1). So at every tower point all parts of every
shape hold by construction, and the tower point is an edge exactly when it is a twin base (K68 `leg_succ`).

Off the tower, the progression carries only the quadratic parts:
- the half, for every t;
- the first 2-step, which holds for even t and fails for odd t when n is even, because the progression step
  12AB t moves q' by 4 mod 8 exactly when AB and t are both odd.

The parts at l >= 5 (and the 4-part) are Frobenius conditions in Q(sqrt(AB), zeta_l, u^(1/l)). The progression fixes
q' only modulo 12AB, which reaches the abelian part of that field and not the Kummer part. They hold at the rate 1/l,
independently of t, and no off-tower point in range held all of them at once.

Prior art:
- Chebyshev/Dickson polynomials and their congruences modulo x^2 - 4 (Dickson 1897);
- Kummer theory and Chebotarev density for the l-parts.

## 5. Laws

Kernel file `proofs/LineSK73Tower.lean` (imports LineSK72Mirror; 9 theorems).
- Built alone on one thread; the second build was clean after one rewrite fix.
- Audit `session112_axioms.txt`: 963 theorems in 76 files, 0 sorryAx. 7 new theorems rest on propext,
  Classical.choice and Quot.sound; `tower_t_one` and `self_parity` rest on propext and Quot.sound.

- L73.1 `tower_self` PROVED. x^2 - 4 divides T^k(x) - x, for every integer x and k.
- L73.2 `dickson_self` PROVED. x^2 - 4 divides V_(2j)(x) - 2 and V_(2j+1)(x) - x.
- L73.3 `tower_class` PROVED. T^k(6m) = 6(m + 2(9m^2 - 1) t) for some integer t.
- L73.4 `tower_t_one` PROVED. T(6m) = 6(m + 2(9m^2 - 1) * 2m).
- L73.5 `self_parity` PROVED. m odd: every n' = m + 2(9m^2 - 1) t is odd.
- L73.6 `jac_shift`, `jac_two_shift` PROVED. J(a | k1) = J(a | k2) for odd k1 = k2 mod 4|a|; k2 = k1 + 4 mod 8 gives
  J(2 | k2) = -J(2 | k1).
- L73.7 `self_odd_block` PROVED. The hypotheses:
  - m = 2k with k >= 1;
  - n' = m + 2(9m^2 - 1)(2s + 1);
  - q' = 6n' + eps' prime >= 5;
  - n' = 3^a r with r even and 3 not dividing r.
  Then q' does not hold 6m.
- L73.8 `self_even_step` PROVED. m = 2k (k >= 1), n' = m + 2(9m^2 - 1)(2s), q' = 6n' + eps' prime >= 5:
  (2(3m + 1) | q') = 1 and (2(3m - 1) | q') = eps'.
- L73.9 Off the tower points, each l-part holds at rate 1/l and no off-tower point in range is an edge. MEASURED (13304
  gears, 0 off-tower edges).

## 6. Counterpoints and adjudications

- The brief's point that at t = 0 "every part of every shape holds": it holds for n's own shape r = n / 3^(v_3 n), where
  u has order 3 or 6 in a torus of order 6n. For another shape r' along the progression, the parts are relative to the
  torus of order 6n'.
  - Counterpoint: the parts at t = 0 are not inherited by the points t != 0 as such. What carries them is the map T,
    not the class.
  - Adjudication: carried at the tower points (PROVED); not carried elsewhere (MEASURED, rate 1/l).
- The odd-t block makes half of the progression for even n empty of edges. Counterpoint: this is a block by
  construction on a class of t, of the kind the owner asked to look for, and it is exact (0 exceptions). The other half
  (t even) keeps the first step.
- P5 asked for fewer than 20 off-tower edges; 0 were found. Counterpoint: zero is a strong statement on a finite range.
  Adjudication: it is MEASURED to t = 3000. The structural statement is that only the tower carries the Kummer parts by
  construction.

## 7. Where the line stands

On the self-class progression n' = n + (18n^2 - 2) t:
- the half holds for every t;
- n odd: no 2-part;
- n even: odd t are blocked, and even t keep the first 2-step;
- the 4-part and the l >= 5 parts are free off the tower;
- the tower points t_k (t_1 = 2n) carry every part, and are edges exactly when T^k(6n)/6 is a twin base.

The successor statement restricted to the progression: some tower point T^k(6n)/6 is a twin base (K68 `leg_succ`), or
an off-tower point n' = n + 2AB t (t even when n is even) is a twin base with every Kummer part of r' holding at
6n' -+ 1. No law in K50-K73 ties the Kummer parts to t off the tower.

Open items.
- OPEN: some tower point m_k = T^k(6n)/6 of every base is a twin base, i.e. T^k(6n) -+ 1 both prime. Next test: the
  rows T^k(6n) -+ 1 of n's own orbit as objects, their prime factors (each one a gear holding 6n at level <= k by K68),
  and whether the factor pattern of the two rows can leave both prime. This reads n's own tower in its own coordinate.
- OPEN: the off-tower points, which need every Kummer part at once. Next test: the odd-index Lucas images V_j(6n)/6
  (`dickson_self`), which lie on the same progression: which parts they carry by construction (ord u divides 6j at
  V_j(6n) + eps').
- Measurement only: the l-part rate table.