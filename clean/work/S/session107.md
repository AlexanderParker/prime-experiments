# Session 107, line S: the successor map on twin bases

Parent: session 106 (the layer law; twin columns whose step row the construction fixes). Spawned by its open
statement: every twin base n has a level k >= 1 and a twin member q > 6n + 2 with T^k(6n) = +-1 (mod q). Writing q
as a member of the pair 6n' -+ 1 of a twin base n' > n turns the statement into a relation between bases, worked here
as a map.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

## 1. Pre-registration (written before any computation)

Coordinates. A twin base n has 6n - 1 and 6n + 1 prime. X = 6n, Y_k = T^k(X), T(x) = x^3 - 3x. An edge n -> n' is a
twin base n' > n, a level k >= 1 and a member q = 6n' + eps (eps = +-1) with q | Y_k - delta (delta = +-1). Write
a = v_3(n') and r = n' / 3^a (the 3-free part of n'). u_n is a root of u^2 - 6n u + 1 in the field of q^2 elements;
x = u + 1/u carries T to u -> u^3.

Theory.
(a) Alignment. q = 6n' + eps divides Y_k - delta iff Y_k = -eps delta 6n' (mod q): the level-k number of n sits on
the level-0 number of n' (up to sign) modulo the shared gear. T is odd, so from there on the two orbits agree modulo
q: T^(k+j)(6n) = -eps delta T^j(6n') (mod q) for every j >= 0. An edge is an orbit merge at a gear.
(b) Level cap and the fixed level. A row q of level k that is a twin member of n' has 3^k | n' (K59
`pair_gate_column`). So an edge into n' needs 3 | n' and has level k <= a. With the telescoped tower
T^K X - 2 = (X - 2) prod_{k<K} (T^k X + 1)^2 and T^K X + 2 = (X + 2) prod_{k<K} (T^k X - 1)^2, a prime q is a row of
some level below K iff q | T^K(X)^2 - 4 (for q not dividing X^2 - 4). With K = a + 1 the edge is decided at one level
fixed by n': n -> n' through q iff q | T^(a+1)(6n)^2 - 4. No window enters.
(c) Side law. An edge through q = 6n' + eps has (36n^2 - 4 | q) = eps: a square for the member 1 mod 6, a non-square
for the member 5 mod 6 (K61 `gate_character`).
(d) The tooth set is a Dickson image. Let H_eps be the residues y with (y^2 - 4 | q) = eps, together with +-2, and
D_r(s + 1/s) = s^r + s^(-r) (the Lucas V polynomial of degree r). The teeth of q together with +-1 and +-2 are exactly
D_r(H_eps). Proof: x = s + 1/s with s in the cyclic group of order q - eps = 6n' = 2 * 3^(a+1) * r; x is a tooth,
+-1 or +-2 iff s^(2 * 3^(a+1)) = 1, iff s is an r-th power. So n -> n' through q iff 6n is in D_r(H_eps) modulo q.
For r = 1 (n' a power of 3) the teeth are the whole eps-half and the edge condition is the character (c) alone.
(e) The construction-fixed map. A map n -> f(n) given by a polynomial with 6f -+ 1 dividing a leg for every n is the
tower map n -> m_k (Y_k = 6 m_k), since the legs are irreducible polynomials in n (session 106 (a)). It is an edge iff
both legs of level k are prime, i.e. iff m_k is itself a twin base. Since v_3(T x) = v_3(x) + 1 when 3 | x,
v_3(m_k) = k + v_3(n): the tower map meets the level cap (b) with slack v_3(n).
(f) The converging statement. "Every twin base has a successor" gives an unbounded set of twin bases (each successor
is larger), so it carries the root statement. For an edge that is not the tower map the stop object is the cofactor
c(n, q) = ord(u_n) / gcd(ord(u_n), 2 * 3^(a+1)); the edge holds iff c = 1. The construction fixes ord(u_n) modulo q
only where q divides a leg, which is the edge itself.

What the kernel already decides (read first).
- (b) the level cap: decided by K59 `pair_gate_column` (3^k | m for a row q = 6m -+ 1 of level k). The telescoped
  tower and the fixed-level iff are not stated (K37 `T_sub_two`, `T_add_two` give one step).
- (c): decided by K61 `gate_character`.
- (a): not stated; K62 `tc_iter_dvd_sub` gives the orbit transport, the alignment form and the oddness are not
  stated.
- (d): not in the kernel (needs the cyclic group of the torus); written with its proof, checked.
- (e): the 3-adic tower and the tower-map edge are not stated. The polynomial uniqueness rests on the irreducibility of
  the legs (written in session 106).
- (f): not stated.

Predictions (numbers), on twin bases n <= 300 (55 bases) and twin members q <= 10^6 above 6n + 2 (Part B data).
- P1 every edge has 3^k | n' and k <= a: 0 exceptions.
- P2 every edge has (36n^2 - 4 | q) = eps: 0 exceptions.
- P3 orbit merge: T^(k+j)(6n) = -eps delta T^j(6n') (mod q) for j = 0..6 at every edge: 0 exceptions.
- P4 fixed level: for every base and every twin member q in (6n + 2, 10^6] with 3 | n', [edge at some level 1..a] iff
  q | T^(a+1)(6n)^2 - 4: 0 mismatches.
- P5 Dickson image: for every twin member q <= 3000 with a >= 1, teeth together with +-1, +-2 equal D_r(H_eps):
  0 mismatches.
- P6 share of edges at the top level k = a: between 0.65 and 0.85.
- P7 bases with at least one edge: 45 of 55, the 10 without being 30, 33, 100, 103, 137, 143, 170, 172, 242, 247
  (reproduction of session 106 Part B and of the peer's check).
- P8 tower map: bases with m_1 a twin base 0 to 6; with m_2 a twin base 0 to 2; with m_3 a twin base 0 to 1.
- P9 v_3(m_k) = k + v_3(n) for k = 1..4 at all 55 bases: 0 exceptions.
- P10 the 10 bases without an edge: at each, at least 100 twin members q in (6n + 2, 10^6] pass both necessary
  conditions (3 | n' and the character (c)); the least cofactor c over them is at most 10 at each base.

Refutation. An exception to P1-P5 or P9 refutes the law or the script (each read against the kernel name). P6, P7,
P8, P10 outside their ranges are FALSE AS STATED with the instance, a counterpoint and an adjudication.

Next child, fixed in advance. If (a)-(e) hold: the predecessor side, the set of bases a single twin gear q collects
(6n in D_r(H_eps) with 6n < q - 2), read as a structural law on the Dickson image along the multiples of 6. If (d)
fails: the tooth set in its own coordinate before any map.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | 0 exceptions | 0 of 105 edges | holds (K59 `pair_gate_column`) |
| P2 | 0 exceptions | 0 of 105 | holds (K61 `gate_character`) |
| P3 | 0 exceptions | 0 of 105 (j = 0..6) | holds (K68 `edge_sync`) |
| P4 | 0 mismatches | 0 of 299260 pairs; cofactor form 0 | holds (K68 `edge_level`) |
| P5 | 0 mismatches | 0 of 48 gears | holds (written proof (d)) |
| P6 | 0.65-0.85 | 72 / 105 = 0.686 | holds |
| P7 | 45 of 55, the listed 10 | 45 of 55, the same 10 | holds |
| P8 | 0-6 / 0-2 / 0-1 | 4 / 0 / 0 | holds |
| P9 | 0 exceptions | 0 (k = 1..4, 55 bases) | holds (K68 `level_three_exact`) |
| P10 | >= 100 candidates, least c <= 10 | 2663-2753 candidates; least c = 2 at 9 bases, 4 at n = 143 | holds |

## 2. Setup

Scripts `session107.py` (edges, P1-P4, P6-P10) and `session107b.py` (P5), outputs `session107_out.txt` and
`session107b_out.txt`. Twin members q <= 10^6: 16336. Twin bases n <= 300: 55. For each base and each twin member
q in (6n + 2, 10^6] the orbit of 6n mod q is followed to level max(9, a + 1), a = v_3(n'). The order of u_n is
computed from the Lucas values (u^m = 1 iff V_m(6n) = 2 mod q) over the divisors of q - eps = 6n'; the cofactor is
c = ord(u_n) / gcd(ord(u_n), 2 * 3^(a+1)). The tower map uses exact primality of Y_k -+ 1 for k = 1, 2, 3.

## 3. Results

Edges. 105 edges n -> n' with q <= 10^6 at 45 of the 55 bases. Every one has 3 | n' and level k <= a = v_3(n');
every one has the character (36n^2 - 4 | q) = eps; at every one the orbits of 6n and 6n' agree up to the sign
-eps delta modulo q from level k on (j = 0..6). eps = delta at 54 edges, eps = -delta at 51.

Edges by (a, k):

| a | k = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 14 | | | | | | | | |
| 2 | 5 | 10 | | | | | | | |
| 3 | 2 | 10 | 20 | | | | | | |
| 4 | | 1 | 5 | 10 | | | | | |
| 5 | | 1 | | 1 | 4 | | | | |
| 6 | | | | | 2 | 5 | | | |
| 7 | | | | 1 | | 2 | 1 | | |
| 8 | | | | | | | | 2 | |
| 9 | | | | | | | | 3 | 6 |

72 of 105 edges sit at the top level k = a, the level holding 2 * 3^a of the gear's 3^(a+1) - 3 teeth. The single
edge at a gear with r = 1 (n' a power of 3) is 2 -> 3 through q = 19.

Tooth positions (first edges; the residue chain 6n, T(6n), ..., T^k(6n) mod q and the order of u_n, which is
3^(k+1) for delta = -1 and 2 * 3^(k+1) for delta = 1, 12 of 12 as expected):

| n | n' | q | k | chain | ord(u_n) |
|---|---|---|---|---|---|
| 1 | 33 | 197 | 1 | 6, 1 | 18 |
| 1 | 33 | 199 | 1 | 6, 198 | 9 |
| 2 | 3 | 19 | 1 | 12, 1 | 18 |
| 3 | 18 | 109 | 1 | 18, 1 | 18 |
| 3 | 378 | 2269 | 2 | 18, 1240, 1 | 54 |
| 3 | 30618 | 183709 | 6 | 18, 5778, 8639, 182040, 27361, 122033, 183708 | 2187 |
| 5 | 65772 | 394633 | 4 | 30, 26910, 78608, 270471, 1 | 486 |

The full edge list is in `session107_out.txt`.

Fixed level. Over 299260 pairs (base, twin member with 3 | n'), "q is a row of some level of n" and
"q | T^(a+1)(6n)^2 - 4" agree at every pair; "edge" and "c = 1" agree at every candidate.

Dickson image. For the 48 twin members q <= 3000 with a >= 1, the teeth with +-1, +-2 are exactly D_r(H_eps), of
size 3^(a+1) + 1, at every gear.

The bases without an edge (q <= 10^6): 30, 33, 100, 103, 137, 143, 170, 172, 242, 247, the same 10 as session 106
Part B and the peer's check. Each has 2663 to 2753 candidate gears that pass the level cap and the character; on each
of them c >= 2. The least cofactor is 2 at nine of the ten and 4 at n = 143. c = 2 means ord(u_n) = 4 * 3^j: the
orbit of 6n mod q falls on the third fixed point of T, the residue 0 (T(0) = 0), instead of on +-2.

Tower map. m_1 is a twin base at 4 of 55 bases: 1, 32, 100, 278 (both legs of level 1 prime). m_2 and m_3 are twin
bases at none. v_3(m_k) = k + v_3(n) at every base for k = 1..4. Base 100, without an edge up to 10^6, has the tower
edge 100 -> m_1 = 35999700 at level 1 (q = 215998199, 215998201).

## 4. Mechanism

The edge is an orbit merge. q = 6n' + eps divides T^k(6n) - delta exactly when T^k(6n) equals -eps delta 6n' modulo q
(K68 `base_align`): the level-k number of n sits on the base number of n' modulo the member of n''s pair. T is odd
(`tc_iter_neg`), so from there the two orbits run together up to sign at every later step (`orbit_sync`,
`edge_sync`). The orbit of 6n' modulo its own member is -+1, then the fixed point +-2; an edge is the orbit of 6n
falling into that same track.

The target base fixes the level. The gear 6n' + eps carries rows only at levels k with 3^k | n' (K59
`pair_gate_column`), so the levels run 1..v_3(n') and a gear with 3 not dividing n' carries none. The tower telescopes:
T^K X - 2 = (X - 2) prod_{k<K} (T^k X + 1)^2 and T^K X + 2 = (X + 2) prod_{k<K} (T^k X - 1)^2 (`basin_two`,
`basin_neg_two`). So q is a row of some level of n iff q divides T^(a+1)(6n)^2 - 4 (`edge_level`): one level, fixed by
n', decides the edge. In the owner's words: the alignment is decided by the target, and no window enters.

The teeth are a Dickson image. Modulo q, x = s + 1/s turns T into s -> s^3 on the cyclic group of order q - eps = 6n'
(for the half H_eps of residues with (x^2 - 4 | q) = eps). The residues whose orbit reaches +-2 are those with
s^(2 * 3^(a+1)) = 1, the image of s -> s^r with r = n' / 3^a. So the teeth of the gear with +-1, +-2 are D_r(H_eps),
the values of the degree-r Lucas polynomial on the eps-half. The edge n -> n' is: 6n lies in D_r(H_eps) modulo q.
Two necessary conditions are forced by the gear alone: 3 | n' (the level cap) and the character of 36n^2 - 4 (the
half). The rest is the cofactor c(n, q) = ord(u_n) / gcd(ord(u_n), 2 * 3^(a+1)), which the edge needs to be 1.

The construction-fixed map is the tower map. The only polynomial rows are the legs (session 106 (a)), so the only
map n -> f(n) that the construction fixes for every n is n -> m_k. It is an edge iff both legs of level k are prime,
i.e. iff m_k is a twin base (`leg_succ`, with `tc_grow` for m_k > n). The 3-adic tower climbs one step per level:
v_3(T x) = v_3(x) + 1 when 3 | x (`tc_three_step`), so v_3(m_k) = v_3(n) + k (`level_three_exact`), and m_k meets the
level cap of its own gear with v_3(n) to spare.

The converging statement carries the root statement. `succ_unbounded`: if every twin base has a successor, then from
one twin base the twin bases are unbounded. A law that gives every twin base a successor proves the root statement.

Prior art, one line each. Chebyshev / Lucas V polynomials and the conjugation x = s + 1/s (Dickson polynomials;
their value sets over finite fields: Chou, Gomez-Calderon, Mullen 1988). The functional graph of x -> x^3 - 3x over
F_q (Gassert 2014). The minimal polynomial of 2cos(2pi/m) (Lehmer 1933), behind the leg irreducibility.

## 5. Laws

Kernel file `proofs/LineSK68Succ.lean` (imports LineSK67Layer; 12 theorems and the definitions `twinBase`,
`succEdge`). Audit `session107_axioms.txt`: 919 theorems in 71 files, 0 sorryAx. Of the new 12, five rest on
propext, Classical.choice and Quot.sound (`base_align`, `edge_sync`, `edge_level`, `tc_grow`, `leg_succ`) and seven on
propext and Quot.sound only (`tc_iter_neg`, `orbit_sync`, `basin_two`, `basin_neg_two`, `tc_three_step`,
`level_three_exact`, `succ_unbounded`).

- L68.1 `base_align` PROVED. For eps^2 = 1 and q = 6n' + eps: q | Y - delta iff q | Y + eps delta 6n'.
- L68.2 `tc_iter_neg`, `orbit_sync`, `edge_sync` PROVED. T^j(-x) = -T^j(x); if q | Y - sZ with s = +-1 then
  q | T^j Y - s T^j Z for every j; at an edge, q | T^(k+j)(X) + eps delta T^j(6n') for every j.
- L68.3 `basin_two`, `basin_neg_two` PROVED. For a prime q: q | T^K X - 2 iff q | X - 2 or q | T^k X + 1 for some
  k < K; q | T^K X + 2 iff q | X + 2 or q | T^k X - 1 for some k < K.
- L68.4 `edge_level` PROVED. For a prime q >= 5 with q = 6n' + eps, 3^K not dividing n', q not dividing X^2 - 4:
  q is a row of some level of X iff q | T^K(X)^2 - 4.
- L68.5 `tc_three_step`, `level_three_exact` PROVED. x = 3^(b+1) u, 3 not dividing u: T x = 3^(b+2) u' with 3 not
  dividing u'. n = 3^a u: T^k(6n) = 3^(a+1+k) w with 3 not dividing w.
- L68.6 `tc_grow`, `leg_succ` PROVED. x > 2 gives T^k x >= x + k; if T^k(6n) = 6m with k >= 1, n >= 1 and 6m -+ 1
  prime, then n -> m is an edge.
- L68.7 `succ_unbounded` PROVED. If every twin base has a successor and one twin base exists, the twin bases are
  unbounded.
- L68.8 the Dickson tooth law. MEASURED on the 48 twin gears q <= 3000 with a >= 1, 0 mismatches; written proof in (d)
  of the pre-registration, the kernel form OPEN (next test: the cyclic torus of order q - eps over ZMod q and its
  quadratic extension). The teeth of q = 6n' + eps with +-1, +-2 are D_r(H_eps), r = n' / 3^v_3(n').
- L68.9 the edge criterion by the cofactor. MEASURED on all 299260 pairs, 0 mismatches (follows from L68.8): an edge
  through q holds iff c(n, q) = 1.

## 6. Counterpoints and adjudications

No prediction was refuted. Two readings of the data carry a counterpoint.
- "The 10 bases have no successor." Instance: none of them has an edge with q <= 10^6. Counterpoint: base 100 has the
  tower edge 100 -> 35999700 (level 1, q = 215998199 and 215998201), and 33 and 242 have level-2 hits above 10^6
  (session 106 Part A). Adjudication: the list is the bases without an edge below 10^6, and the edge level is fixed by
  n' (L68.4), so a larger gear is never excluded by the level; the list is a range statement only.
- "The tower map is the route." Instance: it gives edges at 4 of 55 bases at level 1. Counterpoint: at levels 2 and 3
  it gives none, and its edge condition is the twin property of m_k itself. Adjudication: the tower map moves the
  question from n to m_k unchanged; it is the construction-fixed map and it is the root statement at the larger
  base.

## 7. Where the line stands

The successor relation is built: an edge is an orbit merge at a gear; the target base fixes its level
(v_3(n') + 1) and its half (the character); the gear's teeth are the Dickson image D_r(H_eps). The only
construction-fixed map is the tower map, whose edge is the twin property of m_k. A law giving every twin base a
successor proves the root statement (L68.7), so the converging statement is the root statement with the alignment
added.

Stop object, exact. For the tower map: the twin property of m_k (both legs of level k prime). For every other edge:
the cofactor c(n, q), equivalently whether 6n lies in D_r(H_eps) modulo q, with r the 3-free part of n'. The
construction fixes 6n's residue against D_r(H_eps) only at the gears of n's own legs. Read on the 10 bases without an
edge below 10^6: every candidate gear has c >= 2, and the nearest are c = 2, orbits that fall on the fixed point 0.

Open items.
- OPEN: for every twin base n there is a twin base n' > n with 3 | n' and 6n in D_r(H_eps) modulo q = 6n' + eps
  (equivalently q | T^(v_3(n')+1)(6n)^2 - 4). Next test: the predecessor side fixed in advance: the set of bases a
  single twin gear collects (multiples of 6 below q - 2 in D_r(H_eps)), read as a structural law on the Dickson image
  along the multiples of 6, beginning with the gears of small r, where D_r has degree r and the image is the r-th
  power class.
- OPEN: the kernel form of the Dickson tooth law L68.8. Next test: the cyclic torus of order q - eps over ZMod q and
  its quadratic extension.
- Measurement only: the share of edges at the top level (0.686) and the balance eps = delta (54) against
  eps = -delta (51).
