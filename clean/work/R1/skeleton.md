# Proof skeleton (state of 2026-11-26)

Every kernel file below is in `C:/dev/primes/proofs`, compiled alone with `lake env lean --threads=1`; each named
theorem depends on [propext, Classical.choice, Quot.sound] only (rebuilt independently by the owner where noted).
Two-tooth machine: columns c, x = 6c + 1, members 6c - 1 = x - 2 and 6c + 1 = x; row k >= 5 strikes c when
x = 0 or 2 (mod k). Twin stretch of a prime h: x in [h^2, h'^2), h' the next prime.

## 1. The kernel chains

### Chain A: twin stretches to windows (q, q^2], q >= 16

- `TwinStretchR2.lean` (owner rebuilt, 51 s)
  - `TwinStretch.exists_next_prime`: the next prime h' after a prime h exists and h' <= 2h (Bertrand, Mathlib
    `Nat.exists_prime_lt_and_le_two_mul`).
  - `TwinStretch.member_product`, `TwinStretch.member_prime`, `TwinStretch.stretch_strike` (law C7-2): in the
    stretch of h, a column whose members have no prime factor below h is struck by row h exactly when one member
    is h m (m prime, h <= m, h m < h'^2), the partner then prime.
  - `TwinStretch.window_of_S2` (law R2): if every twin stretch holds a twin pair, then every window (q, q * q],
    q >= 16, holds a twin pair (y, y + 2) with q < y.

### Chain B: twin rows to twins above every bound

- `TwinChain.lean` (owner rebuilt, 10 s)
  - `TwinChain.twins_unbounded` (law TC): if every twin pair (h, h + 2) has a twin pair with upper member in
    [h^2, (h + 2)^2), then for every N there is a twin pair (y, y + 2) with N < y.

### Chain C: one centre per scale to windows (q, q^2], q >= 211

- `PrimorialFlip.lean` (owner rebuilt, 30 s)
  - `PrimorialFlip.Ps`, `Ps_pos`, `dvd_Ps`, `Ps_eq_of_no_prime`, `Ps_seven`: P_s = product of the primes 5..s.
  - `PrimorialFlip.F1`: a divisor k of P divides (6 P t)^2 + 6i + e exactly when it divides 6i + e.
  - `PrimorialFlip.HomeTwin`, `PrimorialFlip.FL`: a twin pair (y, y + 2) with
    36 P^2 - 3P + 3 <= y + 1 <= 36 P^2 + 3P - 3 lies in (q, q^2] whenever 6P + 1 <= q and q + 3P <= 36 P^2 + 1.
  - `PrimorialFlip.window_of_home_twins`: if every prime s >= 7 has a HomeTwin of P_s, every window (q, q * q]
    with q >= 211 holds a twin pair.
- `SquareDifference.lean` (owner rebuilt, 12 s)
  - `SquareDifference.F1` (as above), `SquareDifference.SD`, `SquareDifference.SD_centre`: at a centre
    M = 6 P t the member M^2 - a^2 (1 <= a, a + 2 <= M) is not prime: the SD columns i = (1 - a^2)/6 are struck at
    every centre.

### The three-tooth line (GC_q: a gear p with p <= q < 6p - 1 and 6p - 1, 6p + 1 prime)

- `GearColumnThree.lean`: `GearColumnThree.three_teeth` (C2: h | p(6p - 1)(6p + 1) exactly at p = 0, +-c_h mod h),
  `GearColumnThree.window_law` (C3: p, 6p - 1, 6p + 1 all prime exactly when no prime h with h^2 <= 6p + 1 strikes p).
- `GearColumnRun` files: `gc_fails_iff_struck_run` (C4), `row_no_two`, `row_run_le_three` (C5), `pair_run_le_two`,
  `pair_run_two` (C8), `pair_generator`, `sparse_row`, `sparse_run` (C9), `stretch_law` (C6), `stretch_map` (C7),
  `stretch_length` (C10), `least_period`, `struck_x`, `struck_two_x`, `struck_three_x`, `struck_offset` (law X),
  `island_exact`, `island_lists`, `island_B11`, `island_B13` (law I; `GearColumnX.lean`, `GearColumnXCheck.lean`),
  `gc_fail_stretch_empty` (law R: for q >= 185, GC_q fails only if every stretch of the window is empty).
- `GearColumnM.lean`: `law_M_members` (law M), `covering`, `covering_position`, `dvd_iff_mod_x` (the covering
  condition of four stretches).
- `GearColumnMutual.lean`: `mutual_strike_list` (C1).

### Ends of the chains

- "Twins in every window (q, q^2] for q >= 211": `PrimorialFlip.window_of_home_twins` from R.9.4; for q >= 16
  `TwinStretch.window_of_S2` from S2.
- "Twins above every bound": `TwinChain.twins_unbounded` from S2 at the twin rows.

## 2. The open statements, one line each

- R.9.4: for every prime s >= 7 the home period around (6 P_s)^2 (columns 6 P_s^2 + i, |i| <= (P_s - 1)/2)
  holds a twin column. MEASURED for s = 7..19 (4, 14, 91, 1002, 12,338 twins). Gives Chain C's end.
- S2 (R.9.2): every twin stretch [h^2, h'^2) holds a twin column. MEASURED for every row 5..30,000. Gives Chain A's
  end; it follows from R.9.3 (the rows below h leave more than pi(h'^2/h) - pi(h - 1) open columns).
- The twin-row form: for every twin pair (h, h + 2) the stretch [h^2, (h + 2)^2) holds a twin column. MEASURED for
  the 466 twin rows to 30,000. Gives Chain B's end.
- (Three-tooth line) R.8.1: no four consecutive prime rows h >= 17 all have empty stretches; with law R it gives
  GC_q for every q >= 185.

## 3. The wall map: the machine follows the product over rows

- SL (R.8.1.14): the first opening has the same distribution from h^2, a composite square, h5^2 and a non-square
  start. Gives: openings are a property of length against rows. Stops: a distribution says nothing about one start.
- OV (R.8.1.19): the striker classes of j and j + d share classes only at the C9 distances; the whole machine of h
  follows the product over rows on the first offsets (first strikers, shares T = 1..4). Gives: exact shares as
  inclusion-exclusion of products. Stops: h sits as a typical class vector; a share cannot place h.
- MR (R.9.3.1): at a twin row the mirror i -> -i acts on each row as a shift by 12 n^2; the mirror factor per row
  is k/(k - 2), k(k - 3)/(k - 2)^2 or 1 - 4/(k - 2)^2 by n mod k. Gives: mirror pairs exactly as the product of
  these factors. Stops: the factors describe pairs, not the existence of one opening.
- PX (R.9.4): c_k(s') = s'^2 c_k(s); a strike persists across scales only at 0..4 rows per scale; the twins of s'
  sit where s struck at the base share. Gives: the scales are one multiplicative object. Stops: no memory, so no
  scale carries an opening to the next.
- NU (R.9.4.2): row k strikes column i at 2 + L(-(6i + 1)) + L(-(6i - 1)) classes of t; at t = 1 exactly when
  -(6i +- 1) = 36 P_s^2 (mod k). Gives: the weight orders the twins (deciles within 3 sd), and the actual phase
  explains the departures (row 19 at s = 17). Stops: the weight is an average over t; t = 1 is one point.
- Level independence (session 24): the centres (6 P_r t)^2 of one level have independent empty periods (|z| <= 1.00).
  Gives: many independent chances per window. Stops: independence is measured, and an empty period is possible.
- Stripe model (session 25): the empty centres of level 5 follow the product of the F2 stripes in every class of
  t mod k (|z| <= 0.27). Gives: no hidden repetition. Stops: the product of stripes leaves a positive share of
  empty centres at every size.
- TO (R.9.4.7, session 33): the top-open columns are exactly the complement of the admissible top images
  u_j(d) = 12Pj - 2jd - d^2, flat in u (0.77..0.80 per bin). Gives: the top part as an explicit set. Stops: "u in no top
  image" is "36P^2 + u has no divisor in (3P - 2, sqrt N]"; no residue or position obstruction inside the part.
- JR (line M, session 36): each joining row is two forbidden classes mod p moving by -Q' per turn; the same-object
  relation is carried only at the primorial period (N3). Gives: R.9.4 as a covering of the home pattern. Stops: no law
  relates the phases of different joining rows, all residues of one square.
- VL (line V, session 38): in S_g the real class is the least lift R = g; covering lifts start at 1423, 5717, 2117,
  all above g'^2 (MEASURED). Gives: the real vector is separated from the covering vectors by the size of its root
  only. Stops: for R <= g covering is a twin-free run below g'^2, which is S2.

## 4. The wall statement (unstick round 3, `work/unstick3.md`)

W(R, segment): at a square origin R^2, the active rows (primes 5 up to the rung), each striking two classes placed by
R^2 mod k, do not cover the segment of columns up to the next square. R.9.4 is W at R = 6 P_s (the home period, the
parabola line and line M); S2 is W at R = g (the stretch [g^2, g'^2), line V). Each line built the residues exactly
and stopped where only the size of R separates the real vector: the quotient profile floor(R/k) together with the
residue class is the integer itself, and size acts through the rows with small residue R - k (k > R/2), whose phases
are actual squares (R - k)^2. Next construction: SE, the separation depth of the real path from the covering paths
at g = 29, predicted at a top gear.

## 5. The brick: CRT symmetry (PROVED; sessions 37-41)

Every squared vector (phi_h = r_h^2 mod h for the gears h <= g) is the square of some integer: by CRT there is an R
with R = r_h (mod h) for every h, so the vector is the phase vector of the origin R^2. Hence a statement decided by the
residues alone is a statement about a whole class of origins. It either holds for the whole family (as U, CA17 do
through g = 17, lost at g = 29) or it is a survivor count on the real vector (as the capacity certificate CA is at
the real point). The real vector differs from the covering vectors only by size: its root is g, so its columns are
actual numbers below g'^2, and in S_g the only root that small is g itself (session 38). So "no small root covers"
(VL) is S2 itself, not a step toward it, and a proof of W needs an input that is not a residue. In the literature this
is where the sieve's parity barrier sits; it is named here after the mechanism. Line Y (session 42) lists the inputs
of that kind in the function-field proofs: the coefficient variety and the large-q limit, Pellet's formula for the
parity of the factor count, Frobenius additivity, the Capelli tower.

Correction (owner, session 47): the scope of the brick. The brick is about a named origin (the stretch after g^2,
the home period). There the whole-family statement is lost: the longest struck run of the rows 5..g exceeds the
stretch at g = 17 and 29 (17 > 12, 42 > 20), and a proof must separate the real vector. It does not speak about the
window: the longest struck run is below the window columns at every q computed (1, 4, 6, 10, 17, 24, 33, 42 against
3, 7, 18, 26, 45, 57, 84, 135 at q = 5..29), and FW(q) (the run is shorter than the window) is residue-only,
position-free and gives a twin in the window. So "a proof of W needs an input that is not a residue" holds for W at
a named origin only. FW, its proof and the cards on it: `work/S/session47.md`.
