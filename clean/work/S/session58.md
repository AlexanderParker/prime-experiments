# Session 58, line S: the kernel session

Owner's direction: "we need everything in the kernel so we're not just operating on assumption." No new
mathematics and no new runs of the machine. Every file below was compiled alone from `C:/dev/primes/proofs`
with one thread (`env -C C:/dev/primes/proofs lake env lean --threads=1 <File>.lean`), one process at a time,
never `lake --dir`. Files that later files import were written to `.lake/build/lib/lean` with `-o`; the
lakefile is unchanged and no other target was built.

## 0. Owner's check of session 57 (recorded as the owner's)

0 differences in what was recomputed. Two teeth, y = 28,109, h = 500,000,000: 20,410,209 fixed columns,
rho = 0.8586609, cost 27,919.41, by the owner's own sieve. The bound of Z2 is above P (1 - d)^L at
ln q = 59.5, 65, 70, 80, 90, 93.5 with the owner's bounds (m = 8 or 16 times 3L, the tail set 3,000,000 below):
margins (ln) 10,305, 12,451, 11,832, 8,068, 3,490, 1,930. The margins of session 57 are smaller with its choice
of m (least 68.4 over the intervals, 6,152.5 at ln q = 70). Part 1 and the band counts were read, not
recomputed.

## 1. The owner's file `proofs/LeftPrimeWalk.lean`: rebuilt and audited

Compiled alone in 10 s, 0 errors. Axioms (a copy with `#print axioms` appended, deleted after):

| theorem | axioms |
|---|---|
| left_factor, exists_left_prime_factor, first_open_left_prime, left_walk_lands, left_primes_unbounded, right_factor_step_fails, open_lt_sq_prime, top_left_open, top_left_mod | propext, Classical.choice, Quot.sound |
| left_mul_left | propext |

Audit of the statements against the docstring: each states what the docstring says. `first_open_left_prime`
uses no window: the left prime factor of an open left number is an open left number no larger.
`open_lt_sq_prime` uses `N < (q + 1)^2` and `1 < N`; the step is `q < minFac N`, so `(q + 1)^2 <= minFac^2 <= N`
when N is composite. `right_factor_step_fails` is the instance 25 on the machine 3, checked by `decide` (no
`native_decide`). Nothing to correct.

## 2. The kernel files of line S

| item | file | lines | theorems | seconds (one thread) | errors |
|---|---|---|---|---|---|
| K1 | `LineSK1Machine.lean` | 574 | 30 | 30 | 0 |
| K2 | `LineSK2ThmA.lean` | 305 | 16 | 30 | 0 |
| K3 | `LineSK3LemmaK.lean` | 847 | 31 | 44 | 0 |
| K4 | `LineSK4ThmFZ.lean` | 478 | 25 | 29 | 0 |
| K5 | `LineSK5Step.lean` | 231 | 9 | 26 | 0 |
| K6 | `LineSK6Band.lean` | 149 | 5 | 24 | 0 |
| K7 (1) | `LineSK7Identities.lean` | 258 | 10 | 40 | 0 |
| K7 (2) | `LineSK7RowClosure.lean` | 351 | 16 | 33 | 0 |
| K7 (3) | `LineSK7EasyRow.lean` | 192 | 5 | 33 | 0 |
| audit | `LineSAxioms.lean` | 160 | (147 `#print axioms`) | 24 | 0 |

Import chain: K1 <- K2 <- K3 <- K4 <- K5 <- K7 (2) <- K7 (3). K6 and K7 (1) import Mathlib only.

Axioms, all 147 theorems (`work/S/session58_axioms.txt`): 142 on propext, Classical.choice, Quot.sound;
`mod_cast_eq` on propext; `dvd_mod_add_iff`, `dvd_mod_add_iff6`, `opn_applyPins`, `not_smooth_mul` on propext,
Quot.sound. No `sorryAx`, no `native_decide`, no axiom of the project's own.

## 3. The items

The common object (K1). A row is a finite set of phases `Φ` and a strike predicate `hit f x` (the phase f strikes
the column x). The machine is a list of rows; a phase vector is a list of phases, one per row. `Ex rs F` is the
mean of F over the phase vectors, one row at a time, each row uniform on its phases: the rows are independent
by construction. `opn rs l x`: no row strikes x at l. `X rs l V`: the number of open columns of V. A class is a
list of pins (some rows fixed at given phases); `applyPins` is the machine of the class, `classShare` its share,
`fixedSet` its fixed columns, `freeProd` the product of the shares of the free rows. The two machines:
`toothRow p` (phases 0..p-1, the phase f strikes x iff p | f + x) and `twinRow p` (iff p | 6(f + x) - 1 or
p | 6(f + x) + 1); at the start s the phase of the row p is s mod p and the column of the offset x is s + x.

### K1. The machine as a finite object; theorem A_R, exact part. PROVED (kernel)

- `period_link`: for pairwise coprime moduli whose rows have the phases 0..p-1,
  `(Σ_(s < P) F (ps.map (s % ·))) / P = Ex (ps.map rowOf) F`. The columns modulo the period are the phase vectors
  (the Chinese remainder theorem, one row at a time, `crt_sum`).
- `opn_tooth_iff`, `opn_twin_iff`: at the start s, the column s + x is open iff no row divides s + x (one tooth),
  iff no row divides 6(s + x) - 1 or 6(s + x) + 1 (two teeth).
- `Nwin_div`: N(V)/P is the mean of the indicator of X = 0; `mean_pow`: the mean over one period of z^X is `Ex`.
- `tooth_hit_card`, `share_tooth`: a row p >= 1 strikes a column at exactly one phase; share 1 - 1/p.
- `twin_hit_card`, `share_twin`: a prime row p >= 5 strikes a column at exactly two phases; share 1 - 2/p.
- `Ex_X`: the mean of X is the sum over the columns of the product of the shares. `Ex_class`: the mean of F
  times the indicator of a class is `classShare` times the mean of F over the class.
- `theorem_A_exact`: every row with the same share σ r at every column of V; then the mean of X over a class is
  `#fixedSet * freeProd σ`.

Hypotheses the kernel needed that the written proofs did not state (findings):
- The share 1 - 2/p needs p prime with p coprime to 6 (`twin_hit_card`: 6 invertible mod p, and the two classes
  6^-1 and -6^-1 distinct, which needs p ≠ 2). The one-tooth share needs only p >= 1.
- The period link needs pairwise coprime moduli and nothing about primality.

### K2. The bound of theorem A_R. PROVED (kernel)

- `Ex_jensen`: for every z > 0, `z ^ (Ex g) <= Ex (z ^ g)` (the tangent of exp at the mean).
- `Ex_ge_class`: for F >= 0, `classShare * Ex(class) F <= Ex F`.
- `theorem_A_bound`: `classShare * z ^ (C_R * δ_R) <= E z^X`, z > 0.
- Over the starts: `class_mean` (the mean of X over the starts s ≡ s0 modulo every row of R is C_R δ_R),
  `theorem_A_starts` (the mean of z^X over one period is at least (∏_R 1/p) z^(C_R δ_R)), and `theorem_A_tooth`
  (one tooth, the class s ≡ 0: C_R the columns of the window with no row of R as a factor). With `twinRow` and
  `share_twin` the same theorems are theorem A2_R of session 57.

Findings:
- The bound holds for every z > 0; the written statement of session 56 says 0 <= z <= 1 (session 54 had z > 0).
  The kernel takes z > 0 (the power z^(C δ) is a real power).
- The class may be any residue s0 on any set R of rows and the window any finite set of offsets; the centred and
  band classes of sessions 54 to 57 are cases.

### K3. D and lemma K, one tooth and two teeth. PROVED (kernel)

- `D_product` (D of session 51): if no phase of any row strikes both a column of S1 and a column of S2, then
  `c (S1 ∪ S2) <= c S1 * c S2`, c = the probability that every column is struck.
- `K_right`: no phase of a row on two columns of V, every column of V missed with probability δ:
  `c V <= (1 - δ)^|V|`.
- `K_left_union`: every row r strikes each column of W at the share π r of its phases, no phase on two columns of
  W, w r = -log(1 - π r), S = the sum of w over the rows that strike a column of W. For every U ⊆ W and every
  real s: `max(0, 1 - δ e^s)^|U| <= P(every column of U struck, or S > s)`.
- `K_left`: the written form, `(1 - δ e^s)^|V| - P(S > s) <= c V` for δ e^s <= 1.
- `tail_mgf`: `P(S > s) <= exp(-t s + Σ_r π_r |W| (e^(t w_r) - 1))` for t >= 0.
- `tail_tooth`: rows p > m >= 1, distinct, π = 1/p: `P(S > s) <= exp(-m s + (e - 1)|W|)`.
- `tail_twin`: rows p > m >= 2, distinct, π = 2/p: `P(S > s) <= exp(-(m - 1)s/2 + 2(e - 1)|W|)` (lemma K2).
- `tooth_one_each`: a row p >= L has no phase on two columns of a window of L consecutive columns.
  `twin_one_each`: a prime row p >= 5 with p >= 3L + 1 has none.

Findings:
- D holds for any phase laws written as finite phase sets and for any two sets of columns, disjoint or not;
  rows with no phase are allowed. The step is `avg_prod_le`: at each phase one of the two sets is untouched, so
  the mean of the products is at most the product of the means.
- The left side of lemma K goes through by induction on the rows, with no ordering of the columns and no
  conditioning on the histories F_i. The induction gives the union form
  `P(all struck or S > s) >= max(0, 1 - δ e^s)^v` at every real s, with no hypothesis on δ e^s; the written form
  follows from it. Each row step is the scalar inequality `scalar_step`, which holds with no bound on π w (the
  linter flagged that hypothesis unused).
- What the induction uses of the rows: each row strikes every column of W at exactly the same share π r, and the
  weight is exactly w r = -log(1 - π r), so that e^(-w) = 1 - π. The tails use that the rows are distinct
  integers above m.
- The two-teeth tail: the kernel sums 2/(p(p - 2)) over all integers p > m, total 1/(m - 1) + 1/m; the constant
  2(e - 1) of lemma K2 comes from (m - 1)(1/(m - 1) + 1/m) <= 2. The proof gives (e - 1)(2 - 1/m) on the way.
- The window lemmas: one tooth uses no primality; two teeth uses it twice (p | 6δ gives p | δ; p | 2(3δ ± 1)
  gives p | 3δ ± 1).

### K4. Theorems F and Z from K1 to K3. PROVED (kernel)

- `split_c`: rows `low ++ high`: the probability that the window is all struck is the mean over the low rows of
  the probability that the high rows strike the open set of the low rows.
- `theorem_F` (abstract): `Ex_low (1 - δ1 e^s)^X - τ <= N/P <= Ex_low (1 - δ1)^X`, with the high rows HitEach on
  the window and τ any bound of the tail.
- `theorem_Z` (abstract): a class of the low rows, the free low rows with a common share σ:
  `classShare * ((1 - δ1 e^s)^(C δ2) - τ) <= N/P`, C = #fixedSet, δ2 = freeProd σ.
- `theorem_F_tooth`: the machine, distinct primes, high rows above m, m >= 1, L <= m + 1, window a..a + L - 1:
  the two sides of theorem F with τ = exp(-m s + (e - 1)L), at the start level (means over the period of the low
  machine).
- `theorem_Z_tooth`: the class s ≡ s0 on any set R of low rows: N/P >= (∏_R 1/p)[(1 - δ1 e^s)^(C δ2)
  - exp(-m s + (e - 1)C)], C the columns of the window with no row of R dividing s0 + x, δ2 the product of
  1 - 1/p over the free low rows, δ1 over the high rows. Theorem Z (session 54, R = rows up to y, centred) and
  Z_B (session 56, R = the band) are cases.
- `theorem_Z_twin` (Z2): the same in two teeth, rows primes >= 5, m >= 3L, m >= 2, the tail of lemma K2.
- `exceeds_of_Z_tooth`, `exceeds_of_Z_twin`: the instance form. If the explicit right side exceeds (1 - d)^L
  (d the product over all rows), then N(L) > P (1 - d)^L. The numbers are hypotheses.

Findings:
- The tail in theorem Z is taken over the open sets of the class only (subsets of the fixed columns). The kernel
  needed the support of the class (`Supp`, `Ex_mono_supp`, `openSet_fixed`): a bound that holds on the phase
  vectors of the class only. This is a construction detail of the proof.
- Z needs δ1 e^s < 1 strictly (the Jensen step takes a real power of 1 - δ1 e^s > 0); F needs only <= 1.
- F one tooth: m >= 1 and L <= m + 1 (the written L - 1 <= m). Z2: 3L <= m and m >= 2.

### K5. The conditional step with shared phases (B6 of session 56). PROVED (kernel)

- `Ex_prodPh`: the mean of a product of one factor per row is the product of the means.
- `step_joint`, `step_hist`, `step_conditional`: the history F is, for each row r, the set J r of the earlier
  columns H that r strikes. Then
  `P(ci open | F) = ∏_r #{phases with history J r that miss ci} / #{phases with history J r}`.
- `row_fixed` (one tooth, J r not empty, a row of R): exactly one phase has this history; at it the row strikes
  ci for certain or misses it for certain.
- `row_free` (one tooth, J r empty): with k the number of classes of the row among H, p - k phases have this
  history, and p - k - 1 of them miss ci when the class of ci is new, p - k when it is one of the k. So the share
  of a strike on ci is 1/(p - k) or 0, as written.

Findings: the step needs each row's history to have at least one phase (P(F) > 0, row by row); the counts need
p >= 1 and use no primality.

### K6. The fixed columns of a band (B1 of session 56). PROVED (kernel)

- `band_factor`: L < p^2 for every prime p > y2: a band-free n with 1 <= n <= L is y1-smooth or s t with s
  y1-smooth and t one prime above y2.
- `band_unique`: the factorisation is unique.
- `band_count` (y1 <= y2): `#{n <= L band-free} = #{n <= L y1-smooth} + Σ_(s <= L, y1-smooth) #{primes in (y2, L/s]}`.
  This is the written C = Ψ(L, y1) + Σ_(s <= L/y2) (π(L/s) - π(y2)), with π(L/s) - π(y2) written as the count of
  the primes in (y2, L/s] (the terms with s > L/y2 are 0).
- `band_twin`: two teeth: for 6L + 1 < p^2 for every prime p > y2, each band-free 6n - 1, 6n + 1 (1 <= n <= L) is
  y1-smooth or a y1-smooth number times one prime above y2.

Finding: "L < nextprime(y2)^2" enters only as "L < p^2 for every prime p > y2". The four-case count of session 57
(C = N(s, s) + N(s, t) + N(t, s) + N(t, t)) is written only.

### K7. C0, (I1), (I2), (I3), the recursions of T and D through an easy row, C2, C3

Part 1 (`LineSK7Identities.lean`). PROVED (kernel):
- `abel`: summation by parts.
- `I1`: T_k = U_k - d k a_k, with T_k = d Σ_(j>=k) (L - j) a_j - (1 - d) Σ_(j>=k+1) j a_j and
  U_k = L d Σ_(j>=k) a_j - Σ_(j>=k+1) j a_j. No hypothesis.
- `I2`: G'(z) - L d G(z) = (1 - z) Σ_(k>=1) U_k z^(k-1). `I1_gen`: (1 - d + d z) G'(z) - L d G(z) =
  (1 - z) Σ_(k>=1) T_k z^(k-1).
- `I3`: (1 - d + d z) G_L(z) - G_(L+1)(z) = (1 - z)^2 Σ_(k<=L) D_k z^k.
- `C0_conditional`: for every real q >= 101, if -log(1 - d) >= 2.4972 (1 - 1/ℓ^2)^2/ℓ^2 (ℓ = log q),
  θ <= 1.01624 q and W >= (q^2 - q - 2)/6, then θ < W(-log(1 - d)) and e^θ (1 - d)^W < 1.
Findings:
- (I2) and (I1) need only U_0 = 0, that is L d Σ a = Σ k a_k, at any total mass. (I3) needs only Σ b = d Σ a
  (D_L = 0).
- C0: the written proof uses that (q - 1)/ln^2 q increases from ln q > 2. The kernel uses ln q <= 4 q^(1/4)/e
  (from ln x <= x/e) and (1 - 1/ℓ^2)^2 >= 9/16 (ℓ >= 2), which leaves a polynomial inequality in q^(1/4) that
  holds for q^(1/4) >= 3.17. The primes 5 <= q <= 97 are the computed table (third kind, section 4).

Part 2 (`LineSK7RowClosure.lean`). PROVED (kernel):
- `pow_drop`, `pow_drop'`: z^(X - m) = z^X + m (1 - z) z^(X-1) + (1 - z)^2 Σ_(j < m - 1) (j + 1) z^(X - m + j).
- `C3_window`: one window, (1/r) Σ_c z^(X - m_c) = w^X - IS + SH. `C3_mean`: E_(M+r) z^X = E_M (w^X - IS + SH)
  on the machine M ++ [r].
- `IS_nonneg` (z, w >= 0, the tangent of x^X, `pow_tangent`), `SH_nonneg` (z >= 0), `SH_zero` (no phase on two
  openings).
- `C2_le` (0 <= z <= 1) and `C2_ge` (z >= 1): rows U that strike every column of the window at the share π u with
  no phase on two columns: E_(T ++ U) z^X <= E_T (1 - δ_U (1 - z))^(X_T). The one-set forms `C2_inner_le`,
  `C2_inner_ge` hold for any set of columns O, so the written form (S = the columns T leaves open) is a case.
Findings:
- C3 needs Σ_c m_c = t X, that is every opening struck by exactly t phases of r; m_c <= X is automatic.
- `pow_tangent` (b^n + n (a - b) b^(n-1) <= a^n) holds for all a, b >= 0 by one induction, with no case split
  on the order of a and b.
- C2 above z = 1 uses Bernoulli (1 - π k <= (1 - π)^k) and the product formula of K5.

Part 3 (`LineSK7EasyRow.lean`). PROVED (kernel):
- `easy_row`: the row r easy on V and the next column y0 ∉ V (no phase on two columns of V ∪ {y0}, every column
  struck at t of the n phases, θ = t/n): for every F,
  E_(M+r) F(X, Y) = E_M [θ X F(X - 1, Y) + θ F(X, 0) + (1 - θ X - θ) F(X, Y)].
- `T_point`, `T_recursion`: T'_k = (1 - (k + 1)θ) T_k + k θ T_(k+1) + d θ^2 k [(k + 1) a_(k+1) + (L - k) a_k],
  d' = d (1 - θ).
- `D_point`, `D_recursion`: D'_k = (1 - (k + 2)θ) D_k + (k + 1) θ D_(k+1) + d θ^2 (k + 1) a_(k+1).
Findings:
- Both recursions hold count by count: for every count x the identity of the integrands (`T_point`, `D_point`)
  holds, so they hold for every law of X; the proof is per-count algebra. Checked first symbolically (sympy,
  k <= 5, x <= 8, symbolic L, d, θ: 0 differences), then proved for all k, x.
- The kernel's T recursion reuses the joint lemma and so carries the next column y0 and its easiness as a
  hypothesis; the T statement itself uses only the window.

Every item went through to the end; no item stopped at an open step.

## 4. The ledger of line S, sessions 50 to 57

Kinds: K = kernel-checked (file, theorem); W = written proof only; N = rests on computed counts or published
bounds (for these: what a kernel statement would have to assume).

| session | PROVED entry | kind | where / what it rests on |
|---|---|---|---|
| 50 | size form of M (slice t at every lap n >= F_(t+1) - F) | W | |
| 50 | the class machine (a class of a lap sharing no row is the two-class machine with tooth distances a_p/n) | W | |
| 50 | columns at the mirror centre ((P + t)/2 open iff (3t ∓ 1)/2 free of 5..q) | W | |
| 50 | EL'(q) at q = 5..13; S2(q) at q = 5..29 | N | finite enumerations; a kernel form checks the machines by computation on the period |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 (h(1) >= d, N(2) P <= N(1)^2), PH0, the need identity | W | D1 is `D_product` at two adjacent columns plus the check that no row divides δ(9δ^2 - 1) at δ = 1 (to write in Lean) |
| 51 | E (h(L) >= d_up(L) π_L) | W | follows from D (kernel) |
| 51 | R1 (recursion of the covariance through one row) | W | |
| 51 | forms of the hazard; N(L) even | W | |
| 51 | second moment of the first lap, N(q) <= ρ P for q > 10^7 | N | the constant C_q < 1.4174 and the two estimates of Rosser and Schoenfeld; a kernel form takes those bounds as hypotheses |
| 52 | kernel `OnePrimeWalk` (walk_lands etc.) | K | `OnePrimeWalk.lean` (session 52; not rebuilt this session) |
| 52 | C0: P (1 - d)^W < 1, every q >= 5 | K + N | `LineSK7Identities.C0_conditional` for q >= 101, conditional on the two Rosser–Schoenfeld bounds; q = 5..97 by the computed rates (a kernel form: the 22 primes with d and θ as exact rationals and a certified bound of ln, a finite computation, to write) |
| 52 | C1: M1 one tooth with its closed form; pairs a multiple of r apart at most 1/r; Var X <= L d (1 - d) | W | |
| 52 | C1 two teeth: W_p(L) <= 4L/p; the reduction of M1 to the rows up to 3L + 1 | W | |
| 52 | C2: the closure of GF, both sides of z = 1, both teeth | K | `LineSK7RowClosure.C2_le`, `C2_ge` (with `hitEach_tooth`, `hitEach_twin`) |
| 52 | GF at every L <= 46 (one tooth), L <= 10 (two teeth), every q; GF on the rows 5, 7 | K + N | C2 (kernel) plus the integer certificates on the machines below L/2 (one tooth) and up to 3L - 2 (two teeth); a kernel form needs those certificates as computations |
| 52 | C3: E_(M+r) z^X = E_M w^X - E IS + E SH | K | `C3_window`, `C3_mean`, `IS_nonneg`, `SH_nonneg`, `SH_zero` |
| 52 | PAIR(1) | W | from C1 |
| 53 | (I1), (I2) | K | `LineSK7Identities.I1`, `I2`, `I1_gen` |
| 53 | OS gives SB; TS gives GF; SB gives the exponential form | W | the identities are kernel; the sign and calculus steps are written |
| 53 | B2: OS through an easy row | K + W | the recursion is `T_recursion`; the sign argument (OS passes) is written |
| 53 | B2: an independent row, one period | W | |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | N | the recursion (kernel) plus integer checks on the machines 2..23 and 5..23 |
| 53 | B3: the recursion of T through any row | W | the easy case is kernel |
| 54 | theorem A (aligned classes), the mean δ X_y, G_q(z) >= (1/P_y) z^(δ X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts`, `theorem_A_tooth` |
| 54 | the gate in closed form (K(ρ d, d), I(ρ)) | W | |
| 54 | the step of ρ (band factor) | W | |
| 54 | lemma K | K | `K_right`, `K_left`, `K_left_union`, `tail_tooth` |
| 54 | theorem F | K | `theorem_F`, `theorem_F_tooth` |
| 54 | theorem Z | K | `theorem_Z`, `theorem_Z_tooth` |
| 54 | the instance of Z (231 <= ln q <= 501, L = 10^9 + 1) | N | the count C = 54,862,052 (sieve) and the bounds of d_m, d_q (Rosser–Schoenfeld); kernel form `exceeds_of_Z_tooth` with these as hypotheses and the numeric inequality as `hnum` |
| 54 | B2: the chain frame, tilt map, base g_2 <= (1 - d_q)^L | W | |
| 54 | (I3) | K | `LineSK7Identities.I3` |
| 54 | the chain identity of the step law with Δ_2 | W | |
| 54 | B3: the recursion of D through an easy row | K | `D_recursion` |
| 54 | DK passes an easy row; independent row; one period | W | |
| 54 | NC at every L <= 57 for every q | N | the recursion (kernel) plus the DK cells on B_L in integers and the gap tables |
| 54 | B4: the recursion of D through any row | W | |
| 55 | B1: the closed forms of which classes exceed which statement | W | |
| 55 | B2: Proposition R (no class with L <= y^2 exceeds GF(7/8), EXP(7/8), LEM(7/8)) | W | |
| 55 | B2 (c): κ >= 0.895 exceeded, explicit instances | N | sieve counts and bounds of the products |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R (any set of rows in phase) | K | the K2 theorems with any R and any s0 |
| 56 | the identity of the fixed columns of a band | K | `band_factor`, `band_unique`, `band_count` |
| 56 | the two-term bound (Bonferroni with Abel partial summation) | W | its instances use the prime sums to 10^9 and the bounds above (N) |
| 56 | theorem Z_B | K | `theorem_Z_tooth` with R = the band |
| 56 | theorem B (every κ > 0 exceeded) | W + N | Rankin's bound for Ψ, the bounds of π(x), θ(x) and of ∏(1 - 1/p); a kernel form takes them as hypotheses (a long statement) |
| 56 | B2, B3, B4 instances (GF, EXP, LEM at 7/8, 1/2, ...; chain cells from ln q = 425) | N | the exact sums to 10^9 and the bounds above; kernel form `exceeds_of_Z_tooth` for the Z instances |
| 56 | B6: the conditional step | K | `step_conditional`, `row_fixed`, `row_free` |
| 57 | theorem A2_R | K | the K2 theorems with `twinRow`, `share_twin` |
| 57 | the gate with twin products | W | |
| 57 | lemma K2 | K | `K_left`, `K_right`, `tail_twin`, `twin_one_each`, `hitEach_twin` |
| 57 | theorem Z2 | K | `theorem_Z_twin` |
| 57 | the instance of Z2 (59.5 <= ln q <= 93.5, L = 10^9 + 1) | N | the count C = 20,410,209 (sieve, y = 28,109) and the bounds of ∏(1 - 2/p) at m and q (through T(x) and the bounds of ∏(1 - 1/p)); kernel form `exceeds_of_Z_twin` |
| 57 | the band identity in two teeth | K | `band_twin` (per number); the four-case count is W |
| 57 | theorem B in two teeth | W + N | as theorem B |

The conditional forms in Lean:
- `C0_conditional` (K7 part 1): the two Rosser–Schoenfeld bounds at q as hypotheses.
- `exceeds_of_Z_tooth`, `exceeds_of_Z_twin` (K4): the machine as a list of primes, the class, m, s, and the
  numeric inequality `hnum` (the explicit bound of Z above (1 - d)^L) as hypotheses. To make an instance a kernel
  theorem for every machine of an interval of ln q, the kernel would also take: the count C of the class (a
  sieve to 10^9, taken as a hypothesis), the bounds of the products over the rows up to m and up to q
  (Rosser–Schoenfeld; hypotheses), and the inequality `hnum` with those bounds, a finite real inequality
  (interval arithmetic). The machines of the interval enter only through the product over the rows above m.

## 5. Where line S stands

PROVED in the kernel for every q: the machine and its period (K1); theorem A_R and A2_R, exact and bound (K1,
K2); D, lemma K, lemma K2 with their tails and window conditions (K3); theorems F, Z, Z_B, Z2 and their instance
forms (K4); the conditional step B6 (K5); the band identity, one tooth and two teeth (K6); (I1), (I2), (I3), C2 on
both sides of z = 1, C3, the recursions of T and D through an easy row (K7); C0 for q >= 101 conditional on the
two Rosser–Schoenfeld bounds.
Resting on computed counts or published bounds: every instance at a large machine (Z at 10^9 in one and two
teeth, the GF/EXP/LEM instances, the chain cells), C0 at q <= 97, theorem B, GF at L <= 46 and L <= 10, OS at
L <= 58, NC at L <= 57.
The twin line stands at FW(q): N(W(q)) <= P (1 - d)^W(q), equivalently (C0) N(W(q)) = 0. OPEN. The build stops
at the covering of the fixed columns at L = W, where every row has phases on many of them (two classes a phase).

## 6. Next test

The kernel next: the sign steps written only (OS passes an easy row; DK passes an easy row; TS gives GF; SB gives
the exponential form; D1; E), each as a Lean file on top of K7, in that order. The open node is unchanged: the
twin covering on 5..19, 5..23, 5..29 at every L from q to W, exact against independent, split into raised shares,
rows used up and shared classes (section 6 of session 57).
