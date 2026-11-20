# docs/novel/nilpotent-invariants.md

## Objects

1. Blocked walk N - "with `S` the slot shift and `B = diag(blocked)`, the blocked walk `N = BS` satisfies `N^n = diag(v_n) S^n` and `N^F = 0`, where `F = F(M)` is the machine's maximal gap" (L14-16).
2. Jordan decomposition - "a direct sum of nilpotent Jordan blocks, one block of size `g` for each gap of `g` slots: N ≅ ⊕_g J_g^{⊕ W_1(g)}" (L26-29).
3. Rank ladder - "rank(N^n) = Σ_g W_1(g) (g-n)_+ (the gap histogram's TAIL SUM)" (L36); "`r_L = rank(N^L)`" (L121).
4. Hermitian A = N + N^T - "a disjoint union of PATH graphs `P_g`" (L49-50).
5. Norm cliff - "‖N^n‖_op = 1 for every n < F, = 0 for n ≥ F" (L59).
6. Numerical radius w(N) - "max_{‖x‖=1} |⟨Nx, x⟩|" (L71).
7. Pseudospectral radius r_ε(N) and resolvent norm (L84-86).
8. Potential h - "`h : Z_P → R` with (*) h(k) - h(k-1) ≥ 1 for every BLOCKED slot k" (L95-97); osc(h) (L100).
9. Multiplicative certificate - "`w = exp(h/t)` ... a SCHUR TEST on `A`"; "`β = max_{k blocked} w_{k-1}/w_k`, `κ = max w / min w`" (L101-105).
10. Kernel flag - "`ker N ⊂ ker N^2 ⊂ …` is a nested family of SUBSETS of `Z_P`" (L110-111).
11. m_t(L) - "counts closed `2t`-walks on `Z` of range `L`" (L120-121).
12. Δ on the merge step - "the edges whose right endpoint is newly blocked by `q'`" (L127-128).

## Laws, each with its status

1. THEOREM (JORDAN = GAP HISTOGRAM) - "N ≅ ⊕_g J_g^{⊕ W_1(g)}"; "#{Jordan blocks of size exactly L} = W_1(L), largest block = F" (L25-37). Status: PROVED (L157); script: exact integers at machines 11/13/17/19, "the explicit permutation is built at machines 11 and 13 and the permuted matrix asserted EQUAL to `⊕_g J_g` entry by entry" (L163-166).
2. COROLLARY (INVARIANT COMPLETENESS) - "Every UNITARY INVARIANT of `N` is a function of the gap histogram `W_1` alone" (L39-42). Status: PROVED, "a corollary of unitary equivalence" (L157-158).
3. Path decomposition upgrade - "the Hermitian `A = N + N^T` being a disjoint union of PATH graphs `P_g` is exactly the symmetrised shadow of this Jordan decomposition" (L48-51).
4. (a) Norm cliff - "‖N^n‖_op = 1 for every n < F, = 0 for n ≥ F, ‖N^n‖_{S_p} = rank(N^n)^{1/p}"; "any envelope `‖N^n‖ ≤ C λ^n` with `λ < 1` forces `C ≥ λ^{1-F}`" (L56-65). Status: PROVED; script at machine 11, all n (L167-168).
5. (b) Numerical radius - "w(N) = ... = cos( π / (F+1) )   EXACTLY, F = π / arccos( w(N) ) - 1" (L71-72). Status: PROVED; script: "direction-independence ... to 6.7e-16 at machine 11"; Schur test "to 1e-9 at every machine" 11-19 (L169-172).
6. (c) Pseudospectrum - "‖(zI - N)^{-1}‖ = |z|^{-F} (1 + O(|z|)), r_ε(N) = ε^{1/F} (1 + o(1)), F = lim_{ε→0} log(1/ε) / log(1/r_ε)" (L84-86). Status: PROVED; script: "25.782, 25.107, 25.005 at machine 19 for `ε = 1e-6, 1e-12, 1e-24`" (L173-176).
7. Dequantisation - "`t · log ‖(zI-N)^{-1}‖ → F`. So THE (+,×) RESOLVENT COMPUTES THE (max,+) LONGEST PATH" (L88-90). Status: stated as consequence of (c).
8. (d) Potential bound - "`F ≤ 1 + osc(h)`, and it is TIGHT: `h(k) =` (distance back to the previous opening) achieves `osc = F - 1` exactly"; "`F ≤ 1 + log κ(w) / log(1/β(w))`" (L99-104). Status: PROVED (L160); script: "the additive and multiplicative certificates both asserted EXACTLY equal to `F` at machines 11-19" (L177-178).
9. (e) Kernel - "`ker N^n` is a COORDINATE subspace"; "`dim ker N^n` asserted equal to `P - Σ_g W_1(g)(g-n)_+`, and the kernel asserted to be a coordinate subspace at machine 11" (L109-110, L179-180).
10. (f) Moments reduce - "`tr(A^{2t}) = Σ_L m_t(L) r_L`"; "Verified `t = 1..6` at machine 11" (L120-123). Status: PROVED identity (L160) + script.
11. (f) Weyl on the merge step - "Measured: the longest run of consecutive newly-blocked slots is 1 at every step 11→13, 13→17, 17→19, 19→23, so `λ_max(Δ) = 1` and the Weyl bound is `2cos(π/(F_old+1)) + 1 = 2.85, 2.93, 2.97, 2.99 > 2`" (L128-131). Status: measured at 4 steps, 0 exceptions.

## Regularities whose mechanism is open

1. "the longest run of consecutive newly-blocked slots is 1 at every step 11→13, 13→17, 17→19, 19→23" (L128-130) - measured at 4 steps with no exception; mechanism: open.

## Construction arguments

1. "`N e_k = b(k+1) e_{k+1}`, so the directed graph of `N` is the disjoint union of the chains of consecutive blocked slots; between openings at `m` and `m+g` the chain is `m → m+1 → … → m+g-1 → 0`, a single Jordan block of size `g`." (L31-34). Complete.
2. "Every UNITARY INVARIANT of `N` is a function of the gap histogram `W_1` alone ... so no operator invariant can bound `F` except circularly." (L39-45).
3. "`N^n = diag(v_n) S^n` is a PARTIAL ISOMETRY: its singular values are `0/1` ... A step function: there is NO decay rate to estimate" (L56-62). Ends at "THE WHOLE OF `F` SITS IN THE CONSTANT" (L64-65).
4. "`h` increases by at least `L` along any run of `L` blocked slots, so `F ≤ 1 + osc(h)`, and it is TIGHT" (L99-100).
5. "`ker N^n` is a COORDINATE subspace ... Its DIMENSIONS are histogram tail sums - unitary data, circular - while its POSITION relative to the CRT gear tensor basis is not a unitary invariant at all." (L109-113).
6. "a closed walk's support is an interval, so it demands exactly an `L`-run of blocked slots" (L121-122). Ends at "No new information." (L125-126).
7. "The merge step's content is WHICH edges are added, never how many." (L132). Ends there.
---

## The owner's words

none attributed to the human. (A brief is quoted without attribution: "answering the round's brief "when the spectrum is empty, what carries the information?"" L8-9; "The natural next question - which the round-23 brief asked - is what the OTHER operator invariants see there" L17-20.

## Open leads

1. "Open here: does the numerical-radius SDP admit any tensor-structured dual certificate at all (the arity ladder measures exactly this)" (L215-216).
2. "and does a bound proved in the max-plus semiring dequantise to a usable resolvent bound." (L216-217).
3. "a bound proved in any one of them transfers by dequantisation" (L199) - no instance given.
4. "it is SDP-representable and every upper bound on it has a dual certificate.
6. "Not yet checked (agent without web access)" (L221).
