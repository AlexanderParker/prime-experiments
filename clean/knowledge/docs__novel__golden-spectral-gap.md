# docs/novel/golden-spectral-gap.md

## Objects

1. `A_q = Z_q - {u, -u}`, `u = 6^{-1} mod q`; per-gear DFT `hat_q(0) = q-2`, `hat_q(j) = -2 cos(2 pi j u / q)` "(j != 0, always real)" (L15-17).
2. Global transform on `Z_P`: `hat(j) = prod_q hat_q(j (P/q)^{-1} mod q)` (L19-20).
3. The golden gap: `max_{chi != trivial} |hat(chi)| / hat(trivial) = phi/3` (L22-25).
4. Tripled teeth: `{3u, -3u} = {(q+1)/2, (q-1)/2}`, "adjacent residues at the antipode" (L31-32).
5. The golden line: "the dominant oscillatory line of the log gap histogram ... at frequency 2/5" (L47-48).

## Laws, each with its status

1. `hat_q(j) = -2 cos(2 pi j u / q)` and the factorisation of the global transform (L15-20). Status: "PROVED (elementary, lines above) + SCRIPT-VERIFIED" (L53); "per-gear closed form vs direct DFT for gears 5..43 (max deviation 8e-14) ... global factorisation vs FFT at machine 17 over all 85085 frequencies (max deviation 4e-11)" (L58-61).
2. GOLDEN GAP: "hat_5(2) = -2 cos(4 pi/5) = phi = (1+sqrt 5)/2 exactly, and for every machine containing gear 5, max_{chi != trivial} |hat(chi)| / hat(trivial) = phi/3 = 0.53934..., attained only by gear 5's local-frequency +-2 mode" (L22-27). Proved in text; "confirmed by full character enumeration at machines 13 and 17" (L61-62).
3. T3 LAW: "6u = 1 (mod q) forces 3u = (q+1)/2 (mod q) ... hat_q(3) = -2 cos(pi/q) -> -2, near-extremal for a 2-point set, for every prime gear q >= 5" (L31-34). Status: "KERNEL-CHECKED since round 20 (`LiteralCapTable.tripled_teeth_antipode` in proofs/LiteralCapTable.lean ... for every gear forever - standard three axioms)" (L53-56); "asserted for all primes 5 <= q <= 100000" (L59).
4. "the round-19 identity 2u = 3^{-1} mod q" (L35-36), cited.
5. Measured (round 20): "the dominant oscillatory line of the log gap histogram at machines 29/31 is the golden line at frequency 2/5, and dividing by the closed-form arithmetic factor removes 99.6%+ of its power" (L46-49); "measured at machines 23/29/31" (L62).

## Regularities whose mechanism is open

1. "the project's repeated empirical finding that gear 5 controls all corridor phenomenology (AP lemma, adjacent-gap exclusion, address pinning)" (L43-45): the golden gap is offered as its "spectral-gap form"; no derivation of those phenomena from the gap is given here.
2. The golden-line collapse "removes 99.6%+ of its power" (L49): the remainder is not discussed.

## Construction arguments

1. "Each gear blocks two residues (teeth) mod q, so its indicator is a two-term exponential sum, and the whole machine's Fourier transform factorises over gears." (L5-7). Completed.
2. The gap is gear 5's alone: "all other gears contribute max ratio 2 cos(pi/q)/(q-2) < phi/3, and mixing gears only shrinks the product" (L27-29). Completed.
3. "6u = 1 (mod q) forces 3u = (q+1)/2 (mod q), so the tripled teeth {3u, -3u} = {(q+1)/2, (q-1)/2} are adjacent residues at the antipode" (L31-32). Completed (kernel). The line

## Open leads

1. "whether a genuine large-sieve inequality on W_j (window counts) can be run from the exact spectrum is an open next construct" (L78-80).
2. "Any future large-sieve or spectral bound on window counts starts from these exact coefficients." (L68-69).
3. "the gap phi/3 bounds how fast exposure equidistributes" (L77-78): stated, not developed.
4. "Not yet checked (agent without web access). To check: ..." (L84-88).
