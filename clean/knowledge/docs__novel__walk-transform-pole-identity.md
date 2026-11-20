# docs/novel/walk-transform-pole-identity.md

## Objects

- a1. "Machine `M_y`: gears the primes `5..y`, gear `q` blocks slot `k` iff `6k = -+1 (mod q)`, i.e. `k = +-v_q` with `v_q = 6^{-1} mod q`. `P = prod q`, `N = prod (q-2)` openings per period, `chi` the open indicator, `B = 1 - chi`" (L20-23).
- a2. W(s): "`W(s) = min{d >= 1 : chi(s+d) = 1}`" - "how far is it from here to the next surviving slot" (L10-11, L23).
- a3. "`g(o)` the gap starting at the opening `o`, `lambda = P/N` the mean gap" (L23-24).
- a4. Ghat: "`Ghat(m) := sum over openings o of g(o) e(-mo/P)`" (L30) - "the opening set weighted by the gap that starts at each opening" (L14).
- a5. Shat: "`Shat(m) = sum over openings o of e(-mo/P) = prod_q hat_q(m c_q)`, `hat_q(0) = q - 2`, `hat_q(j) = -2 cos(2 pi j v_q / q)`, `c_q = (P/q)^{-1} mod q` (the CRT frequency each gear sees)" (L43-45).
- a6. Dhat: "the gap-FLUCTUATION transform" (L48).
- a7. S_q: "`S_q = (q-2) + sum_{k=1}^{q-1} |2 cos(2 pi k / q)|`" (L65).
- a8. Tooth-counterfactual family / null family: "a null family that fixes the density and moves only the residue classes" (L92-93; L70).
- a9. L2cert: "the smallest `L` whose Chebyshev bound drops below 1" (L138-139).
- a10. Three forms priced by term count: scan ("`2 pi(q) (F+1)` residue tests"), flat/DFT ("`P` coefficients"), inclusion-exclusion ("`2^{F+1}` gear-factorised terms") (L110-121).
- a11. The 9g floor: "compute the first integer outside a union of `2 pi(q)` arithmetic progressions from the `pi(q)` residues of `s` alone" (L154-155).
- a12. Depth-SUM identity (cited): "`sum_{j>=1} W_j(g) = prod_q c_q(g)` is closed form while its depth-1 term is not" (L124-125).

## Laws, each with its status

- b1. IDENTITY 1 (pole identity): "For every `m != 0`, What(m) * (1 - e(m/P)) = - e(m/P) * Ghat(m)"; "At `m = 0`: `Ghat(0) = P` and `What(0) = sum_g W_1(g) g(g+1)/2`" (L27-32). "**PROVED** (three lines from the recursion) ... verified at ALL nonzero frequencies at m11/13/17/19, max relative error 6.95e-16 / 3.49e-16 / 2.93e-16 / 5.07e-16" (L99).
- b2. Recursion: "`W(s) = 1 + B(s+1) W(s+1)`" (L34). Exact, used in the proof.
- b3. "`Shat = prod_q hat_q(m c_q)`": "**PROVED** (CRT) + SCRIPT-VERIFIED to 3e-12" (L100). "The project's round-20 statement of the machine DFT (`golden-spectral-gap.md`, lateral item 29a) omits it [c_q]; the corrected form is gated here on the first 4000 frequencies at four machines" (L58-60).
- b4. IDENTITY 2 (split): "Ghat = lambda * Shat + Dhat"; "By Parseval the energy shares are exactly `lambda^2 : Var(g)`, i.e. closed-form share = lambda^2 / (lambda^2 + Var(g)) = 0.7683, 0.7385, 0.7117, 0.6902 at m11, m13, m17, m19, decreasing in the machine." (L40-54). "**PROVED** + SCRIPT-VERIFIED (exact agreement)" (L101).
- b5. IDENTITY 3 (L1 blindness): "sum_m |Shat(m)| / P = prod_q S_q / q ... which is INDEPENDENT OF THE TOOTH VECTOR" (L62-68). "**PROVED** (`k -> k v_q` is a permutation) + SCRIPT-VERIFIED at all 30 / 180 / 1440 tooth vectors" (L102).
- b6. "`F` varies over that family by a factor 1.83 / 2.50 / 2.29 at m11 / m13 / m17" (L70-71). Measured.
- b7. "Per-gear factor `S_q/(q-2) -> 1 + 4/pi = 2.2732`; the measured mass ratios grow by x2.32, x2.31, x2.31 per gear." (L72-73).
- b8. Term-count table, "EXACT COUNTS" (L103): y / P / N / F / scan tests / flat terms / IE subsets = 11 / 385 / 135 / 7 / 48 / 385 / 2^8; 13 / 5005 / 1485 / 11 / 96 / 5005 / 2^12; 17 / 85085 / 22275 / 18 / 190 / 85085 / 2^19; 19 / 1616615 / 378675 / 25 / 312 / 1616615 / 2^26; 23 / 37182145 / 7952175 / 34 / 490 / 37182145 / 2^35 (L112-117). "The scan (`2 pi(q) (F+1)` residue tests) wins at every machine." (L119).
- b9. L1 vacuity: "bound / main term at L = F: 2.740, 5.254, 8.501, 15.37 at m11, m13, m17, m19" (L129-130). "MEASURED, exact" (L104).
- b10. L2 vacuity: "L = F-1: bound 63.2 / 669.2 / 6948.9 / 89921.7 vs TRUE 4 / 12 / 20 / 20 - vacuity 15.8x / 55.8x / 347.4x / 4496.1x, growing; L = F: bound 49.0 / 612.6 / 6373.2 / 81565.3 vs TRUE 0 - NO CERTIFICATE" (L131-135). "MEASURED, exact" (L104).
- b11. L2cert over the counterfactual family: "m11 F in [6,11] L2cert in [35,131] median L2cert/F 7.7x; m13 F in [10,25] L2cert in [280,637] median 29.4x; m17 F in [14,32] L2cert in [2119,4989] median 161.3x; spearman(F, L2cert) = -0.038, +0.023, -0.186" (L141-144). Measured.
- b12. Pole-phase law: "now identified as the `m`-th Fourier coefficient of `W`, which explains why the phase `90 + 180k/p` degrees appeared at every gear and frequency - it is the argument of `-e(m/P)/(1-e(m/P))`" (L163-165).
- b13. "'no character-sum form beats the scan' - **OPEN** - none was found here, and none is claimed absent" (L105).

## Regularities whose mechanism is open

- c1. Closed-form energy share "0.7683, 0.7385, 0.7117, 0.6902 at m11, m13, m17, m19, decreasing in the machine" (L52-54) - mechanism: open for the decrease.
- c2. L2 vacuity "15.8x / 55.8x / 347.4x / 4496.1x, growing" (L134) - mechanism: open for the growth.
- c3. "spearman(F, L2cert) = -0.038, +0.023, -0.186" (L144): "its variation is essentially uncorrelated with the quantity it is supposed to bound, and at the largest machine the correlation is NEGATIVE" (L146-148) - mechanism: open; the document's reading is "what they vary with is not `F`" (L150).
- c4. TRUE number of empty windows at L = F-1: "4 / 12 / 20 / 20" at m11..m19 (L133) - reported, mechanism: open.

## Construction arguments

- g1. Pole identity from the recursion: "`W` satisfies the exact recursion `W(s) = 1 + B(s+1) W(s+1)` (if `s+1` is open then `W(s) = 1`; otherwise `W(s) = 1 + W(s+1)`)" (L34-35). Ran to completion (Identity 1).
- g2. CRT frequency: "the additive character mod `P` factors over the gears as `m s / P = sum_q m c_q s_q / q`, so gear `q` sees frequency `m c_q`, not `m`" (L56-57). Ran to completion.
- g3. L1 blindness: "INDEPENDENT OF THE TOOTH VECTOR (`k -> k v_q` permutes the summands because `v_q` is invertible). Hence the trivial (large-sieve shaped) character bound on the number of openings in a window is IDENTICAL at every member of the tooth-counterfactual family" (L67-70). Ran to completion as a negative: "No bound built from `|Shat|` alone can determine `F`" (L71-72).
- g4. Stopped there; the open form is "is the gap-weighted opening transform computable below a scan?" (L157-158).
---

## Open leads

- f1. "'no character-sum form beats the scan' - OPEN - none was found here, and none is claimed absent" (L105).
- f2. "the floor is now the single question 'is the gap-weighted opening transform computable below a scan?'" (L156-158).
- f3. "`Dhat`, the gap-FLUCTUATION transform, is not [closed form]" (L48).
- f4. "Identity 1 says exactly which object carries the irreducible content: `Ghat`, the gap-weighted opening transform, i.e. depth-1 adjacency selection" (L122-124) - no later step on Ghat in this document.
- f6. Ramanujan-sum fact "textbook fact, not re-fetched" (L179).
