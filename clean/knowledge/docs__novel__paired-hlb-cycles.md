# docs/novel/paired-hlb-cycles.md

## Objects

1. Twin-slot machine - "The project's twin-slot machines delete two residue classes per gear; their surviving slots are twin-candidate pairs" (L75-76); "slot frame; gears q >= 5 prime, teeth T_q = {u, -u}, u = 6^{-1} mod q; machine M_y = all gears 5..y, period P = prod q, openings = surviving slots" (L89-90).
2. c_q(g) and H_g - "c_q(g) := #{r in Z_q : r, r+g not in T_q}  =  q - nu_q(H_g), where H_g = {0, 2, 6g, 6g+2} and nu_q counts its distinct residues mod q" (L94-96).
3. n_g(M) - "the population of gap value g in M's cyclic gap sequence" (L104-105).
4. N2(g) - "prod_{q<=y} c_q(g) (the CRT count of opening pairs at lag g)" (L105-106).
5. N3(0,t,g) and c_q(X) - "N3(0,t,g) = prod_q c_q({0,t,g}) (triples; c_q(X) = q - |union_x (T_q - x)|)" (L106-107).
6. S(g) - "prod_{5<=q<=6g+2} (q - nu_q(H_g))/(q-4)" (L119).
7. m_{s,j}(M) - "Aggregating word counts by (sum s, length j)" (L128-129).
8. A_q and its eigenvectors - "A_q = diag(q-2j-2) + superdiag(2j)"; "v^(k)_j = (-1)^(k-j) C(k-1, j-1) (inverse Pascal)" (L136-138).
9. Sporadic term - "the finitely many residue coincidences mod q'" (L134).
10. Word-level transfer - "For a word W occurring in M and a copy residue r in Z_q', the fate of W is deterministic: opening at offset sigma killed iff r + sigma in T; if both ends survive, W fuses to the image word (splits at surviving interiors)" (L149-151).
11. S_k - "S_k  =  sum_{0 < t_1 < ... < t_k < g}  N_{k+2}(0, t_1, ..., t_k, g),   S_0 = N2(g)" (L202).
12. y_0(g) - "the least y for which the pinch lower bound is positive" (L235-236).
13. rho, A, B - "rho(y,g) = sum_t prod_q c_q({0,t,g})/c_q({0,g})  =  A(g) * B(y)/B(6g+2) ... B(y) = prod_{5<=q<=y} (q-6)/(q-4)" (L243-244).
15. Holt's n_{s,j} and the constellation s = (2, 6g-2, 2) - "Holt's n_{s,J} counts instances of a constellation with NO ROUGH NUMBER between the boundary points" (L63-64; L26-36).
16. The window (y, y^2] - "Primality of survivors lives in the window (y, y^2] - the project's own horizon theorem" (L271-272).

## Laws, each with its status

1. LOCAL FACTOR IDENTITY - "c_q(g) ... =  q - nu_q(H_g)"; "c_q(g) = q-2 iff q | 6g, q-3 iff q | 6g -+ 2, q-4 otherwise" (L92-97). Status: proved (L99-101); "Asserted for all q < 2000, g in 1..59 plus boundary cases" (L101-102); "KERNEL-CHECKED since round 22 at all four gears of machine 13 for every g < 40 - `DepthSum.local_factor_5/7/11/13` (proofs/DepthSum.lean), NO AXIOMS" (L5-7); product form `DepthSum.depth_sum_hl_form` "over the whole 5005-slot period" (L8-9). Attribution: "THE LOCAL-FACTOR IDENTITY IS HOLT'S, SPECIALISED" (L33).
2. Depth-sum identity - "sum_j W_j(g) = N2(g) (Lateral, round 20, proved)" (L111). Attribution: "THE DEPTH-SUM IDENTITY IS HOLT'S COROLLARY 1" (L40).
3. PAIRED HL-B IN CYCLES (pinch) - "N2(g) - sum_{t=1}^{g-1} N3(0,t,g)   <=   n_g(M)   <=   N2(g)" (L109). Status: proved (L111-113); "the pinch exact at machines 13/17/19 by full sieve for every g <= 26" (L123-124).
4. Convergence - "n_g(M_y) / n_g'(M_y)  ->  S(g)/S(g')" with "N3/N2 ~ prod (q-6)/(q-4) -> 0 like 1/(log y)^2" (L115-119). Status: proved with rate; verified "through y = 10^6 by pure CRT products, e.g. n_5/n_4: target 3.150, interval [3.06, 3.22] at y = 10^6; correction sums falling 0.20 -> 0.02 (g=4) across y = 10^2..10^6" (L124-126).
5. Aggregated recursion - "m_{s,j}(M + q')  =  (q' - 2j - 2) m_{s,j}(M)  +  2j m_{s,j+1}(M)  +  sporadic" (L131); "measured share 6.9% at the +17 rung" (L134-135). Status: "generically" (L129); sporadic share measured at one rung.
6. Eigenvector identity - "INDEPENDENT of q and IDENTICAL to the eigenvectors of Holt's one-residue matrix"; "eigenvalues (q-2j-2)/(q-2) vs (q-j-1)/(q-2). Verified in exact rational arithmetic for q in {17, 19, 101, 997}, k <= 12, both systems." (L140-146).
7. Word-level transfer - "gives n_w(M + q') EXACTLY - verified for every one of 6714 words (sum <= 24) at 5005 -> 85085 and 10489 words at 85085 -> 1616615" (L152-154).
8. Holt correspondence checks - "(A) the twin-slot survivors of the project's machine ARE exactly the left endpoints of the gaps of 2 in the cycle of rough numbers (1,485 of them at P = 30,030; 22,275 at P = 510,510, sets equal); (B) N2(g) = prod_q c_q(g) equals, to the unit, ... Holt's right-hand side - at every g <= 6 and both machines; (C) ... at machine 17, g = 5: n_g = 4,230 while Holt's n_{s,J} = 0" (L54-60). Status: assertion-checked (`research/holt_correspondence.py`).
9. Doubled spacing - "q - (2j+2) = q - 2j - 2 is the diagonal measured here, against q - (j+1) for one-residue words of length j" (L46-48). Status: "DERIVED RATHER THAN OBSERVED" (L45).
10. Status: proved; "verified exactly by full sieve at machines 13 and 17 for g = 4, 5, 6, 8, 10 and k <= 3, together with the alternation" (L218-219).
11. MOMENT FORM - "S_k  =  sum_j C(j-1, k) W_j(g)"; "S_1 = sum_j (j-1) W_j OVERCOUNTS sum_{j>=2} W_j by exactly sum_{j>=3} (j-2) W_j" (L213-216). Status: proved + verified (same runs).
12. Order-1 vs order-3 thresholds - table g = 6..30: "y_0 order 1  41 53 67 103 199 467 1009 2609"; "y_0 order 3  41 53 67 79 97 127 167 367" (L223-225); "never worse, and log y_0 falls by up to a factor 1.35 ... (log y_0/sqrt g moves from ~1.44 to ~1.08 but stays flat)" (L227-228). Status: computed.
13. EFFECTIVE POLIGNAC IN THE PAIRED SIEVE - "for EVERY y >= y_0(g) the gap value g occurs in M_y's cyclic gap sequence - unconditionally, with no scan" (L236-238); table y_0(g) for g = 2..100 (L248-251); "log y_0(g)/sqrt(g) confined to [1.305, 1.531] over g in [10, 100]"; "THE EFFECTIVE THRESHOLD IS y_0(g) = exp(Theta(sqrt(g))) - not polynomial in g" (L253-255). Status: the existence statement is proved from the pinch; the Theta(sqrt g) shape is measured on the table.
14. "Every gap up to g = 2, 3, 4, 5, 6, 8, 10 is already guaranteed at y = 6g+2 itself." (L259-260).
15. Max-gap consequence - "F(2,y) >= 3 G(y) ~ c (log y)^2: 60, 90, 180, 240 at y = 10^3..10^6. The truth is of order y^2 (F(2,37) = 264 already)." (L265-266).
16. Period share - "y^2 / P_y  =  exp( -(1+o(1)) y ) of the period: 2.2e-4 at y = 19, 1.1e-9 at y = 37, 2.6e-34 at y = 101" (L274-276).
17. Holt's Corollary 1 as quoted - "sum_{j >= J} n_{s,j}(p#)  =  prod_{q <= p} (q - nu_q(s))" (L26-28). Status: external result, read from arXiv:2502.20470.

## Regularities whose mechanism is open

1. Order-3 flatness - "log y_0/sqrt g moves from ~1.44 to ~1.08 but stays flat" (L228), over 8 values of g.
2. "Every gap up to g = 2, 3, 4, 5, 6, 8, 10 is already guaranteed at y = 6g+2 itself." (L259-260; table L248-249 gives y_0 = 14, 20, 26, 32, 38, 50, 62 = 6g+2). reason: open.
3. "sporadic ... measured share 6.9% at the +17 rung" (L134-135) - one number, no law.

## Construction arguments

1. Local factor: "the forbidden r are {u, -u, u-g, -u-g}; multiplying by the unit -6 and shifting by +1 maps this set to {0, 2, 6g, 6g+2}; affine bijections preserve distinctness. QED." (L99-101). Complete.
2. Pinch: "Lower: every j>=2 window summing to g has an interior opening at some offset t in (0, g); the union bound over t majorises sum_{j>=2} W_j. QED." (L112-113). Complete; slack identified at L215-217.
3. Convergence: "since c_q(g)/c_q(g') = 1 for every q > 6 max(g,g') + 2, the population ratio of two fixed gaps converges with explicit rate to a FINITE product" (L115-117).
4. Eigenvectors: "2(k-j) v_j = -2j v_{j+1} in the paired case and (k-j) v_j = -j v_{j+1} in Holt's - the factor cancels, only the binomial recursion survives." (L142-143). Complete.
5. Doubled spacing: "A paired gap word of length j is a constellation with 2j+2 boundary points ... a one-line consequence of the point count" (L45-50). Complete.
6. Word fate: "opening at offset sigma killed iff r + sigma in T; if both ends survive, W fuses to the image word (splits at surviving interiors)." (L150-151). Complete (verified at two rungs).
7. "Since a depth-j window at lag g has exactly j-1 interior openings, S_k  =  sum_j C(j-1, k) W_j(g)" (L210-213). Complete.
8. Square root: "the correction sum has g-1 terms each of size ~ C/(log y)^2, so positivity needs log y >~ sqrt(g)" (L257-258).
10. Boundary: "The pinch is a FULL-PERIOD statement. Primality of survivors lives in the window (y, y^2] ... and that window is a share y^2 / P_y  =  exp( -(1+o(1)) y ) of the period" (L270-276).
11. Object separation: "his constellation forbids ANY rough number in the 6g-2 span, ours forbids only twin candidates" (L60-61). Complete.
---

## Open leads

1. "whether the TRUE threshold is polynomial in g remains open" (L314).
2. "The project's lemma (D): the deficit measured there is the deviation of QUALIFYING-gap correlations from this document's baseline; the exact eigenbasis is the right frame to pose it in." (L306-308) - not posed here.
4. "Holt's open asymptotics (driving-term analysis): the paired version inherits them with doubled spacing." (L309-310).
5. "Kernel-checkable pieces (finite, named for Formalist if ever wanted): the identity for fixed q; one rung of the word-level transfer; the eigenvector identity for fixed size." (L189-191). The identity is reported kernel-checked (L5-9); the other two are not.
6. "no unconditional prime-side consequence has been found from it" (L281-282).
7. Correction to `docs/novel/depth-sum-identity.md` "flagged to that lane" (L42-44) - outcome not stated.
8. The two y_0 tables differ at g = 6, 8, 10: "41 53 67" (order 1, L224) against "38 50 62" (L249); the document does not comment.
