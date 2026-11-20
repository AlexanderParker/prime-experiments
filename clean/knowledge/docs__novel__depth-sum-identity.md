# docs/novel/depth-sum-identity.md

## Objects

1. The machine: "gears Q = {primes 5..y}, period P = prod Q, openings = residues avoiding both teeth {u, -u} of every gear (u = 6^{-1} mod q)" (L12-14).
2. `W_j(g)`: "number of cyclic windows of j consecutive gaps whose sum is g" (L14-15).
3. `c_q(g) = #{r mod q : r and r+g both exposed to gear q}`, "(closed form, round 18: q-2 if q | g; q-3 if 3g = +-1 mod q; q-4 otherwise)" (L15-16).
4. `F_j = max{g : W_j(g) > 0}`: "the spectrum objects of Jacobsthal-type problems" (L30-32).
5. Renewal decomposition: "W_1(g) = [closed form] x [renewal factor], isolating the interior disjunction as the single unexplained object" (L93-94).
6. Holt's constellation for a twin-slot pair at lag g: "(2, 6g-2, 2), with boundary points {0, 2, 6g, 6g+2}" (L119-120).

## Laws, each with its status

1. The identity: "for every g >= 1: sum_{j >= 1} W_j(g) = prod_{q in Q} c_q(g)" (L16-19). Status: "PROVED (one line) + SCRIPT-VERIFIED (finite, exact) + BOTH HALVES KERNEL-CHECKED at machine 13 (round 22, proofs/DepthSum.lean); the GLUE between the halves is not" (L40-42). Script: machines 11, 13, 17, 19, 23, 29, "all g = 1..64, integer-exact, zero mismatches" (L49-51).
2. Corollary (depth-uniform bound): "W_j(g) <= prod_q c_q(g) for every j" (L21-23).
3. `c_q` closed form (round 18), "asserted against brute force at every use" (L51-52).
4. Kernel, abstract half: `DepthSum.window_depth_unique` and `DepthSum.depth_partition` "(sum_j W_j(g) = the count of starts reaching g at SOME depth; the per-depth sets are pairwise disjoint)" (L53-58).
5. Kernel, machine-13 half: `DepthSum.depth_sum_at_13`: "over the whole 5005-slot period, the lag-g opening-pair count EQUALS c_5 c_7 c_11 c_13 for every g < 40"; `DepthSum.depth_sum_hl_form` "prod_q (q - nu_q({0,2,6g,6g+2}))"; "Both depend on NO AXIOMS AT ALL" (L59-63).
6. Round 26, periodicity bridge (`proofs/Machine13Per.lean`): `Machine13.opSeq_shift (n) : opSeq (n + 1485) = opSeq n + 5005`, `Machine13.g13_shift`, `Machine13.windowSum_g13_shift`; base case `Machine13.ow13_1485 : ow13 1485 = 5005`, "NO AXIOMS" (L69-79). "`1485 = prod (q - 2)` openings per period of `5005` slots" (L77).
7. Correspondence with Holt: "Under that correspondence sum_j W_j(g) = prod_q c_q(g) IS his Corollary 1. Verified by assertion, not argued: research/holt_correspondence.py checks the correspondence exactly and confirms N2(g) equals Holt's RHS to the unit." (L121-123).
8. "at machine 17, g = 5, this project's n_g = 4,230 against Holt's n_{s,J} = 0, so the correspondence is a specialisation, not an identification of the whole framework" (L131-133).

## Regularities whose mechanism is open

1. "isolating the interior disjunction as the single unexplained object" (L93-94): the renewal factor of `W_1(g)` is named as unexplained.
2. "Nobody has a formula for any single depth j" (L7-8): only the sum over depths is closed.

## Construction arguments

1. "every ordered pair of openings (r, r+g) is the endpoint pair of exactly one window - the one spanning the j gaps between them (j <= g since gaps are >= 1); conversely every j-window with sum g is such a pair. The RHS counts the pairs by CRT." (L44-47). Completed. It gives the sum over depths only;
2. "a window from a given start summing to g has a UNIQUE length, because a strictly increasing position sequence makes j |-> pos(a+j) - pos(a) injective" (L54-56). Completed (kernel).
3. "So the enumeration IS periodic as a kernel fact, and the depth-`j` window counts of `depth_partition` are counts over one period." (L79-81).

## The owner's words

none (the verdict was "recorded by the manager", L110-111; no words of the human are quoted).

## Open leads

1. "STILL NOT done, and it is now the ONLY missing step: the BIJECTION between the `N` window starts of one period and the `P` residues - i.e. that `(Finset.range 1485).filter (windowSum ... = g)` and `pairCount13 g` count the same objects. That is a `Finset` re-indexing argument, no longer a fact about the machine." (L82-86).
2. The kernel halves exist at machine 13 only, `g < 40` (L41, L59-61).
3. "the interior disjunction as the single unexplained object" (L93-94); nothing later in the document picks it up.
4. The depth-uniform bound "applies at machines far beyond any scan (the same arithmetic reaches y = 53+)" (L33-34); no such application is recorded here.
5. "STANDING LESSON ... Any entry in this register whose verdict predates a new arXiv listing in its area should be re-checked before publication, not before citation." (L135-142).
