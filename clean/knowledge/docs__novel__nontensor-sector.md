# docs/novel/nontensor-sector.md

## Objects

1. Blocking B - "The one object that is NOT a product is BLOCKING, B = I - (x)_q E_q - the complement of a product" (L13-14).
2. Schmidt rank across a cut - "For a bipartition of the gears G1 | G2 (d1 = prod G1, d2 = prod G2, d1 d2 = P), CRT makes any function on Z_P a d1 x d2 matrix. Its rank is the SCHMIDT RANK across that cut" (L24-26).
3. Tensor-rank lower bound - "max over cuts of the Schmidt rank is a certified LOWER BOUND on the tensor rank over the full m-fold gear partition" (L28-30); table "TR_low" (L103-104).
4. Blocking vector - "b = 1 - (x)_q e_q", reshaped as "J - x y^T with J = 1 1^T, x = (x)_{G1} e_q, y = (x)_{G2} e_q" (L33-35).
5. Merge cut - "Cut off the TOP gear q'. Then V[r, k] = prod over i with (k+i) OPEN in the old machine of [ r+i in T_q' ]" (L46-48).
6. Singleton classes and literal pairs - "the vectors 1_{T - i} (one per realised singleton class), and single basis vectors e_r (one per realised literal pair, i.e. per offset difference +-2u' mod q')" (L53-55).
7. Window indicator - "v_n(k) = prod_{i<n} b(k+i),   F(M) = min{ n : v_n == 0 }" (L67).
8. rank_n profile - "The profile in between is the size of the sector at depth n" (L71-72).
9. Corridor cut - "the FIXED corridor cut {5,7} (d1 = 35 for every machine)" (L75).

## Laws, each with its status

1. RESULT 1 - "SCHMIDT RANK OF B = 2 EXACTLY, at every cut, at every machine, while the exposure E_M has rank 1 at every cut. Likewise BS = (x)S_q - (x)(E_q S_q) has operator Schmidt rank exactly 2." (L38-41). Status: PROVED "(two lines, above)" (L147); "asserted at machines 11/13/17 over ALL bipartitions (3, 7, 15 cuts)" (L150-151).
2. RESULT 2 - "rank_n(merge cut) = [n < F_old] + #singleton classes + #literal pairs <= 2n + 1" (L57-58). Status: structure PROVED "(|T| = 2 forces |O| <= 2 for n <= q')" (L147-148); "VERIFIED EXACTLY (measured rank == predicted rank at every row) at machines 11/13/17/19/23 for all n <= min(14, q')" (L60-61).
3. "rank_n <= min(2^n, d1, d2), with rank_1 = 2 and rank_F = 0" (L71). Status: PROVED (L148).
4. "(BS)^n = diag(v_n) S^n" (L69), "NILPOTENT, spectrum {0} at every depth" (L114).
5. RESULT 3, corridor cut - "the peak rank is 15, 26, 33, 35 at machines 13, 17, 19, 23 (at depths 6, 8, 10, 11) - it SATURATES the cut" (L75-77). Status: measured, "exact mod-p ranks at two primes, agreeing" (L72-73).
6. RESULT 3, all cuts - "AT EVERY FIXED CUT the peak rank rises from machine 19 to machine 23, and five cuts become FULL" with the 13-row table (L78-95). Status: measured, 13 cuts, 0 exceptions to "rises".
7. RESULT 3, single-gear cuts - "every SINGLE-GEAR cut is already FULL from machine 17 on (peak rank 5/5, 7/7, 11/11, 13/13, 17/17 at m17; and 19/19 as well at m19), while at machine 11 only the gear-5 cut is full" (L97-100). Status: measured.
8. "machine 11 13 17 19 23 / TR_low 6 17 54 161 326" (L103-104). Status: measured, certified lower bounds.
9. VERDICT - "the tensor rank of the deep window indicator grows at least like the largest available cut, ~ sqrt(P) = exp(Theta(y))" (L106-109). Status: "MEASURED (open): that the peak rank keeps saturating the cut, hence the sqrt(P) growth statement. Five machines" (L159-161).
10. "F(M) recovered as the depth where v_n vanishes: 7, 11, 18, 25, 34 at machines 11/13/17/19/23, asserted against the known ladder" (L157-158).
11. Cited: "the tropical 2-point boundary (r20 R37), the operator counting boundary (Constructor R41: no function of the marginal data bounds the index of the sum), and the bounded-moment LP that never bites (Lateral r21, margins 1e1..1e10 and growing)" (L118-121); "Constructor's independently measured truncation arity (3-point at 19/23, 4-point at 29)" (L171-172). Status: cited only.

## Regularities whose mechanism is open

1. "AT EVERY FIXED CUT the peak rank rises from machine 19 to machine 23" (L78) - 13 of 13 cuts; mechanism: open.
2. "saturation arrives cut by cut as the machine grows" (L99-100) - single-gear cuts full from m17, only gear 5 full at m11; mechanism: open.
3. Corridor-cut peak depths "6, 8, 10, 11" at machines 13, 17, 19, 23 (L76-77) - listed, not explained.
4. "Measured peaks reach 35/35 at {5,7} but only 326/391 at {17,23}; the deficit's law is unknown." (L196-197).

## Construction arguments

1. "Everything the machine can compute gear by gear is a tensor (Kronecker) product over the gears ... Framing; continues in Results 1-3.
2. Result 1: "Both x and y are non-constant 0/1 vectors (every gear has teeth and exposure), so SCHMIDT RANK OF B = 2 EXACTLY" (L35-38). Ends at "It does not grow. The difficulty of F is therefore not dimensional at depth 1." (L42-43).
3. Result 2: "the column depends ONLY on the old machine's opening pattern O inside the window, which is the merge law's own content. Since |T_q'| = 2, for n <= q' the column VANISHES unless |O| <= 2" (L50-52). Ends at "The MERGE DIRECTION IS FIXED-ARITY, and this is a structural reason why the merge law is a theorem at all." (L61-62). Scope: n <= q'.
4. Result 3: "Inclusion-exclusion gives v_n = sum_{I subset [n]} (-1)^{|I|} (x)_q (prod_{i in I} e_q(.+i)), so rank_n <= min(2^n, d1, d2)" (L69-71).
5. "a bounded answer means a fixed-arity rule exists, and an unbounded one means only an arity-free generator (nilpotency) can work" (L18-20), concluded at L169-177. Stops on the measured growth (L159-161).
6. "The growth is carried by (BS)^n = diag(v_n) S^n - which is NILPOTENT, spectrum {0} at every depth ... So the direction in which the sector grows is exactly the direction that has no spectrum, no eigenvalues, and no bounded-order correlation signature." (L113-117).
7. "adding a gear is cheap, reading a machine's own joint structure is not" (L179-180). Ends there.
---

## The owner's words

none attributed to the human. (A question is given without attribution: "The round-22 spine question was: HOW BIG is that non-factoring part, and DOES IT GROW WITH THE MACHINE?" L17-18.

## Open leads

1. "Open here: is rank_n = min(2^n, d1, d2) exactly in a range of n, i.e. is the sector GENERICALLY full? Measured peaks reach 35/35 at {5,7} but only 326/391 at {17,23}; the deficit's law is unknown." (L194-197).
2. "MEASURED (open): that the peak rank keeps saturating the cut, hence the sqrt(P) growth statement. Five machines; the cut cap d1 <= 400 is a compute limit, not a mathematical one." (L159-161).
4. Machine-23 run: "depths 1-6 are marked "." there because the support exceeded the 6e6 build cap" (L162-164).
6. Cuts not yet full at m23 (e.g. {7,13} 86/91, {5,7,11} 201/385; L86-95) - no later statement.
