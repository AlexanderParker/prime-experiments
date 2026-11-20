# docs/novel/paired-holt-recursion.md

## Objects

1. n_w(M) - "the number of occurrences of the word w = (g_1, ..., g_j) as consecutive gaps in M's cyclic gap sequence, and sigma_i = g_1 + ... + g_i for its interior partial sums" (L27-29).
2. New gear and tooth set - "q' a new gear with tooth set T (|T| <= 2, gcd(P, q') = 1)" (L26-27).
3. coef(w) - "#{ r in Z_q' : r not in T,  r + sum(w) not in T, r + sigma_i in T for every i = 1..j-1 }" (L34-35).
4. Transfer-matrix diagonal - "The autocorrelation is the transfer-matrix diagonal." (L44).
5. Word-survival diagonal and eigenvalue scale - "generically q' - 2(j+1), so after normalising by the openings growth A(M+q') = (q'-2) A(M), the eigenvalue scale is (q' - 2j - 2)/(q' - 2)" (L45-47).
6. General-difference frame and collapse - "|T| = 1 (the gcd collapse q' | e in the general-difference frame)" (L49); "general-difference frame e = 344 ..., T = {0, -e}" (L95-96).
7. Copy parameter - "Parameterise copies by r = (o + kP) mod q'" (L82-83).

## Laws, each with its status

1. The recursion - "n_g(M + q') = sum over words w with sum(w) = g of  coef(w) * n_w(M)" (L32). Status: "SCRIPT-VERIFIED (exact identity, every gap value, four rungs including the degenerate one-residue case); the proof is a short counting argument (below), not yet kernel-checked" (L3-5). Rungs: [5,7,11,13] -> +17, 17 gap values; [5,7,11,13,17] -> +19, 23 gap values; e = 344, [3,5,7,11,13] -> +17, 22 gap values; e = 102 collapse, 26 gap values (L93-98). Round 21: "6714 words exact at 5005 -> 85085 and 10489 at 85085 -> 1616615" (L6-7).
2. Position-freeness - "The coefficient depends only on the word mod q' - it is position-free" (L37).
3. Diagonal - "coef(g) = ... q'-2 if q' | g, q'-3 if g = +-(t_2 - t_1) mod q', q'-4 otherwise ... THIS IS EXACTLY the round-19 exposed-set autocorrelation law c_q'(g)" (L41-44); "the j = 1 diagonal equals the c-law in all cases" (L100). Status: verified in all four runs.
4. Word survival - "generically q' - 2(j+1)" (L45); "the word-survival diagonals match q' - 2(j+1) generically (observed value sets printed per length)" (L100-101). Status: observed.
5. Contraction - "(q' - 2j - 2)/(q' - 2). Holt's one-residue system has (q' - j - 1)/(q' - 2): the paired system contracts TWICE as fast per unit of word length" (L47-48).
6. Degenerate case - "|T| = 1 ... degenerates the same formula to Holt's own one-residue recursion" (L49-51); verified at "e = 102 with 17 | e, T = {0}" (L97-98).
7. "an old opening at position o is killed in exactly |T| copies" (L81-82). Status: part of the paper proof.
8. Holt's Theorem 3.2 as read - "n_{s,j}(p'#) = (p'-j-1) n_{s,j}(p#) + n_{s,j+1}(p#)" (L147-148). Status: external.
9. Cited: "the round-19 anti-correlation deficit (x26, x6.7, x1400)" (L107-108); "The round-19 histogram residue law (richest classes at +-2u of gears 5 and 7, the log(c_5 c_7) variance reduction)" (L115-116). Status: cited measurements.

## Regularities whose mechanism is open

1. "the round-19 anti-correlation deficit (x26, x6.7, x1400)" (L107-108) - said to be "a spectral property of a matrix whose entries are KNOWN" (L109-110); not derived in this document ("open, now well-posed", L132).
2. Word-survival diagonal holds "generically" (L45, L101) - the non-generic cases are not characterised here.

## Construction arguments

1. "M + q' is q' concatenated copies of M's cycle with the new gear's kills applied. Because gcd(P, q') = 1, an old opening at position o is killed in exactly |T| copies - one for each tooth t: the unique lap k with o + kP = t mod q'. ... a maximal run g_1..g_j fuses into a single new gap in a given copy iff every interior opening is killed there (r + sigma_i in T) while both flanking openings survive (r not in T, r + sum not in T). Counting admissible r in Z_q' gives coef(w) ... no position dependence enters because r ranges over all of Z_q' for every occurrence." (L79-87). Complete on paper; "not yet kernel-checked" (L4-5).
2. "The coefficient depends only on the word mod q' - it is position-free - so the map from the old census vector to the new one is linear with universal coefficients." (L37-38). Complete.
3. "Word survival (a length-j word persisting unfused): generically q' - 2(j+1) ... the paired system contracts TWICE as fast per unit of word length." (L45-48).
4. "|T| = 1 ... degenerates the same formula to Holt's own one-residue recursion - his theorem is the collapsed case of this one." (L49-51). Complete.
---

## The owner's words

1. Referred to, not quoted: "The HUMAN DIRECTIVE's transfer-matrix frame now has its exact object: the round-19 anti-correlation deficit (x26, x6.7, x1400) and Constructor's p_j target can be restated on this recursion - the deficit is a spectral property of a matrix whose entries are KNOWN (the coef formula), not fitted." (L107-110).

## Open leads

1. "not yet kernel-checked" (L4-5); "Formalist: coef position-freeness and any fixed rung of the identity are finite and kernel-checkable" (L118-119).
2. "The project's lemma (D) / suppression law: the anti-correlation deficit as a spectral gap of the truncated paired transfer matrix - open, now well-posed." (L131-132).
3. "Constructor's p_j target can be restated on this recursion" (L108-109) - not done here.
5. "Import path from Holt not yet used: his eigenvector analysis ... and driving-term asymptotics" (L120-123). The eigenvector part is reported done in the header (L8-9); driving-term asymptotics are not.
6. "the paired version - do normalised paired-gap populations converge to the HL pair-correlation ratios? The recursion is the tool; not yet run." (L134-135) - the header (L8-9) points to paired-hlb-cycles.md for "the HL-B payoff".
7. "Eigenvector p-independence for the paired matrix: open by analogy with Holt, untested." (L138-139) - the header (L8-9) reports "q-independent Pascal eigenvectors shared with Holt's matrix"; section 5 was not updated.
