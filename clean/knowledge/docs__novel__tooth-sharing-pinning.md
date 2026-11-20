# docs/novel/tooth-sharing-pinning.md

## Objects

- a1. Slot frame: "slot k = the pair (6k-1, 6k+1); gear q blocks the two residue classes k = +-(6^{-1} mod q) mod q" (L9-10).
- a2. Twin gear pair (p, p+2) with u' = (p+1)/6 and P = p(p+2) (L21-22).
- a3. SHARED TOOTH: "the two gears' teeth carry the same numeric value u' (u' = 6^{-1} mod p and u' = -6^{-1} mod (p+2))" (L24-26).
- a4. PINNED DOUBLE-KILL CLASSES: "k = +u', -u', +u'(p+1), -u'(p+1) (mod P)"; equal-sign classes are SPLIT kills, mixed classes are SAME-MEMBER kills (L28-38).
- a5. TWIN-PRODUCT SLOT: "At k = u'(p+1) both gears kill the SAME member, the semiprime p(p+2)" (L38-45).
- a6. WASTE COROLLARY: "every twin gear pair donates >= 2 deterministic in-window wasted kills" (L47-50).
- a7. Roots-of-unity law (constructor R6): "for ANY gear pair (q, q'), slot k is hit by both iff 36 k^2 = 1 (mod qq')" (L52-53).
- a8. SHARING LAW (lateral r2): "survivors per full period = prod(q-2) regardless of phases" (L110-111).
- a9. Self-block census U(t) and "the flagship identity P(t) = t + T(t) - B(t) + U(t) (lateral r5)" (L119-120).
- a10. Joint-necessity census: "twin pairs jointly own a pseudo-twin at the product slot when p(p+2) + 2 is prime" (L141-143).
- a11. T1 twin-dead-centre law (mechanic, round 10): "its product slot k = 6m^2 sits at offset T/2 exactly" (L144-146).

## Laws, each with its status

- b1. (a) Shared tooth. PROVED (L82-87).
- b2. (b) The four double-kill classes mod P. PROVED (L88-92); "all four classes checked against brute-force double-kill enumeration for all 60 twin pairs with p < 2000, 60/60 exact" (L98-100).
- b3. (c) "6 u'(p+1) - 1 = (p+1)^2 - 1 = p(p+2)"; the upper member p(p+2) + 2 "is coprime to both" (L41, L93-96). PROVED.
- b4. (d) Waste corollary, "follows by the size bounds stated" (L47-50, L96).
- b5. Overall status: "PROVED (elementary proof below; script-verified 60/60 twin pairs to 2000; not kernel-checked)" (L3-4).
- b6. R6: slot k hit by both gears iff 36 k^2 = 1 (mod qq') (L52-54). Cited.
- b7. Sharing law: "the sub-period expectation E[waste_shared - waste_indep] = 1 - 2R/P was confirmed pair-by-pair against this pinning" (L112-113).
- b8. Flagship identity P(t) = t + T(t) - B(t) + U(t), "exact per-slot at every tested scale" (L119-121). Cited.
- b9. "The g = 2 case is the unique gap class whose split-double supply is unconditionally in-window at every scale (lateral r3): b0 = 1 only at g = 2" (L122-124). Cited.
- b10. "a small deterministic pro-survivor bias, quantified by the sharing law as ~ +1.3 survivors per 10 twin pairs" (L136-137).

## Regularities whose mechanism is open

- c1. T1: "every twin dead-centres the thinnest layer band above it - its product slot k = 6m^2 sits at offset T/2 exactly; the same product-slot landmark appearing in the descent frame" (L144-147). Cited, mechanism: open here.
- c2. p(p+2) + 2 prime at "p = 5, 149, 179, 239, ..." (L143): listed, "never censused".

## Construction arguments

- g1. "6u' = p+1 = 1 (mod p), so u' = 6^{-1} = c_p (mod p) ... Also 6u' = p+1 = -1 (mod p+2), so u' = -6^{-1} = -c_{p+2} (mod p+2)" (L82-85). Complete.
- g2. "four sign patterns, hence exactly four classes mod P ... p+1 = +1 (mod p) and p+1 = -1 (mod p+2), so u'(p+1) = +u' (mod p) and = -u' (mod p+2)" (L88-92). Complete.
- g3. "6u' = p+1 gives 6u'(p+1) - 1 = (p+1)^2 - 1 = p(p+2). Both p and p+2 divide the lower member of slot k = u'(p+1); the upper member ... is coprime to both" (L93-96). Complete.
- g4. "Since u' <= (y+1)/6 and p(p+2) < y^2 for every twin pair with p+2 <= y, the classes +-u' and the product slot all appear inside the working window at every level: every twin gear pair donates >= 2 deterministic in-window wasted kills." (L47-50).
- g5. "sharing moves WHERE the waste lands, never HOW MANY survive" (L111-112).
- g6. "b0 = 1 only at g = 2, the split representative x = u' <= K. The pinning is why." (L123-124).
---

## Open leads

- f2. "listed as a proposed Lean handoff ..., status untracked" (L100-101).
- f3. "T1 twin-dead-centre law ...: the same product-slot landmark appearing in the descent frame." (L144-147). Named, not connected further here.
- f4. "unless combined with a counting mechanism" (L130): no combination is reported.
