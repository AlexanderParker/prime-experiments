# docs/novel/spectrum-bound-on-L.md

## Objects

- a1. Word: "the gaps between the deleted openings, each of which must be 0 or +-d' modulo the new gear q', with the two nonzero classes strictly alternating" (L9-11).
- a2. L(M) = "the length of the longest such word that is actually realised in M" (L11-12); "it equals A_kill - 1 and J_max - 2 (kernel-checked, proofs/WordLegal.lean, R89)" (L31-32).
- a3. Hypothesis (B): "L(M) <= c_B for an absolute constant c_B" (L98; L12-13).
- a4. Notation: q' = nextprime(y); u "the small representative of 6^{-1} mod q'"; d' = 2u; a = d', b = q' - a "(so a + b = q' and 3a = q' -+ 1)"; a_min = min(a, b); G = F(M + q'); p padded letters (0 mod q'), n = m - p nonzero letters; T = floor((G - 2)/q') (L17-21).
- a5. T3: "the tooth-transition condition ... says the nonzero-class letters strictly alternate, padded letters being transparent" (L54-56).
- a6. THE ATTAINMENT THEOREM R68: "If consecutive openings x_0 < ... < x_J of M have a legal middle-gap word then x_J - x_0 <= F(M + q')." (L66-68).
- a7. EXPCAP (Constructor R100): "exposure at word length m is decided by the gears <= 2m + 2" (L42-43).
- a8. c_A (constant in "G <= F_2(M) + c_A L"), eps of a letter, (A) and (A-pad) (L104, L117-121).
- a9. "Jacobsthal-square condition F(M) <~ q'^2/8" (L114).
- a10. The tooth-counterfactual family (165,584 rows) (L92-93).

## Laws, each with its status

- b1. (SIMPLE) "L(M) <= 2T + 1, and, letter-aware, L(M) <= 2T + 1 - p" (L23). Status "PROVED (paper), SCRIPT-VERIFIED at 12 corpus machines and 165,584 counterfactual machines" (L3-4); proof L49-82.
- b2. (PARITY) "L(M) <= max( 2T, 2*floor((G - 2 - a_min)/q') + 1 )" (L24). Same status.
- b4. (*) span(word) >= p*q' + floor(n/2)*q' + [n odd]*a_min (L64); (**) span(word) <= G - 2 (L73).
- b5. R68: "proved; Constructor R68 = R46's Kleene-star identity, verified exactly at eight steps" (L66-67). T3 "kernel-checked as part of R89's word reduction" (L54-55).
- b6. "STATUS. Unconditional given R68 (proved) and T3 (kernel-checked)." (L84).
- b7. Script gates: "corpus (173 assertion gates)"; "family (22 gates) checks (SIMPLE), (PARITY) and the padded-aware form at every one of 165,584 rows of the tooth-counterfactual family - zero violations, including the family's L = 5 member, where (PARITY) equals 5 exactly" (L88-94).
- b8. EXPCAP "exceeds the true L by 16 and 18 at m37 and m53, where the spectrum bound gives 5 at both" (L44-45).
- b9. Closure: "G <= F_2(M) + c_A L and L <= 2(G-2)/q' + 1 ==> G <= ( q'(F_2 + c_A) - 4 c_A ) / ( q' - 2 c_A ) for q' > 2 c_A", which "for c_A = 4 delivers the increment inequality (D) ... whenever 8 F(M) <= q'^2 - (F_2(M) - F(M) + 12) q' + 16" (L104-109).
- b10. "Measured at the corpus, this holds at 8 of the 13 steps m11..m59 - failing only at the five small ones ... F divided by the right-hand side falls from 0.87 at m41 to 0.57 at m59"; "the corpus sitting at F/q'^2 = 0.038 .. 0.052 throughout" (L111-115).
- b12. The bound "is TIGHT at m11, m13 and m29, and at 13-87% of counterfactual machines" (L138-140).
- b13. "the counterfactual family reaches L = 5 where the real machine has 2" (L100-101).

## Regularities whose mechanism is open

- c1. "the corpus sitting at F/q'^2 = 0.038 .. 0.052 throughout" (L115); "measured, the corpus is a factor 2.4-3.3 inside it" (L135-136). mechanism: open.
- c2. "c_A = 4 is measured on LITERAL letters only" (L117): a measured constant.
- c3. The real machine's L is 2 while the counterfactual family reaches 5 (L100-101).
- c4. "the margin grows: F divided by the right-hand side falls from 0.87 at m41 to 0.57 at m59" (L112-113).

## Construction arguments

- g1. "the nonzero-class letters strictly alternate, padded letters being transparent. Hence in any legal word, consecutive nonzero letters lie in opposite classes, so any two consecutive nonzero letters sum to at least a + b = q'" (L55-57), giving (*) (L60-64). Complete.
- g2. "A realised legal word of m letters occupies m+1 consecutive openings; take one further opening on each side to get the window x_0 < ... < x_{m+2}, whose m middle gaps are exactly the word. Hence before + span(word) + after <= G, before, after >= 1" (L68-73). Complete given R68.
- g3. "Combining (*) and (**): p + floor(n/2) <= (G - 2)/q', and since the left side is an integer, p + floor(n/2) <= T. Then L = n + p <= ... <= 2T + 1" (L75-82). Complete.
- g4. "The 'sum to exactly q'' step is special to the twin-tooth pair {+6^{-1}, -6^{-1}}: the pair of legal gap classes is +-2*6^{-1}, and those two smallest values are complementary mod q' by construction, not by accident." (L36-38).
- g5. "because it is linear in G = F(M + q'), it can be substituted back into R99 without circularity" (L101-105).
- g6. "No use is made of the cover half of the realisability CSP, of phase saturation, or of any property of the gears of M beyond 'openings are distinct integers'." (L84-86).
---

## Open leads

- f1. "Not yet checked (agent has no web access). Terms a check should try: ..." (L144-153).
- f2. "Constructor's open (A-pad)" (L120-121).
- f3. The Jacobsthal-square condition "F(M) <~ q'^2/8" (L114) with "an explicit constant below 1/8" needed (L135).
