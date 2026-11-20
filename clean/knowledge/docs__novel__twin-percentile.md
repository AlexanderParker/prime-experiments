# docs/novel/twin-percentile.md

## Objects

- a1. F_e(y): for the machine of primes <= y and each even difference 2e, "the maximal window length avoiding a slot with both members coprime to the primorial (the per-difference paired-Jacobsthal quantity ...)" (L16-19).
- a2. The coprime class: "the 2,880 differences e coprime to P = 15015 - the hardest gcd class, the one containing the twin difference" (L19-21).
- a3. The twin's rank / percentile inside that class (L24); tie-aware bookkeeping below / ties / above (L125-131).
- a4. delta_q(e) = min(e mod q, q - e mod q) and the delta-profile; the twin "is the maximally clustered member of the family" (L30-32).
- a5. F_max/lambda, "extreme over mean gap", per gcd class (L43).
- a6. Reduction A: "the twin case of Ziller-Morack's Conjecture 6" (L35-36).
- a7. The fixed-twin ladder F(2,y) and the family max = h_2/2 from Ziller-Morack's table "as an EXTERNAL denominator"; the extreme/twin ratio (L107-115).

## Laws, each with its status

- b1. y = 13, coprime class, exhaustive: "F_e ranges 30..75, mean 38.83, median 39; the twin difference gives F = 33 - rank 385 of 2,880, the 13.3rd percentile; 77.2% of coprime differences have a strictly LARGER maximal gap; the extremal differences reach 75 = 2.27x the twin value" (L23-26).
- b2. y = 17: "twin 54 vs family max 96 (1.78x), the 21st percentile (coprime class ...)" (L28-29).
- b3. "the twin difference has delta_q(e) ... = 1 for EVERY gear q"; extremal profiles "(1,1,1,3,6) at <= 13, (1,1,2,4,6,8) / (1,1,2,3,4,3) at <= 17" (L30-33).
- b4. Companion measurement: "Across the 31 gcd classes at gears <= 13, F_max/lambda ... ranges 2.88 (gcd = 5005) to 7.52 (gcd = 3)" (L42-44).
- b5. "the uniform bound p_n^2 - p_n has, at y = 13, a factor-4.7 slack at the twin difference (156/33) but only 2.08 at the family extreme (156/75)" (L97-99).
- b6. Twelve-machine table, y = 5..43 (L112-115): twin F 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309; max F 9, 15, 33, 75, 96, 129, 183, 225, 285, 354, 447, 522; extreme/twin 1.50, 1.00, 1.57, 2.27, 1.78, 1.72, 1.79, 1.74, 1.64, 1.34, 1.64, 1.69. "The twin difference attains the family maximum only at y = 7"; "from y = 11 on the extreme runs 1.34x-2.27x the twin value (median 1.70x over y >= 11)" (L117-119).
- b7. Tie-aware rows (L128-131): y=13 coprime (n=2,880) below 384 (13.3%), ties 272 (9.4%), above 2,224 (77.2%); y=13 full (n=7,507) below 4,519 (60.2%), ties 396, above 2,592 (34.5%); y=17 coprime (n=46,080) below 9,824 (21.3%), ties 4,640 (10.1%), above 31,616 (68.6%); y=17 full (n=127,627) below 84,859 (66.5%), ties 6,920, above 35,848 (28.1%).
- b8. Round-23 referee pass: "Independent code recomputed the per-difference family arrays from scratch at y = 13 and y = 17 ... compared elementwise and found IDENTICAL"; "NO defect was found in this document." (L236-249).
- b9. Round 22: Ziller-Morack's ancillary files "publish maximisers, not a per-difference ranking" (L218-223); "the family extreme is 1.3x-2.3x the twin case at every machine" (L230-231).
- b10. "The one high twin share (0.746 at y = 37) is the twins' own near-budget jump 2.432 q' at 31->37 - the corpus's known outlier - and it relaxes back to ~0.6 immediately after." (L119-121).

## Regularities whose mechanism is open

- c1. The twin difference at the 13.3rd (y = 13) and 21st (y = 17) percentile of its own gcd class (L24, L28-29): "Not a theorem - the numbers are facts, the reading 'twins are the easy end' is an interpretation of two data points of y plus the delta-profile structure" (L74-76).
- c2. Extreme/twin ratio between 1.34x and 2.27x at every machine from y = 11 to 43, median 1.70x (L115-119).
- c3. "The twin difference attains the family maximum only at y = 7" (L117).
- c4. "two classes with the same mean gap can differ by more than 2x in maximal gap" (F_max/lambda 2.88 to 7.52; L43-45).
- c5. "every extremal profile spreads its deltas" (L32-33): profiles listed, no rule.
- c6. The 31->37 jump "2.432 q'", "the corpus's known outlier" (L119-121).

## Construction arguments

- g1. "the twin difference has delta_q(e) = min(e mod q, q - e mod q) = 1 for EVERY gear q - it is the maximally clustered member of the family, while every extremal profile spreads its deltas" (L30-33).
- g2. "two classes with the same mean gap can differ by more than 2x in maximal gap.
- g3. "the full family is easier on average than the coprime class (most non-coprime classes are denser machines with smaller F), which is why the full-family percentile is higher" (L135-138).
- g4. "The percentile also explains why the corridor/cap machinery generalises easily (it was built at the easy end) while per-d constants degrade toward the extremal differences." (L91-94).
- g5. "the coprime class is exactly the kappa_d = 2 class of the per-difference sieve-dimension corollary in j2-upper-bound.md, so 'the twin difference is at the 13th percentile of the hardest class' and 'the hardest class is the one where the proved exponent is worst' are the same statement" (L253-257).
---
LANE 29 COMPLETE

## Open leads

- f1. "whether the lemma-(D) constants degrade monotonically with percentile rank is open; the extremal delta-profiles are the stress test" (L148-149).
- f2. "Stability question: does the twin percentile converge as y grows ... the percentile itself still needs per-difference scans beyond 17" (L150-153).
- f3. "suggesting a per-difference refinement of the conjecture as the natural sharper statement" (L146-147). Not written out here.
- f4. "Any method strong enough to handle the EXTREMAL differences of the family would give all of Polignac at once" (L38-39).
- f5. The delta-profile reading (clustered vs spread) is given as "Structural reading" (L30) with scripts named (L81-82) and no stated law.
- f6. Placement: "It belongs as a section inside the paired-Jacobsthal upper-bounds note" (L227-228); "this is a SECTION of Unit 1, not a unit" (L252-253).
