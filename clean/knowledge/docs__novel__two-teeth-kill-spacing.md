# docs/novel/two-teeth-kill-spacing.md

## Objects

- a1. The step and its letters: "Step M -> M+q', c = 6^{-1} mod q', teeth {+-c}, u' = round(q'/6), letters a = 2u', b = q'-2u'." (L23-24).
- a2. Merge window: "maximal run of consecutive M-openings all killed by q' (k kills, k-1 interior spacings s_i = interior gaps of the merged window, span = sum s_i)" (L24-26).
- a3. Padding / padded link: a spacing that is "exactly a multiple of q' (padding)"; "padded links are transparent to the alternation" (L14-16).
- a4. Exposure projector: "E' = I - D' the exposure projector of q', on the tensor grid Z_P (x) Z_q'" (L46-47).
- a5. Sum splitting: "B_new S_new = (B_M S_M) (x) S' + (E_M S_M) (x) (B' S')" (L49); "the NEW blocked walk = OLD blocked walk (x) shift PLUS old renewal step (x) q'-kill, and F(M+q') = nilpotency index of this sum of two Kronecker products" (L51-53).
- a6. Binary kill-words; left factor "an old-machine pattern event", right factor "a mod-q' event" (L53-57).
- a7. 2-point relaxation: "every adjacent kill pair individually realizable" (L142-143).
- a8. Cyclic-seam chain: "the cyclic-seam chain R19's linear scan did not stitch" (L125-126).
- a9. Named but not defined here: litcap (L136, L137), corridor censuses (L66), "the anti-correlation clause" (L148), part (D) (L147, L156), (A) the word list (L134).

## Laws, each with its status

- b1. T1 (letters identity): "{2c mod q', -2c mod q'} = {a, b}: the tooth-difference residues ARE the literal alphabet. (6u' = q' -+ 1 gives u' = +-c mod q'.)" (L28-29). Kernel: `TwoTeeth.teeth_letters` (L100).
- b2. T2 (residue law): "s_i mod q' in {0, +2c, -2c}" (L30). Kernel: `MergeLaw.interior_gap_mod` "(stated for merged-window interiors; teeth abstract as {u, q-u})" (L101-102).
- b3. T3 (sign alternation): "the nonzero-class spacings STRICTLY ALTERNATE in sign (padded spacings transparent), and |#a - #b| <= 1 within any window" (L31-34). Kernel: `TwoTeeth.spacing_from_lo` / `spacing_from_hi` (L103-106); `TwoTeeth.next_kill_of_lo` / `next_kill_of_hi` / `kill_spacing` / `kill_period` - "two consecutive spacings summing to exactly q'" (L107-109).
- b4. T4 (minimum): "every nonzero-class spacing >= a = 2u'; padded >= q'" (L35). Kernel: `TwoTeeth.kills_gap_ge`, `TwoTeeth.kill_spacing_min` / `kill_spacing_min_gear` (L110-111).
- b5. T5 (FUEL-SPAN LAW): "k <= 1 + span/(2u') <= 1 + 3*span/(q'-1) - closed form, no census" (L38-39). Kernel: `TwoTeeth.fuel_span_cap`, `TwoTeeth.fuel_le` (L112-113).
- b6. Gear side conditions "(0 < u', 4u' < q') are discharged from 6u' = q' -+ 1, q' >= 5 by `TwoTeeth.gear_side`" (L115-116).
- b7. M1 (value law, MEASURED): "every realized spacing VALUE is exactly a, b, or q' - the classes admit a+q', b+q', 2q', ...; the machine realizes none of them, at any of the six full joint periods scanned (29->31, joint period 3.34e10: spacings 10: 7,815,766 / 21: 205,068 / 31: 4,180 - nothing else ...)" (L40-44). Range: every window of every full joint period 11->13 .. 29->31 (L4-5); exceptions: 0. "M1 ... remains MEASURED only" (L117-118). At 19->23 kernel-checked: "`Machine23.merge_alphabet` pins every letter to {8, 15, 23} (using the kernel gap cap F(19) <= 25)" (L118-120).
- b8. Sum-splitting identity (a5): "one line of algebra (I (x) I - E (x) E' = B (x) I + E (x) B')" (L51). Script-verified: "dense exact identity at {5}+7 and {5,7}+11; operational index(sum) = F(M+q') at all four steps 11->13 .. 19->23" (L126-129).
- b9. Right-factor support: "The right factor is nonzero EXACTLY when the kill offsets obey T2/T3 - the spacing law is the complete support description of the right factor." (L57-58). Script: "right-factor 0/1 matrices nonzero on spacing-law patterns and zero on violating ones, q' = 13 and 23" (L128-129).
- b10. "the four k=4 windows are exactly Mechanic's four (10,21,10) addresses" at 29->31 (L44). Measured.
- b11. "at the measured steps the realized k_max saturates T5's cap at 11->13 and 19->23 and sits one below elsewhere" (L137-139). Measured.
- b12. "Window counts cross-check R19's chain censuses exactly (with one extra window per period at 13->17 and 23->29 - the cyclic-seam chain R19's linear scan did not stitch)" (L124-126). Measured.
- b13. Counting boundary (nilpotency_additivity.py P3): "the index of the sum is NOT bounded by any function of the marginal data (index of the old walk F, index of the kill factor 2, T1-T5, litcap). The 2-point relaxation ... is satisfied by the INFINITE alternating word from 19->23 on (pairs (a,b) and (b,a) both occur adjacently), while the true chain stops: the growth bound delta <= q' is a >= 3-POINT joint-realizability statement, nothing weaker" (L140-146). Script result.

## Regularities whose mechanism is open

- c1. M1: no spacing a+q', b+q', 2q' is realized at any of six full joint periods (0 exceptions, 11->13 .. 29->31). "M1 is measured, open: nothing in the residue arithmetic forbids a spacing a + q'; the machine never realizes one (through 29->31). A spacing a + q' would be a single old gap of that size with both endpoints killed - its absence at scanned machines is a size-times-residue coincidence event, unexplained." (L92-95).
- c2. "the realized k_max saturates T5's cap at 11->13 and 19->23 and sits one below elsewhere" (L137-139) - mechanism: open.
- c3. "the four k=4 windows are exactly Mechanic's four (10,21,10) addresses" (L44) - stated as a match; mechanism: open here.

## Construction arguments

- g1. "When gear q' is added to a machine M, the openings it kills inside one merge window are not free to sit anywhere: consecutive kills are separated by exactly one of TWO values ... or by exactly a multiple of q' (padding), and the two values must strictly ALTERNATE" (L12-16). Proof: "consecutive kills lie in {+-c} mod q'; differences of two such residues are 0 or +-2c ... the transition table is forced ( +2c only from -c, -2c only from +c, 0 keeps ); two equal nonzero signs in a row would need 3c or -3c in {+-c}, i.e. q' | 2c or q' | 4c - impossible" (L84-88). Ran to completion for the residue CLASSES (T1-T5, kernel).
- g2. The same argument for exact VALUES
- g3. Fuel cap from span: "a window whose interior spans L slots can contain at most 1 + 3L/(q'-1) kills - the fuel cap needs no census, it is span arithmetic" (L17-19); "span = sum of k-1 spacings, each >= a = 2u' >= (q'-1)/3" (L90). Ran to completion (T5).
- g4. Operator form: "all entries are >= 0 (the operator is a masked permutation), so the power is nonzero iff SOME word has both tensor factors nonzero, and the factors live in coprime moduli (CRT): left = an old-machine pattern event, right = a mod-q' event" (L54-57); "which kill patterns are even q'-realizable is decided by this law alone, before the old machine is consulted" (L20-21).

## The owner's words

- d1. L6-7: "Established round 21 (constructor), from a law found live with the human on 2026-08-24." No words of the human are quoted.

## Open leads

- f1. "Not yet checked (agent without web access this round). Suggested searches: Holt Rudd cycle of gaps closures spacing two residue classes; ..." (L165-168); "none of which was searched separately yet" (L171-172).
- f2. "M1 (why no spacing a + q' is ever realized) is a new, sharply falsifiable micro-question; first place to look: 31->37, where padding onsets." (L160-161).
- f3. "What remains of (D) in this frame: which spacing-compatible kill patterns the old machine realizes - the anti-correlation clause." (L147-148).
- f4. "The increment law / part (D) (the route's sole open input): this entry proves the grammar-and-count shell and locates the remaining content exactly (>= 3-point)." (L156-157).
- f5. "Ziller-Morack Conjecture 6 / h_2 growth: the per-prime growth mechanism is now grammar + span arithmetic; only the flank sizes are open." (L158-159).
- f6. "(the corridor/litcap CAP on word length remains separate)" (L136).
- f7. Outside statement left as a claim: "for any two-residue-classes-per-prime sieve, the per-prime strike pattern on the survivor set has a two-letter alternating grammar with a closed-form density cap - the structural reason paired-Jacobsthal-type functions grow by O(q') per prime" (L150-152).
