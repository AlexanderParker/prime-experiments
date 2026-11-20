# Lane 30 - reader report (review 2026-11-14)

## Files and line ranges read

1. docs/novel/two-n-gap-reordering.md : lines 1-185 (whole file) - read
2. docs/novel/two-teeth-kill-spacing.md : lines 1-172 (whole file) - read
3. docs/novel/uniform-order-bound.md : lines 1-181 (whole file) - read
4. docs/novel/unit1-submission-memo.md : lines 1-159 (whole file) - read
5. docs/novel/walk-path-parts.md : lines 1-101 (whole file) - read
6. docs/novel/walk-path-transforms.md : lines 1-153 (whole file) - read
7. docs/novel/walk-tooth-frame.md : lines 1-127 (whole file) - read
8. docs/novel/walk-transform-pole-identity.md : lines 1-197 (whole file) - read
9. research/alignment/harvest_archive.md : lines 1-2831 only - read (in consecutive chunks 1-220, 220-479, 479-738, 738-997, 997-1276, 1276-1545, 1545-1814, 1814-2083, 2083-2342, 2342-2591, 2591-2831)

Every line in the lane list was read: YES. Nothing in the list was skipped.

Not read, by instruction: research/alignment/harvest_archive.md lines 2832-3687 (another lane). Several entries inside lines 1-2831 point to a "refuted list" (L185, L440, L527, L653, L1420); that list does not appear inside lines 1-2831, so those pointers are reported as pointers only.

Item counts (items are the lettered bullets; "none" sections count 0):

| letter | docs 1-8 | doc 9 (A / B / C / D) | total |
|---|---|---|---|
| a objects | 76 | 30 / 25 / 23 / 25 | 179 |
| b exact laws | 94 | 69 / 55 / 48 / 41 | 307 |
| c unexplained regularities | 24 | 17 / 11 / 23 / 9 | 84 |
| d owner's words | 2 | 3 / 0 / 0 / 0 | 5 |
| e closings | 35 | 29 / 26 / 26 / 21 | 137 |
| f loose ends | 44 | 18 / 15 / 17 / 9 | 103 |
| g construction arguments | 32 | 35 / 36 / 18 / 25 | 146 |

Documents: 9.

Line numbers below are the source line numbers of the named document ("L12" = line 12).
Items are reported as written in the documents; nothing here is an evaluation.

---

## 1. docs/novel/two-n-gap-reordering.md (lines 1-185)

### a. OBJECTS

- a1. Phase vector / CRT-lex order: "Sort the machine's openings not by position but by PHASE VECTOR (CRT-lex: key = (k mod q_1, ..., k mod q_n), compared lexicographically)" (L9-10).
- a2. Exposed set: "A_i = Z_{q_i} \ {+-6^{-1} mod q_i} the exposed set (|A_i| = q_i - 2 =: m_i) written as an increasing list a_i^{(0)} < ... < a_i^{(m_i - 1)}" (L21-22); "P = prod q_i, N = prod m_i" (L23).
- a3. The wrap: "w_i = a_i^{(0)} - a_i^{(m_i-1)} mod q_i = -max(A_i) mod q_i (the wrap)" (L25).
- a4. D(i, d): "the CRT element that is 0 mod q_{i'} for i' < i, d mod q_i, w_{i'} mod q_{i'} for i' > i" (L26-28).
- a5. Mixed-radix odometer: "lex order on phase vectors is exactly the MIXED-RADIX ODOMETER on the digit vector (j_1, ..., j_n), j_i indexing A_i, with j_n least significant" (L39-41).
- a6. d_i: "#distinct consecutive differences of the sorted set A_i" (L53).
- a7. Interior run: "'interior' means the run contains neither 0 nor q-1" (L58-60).
- a8. E_i: "the CRT idempotent of gear i (E_i = 1 mod q_i, 0 mod the others)" (L80-81).
- a9. Phi(t): "Phi(t) = sum_i a_i^{(j_i(t))} E_i (mod P), with (j_i(t)) the mixed-radix digits of t in radices (m_1, ..., m_n). Phi is an explicit bijection [0, N) -> O: a generalised van der Corput / Halton-type DIGITAL SEQUENCE" (L83-87).
- a10. Dispersion: "the machine's record gap is exactly P times the sequence's DISPERSION (largest empty interval)" (L87-88).
- a11. Dual measurement: "the number of distinct LEX-INDEX displacements between NATURAL-order neighbours" (L141-143).

### b. EXACT LAWS

- b1. 2n law: in CRT-lex order "the adjacent differences (mod P) take EXACTLY 2n DISTINCT VALUES at n gears - 6, 8, 10, 12, 14 at machines [5,7,11] through [5..23]" (L10-12). Theorem with values and multiplicities: values D(i,1), D(i,2), i = 1..n; "mult(D(i, d)) = s_i(d) * prod_{i' < i} m_{i'}, s_i(1) = q_i - 3 - s_i(2), s_i(2) = 1 if q_i in {5,7}, else 2" (L30-35). Status: "PROVED (elementary), and SCRIPT-VERIFIED exactly by research/lex_odometer.py (parts A-H, 145 assertion gates, exit 0 ...)" (L90-94).
- b2. (*) "#distinct differences = sum_i d_i" (L52-53). Proved (carry position recoverable from the difference, L48-50).
- b3. STEP-TYPE LAW for d_i: "If a gear removes a set T from Z_q, the sorted survivors' consecutive differences are exactly {L+1 : L an INTERIOR maximal run of T} together with 1 whenever two survivors are adjacent" (L55-60). Status: "proved, and gated on 400 random removals" (L55).
- b4. "The two teeth are never adjacent ... and 0 is never a tooth. So every interior run has length 1, giving the value 2 ... Hence d_i = 2 for every gear and the count is 2n." (L62-66). Proved.
- b5. Cyclic closure is free: "The last-to-first difference is CRT(w_1, ..., w_n) ... w_1 in {1,2}, so the wrap difference IS D(1, w_1) and is already counted. So the linear and cyclic distinct counts are both 2n." (L68-73). Proved.
- b6. Order-independence: "the COUNT is the same for every one of the n! orderings of the gears used to build the key - although the 2n VALUES are different for different orderings" (L76-78). Proved from (*); script: "all n! orderings at n <= 4 plus samples at n = 5, 6" (L93-94).
- b7. Phi bijection [0, N) -> O (L83-87). Script-verified (L94).
- b8. Natural (positional) order distinct-difference counts: "4, 7, 10, 17, 23 at the same machines" (L12-13). Stated as measured values.
- b9. Deflation, gated: "Re-choosing the teeth at every gear, over 60 admissible tooth vectors at mods [5,7,11,13], leaves the distinct-difference count at exactly 2n = 8 EVERY TIME, while F ranges over [10, 18] - a factor of 1.8." (L129-131).
- b10. "coprime non-prime moduli [8,9,25] with two-point removals give 2n = 6 as well" (L132-133).
- b11. "For a two-point removal that number [of distinct interior run lengths] is 1 in every case except the degenerate terminal pair {q-2, q-1}" (L125-127).
- b12. Dual measurement values: "5, 25, 95, 368, 1362 at n = 2..6" (L143). Measured.

### c. UNEXPLAINED REGULARITIES

- none stated as a zero-exception regularity without mechanism. Two number sequences are reported with no mechanism given: the natural-order counts "4, 7, 10, 17, 23" called "irregular" (L12-14), and the dual-measurement counts "5, 25, 95, 368, 1362 at n = 2..6 - it grows" (L143).

### d. OWNER'S WORDS

- d1. L16-18: "Origin: the human's suggestion (2026-08-31) that the sliding windows, viewed in a suitably SORTED order (a "sort step" per turn), should have an obvious gap pattern. Manager probe confirmed it on contact; routed to Lateral for round 27." (Paraphrase by the document; only "sort step" is in quotation marks.) Followed through: yes. Result as written: the 2n law "is now PROVED and generalised, the cyclic closure is proved free, and the framing's promise is REFUTED by a gated invariance test" (L3-5); title "PROVED, AND PRICED" (L1); "Recorded as a closed line, not a route." (L185). Dates as written: status changed "2026-08-29" (L3), suggestion "2026-08-31" (L16).

### e. CLOSINGS

- e1. The 2n law as a handle on the record gap F. "THEREFORE the 2n law is a coordinate/labelling fact that is invariant under everything that moves F." (L135-136); "The DELTA that was hoped for - a new handle on the record gap - does not exist, and section 5 proves it does not. Recorded as a closed line, not a route." (L184-185). Class (i): refuting instance in the repo's own data, quoted: "over 60 admissible tooth vectors at mods [5,7,11,13], leaves the distinct-difference count at exactly 2n = 8 EVERY TIME, while F ranges over [10, 18]" (L129-131); plus the argument from (*) (L124-127).
- e2. The framing "the machine = a trivial product order x an arithmetic shuffle, and every hard question is a property of the shuffle alone" - "is TRUE but empty in the direction that matters ... F is not a statistic of the ORDER permutation at all (it is a statistic of the VALUES Phi(t), i.e. of the metric, which the permutation discards)" (L136-141). Class (i), same instance as e1; second support: the dual measurement "5, 25, 95, 368, 1362 ... it grows, and the complexity has simply been moved, not reduced" (L141-144).
- e3. QMC-dispersion phrasing: "the QMC dispersion machinery in dimension one reduces to gap counting, so nothing is imported by it (checked, recorded as a non-gain rather than a route)" (L150-153). Class (iii)/(iv): closed by reference to outside machinery with the stated reason "reduces to gap counting"; no refuting instance quoted.
- e4. Novelty: "VERDICT: KNOWN IN MECHANISM / PARTIAL OVERLAP. The carry-argument phenomenon is classical (Langevin; Fried-Sos), and the finite CRT version is folklore-grade - 'an afternoon theorem', exactly as the first probe guessed." (L179-181). Class (iii): closed by outside names (prior-art check, L155-177).

### f. LOOSE ENDS

- f1. "An exact, sieve-free, O(n)-memory enumeration of the opening set at ANY machine, in phase order ... the natural streaming enumerator for phase-ordered censuses" (L112-114) - stated as a positive implication; no use of it recorded in this document.
- f2. "The whole opening set is specified by 3n integers: the n radices m_i and the 2n strides D(i, d)" (L115-116) - stated; nothing in the document picks it up.
- f3. The dual measurement (lex-index displacements between natural-order neighbours, 5, 25, 95, 368, 1362; L141-144) - reported, no mechanism, no follow-up in the document.
- f4. "The DELTA that is novel as far as searched is small and technical: the exact multiplicity table, the free cyclic closure for the machine's own teeth, and the order-independence." (L182-183) - no follow-up stated.

### g. CONSTRUCTION ARGUMENTS

- g1. Product set / odometer: "Under CRT the opening set is the product set A_1 x ... x A_n, and lex order on phase vectors is exactly the MIXED-RADIX ODOMETER ... The lex successor increments the last non-maximal digit i and resets every digit below it." (L39-42). Ran to completion: (*) at L52-53.
- g2. Teeth never adjacent: "adjacency needs 2u = +-1, i.e. (since 6u = 1) 3 = +-1 mod q, i.e. q | 2 or q | 4, impossible for q >= 5 - and 0 is never a tooth. So every interior run has length 1" (L62-66). Ran to completion: "d_i = 2 for every gear and the count is 2n. []" (L66).
- g3. Free cyclic closure "(this is a fact about the machine, not about product sets in general)": coordinate 1 of the wrap "is 1 when q_1 - 1 is exposed and 2 when q_1 - 1 is a tooth (q_1 in {5,7})" (L68-72). Ran to completion (L72-74).
- g4. The count sees each gear "ONLY through 'how many distinct interior run lengths does the removed set have'" (L124-125), hence cannot see F. Stopped at: "F is not a statistic of the ORDER permutation at all (it is a statistic of the VALUES Phi(t), i.e. of the metric, which the permutation discards)" (L139-141).

---

## 2. docs/novel/two-teeth-kill-spacing.md (lines 1-172)

### a. OBJECTS

- a1. The step and its letters: "Step M -> M+q', c = 6^{-1} mod q', teeth {+-c}, u' = round(q'/6), letters a = 2u', b = q'-2u'." (L23-24).
- a2. Merge window: "maximal run of consecutive M-openings all killed by q' (k kills, k-1 interior spacings s_i = interior gaps of the merged window, span = sum s_i)" (L24-26).
- a3. Padding / padded link: a spacing that is "exactly a multiple of q' (padding)"; "padded links are transparent to the alternation" (L14-16).
- a4. Exposure projector: "E' = I - D' the exposure projector of q', on the tensor grid Z_P (x) Z_q'" (L46-47).
- a5. Sum splitting: "B_new S_new = (B_M S_M) (x) S' + (E_M S_M) (x) (B' S')" (L49); "the NEW blocked walk = OLD blocked walk (x) shift PLUS old renewal step (x) q'-kill, and F(M+q') = nilpotency index of this sum of two Kronecker products" (L51-53).
- a6. Binary kill-words; left factor "an old-machine pattern event", right factor "a mod-q' event" (L53-57).
- a7. 2-point relaxation: "every adjacent kill pair individually realizable" (L142-143).
- a8. Cyclic-seam chain: "the cyclic-seam chain R19's linear scan did not stitch" (L125-126).
- a9. Named but not defined here: litcap (L136, L137), corridor censuses (L66), "the anti-correlation clause" (L148), part (D) (L147, L156), (A) the word list (L134).

### b. EXACT LAWS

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

### c. UNEXPLAINED REGULARITIES

- c1. M1: no spacing a+q', b+q', 2q' is realized at any of six full joint periods (0 exceptions, 11->13 .. 29->31). "M1 is measured, not proved: nothing in the residue arithmetic forbids a spacing a + q'; the machine never realizes one (through 29->31). A spacing a + q' would be a single old gap of that size with both endpoints killed - its absence at scanned machines is a size-times-residue coincidence event, unexplained." (L92-95).
- c2. "the realized k_max saturates T5's cap at 11->13 and 19->23 and sits one below elsewhere" (L137-139) - no mechanism given.
- c3. "the four k=4 windows are exactly Mechanic's four (10,21,10) addresses" (L44) - stated as a match; no mechanism given here.

### d. OWNER'S WORDS

- d1. L6-7: "Established round 21 (constructor), from a law found live with the human on 2026-08-24." No words of the human are quoted. Followed through: yes - T1-T5 kernel-checked (L97-113), M1 measured (L40-44), operator reading script-verified (L5-6).

### e. CLOSINGS

- e1. Bounding the chain by marginal data / the 2-point relaxation: "THE COUNTING BOUNDARY, sharp (honest negative, nilpotency_additivity.py P3): the index of the sum is NOT bounded by any function of the marginal data ... The 2-point relaxation ... is satisfied by the INFINITE alternating word from 19->23 on (pairs (a,b) and (b,a) both occur adjacently), while the true chain stops" (L140-145). Class (i): refuting instance in the repo's own data (the infinite alternating word at 19->23 on). The document adds "(matches R37's tropical boundary from the operator side)" (L146).
- e2. The corridor-census route to the word list, at the grammar level: "(A), the word list, now DERIVES from the algebra ... one derivation replaces the corridor-census route at the grammar level (the corridor/litcap CAP on word length remains separate)" (L134-136). Not a refutation: replaced by a derivation; class (ii)-adjacent only in the sense that a proof supersedes a census. Reported as a replacement, not a closing by refutation.

### f. LOOSE ENDS

- f1. "Prior-art check: not yet checked (agent without web access)." (L7-8); "Not yet checked (agent without web access this round). Suggested searches: Holt Rudd cycle of gaps closures spacing two residue classes; ..." (L165-168); "none of which was searched separately yet" (L171-172).
- f2. "M1 (why no spacing a + q' is ever realized) is a new, sharply falsifiable micro-question; first place to look: 31->37, where padding onsets." (L160-161).
- f3. "What remains of (D) in this frame: which spacing-compatible kill patterns the old machine realizes - the anti-correlation clause." (L147-148).
- f4. "The increment law / part (D) (the route's sole open input): this entry proves the grammar-and-count shell and locates the remaining content exactly (>= 3-point)." (L156-157).
- f5. "Ziller-Morack Conjecture 6 / h_2 growth: the per-prime growth mechanism is now grammar + span arithmetic; only the flank sizes are open." (L158-159).
- f6. "(the corridor/litcap CAP on word length remains separate)" (L136).
- f7. Outside statement left as a claim: "for any two-residue-classes-per-prime sieve, the per-prime strike pattern on the survivor set has a two-letter alternating grammar with a closed-form density cap - the structural reason paired-Jacobsthal-type functions grow by O(q') per prime" (L150-152).

### g. CONSTRUCTION ARGUMENTS

- g1. "When gear q' is added to a machine M, the openings it kills inside one merge window are not free to sit anywhere: consecutive kills are separated by exactly one of TWO values ... or by exactly a multiple of q' (padding), and the two values must strictly ALTERNATE" (L12-16). Proof: "consecutive kills lie in {+-c} mod q'; differences of two such residues are 0 or +-2c ... the transition table is forced ( +2c only from -c, -2c only from +c, 0 keeps ); two equal nonzero signs in a row would need 3c or -3c in {+-c}, i.e. q' | 2c or q' | 4c - impossible" (L84-88). Ran to completion for the residue CLASSES (T1-T5, kernel).
- g2. The same argument for exact VALUES stopped at: "M1 is measured, not proved: nothing in the residue arithmetic forbids a spacing a + q'; the machine never realizes one (through 29->31). A spacing a + q' would be a single old gap of that size with both endpoints killed - its absence at scanned machines is a size-times-residue coincidence event, unexplained." (L92-95).
- g3. Fuel cap from span: "a window whose interior spans L slots can contain at most 1 + 3L/(q'-1) kills - the fuel cap needs no census, it is span arithmetic" (L17-19); "span = sum of k-1 spacings, each >= a = 2u' >= (q'-1)/3" (L90). Ran to completion (T5).
- g4. Operator form: "all entries are >= 0 (the operator is a masked permutation), so the power is nonzero iff SOME word has both tensor factors nonzero, and the factors live in coprime moduli (CRT): left = an old-machine pattern event, right = a mod-q' event" (L54-57); "which kill patterns are even q'-realizable is decided by this law alone, before the old machine is consulted" (L20-21). Stopped at: "the growth bound delta <= q' is a >= 3-POINT joint-realizability statement, nothing weaker ... What remains of (D) in this frame: which spacing-compatible kill patterns the old machine realizes - the anti-correlation clause." (L145-148).

---

## 3. docs/novel/uniform-order-bound.md (lines 1-181)

### a. OBJECTS

- a1. A_m: "a finite max-plus system A_m whose state is the last m-1 gap VALUES of the old machine. The system only bounds anything if it is NILPOTENT (acyclic); if it is cyclic it says 'infinity' and certifies nothing." (L9-11).
- a2. The step and letters: "For the step M = {5..y} -> q' = nextprime(y) put u' = round(q'/6), a = 2u', b = q' - 2u' (the two literal letters, R40/T1)" (L20-21).
- a3. A_relax(M): "min{ m : one of the two m-letter ALTERNATIONS (a,b,a,...) / (b,a,b,...) is NOT realised as m consecutive gaps of M }" (L23-25).
- a4. Phase saturation: "Gear g blocks slots k = +-c_g (mod g), c_g = 6^{-1} mod g, so a word with prefix-sum offsets X occurs at slot k0 only if k0 + X lies inside E_g = Z_g \ {+-c_g}. If no translate of X fits inside E_g for some gear g of M, the word occurs nowhere." (L93-96).
- a5. EXPOSED half / COVER half of the realisability CSP: "this uses only the EXPOSED half of the realisability CSP; the COVER half - every interior point blocked - is not used" (L96-98).
- a6. litcap: "the longest alternation whose prefix-sum walk stays in the corridor E mod 35" (L37-38).
- a7. Padded letters: "(gaps = 0 mod q', i.e. q', 2q', ...) are T3-transparent" (L45-46).
- a8. CORRCAP(q', F): "the longest T3-legal word with all values <= F whose prefix-sum walk stays inside the corridor E mod 35 - the strongest cap gears 5 and 7 can EVER give" (L49-51); "a longest-path/cycle computation on 30 states (corridor residue x tooth) with the legal values <= F as steps; INFINITE means the graph has a cycle" (L132-133).
- a9. PS-order: the phase-saturation order per class of q' mod 210 (L103-106).
- a10. N(M): "smallest m at which A_m is acyclic" (L156).
- a11. Named, not defined here: A_res (L157); Q*_j(M) in "the merge law F(M+q') <= max_{j <= order} Q*_j(M)" (L169-170).

### b. EXACT LAWS

- b1. THEOREM (uniform alternation order): "For every machine M with y >= 7, A_relax(M) <= 5, and A_relax(M) <= 4 unless q' = 37, 53, 83, 127, 157 or 173 (mod 210). For the one smaller machine, M = {5} (q' = 7), A_relax = 1 directly." (L27-32). Status: "SCRIPT-VERIFIED (finite and exact) for the computational parts; the theorem itself is a two-line argument on top of Mechanic's phase-saturation theorem" (L90-91); gate `research/uniform_order.py` "all assertions passed" (L3).
- b2. "the whole statement is a function of q' mod 210 with no machine in it" (L33-34); closed form over "all 48 invertible classes: PS-order 2 : 24 classes; PS-order 3 : 16 classes; PS-order 4 : 2 classes (23, 187); PS-order 5 : 6 classes (37, 53, 83, 127, 157, 173)" (L103-106). Gate enumeration.
- b3. "The six exceptional classes are EXACTLY R20's litcap-6 classes - the classes at which the literal chain cap is 6 rather than 2, 3 or 4." (L36-37), with the reason "by CRT a translate of a point set fits inside the exposed sets of gears 5 and 7 separately iff it fits inside E mod 35" (L39-40).
- b4. "Adding gears 11 and 13 (moduli 2310 and 30030) refutes NOTHING further - checked exhaustively; the six classes are stable." (L108-110).
- b5. "the gate sweeps every prime q' < 20000 directly (no classes) with all gears of M up to 100 and reproduces the same distribution and the same exceptional residues" (L110-112).
- b6. Gates: "The refuter reproduces phase-saturation-arity.md's alternation-ceiling column exactly at all eight steps 31->37 .. 61->67 ... and refutes NONE of the seven words the project has on its realised record with machine-verified witnesses." (L114-117).
- b7. A_relax exactly at nine machines "from full-period data": machines 11 13 17 19 23 29 31 37 41 -> A_relax 1 2 2 3 2 3 4 2 2; R45 table had 3 at m37 "(m37 entry was an assumption)" (L119-125). "At m37 ... gear 5 refutes (14, 27) by phase saturation, and the exact m37 dictionary confirms it is absent." (L128-129).
- b8. "A_relax(M) <= PS-order(q') is asserted pointwise at all nine machines." (L130).
- b9. CORRCAP, "Measured exactly (part 7 of the gate)" (L53-60): 19->23 F=25 F/q'=1.1 CORRCAP 4; 23->29 34 1.2 2; 29->31 43 1.4 3; 31->37 58 1.6 5; 37->41 88 2.1 25; 41->43 91 2.1 25; 43->47 103 2.2 11; 47->53 118 2.2 5; 53->59 145 2.5 INFINITE; "and INFINITE at every larger ratio tested (F/q' = 3.3, 4.5, 7.0, 13.7)" (L62).
- b10. "max(2, A_relax) <= N <= A_res. Measured exactly this round: N = 2, 2, 2, 3, 2, 3, 4, 3 at m11..m37." (L157-158).
- b11. "The folk identity N = max(2, A_relax), which held 7 of 7 in R49, is REFUTED at the eighth machine: A_relax(37) = 2 but N(37) = 3, and the extra order is bought by a PADDED cycle (the legal value set at m37 is {14, 27, 41, 55, 68, 82} and 41, 82 are transparent to T3)." (L158-161).
- b12. "At the only litcap-6 machine in the corpus, m31, A_relax = 4 in fact - the 4-letter alternation (12,25,12,25) is absent from the exact census" (L163-165).
- b13. "gears 5 and 7 can cover at most ~1.37 q' of the 2q' - 5 interior points of a 4-letter alternation" (L166-167). Stated.

### c. UNEXPLAINED REGULARITIES

- c1. CORRCAP is "INFINITE at every larger ratio tested (F/q' = 3.3, 4.5, 7.0, 13.7)" (L62) - 0 exceptions at four tested ratios; the stated reason is only "since F(M)/q' grows without bound along the chain" (L65-66).
- c2. The CORRCAP values themselves, 4, 2, 3, 5, 25, 25, 11, 5, INFINITE (L55-60): reported as measured; no mechanism for the individual values.
- c3. "Adding gears 11 and 13 ... refutes NOTHING further - checked exhaustively; the six classes are stable." (L108-110) - no mechanism given.
- c4. "q' = 37 mod 210 is the class of the machine's only known padded step (31 -> 37) AND the class where the order is hardest - the same six residues that R20 found capping literal chains at 6." (L144-146) - the litcap identification is explained (L37-42); the coincidence with the padded step is stated without mechanism.
- c5. N = max(2, A_relax) "held 7 of 7 in R49", fails at the eighth machine (L158-161): 1 exception in 8, and the exception has a stated mechanism (padded cycle).

### d. OWNER'S WORDS

- none. (The quoted phrases at L13-14 are attributed to rounds R67 and R25/R26, not to the human.)

### e. CLOSINGS

- e1. Small-gear (corridor / phase-saturation) cap on the order: "PHASE SATURATION CAPS THE ORDER ONLY WHILE F(M)/q' IS SMALL. The first step at which gears 5 and 7 impose no cap at all is 53 -> 59, and since F(M)/q' grows without bound along the chain (F is Jacobsthal-scale, q' ~ y), NO fixed set of small gears can ever cap the order again. The alternation is the last cycle the corridor can kill." (L64-68). Class (i): repo data quoted - "53->59 145 2.5 INFINITE" (L60) and "INFINITE at every larger ratio tested" (L62).
- e2. Congruence arithmetic as a bound on the chain's order: "the chain's order is not going to be bounded by congruence arithmetic, and the search for a uniform order should be aimed at the COVER half of the realisability CSP, not the exposure half" (L140-142). Class (i), same data as e1.
- e3. The folk identity N = max(2, A_relax): "REFUTED at the eighth machine: A_relax(37) = 2 but N(37) = 3" (L158-159). Class (i).
- e4. R45's ladder entry at m37: "R45's `arity_ladder.py` hardcodes 'the 1- and 2-letter alternations are realised' at machines 29, 31 and 37 instead of looking them up. At m37 that is false: gear 5 refutes (14, 27) by phase saturation, and the exact m37 dictionary confirms it is absent." (L127-129). Class (i).
- e5. A uniform A_relax <= 4: "the refutation there uses the COVER half, which no bounded gear set can supply uniformly (gears 5 and 7 can cover at most ~1.37 q' of the 2q' - 5 interior points of a 4-letter alternation, and larger machines make covering EASIER, not harder). So a uniform 4 will not come from this method." (L165-168). Class (ii)-type: closed by an argument inside the document (a coverage count for gears 5 and 7); no refuting instance quoted.

### f. LOOSE ENDS

- f1. "Whether N is bounded at all is OPEN and is now the correctly-posed form of R67(i)." (L161-162).
- f2. "the search for a uniform order should be aimed at the COVER half of the realisability CSP, not the exposure half" (L141-142).
- f3. "Is A_relax <= 4 uniformly after all?" (L163) - left as "a uniform 4 will not come from this method" (L168).
- f4. "the order is the depth parameter of the merge law F(M+q') <= max_{j <= order} Q*_j(M), so any uniform bound on it removes a measured input from the project's route to the twin-prime reduction" (L169-171).
- f5. Prior art: "Not yet checked (no web access in this lane). Terms for the checker: ..." (L175-178).
- f6. "If the tropical-abstraction route is written up, this is the statement that says how much memory the abstraction needs" (L150-152).

### g. CONSTRUCTION ARGUMENTS

- g1. Phase saturation: "Gear g blocks slots k = +-c_g (mod g) ... so a word with prefix-sum offsets X occurs at slot k0 only if k0 + X lies inside E_g ... If no translate of X fits inside E_g for some gear g of M, the word occurs nowhere." (L93-96). Ran to completion for the alternation: "the maximum over all classes is 5, which is the theorem" (L108).
- g2. Closed form: "X for the m-letter alternation is {0, a, q', q'+a, 2q', ...}, so X mod g is determined by (a mod g, q' mod g); and 3a = q' -+ 1 with the sign fixed by q' mod 6 ... With g in {5, 7} everything is therefore a function of q' mod 210." (L100-103). Ran to completion.
- g3. litcap = phase saturation: "by CRT a translate of a point set fits inside the exposed sets of gears 5 and 7 separately iff it fits inside E mod 35. Phase saturation at {5,7} and the literal cap are the same arithmetic seen from two sides" (L39-41). Ran to completion.
- g4. Order of A_m from gears 5 and 7. Stopped at: "A_relax tests ONE candidate cycle. A_m is nilpotent only when EVERY legal cycle is broken, and padded letters (gaps = 0 mod q', i.e. q', 2q', ...) are T3-transparent, so cycles mixing padded and literal letters are legal too." (L44-47) and "NO fixed set of small gears can ever cap the order again. The alternation is the last cycle the corridor can kill." (L66-68).
- g5. Cover half for a uniform 4. Stopped at: "the refutation there uses the COVER half, which no bounded gear set can supply uniformly (gears 5 and 7 can cover at most ~1.37 q' of the 2q' - 5 interior points of a 4-letter alternation, and larger machines make covering EASIER, not harder)" (L165-168).

---

## 4. docs/novel/unit1-submission-memo.md (lines 1-159)

### a. OBJECTS

- a1. j_2 = h_2: "Ziller-Morack's paired Jacobsthal function (arXiv:1706.00317, 2017): the largest gap between consecutive `n` with `n` and `n+E` both coprime to the modulus, maximised over even `E`" (L19-21).
- a2. The ladder: rungs 1, 3E, 2E'', 2G, 2G-infinity, 2 (table, L27-34).
- a3. Lower bounds (P1) and (P2') (L36-38); (P2') construction: "A layered Erdos-Rankin covering with *two* classes per prime, where the second layer is a shifted Eratosthenes and the joint survivors are twin primes" (L66-68).
- a4. Exact-value / maximiser-structure section: "the per-difference family `F_d`, the twin percentile, the shallow-extension cap law" (L38-40) - named, not defined here.
- a5. The j_k family: "`j_1` (ordinary Jacobsthal) and `j_2` are the first two members of a family `j_k` that nobody has written down (`docs/novel/jk-family.md`)" (L83-84).
- a6. Standing gates: "`j2_referee.py`, `j2_citesweep.py`, `j2_odcpages.py`, `jk_family.py` - all GREEN" (L8-10).
- a7. Printed falsification target: "one exact `h_2` beyond `p_n = 73` discriminates the two live growth readings, which are now a full `log z` apart" (L40-42).

### b. EXACT LAWS

(Statuses as given in the memo: "constants" column of the table at L27-34; gates "all GREEN" L8-10.)

- b1. Rung 1: "`j_2 <= 2*3^{n-1}/V_n + 1 < 3^{n+1}(log p_n)^2`" - all explicit (L29).
- b2. Rung 3E: "quasi-polynomial `j_2 < p_n^{9.30 loglog p_n}`, asymptotic constant exactly `2 lambda_* = 7.182242`" - all explicit (L30).
- b3. Rung 2E'': "`j_2 <= 7.2671e11 * p_n^15 (log p_n)^10 + 1`" - all explicit (L31).
- b4. Rung 2G: "`j_2 <= C p_n^{8.04162}(8.04162 log p_n + 1)(log p_n)^2 + 1`, `log10 C = 57.5`" - all explicit (L32).
- b5. Rung 2G-infinity: "`j_2 <<_eps p_n^{s+eps}` for every `s > 7.93727`" - computable (L33).
- b6. Rung 2: "`j_2 <<_eps p_n^{4.266+eps}`" - "not explicit, and not makeable so" (L34).
- b7. (P1): "`h_2 >= (1.349+o(1)) z log z` at every finite scale" (L36-37).
- b8. (P2'): "`h_2 >= (0.01275+o(1)) z (log z)^3 (lll z)^2/(ll z)^4` asymptotically" (L37-38); "(P2') has no finite-`z` content, no writable `x_0` (the `o(1)` decays like `1/logloglog log x`), and no kernel check" (L95-96).
- b9. "the ladder is **uniform in the sifting dimension**" (L82) - stated, source `docs/novel/jk-family.md`.
- b10. Outside conjecture quoted: Ziller-Morack "conjecture `h_2(p_n#) < p_n^2 - p_n` and prove **no upper bound of any strength**" (L21-23).

### c. UNEXPLAINED REGULARITIES

- none.

### d. OWNER'S WORDS

- none quoted. The memo is addressed to the human and puts decisions to them: "to let you decide whether, where and how to submit. **The decision is yours; this memo is not a recommendation to submit.**" (L4-5); "The question that is yours alone: AI-assistance disclosure ... **I have not decided anything about this and should not.**" (L127-131); "This work was produced by an agent team under your direction" (L129). No answer from the human is recorded in this document.

### e. CLOSINGS

- e1. Conjecture 6: "**no progress on Conjecture 6** (proved 4.266 against its 2, and the gap is parity, not arithmetic)" (L47-48). Class (iii): closed by a label ("parity"); no refuting instance.
- e2. Explicitness of rung 2: "not explicit, and not makeable so" (L34); "The paper also *proves where explicitness stops* and extends that boundary first-hand (from the DHR differential-delay system to the `Lambda^2 Lambda^-` family, via Blight's thesis)" (L62-64). Class (ii) as written (cited to the paper; no location in this memo beyond that).
- e3. Order of (P1): "**the order `z log z` of (P1) is not new** - FKMPT arXiv:1802.07604 Remark 7 names this exact sieving system and records that order as 'the 'trivial' bound', without proof or constant" (L52-54). Class (iii): outside name.
- e4. Twin-prime-gap corollary: "**no twin-prime-gap corollary**, because a pigeonhole argument those authors call trivial already beats it" (L54-56). Class (iii): outside name.
- e5. Upgrade of (P2'): "It is parity-free for a structural reason (it stops at Rankin level; the FGKT/Maynard upgrade would need a *lower* bound for twins)." (L68-70). Class (iii): stopped by a named outside requirement.
- e6. Administrative closings: "the round-23 blockers, the round-24 openings and the ODC page-image caveat are all closed, both standing gates are green" (L157-159); "Round 27 closed the last three unread equations - (5.38), (6.69), p. 74" (L102-103). Closed by completed checks.

### f. LOOSE ENDS

- f1. "**one exact `h_2` beyond `p_n = 73`** discriminates the two live growth readings" (L40-42).
- f2. "writing to Ziller and Morack before or alongside submission ... the people who can compute `h_2` at `p_n = 151` - the single number that would most improve the paper" (L122-125).
- f3. "Still to do before anything is sent: LaTeX, and the scope decision: does `F_d` travel with Unit 1, and does the `j_k` section travel inside it or as a separate note?" (L153-156).
- f4. Submission decision (whether, where, how) - put to the human (L4-5, L107-125); no outcome recorded.
- f5. AI-assistance disclosure: "Three shapes to choose between: (a) ... (b) ... (c) no statement." (L147-151); no outcome recorded.
- f6. j_k section: "Including that section converts 'one function, standard tools' into 'a family, and the family is the contribution.' **I recommend including it.**" (L85-86); no outcome recorded.
- f7. (P2') has "no kernel check" (L96).

### g. CONSTRUCTION ARGUMENTS

- none about the machine. One structural statement about the (P2') covering construction: "It is parity-free for a structural reason (it stops at Rankin level; the FGKT/Maynard upgrade would need a *lower* bound for twins)." (L68-70) - the line where it stops is that sentence.

---

## 5. docs/novel/walk-path-parts.md (lines 1-101)

### a. OBJECTS

- a1. Column: "a column `k` is the pair `6k-1, 6k+1`" (L8).
- a2. The walk from q^2: "Take a prime `q` and start at the number `q^2`, walking upward in columns ... until both members of a column are prime." (L7-8).
- a3. "`u_g = 6^{-1} mod g`, `k_0 = (q^2-1)/6`, and let `L` be the least `i >= 1` with column `k_0 + i` unstruck by every gear `5..q`" (L17-18).
- a4. Strike rule: "Gear `g` strikes offset `i` iff `i = (2-q^2) u_g` or `i = (-q^2) u_g (mod g)`" (L18-19).
- a5. lambda(i): "The mean strike depth at offset `i` is therefore a fixed arithmetic function `lambda(i) = sum_g 2 chi_g(i)/(g-1)` of the offset alone" (L28-30).
- a6. The character sub-torus: named in the title (L1) and at L77-78; the quadratic-residue restriction on the gears' phases ("each gear sees a quadratic residue, so it can act only on some of the offsets", L10-11).
- a7. Counterfactual tooth family (L79); re-phasing a single gear (L68-69).
- a8. "the minimum set of gears needed to certify the blocked run" (L82-83).

### b. EXACT LAWS

- b1. (W.a-1) Forced anchor phase: "For `q >= 7`, gear 5's strike offsets are `{1, 4} mod 5` if `q = +-1 (mod 5)` and `{1, 3} mod 5` if `q = +-2 (mod 5)`. Offset 1 is always struck." (L21-22). "PROVED, one line ... SCRIPT-VERIFIED at every prime `q = 7..19997` (2,259 paths, 0 exceptions)" (L50-53).
- b2. (W.a-2) Forbidden walk lengths: "`L != 1 (mod 5)` for every `q >= 7`; `L mod 5 in {0,2,3}` or `{0,2,4}` by the class of `q mod 5`; and `L >= 2`" (L23-24). "PROVED, immediate from (W.a-1). SCRIPT-VERIFIED, 0 exceptions in 2,259 paths." (L54).
- b3. (W.a-3) The fifteen-class law: "`L mod 35` lies in the 15-element set of offsets left open by gears 5 and 7, which is one of exactly six sets, fixed by `q^2 mod 35`" (L25-26). "PROVED ... SCRIPT-VERIFIED at every prime `q = 11..19997` (2,258 primes, 0 exceptions)" (L55-57).
- b4. (W.a-4) The offset character law: "Whether gear `g` can strike offset `i` **at all** is independent of `q`: it requires `-6i` or `2-6i` to be a quadratic residue mod `g`." (L27-28). "PROVED (the necessity half is Euler's criterion). The quantitative half - measured mean depth against `lambda(i)` - is MEASURED: Spearman 0.9985 over offsets `1..79`, values within 2%, 2,260 primes" (L58-60).
- b5. (W.a-5) The top gear is inert on its own walk: "`q` is the smallest striker of no column of the walk except offset 0 - including at `q = 53`, where `q` does strike a second column" (L31-32). "MEASURED, 0 exceptions in 2,260 paths ... Mechanism (a proof sketch, not written out)" (L61-63).
- b6. Landing distribution: "0 landings on the eight highest-`lambda` offsets of `1..79` against 500 of 2,260 on the eight lowest" (L40-41). Measured.
- b7. "the walk from `q^2` is longer than walks from the top gear's other teeth in the same window (median percentile 0.600 over 412 machines, mean ratio 1.243, and 0 of 412 square starts have `L = 1` against 4.80% of 57,125 tooth starts)" (L65-67). Measured.
- b8. "the quadratic-residue restriction costs the machine 13.4% of the maximum walk length reachable by re-phasing a single gear (39.18 free against 33.93 by a real residue of `q`, over 13,861 gear cells)" (L68-70). Measured.
- b9. "the minimum set of gears needed to certify the blocked run has median 9 and maximum 43 over 667 paths, and 88.3% of paths contain a column blocked only by a gear above `sqrt(q)`" (L82-84). Measured.

### c. UNEXPLAINED REGULARITIES

- c1. (W.a-5): 0 exceptions in 2,260 paths; the mechanism is "a proof sketch, not written out" (L61-63).
- c2. "the walk from `q^2` is longer than walks from the top gear's other teeth in the same window (median percentile 0.600 over 412 machines, mean ratio 1.243 ...)" (L65-67) - no mechanism given for the length part (the `L = 1` part follows from (W.a-2)).
- c3. Quantitative half of (W.a-4): measured mean depth tracks lambda(i), "Spearman 0.9985 ... values within 2%" (L58-60) - measured only.

### d. OWNER'S WORDS

- none.

### e. CLOSINGS

- e1. Bounding L by a bounded-order or bounded-machine argument: "nothing here bounds `L`. The branch also measures why: the minimum set of gears needed to certify the blocked run has median 9 and maximum 43 over 667 paths, and 88.3% of paths contain a column blocked only by a gear above `sqrt(q)`, so no bounded-order or bounded-machine argument reproduces the walk." (L82-85). Class (i): the repo's own measurement, quoted.
- e2. `L < d`: "The statement `L < d = 2u_q` (the top gear strikes its own walk exactly once) is a twin-Bertrand-strength statement at scale `q/3` and stays open; these rules constrain `L`'s residue but not its size." (L89-91). Class (iii): left open under a label ("twin-Bertrand-strength"); no refuting instance.
- e3. "Nothing here bears on Ziller-Morack Conjecture 6 or the paired Jacobsthal ladder." (L91-92). Class (v) as written: stated without a reason.

### f. LOOSE ENDS

- f1. (W.a-5) proof: "Mechanism (a proof sketch, not written out)" (L61).
- f2. "The character sub-torus is the first measured respect in which the real machine is provably weaker than its counterfactual tooth family, and it is weaker in the direction the conjecture needs (shorter maximal walks) - a lead for the counterfactual-family work, not a bound." (L77-80).
- f3. `L < d = 2u_q` "stays open" (L89-90).
- f4. Prior art: "NOT YET CHECKED (no web access this lane) ... Terms a checker should run: ..." (L96-101).

### g. CONSTRUCTION ARGUMENTS

- g1. "Because `q^2` is a *square*, the gears cannot be in arbitrary phase: each gear sees a quadratic residue, so it can act only on some of the offsets, and the smallest gear of all is pinned completely." (L10-12). Ran to completion for (W.a-1) to (W.a-4): "`q^2 = 1` or `4 (mod 5)`; the two targets at offset 1 are `-6 = 4` and `-4 = 1 (mod 5)`, so one of them is `q^2` whichever square it is" (L50-51). Stopped at: "these rules constrain `L`'s residue but not its size" (L90-91); "nothing here bounds `L`" (L82).
- g2. Top gear inert: "for `q` to be the smallest striker of a later column, that column's member is `q m` with `m` free of primes below `q`, so `m >= q+2`, which is another tooth arc away" (L62-63). Stopped at: "a proof sketch, not written out" (L61).
- g3. "(W.a-5) removes the top gear from the shaping question entirely, so the walk from `q^2` is a statement about the machine `{5..q-}` only." (L76-77). Rests on the measured (W.a-5).

---

## 6. docs/novel/walk-path-transforms.md (lines 1-153)

### a. OBJECTS

- a1. The path: "The walk from `q^2` under the machine `{5..q}` starts at column `k_0 = (q^2-1)/6` and crosses a run of blocked columns before it lands on a twin. This entry is about that run - the **path**" (L18-20).
- a2. Start slot (anchor-30 coordinate): "the walk begins on the twin slot `29|31` when `q = +-1, +-11 (mod 30)` and on `17|19` when `q = +-7, +-13 (mod 30)`, and **never** on `11|13`" (L24-25).
- a3. Smallest-striker word (L31-33).
- a4. Offset transform: "gear g strikes offset i iff i = i_lo or i = i_hi (mod g), i_lo = (2 - q^2) 6^{-1}, i_hi = -q^2 6^{-1}, i_lo - i_hi = d_g = 2 * 6^{-1}" (L38-41); "The path is therefore exactly the covering of `[0, L)` by two progressions per gear, of difference `g` and separation `d_g`, whose common phase is a function of `q^2 mod g` alone." (L43-44).
- a5. The quadratic-residue bar: "Gear `g` can strike offset `i`, for any `q` whatever, only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`." (L47-48).
- a6. The square phase vector: "Both phases are functions of `q^2 mod g`, a square in every coordinate, so the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L53-55).
- a7. Sole-striker tooth: "`k_0` is the only column of the whole window at which `q` is the sole striker of its member" (L59-60); "`dep(k_0) = 1 +` (the gears dividing `q^2-2`), which is 1 exactly when `q^2 - 2` is prime (the square gate)" (L60-61).
- a8. "`L`, `L^-` are the forward and backward walk lengths and `d = 2*6^{-1} mod q` is the forward tooth arc. The arcs are `(q+1)/3` forward and `(2q-1)/3` backward for `q = 5 (mod 6)`, and `(2q+1)/3` and `(q-1)/3` for `q = 1 (mod 6)`" (L67-70).
- a9. Depth profile: dip, plateau, spike (L75-80).
- a10. Forced-composite square columns: "column `k_0 - 6t^2` is blocked at every `q > 6t+1` (its member is `(q-6t)(q+6t)`)" (L84).
- a11. Tooth-counterfactual family (L135) - named.

### b. EXACT LAWS

- b0. Header claim: "Five statements, all exact and all with zero exceptions over every prime gear `q = 5..19,997` (2,260 walks)." (L20-21). (Statement (D) is later given with "Exactly two exceptions in 2,260 walks", L70-71, and as "MEASURED, not proved", L117.)
- b1. (A) Start slot pinned by q mod 30 (L23-25). "PROVED (elementary)" (L107-108); "0 exceptions to (A)" in 2,260 walks (L110-111); "0/49 starting on `11|13`" over 49 chain levels (L115-116).
- b2. (A) consequences: "gear 5 never strikes the walk's first column"; "gear 5 strikes offset 1 at every prime `q > 5` and the walk always has length at least 2"; gear 5 "takes the offsets `i = 1, 4 (mod 5)` in the first class and `i = 1, 3 (mod 5)` in the second, exactly `2/5` of the path (measured 0.4025 of 88,677 path columns)"; "`k_0 - 1` is a gear-5 tooth only in the first class" (L26-31).
- b3. "In the smallest-striker word this forces `P(next letter = 5 | this letter is not 5) = 2/3` against the letter's own share `2/5`." (L31-33).
- b4. (B) offset transform (L35-44). PROVED (L107-108); "`pt_qr.py` (**493,101,490** (gear, offset) checks with 0 disagreements between the offset-progression form and divisibility" (L112-113).
- b5. QR bar: "Generic offsets admit `3/4` of the machine (median 0.7473 of 2,260 gears over the 192 nonzero offsets checked, min 0.7323); the offsets `i = -6t^2` admit all of it ...; and **offset 0 admits exactly the gears `g = +-1 (mod 8)`** (0.4960 of the machine)." (L48-51). Script: "0 strikes by a barred gear, 0 of 3,212 first-column strikers outside `+-1 mod 8`" (L113-114).
- b6. (C) "The `q^2` tooth is the unique sole-striker tooth of the top gear." (L57). PROVED (L107-108); "0 exceptions to ... (C) at 337,011 teeth" (L111); "49/49 with the square-gate depth identity" (L116).
- b7. (C) measured consequences: "mean depth 2.4212 at `k_0` against 3.2692 at a random blocked column of the same section, depth-1 share 0.1996 against 0.1381, and the path's minimum depth sits at offset 0 in 666 of 2,212 paths (30% against 4.8% for a uniform position)" (L62-64).
- b8. (D) One tooth per run, two-sided: "`L < d` and `L^- < q - d`" (L67). "**Exactly two exceptions in 2,260 walks - `q = 53` forward and `q = 31` backward - and each is in the short direction of its own class.** Maximum of (path)/(arc) over all walks: 1.5000 in the short direction, 0.7692 in the long one." (L70-73). "(D)'s frame" PROVED (L107); "(D) as an inequality (`L + L^- < q`) is **MEASURED**, not proved: 2 exceptions in 2,260, none above `q = 53`" (L117-118); "49 chain levels: 48/49 with `L < d`" (L115).
- b9. (E) depth levels: "Mean depth along the path by normalised position (21 bins, 2,260 paths): 3.05, then 3.24-3.39 across the interior, then 3.75 at the last blocked column ... the plateau is `sum_g 2/g = 3.1805` (measured 3.2692 on a random blocked column), the end spike is `sum_g 2/(g-2) = 3.7007` (measured 3.7668 at the last column, 3.6934 just above the landing) - the neighbour-of-an-opening law applied gear by gear" (L75-80). "(E)'s two independent-gear values" PROVED (L107).
- b10. (E) per-offset law: "the mean depth is a function of `i` alone, given by the root counts of `-6i` and `2-6i`: correlation 0.9694 across 193 offsets, from 2.0465 at `i = 87` to 5.8209 at `i = -54` (the largest values sitting exactly at the offsets `-6t^2`, where `q^2 - 36t^2` splits)" (L80-83). Measured.
- b11. Forced square columns: "column `k_0 - 6t^2` is blocked at every `q > 6t+1` ..., while forward the first such column is at offset `>= (2q+2)/3`, beyond the tooth arc: the forced-composite square columns lie entirely behind the walk" (L84-86). PROVED ("the `-6t^2` family", L107); "9,021 forced square columns all blocked" (L114-115).
- b12. "the transition matrix with 12 zero diagonal cells and 132 non-zero off-diagonal cells" (L111-112). Script result.
- b13. "the length `L` follows the Hardy-Littlewood twin-gap null `(ln q^2)^2/(12 C_2)` to within 2% from `q = 200`" (L101-102). Measured; "named and not claimed" (L102).
- b14. Null on L: "`L` sits at percentile 0.5270 among 1,000 random blocked-column walks of the same section, 47.34% of the walks from the other teeth of `q` are longer, and `L` is at percentile 0.505 among the section's blocked runs" (L131-133). Measured.

### c. UNEXPLAINED REGULARITIES

- c1. (D): `L < d` and `L^- < q - d` with "Exactly two exceptions in 2,260 walks - `q = 53` forward and `q = 31` backward", "none above `q = 53`" (L70-71, L117-118). Measured, not proved.
- c2. Both exceptions of (D) are "in the short direction of its own class" (L71-72) - no mechanism given.
- c3. "Maximum of (path)/(arc) over all walks: 1.5000 in the short direction, 0.7692 in the long one." (L72-73) - no mechanism given.
- c4. The square-phase restriction (density `2^{-pi(q)}`) has no visible effect on L: "the length statistic does not notice - `L` sits at percentile 0.5270 ..." (L130-133) - no mechanism; the document leaves the two readings open (L133-135).
- c5. "the transition matrix with 12 zero diagonal cells and 132 non-zero off-diagonal cells" (L111-112) - reported, no mechanism given in this document.
- c6. L "follows the Hardy-Littlewood twin-gap null ... to within 2% from `q = 200`" (L101-102) - attached to an outside name, no machine mechanism given.

### d. OWNER'S WORDS

- none.

### e. CLOSINGS

- e1. Proving (D): "Proving it is a twin-Bertrand-strength statement at scale `q/3`, as R2.a already recorded for the one-sided form." (L118-119). Class (iii): label; no refuting instance.
- e2. The length L: "The only feature left unexplained is the length `L` itself - the first offset every progression misses - which is the root question." (L125-126); "the root question `F(y) < y^2/6` (Ziller-Morack Conjecture 6 at the real teeth) through the length `L`; nothing else" (L139-140). Class (iii): identified with the root question / an outside conjecture name.
- e3. "Honest shadows: the prime divisors of `n^2 - 2` being `+-1 (mod 8)` is Gauss's second supplement; the per-offset opening density is a Hardy-Littlewood singular series ...; the length `L` follows the Hardy-Littlewood twin-gap null ... Those are named and not claimed." (L99-102). Class (iii): outside names attached to three items (novelty not claimed; the items themselves are kept).
- e4. Orders of interaction: "Orders 0 and 1 account for everything local; exactly one proven pairwise law is needed (for the far end); nothing measured here needs three gears." (L123-125). Reported as a stated result, not a refutation.

### f. LOOSE ENDS

- f1. "The sharp new question it leaves: the walk's phase vector is confined by (B) to a set of density `2^{-pi(q)}`, and the length statistic does not notice ... Either the square-phase restriction is the reason the walk is short (and then it is a route to the root) or it is inert, and that is directly testable on the tooth-counterfactual family." (L130-135).
- f2. (D) as an inequality is "MEASURED, not proved" (L117).
- f3. "The only feature left unexplained is the length `L` itself" (L125-126).
- f4. "The square gate `q^2 - 2` prime is now readable as a half-machine event (the gears `+-1 mod 8` only), which is a small sharpening of the record's square-gate statement." (L140-142) - no follow-up stated.
- f5. Prior art: "Not yet checked (no web access in this lane)." (L146).
- f6. The (D) exceptions `q = 53` forward and `q = 31` backward (L71) - no account given of why these two.

### g. CONSTRUCTION ARGUMENTS

- g1. (A): "Since `q` is coprime to 30, `q^2 = 1` or `19 (mod 30)`, so `k_0 = 0` or `3 (mod 5)`: the walk begins on the twin slot `29|31` ... and **never** on `11|13`" ... "`k_0 + 1` is a tooth of gear 5 in both classes, so **gear 5 strikes offset 1 at every prime `q > 5` and the walk always has length at least 2**; gear 5's whole contribution to the path is fixed in advance" (L23-28). Ran to completion.
- g2. (B): "The members of column `k_0 + i` are `q^2 + 6i - 2` and `q^2 + 6i`, so ... The path is therefore exactly the covering of `[0, L)` by two progressions per gear ... whose common phase is a function of `q^2 mod g` alone." (L35-44). Stopped at: "The only feature left unexplained is the length `L` itself - the first offset every progression misses - which is the root question." (L125-126).
- g3. (B) QR bar: "Gear `g` can strike offset `i`, for any `q` whatever, only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`" (L47-48). Ran to completion.
- g4. (B) square phase vector: "the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L54-55). Stopped at: "the length statistic does not notice ... Either the square-phase restriction is the reason the walk is short ... or it is inert" (L131-135).
- g5. (C): "Every other tooth of `q` inside its own window `(q, q^2]` carries the member `q m` with `1 < m < q`, and every prime factor of such an `m` is a gear of the machine; so `k_0` is the only column of the whole window at which `q` is the sole striker of its member." (L57-60). Ran to completion.
- g6. (D): "The maximal blocked run containing the column of `q^2` holds exactly one strike of the top gear, i.e. `L < d` and `L^- < q - d`" (L66-67). Stopped at: "(D) as an inequality (`L + L^- < q`) is **MEASURED**, not proved: 2 exceptions in 2,260, none above `q = 53`. Proving it is a twin-Bertrand-strength statement at scale `q/3`" (L117-119).
- g7. (E): "column `k_0 - 6t^2` is blocked at every `q > 6t+1` (its member is `(q-6t)(q+6t)`), while forward the first such column is at offset `>= (2q+2)/3`, beyond the tooth arc: the forced-composite square columns lie entirely behind the walk" (L84-86). Ran to completion.

---

## 7. docs/novel/walk-tooth-frame.md (lines 1-127)

### a. OBJECTS

- a1. The walk: "Take the machine `{5..q}` and start at the column that holds `q^2` - the bottom of the certified window - and walk upward to the first opening (the layered walk of `docs/proof-search/anchor-235.md` 9c, which always lands on a twin pair)" (L9-11).
- a2. "`c = 6^{-1} mod q` (so gear `q`'s teeth are the columns `+-c mod q`), `u_q = min(c, q-c) = round(q/6)`, `k_0 = (q^2-1)/6` (the column whose upper member is `q^2`), `L` = the walk length (landing column minus `k_0`), and `T` = the largest gear that is the smallest striker of some traversed column" (L24-27).
- a3. Tooth arc d: "The next strike of `q` is `d = 2c mod q` columns higher, where `d = 2 u_q` when `q = 5 mod 6` and `d = q - 2 u_q` when `q = 1 mod 6`" (L30-31).
- a4. Square gate: "`q^2 - 2` prime is the project's **square gate** ... in its role as a necessity criterion for a gear" (L63-64).
- a5. The pair's walk: "Let `(g, g+2) = (6k-1, 6k+1)` be a twin pair, so `k` is its shared first tooth column, and let `k_0' = k(g-1) = 6k^2 - 2k` be the first column of that pair's own walk (its upper member is `g^2`)" (L34-36).
- a6. The four transfer numbers: "(6j)^2 + 6i - 2", "(6j)^2 + 6i", "(6j+2)^2 + 6i - 2", "(6j+2)^2 + 6i" (L39-40).
- a7. Twin-product column: "the pair's twin-product column `6k^2`" (L45-46).

### b. EXACT LAWS

- b1. (W1) Tooth start and one strike: "`6 k_0 = q^2 - 1 = -1 (mod q)`, so `k_0 = -c (mod q)`: the walk starts on a tooth ... Hence the top gear strikes the interval `[k_0, k_0 + L]` exactly once whenever `L < d`." (L29-32). PROVED; "Verified at all 667 gears `q <= 4999`, 0 exceptions, and the strike count inside `[k_0, landing]` matched the rule at all 667." (L73-74). Exception count: "(W1) **one** (`q = 53`, `L = 27 >= d = 18`)" (L96).
- b2. (W2) The square-gate top layer: "`T = q` iff `q^2 - 2` is prime, provided `L < d`." (L33). PROVED (L76-80); "153 walks with the gate open, all with `T = q`; 514 with it shut, none with `T = q`; 0 exceptions either way" (L81-82).
- b3. (W3) The level-free transfer rule: "If a gear `h` strikes column `k + j` then `h` strikes column `k_0' + i` iff h | (6j)^2 + 6i - 2 or h | (6j)^2 + 6i (h hit the lower member at k+j); h | (6j+2)^2 + 6i - 2 or h | (6j+2)^2 + 6i (h hit the upper member at k+j). Neither `k` nor `g` occurs." (L36-42). PROVED (L84-86); "341 twin pairs `g <= 20000`, `|j| <= 8`, `i <= 40`, 832,915 checks, 0 mismatches" (L87-88).
- b4. (W3) at i = 0: "the conditions are `h | (6j)^2 - 2` and `h | (6j+2)^2 - 2` - the square-gate numbers of the offsets - so at `j = +-1` the entire admissible set is `{7, 17, 31}`" (L42-44); census "produced exactly `{7: 1663, 17: 1149, 31: 281}` carry-overs of 50,906 triples" (L88-89).
- b5. (W4) The pair's frame: "`k_0' = 6k^2 - 2k` sits exactly `2k` columns below the pair's twin-product column `6k^2` ...; those are consecutive strikes of each member, so both newest gears strike the next level's walk interval once each, at distance `2k = (g+1)/3`." (L45-48). PROVED (L91-93); "667 landings, spacing brute-forced over the whole `2k` gap at the 30 smallest, 0 failures" (L93-94).
- b6. Overall status: "PROVED (mechanisms below, all elementary) + SCRIPT-VERIFIED (every prime gear 5..4999; 832,915 congruence checks at the transfer rule)" (L3-4). "Exception counts, all ranges as stated: (W1) **one** ...; (W2) **zero**; (W3) **zero**; (W4) **zero**." (L96-97).
- b7. Hop shares: "Gear 5 makes 40.4% of the 18,743 hops over all 667 walks, gear 7 another 17.5%, gears above `sqrt(q)` only 15.1%, and a median of 3.2% of a machine's gears do all the work of any one walk." (L102-104). Measured.
- b8. `L < d`: "It is measured, not proved; median `L/d = 0.0231`, max 0.5217 above `q = 53`." (L117-118).
- b9. "the square gate's density (153 of 667 primes `q <= 5000`)" (L119). Measured.

### c. UNEXPLAINED REGULARITIES

- c1. `L < d` holds at 666 of 667 gears; the one exception is "`q = 53`, `L = 27 >= d = 18`" (L96); "median `L/d = 0.0231`, max 0.5217 above `q = 53`" (L117-118). Measured, not proved.
- c2. "a median of 3.2% of a machine's gears do all the work of any one walk" and the hop shares 40.4% / 17.5% / 15.1% (L102-104) - no mechanism given in this document.
- c3. Carry-over counts "`{7: 1663, 17: 1149, 31: 281}` ... of 50,906 triples" (L88-89): the set {7, 17, 31} is derived; no mechanism given for the counts.

### d. OWNER'S WORDS

- none.

### e. CLOSINGS

- e1. Information carried from a survivor's neighbourhood one level up: "(W3) makes precise a negative that is usually assumed: a sieve recursion of this shape carries no information from a survivor's neighbourhood to that survivor's own action one level up, because the carriers are pinned by offsets alone." (L58-61). Class (ii): proved inside the repo ((W3), L84-89).
- e2. `L < d`: "(W1)'s hypothesis `L < d ~ q/3` is a twin-Bertrand-strength statement at scale `q/3` (an opening within `q/3` columns of `q^2/6`), far stronger than the root's `L < W`. It is measured, not proved" (L115-117). Class (iii): label; no refuting instance (one exception at q = 53 recorded, L96).
- e3. Square-gate density: "is a Hardy-Littlewood-type count for the polynomial `x^2 - 2`; (W2) gives it a new meaning inside the machine but no new information about it" (L119-121). Class (iii)/(iv): outside name plus "count".
- e4. Reach of (W1): "This is a position fact of the same family as the gear-5 lock and the corridor law: it constrains where the machine can act, not how long a stretch can be." (L106-107). Stated limit, no instance; class (iii)-like (assigned to a family by name).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED." (L5); "NOT YET CHECKED (round 37 branch had no web access). Terms to try: ..." (L125-127).
- f2. `L < d` "measured, not proved" (L117).
- f3. "Outside: an exact local description of the boundary condition of a sieve at its own horizon - the sifting range `(q, q^2]` begins on a zero of the last prime added" (L109-111) - no follow-up stated.
- f4. The single (W1) exception `q = 53` (L96) - recorded, no account given here.

### g. CONSTRUCTION ARGUMENTS

- g1. (W1): "The walk begins standing on one of the top gear's two teeth, and the top gear's other tooth is a third or two thirds of `q` further on, so the top gear strikes the whole walk exactly once - at the very first column - and is then inert for the rest of it." (L14-16); "the certified window opens exactly on a tooth of the gear that certifies it, so the new gear is structurally absent from the first third of the region it creates" (L55-57). Stopped at: "exactly once whenever `L < d`" (L32); "(W1) says the newest gear cannot lengthen the walk beyond its own tooth arc without striking twice, which happens once in range" (L104-106); "It is measured, not proved" (L117).
- g2. (W2): "Since `q^2 - 2 < q^2`, a composite `q^2 - 2` has a prime factor below `q`; so gear `q` is the smallest striker there iff `q^2 - 2` is prime. For `q` to be the smallest striker of a later traversed column, one member must be `q m` with `m` free of primes below `q`, hence `m` prime and `m >= q`; `m = q` is the start, so `m >= q+2` and the column is at least `d` further on, which needs `L >= d`." (L76-80). Ran to completion conditional on `L < d`.
- g3. (W3): "If `h | 6(k+j) - 1` then `6k = 1 - 6j (mod h)`, so `g = 6k - 1 = -6j` and `g^2 = (6j)^2 (mod h)` ... substitute." (L84-86); "the carriers are pinned by offsets alone" (L61). Ran to completion.
- g4. (W4): "Modulo `g` the teeth are `+-k` and `k_0' = -k`, so the next strike is `2k` on; modulo `g+2` the teeth are `{k, 5k+1}` and `k_0' = 3k+1`, so the next strike is again `2k` on, at `6k^2`." (L91-93). Ran to completion.
- g5. "the walk from `q^2` ... is decided by the *old* gears, not the new one" (L101-102). Stopped at: "it constrains where the machine can act, not how long a stretch can be" (L106-107).

---

## 8. docs/novel/walk-transform-pole-identity.md (lines 1-197)

### a. OBJECTS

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

### b. EXACT LAWS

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
- b13. "'no character-sum form beats the scan' - **NOT PROVED** - none was found here, and none is claimed absent" (L105).

### c. UNEXPLAINED REGULARITIES

- c1. Closed-form energy share "0.7683, 0.7385, 0.7117, 0.6902 at m11, m13, m17, m19, decreasing in the machine" (L52-54) - no mechanism given for the decrease.
- c2. L2 vacuity "15.8x / 55.8x / 347.4x / 4496.1x, growing" (L134) - no mechanism given for the growth.
- c3. "spearman(F, L2cert) = -0.038, +0.023, -0.186" (L144): "its variation is essentially uncorrelated with the quantity it is supposed to bound, and at the largest machine the correlation is NEGATIVE" (L146-148) - no mechanism; the document's reading is "what they vary with is not `F`" (L150).
- c4. TRUE number of empty windows at L = F-1: "4 / 12 / 20 / 20" at m11..m19 (L133) - reported, no mechanism.

### d. OWNER'S WORDS

- none.

### e. CLOSINGS

- e1. Bounds built from |Shat|: "**No bound built from `|Shat|` alone can determine `F`.**" (L71-72); "it is blind by construction and not merely weak" (L86-87). Class (ii): proved inside the repo (Identity 3, L62-68, L102), together with the repo's own instance "`F` varies over that family by a factor 1.83 / 2.50 / 2.29" (L70-71).
- e2. The character route as a way under the 9g floor: "**The floor named in `anchor-235.md` 9g is not lifted, and now it has an address.**" (L109-110); "The character route gives either the flat form (`P` coefficients) or the inclusion-exclusion form (`2^{F+1}` gear-factorised terms). **It is the scan in disguise**" (L119-121). Class (i)/(iv): closed on the repo's own term-count table (L112-117); the document's own status line is "'no character-sum form beats the scan' NOT PROVED - none was found here, and none is claimed absent" (L105).
- e3. L1 and L2 bounds: "**Both bounds the frame supplies are vacuous, by exactly measured factors.**" (L127); "L = F: ... vs TRUE 0 - NO CERTIFICATE" (L135). Class (i): repo data quoted (L129-135).
- e4. Moment methods: "This is the sharpest available statement of why moment methods have never bitten in this project: it is not that they are weak, it is that what they vary with is not `F`." (L148-150). Class (i): "spearman(F, L2cert) = -0.038, +0.023, -0.186" (L144).
- e5. Novelty of mechanisms: "Verdict: the MECHANISMS of all three identities are classical (KNOWN); the identities AS STATED ... and the L1-blindness obstruction measured against a null family, are NOVEL AS FAR AS SEARCHED" (L169-174). Class (iii) for the mechanisms.
- e6. Another entry closed by a name: "`depth-sum-identity.md`, was found in round 22 to be Holt's Corollary 1 (arXiv:2502.20470) - that is the depth-SUM side, not the depth-1 object `Ghat` isolated here" (L190-192). Class (iii).
- e7. Correction of the round-20 machine DFT: "omits it [c_q]; the corrected form is gated here" (L58-60); "`golden-spectral-gap.md` (the machine DFT, whose statement this file corrects with the CRT frequency `c_q`)" (L193-194). Class (i): gated correction.

### f. LOOSE ENDS

- f1. "'no character-sum form beats the scan' - NOT PROVED - none was found here, and none is claimed absent" (L105).
- f2. "the floor is now the single question 'is the gap-weighted opening transform computable below a scan?'" (L156-158).
- f3. "`Dhat`, the gap-FLUCTUATION transform, is not [closed form]" (L48).
- f4. "Identity 1 says exactly which object carries the irreducible content: `Ghat`, the gap-weighted opening transform, i.e. depth-1 adjacency selection" (L122-124) - no later step on Ghat in this document.
- f5. Closed-form share "decreasing in the machine" (L54) - no follow-up.
- f6. Sources marked unverified: arXiv:1709.06168 "SECONDARY - definitions seen via search, authors not verified" (L178); moment background "SECONDARY (bibliographic data from the search; texts not fetched)" (L181); Ramanujan-sum fact "textbook fact, not re-fetched" (L179).

### g. CONSTRUCTION ARGUMENTS

- g1. Pole identity from the recursion: "`W` satisfies the exact recursion `W(s) = 1 + B(s+1) W(s+1)` (if `s+1` is open then `W(s) = 1`; otherwise `W(s) = 1 + W(s+1)`)" (L34-35). Ran to completion (Identity 1). Stopped at: "the first term is CLOSED FORM ... and `Dhat`, the gap-FLUCTUATION transform, is not" (L47-48).
- g2. CRT frequency: "the additive character mod `P` factors over the gears as `m s / P = sum_q m c_q s_q / q`, so gear `q` sees frequency `m c_q`, not `m`" (L56-57). Ran to completion.
- g3. L1 blindness: "INDEPENDENT OF THE TOOTH VECTOR (`k -> k v_q` permutes the summands because `v_q` is invertible). Hence the trivial (large-sieve shaped) character bound on the number of openings in a window is IDENTICAL at every member of the tooth-counterfactual family" (L67-70). Ran to completion as a negative: "No bound built from `|Shat|` alone can determine `F`" (L71-72).
- g4. Scan in disguise: "Identity 1 says exactly which object carries the irreducible content: `Ghat`, the gap-weighted opening transform, i.e. depth-1 adjacency selection." (L122-124). Stopped there; the open form is "is the gap-weighted opening transform computable below a scan?" (L157-158).

---

## 9. research/alignment/harvest_archive.md (lines 1-2831 of 3687)

This document is a harvest: each entry has the fields STATEMENT / CALCULATES / STATUS / WHERE / LIMITS. It is reported below in stretches. In every stretch the seven letters a-g are given. Item ids carry the stretch letter (A, B, ...). Where an entry's LIMITS line is the place the entry stops, it is quoted under g.

### Stretch A: lines 1-923 (header, PART 1 to PART 7)

#### a. OBJECTS (stretch A)

- Aa1. Vocabulary "(the human's)": "the machine {5..y} has one gear per prime; gears 2 and 3 are built into the columns (column k = the pair 6k-1, 6k+1). A gear's OPENINGS are the columns it does not strike (g-2 of every g). The machine's openings are the columns every gear leaves open; per period there are prod(g-2). The WINDOW is the certified range (columns with 6k+1 below the square of the next prime). The SECTION is the new part of the window, p^2 < 6k+1 < q^2. A STRETCH is a run of consecutive columns anywhere in the period. The RECORD F(M) is the longest stretch with no opening. ALIGNMENT = the openings of the gears coincide at a column." (L12-18).
- Aa2. Teeth, shield, umbrellas: "two TEETH (the strikes) - the left-kill tooth at `k = u` where `u = 6^{-1} mod q` (q | 6k-1) and the right-kill tooth at `k = q-u` (q | 6k+1); one SHIELD at `k = 0 mod q` ...; and q-3 openings in two runs, the SHORT UMBRELLA of length `2u'-1` with `u' = min(u, q-u)` ... and the LONG UMBRELLA of length `q-2u'-1`" (L27-33).
- Aa3. Low tooth: "`u' = round(q/6)`, which is exactly the column of the gear's own pair" (L52-53).
- Aa4. Double-kill columns / sign lifts: "exactly 4 double-kill columns - the CRT lifts of the four sign choices `(+-u_q, +-u_r)` ... the two SAME-SIGN lifts are product blocks ..., the two MIXED-SIGN lifts are crossed kills" (L130-134).
- Aa5. Composite gear qr and the crossed pair: "`X_crossed = 1 + q((-2 q^{-1}) mod r)`" (L145-150).
- Aa6. Accumulation model: "A machine of n gears = ONE composite gear ... plus a CROSSED CLOUD of `2^n - 2` mixed lifts, mirror-paired with sign complement" (L160-162).
- Aa7. Coincidence hubs: "Many-factor columns are the coincidence hubs" (L178-180).
- Aa8. Class tree: "A node at level i is a residue class mod P_i ... ADDING GEAR q SPLITS EACH NODE INTO q CHILDREN ... the turn law kills exactly 2 of them ...; q-2 survive, the shield-child (= 0 mod q) among them" (L221-225).
- Aa9. Sideways step: "when a branch dies and the search steps to a sibling, the sibling class's smallest representative can jump by PRIMORIAL-SCALE amounts" (L242-245).
- Aa10. Chain condition: "Adding gear q merges k+1 old stretches into one exactly when the k interior openings all lie in `{phi, phi + s} mod q, with s = 3^{-1} mod q`" (L266-268).
- Aa11. k-frame vs adjacent frame (the frame trap) (L279-282).
- Aa12. Qualifying distance / saturation threshold: "chains die entirely once `(q +- 1)/3 > F_k(M)`" (L290-295).
- Aa13. Fuel: "the complete inventory of 3-gap words that would permit k=4" (L323-324).
- Aa14. Horizon: "gears STRICTLY BELOW y decide the open interior exactly" (L355-358).
- Aa15. Layer: "One layer = one prime retiring into the working set, horizon advancing `y^2 -> y'^2`" (L371).
- Aa16. Shadow / territory: "A gear supplies nothing below `q^2` - its ledger line opens at `q^2`" (L388).
- Aa17. Graded depth: "gears <= z are exact on columns whose members stay below `nextprime(z)^2`" (L418-419).
- Aa18. Square gate / floor-setters: "Gears with `q^2 - 2` prime are permanent floor-setters, each owning an eternal square pseudo-twin" (L433-434).
- Aa19. Pseudo-twin / necessity: "a pseudo-twin like (209,211) = (11*19, prime) that only q can unmask" (L445-446).
- Aa20. Umbrella jumping / joint umbrella (L458-462); stack certificate: "per-gear rooms, minima = the binding gears" (L473).
- Aa21. Mex: "The stride (distance to the next joint opening) from any open column is the MEX of the union of the gears' tooth schedules" (L497-498).
- Aa22. Load-extremal vs length-extremal families (L578-581).
- Aa23. Split class and its address: "`x = (q'(b0 + i*q) - 1)/6` with `m0 = (-2 q^{-1}) mod g`, `b0 = (2 + m0*q)/g`, `i = (q'-b0)*q^{-1} mod 6`" (L613-615).
- Aa24. Exposed-set autocorrelation: "`c_q(g) = |{r in A_q : r+g in A_q}|`" (L666-667).
- Aa25. Neighbourhood word and address: "`address = pin(word)`, not inherited" (L683-684).
- Aa26. Corridor: "which mod-35 addresses a stretch of a given length can occupy" (L695).
- Aa27. Spectrum: "`F_j` = the max sum of j consecutive gaps (the gap spectrum)" (L741); suppression "`suppression(j) = F_j - qualmax_j`" (L753); qualifying spectrum Q_j (L766-767).
- Aa28. Holes and COV(M): "HOLES (gap values absent below the record)"; "COV(M), the COVERABILITY SPECTRUM - CRT arithmetic, no period scan" (L818-825).
- Aa29. Limit event V: "an attack belongs to event V iff its missing input is a statement about the machine's own gap word (adjacency and alignment at the top of the gap distribution) with no prime-counting content" (L854-856).
- Aa30. Fresh-block recursion: "gear q's fresh blocks sit at `q*r` with r running over the PRIMES in `band/q`" (L870-871).

#### b. EXACT LAWS (stretch A)

PART 1 (single gear)
- Ab1. Tooth rule (L27-33). "exact (table given for gears 5,7,11,13,17,19; extended table to 47)" (L36).
- Ab2. Teeth sum to q / mirror `k -> -k` (L42-45). "exact / theorem" (L47).
- Ab3. Self-blocking law, low tooth = round(q/6) (L52-56). "exact (verified over the gear table 5..47)" (L59).
- Ab4. "a value appears TWICE exactly when column u' is a twin pair" (L66-69). "exact (gear list to 47)" (L72).
- Ab5. Umbrella ratio 1:2 (L78-81). "exact (tabulated at gears 5, 11, 17, 23, 29, 41, 101, 1009)" (L84).
- Ab6. The +-1 walk (L90-93). "exact, and measured for every sub-machine of up to four gears from 5 to 59" (L97-98).
- Ab7. Column 0 open in every machine (L104-106). "exact / theorem" (L109).
- Ab8. "`F_h(y) = 0 mod 3`"; "the pattern is exactly ISOLATED POINTS AND DOMINOES" (L115-118). "proved; the mod-3 law checked against all thirteen known values of F_h" (L121).

PART 2 (two and three gears)
- Ab9. Pairwise coincidence exactly 4 (L130-134). "exact (worked in full for 5x7 ... 11x13 ...)" (L137-138).
- Ab10. Composite-gear lift (L145-150). "exact (pair table 5x7 .. 11x13, all six pairs)" (L153).
- Ab11. Accumulation model, 2^3 = 8 coincidence columns at all four triples from {5,7,11,13} (L160-165). "exact, verified to n = 3" (L168).
- Ab12. Hubs: "column 141 = (845,847) = (5*13^2, 7*11^2) carries teeth of 5, 7, 11 and 13 all at once ... likewise columns 24 and 596" (L178-180). "exact" (L183).
- Ab13. Pair record falls "5 (5x7) -> 4 (5x11, 7x11) -> 4 (5x13, 7x13) -> 3 (11x13). But triples give 7, 7, 6, 6" (L188-189). "exact (all six pairs and all four triples)" (L194).
- Ab14. {5,7} window: openings 2, 3, 5, 7 are every twin in the window (L199-200). "exact (machine {5,7})" (L202).
- Ab15. 5x7 map: 15 openings, gap word `2,1,2,2,3,2,5,1,5,2,3,2,2,1,2`, record 5, mirror fold (L207-210). "exact" (L212).

PART 3 (adding a gear)
- Ab16. Turn law (L221-225). "proven" (L228).
- Ab17. Tree never extinct (L233-235). "proven" (L237).
- Ab18. Sound prune (L256-259). "proven" (L261).
- Ab19. Chain condition; "predictions 18, 25, 34 for F_k(17), F_k(19), F_k(23) against their true values" (L266-271). "exact, verified from an independent implementation in the k-frame (machines 13, 17, 19, 23)" (L272-273).
- Ab20. Deletion spacing (q +- 1)/3 (L290-292). "exact (census table at machines <=13, <=17, <=19 against new gears q = 17..43)" (L296).
- Ab21. Span law "`span >= floor((k-1)/2) * q`" (L301-303). "proven" (L306).
- Ab22. "All 62 k=3 runs at (gears<=19, q=23) have interior distance word `(s, q-s) = (8,15)` or its mirror `(15,8)` ... 31 of each orientation" (L311-312). "exact, complete anatomy at (gears<=19, q=23)" (L318).
- Ab23. Fuel census: at gears<=23 the k=4 fuel inventory "is EMPTY"; at gears<=29, q = 31 "exactly FOUR qualifying triples, all the same word `(10, 21, 10)` ... forming two mirror pairs about the period midpoint" (L323-329). "exact (machines <=23, <=29, <=31 - the last streamed over period 3.34e10)" (L333).
- Ab24. Fuel non-monotone: "k=3 fuel pairs 70964 / 2 / 0 / 0 / 224 and k=4 fuel triples 216 / 0 / 0 / 0 / 0 at q = 37 / 41 / 43 / 47 / 53" (L339-340). "measured/exact at machine <=31" (L346).

PART 4 (openings relative to the window)
- Ab25. Horizon theorem (L355-358). "theorem, verified y = 13..79; later kernel-checked (`Horizon.exists_prime_factor_lt`, `Horizon.prime_of_no_prime_factor_lt`, `Horizon.twin_of_no_prime_factor_lt`, with the STRICT bound p < y)" (L361-363).
- Ab26. Layer law (L371-375). "verified for the nine layers 13->17 .. 43->47 ...; later kernel-checked as `Layer.layer_novelty`, `Layer.minFac_lt_or_eq`, `Layer.eq_mul_prime_of_minFac_eq`" (L379-382).
- Ab27. Shadow law (L388-390). "kernel-checked (`Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq` ...)" (L393-394).
- Ab28. Composite root law (L400-404). "verified (13-window worked in full); later kernel-checked as `same_census_once` ... and `same_left_own_value`" (L407-409).
- Ab29. Graded depth; "depth needed 7, 11, 15, 20 at y = 41, 109, 197, 389, gears kept 2/11, 3/27, 4/43, 6/75" (L415-423). "exact (worked at y = 41..389; the 13-window fully worked)" (L424).
- Ab30. Square gate: "primality of `q^2 - 2` down the gear list (prime at 5, 7, 13, 19, 29, 37, 43, 47; composite at 11, 17, 23, 31, 41, 53, 59 in range)" (L430-434). "exact computation" (L440).
- Ab31. Necessity law (L445-448). "exact, verified y = 13..59" (L452).
- Ab32. Umbrella jumping: "pinpointed all 55 twins of the 47-window" (L458-462). "exact; scaled to y = 100003 (1.67e9 columns, 27,412,929 twins, 180,504 quadruplets)" (L466).
- Ab33. Stack certificate (L473-476). "exact (47-window worked)" (L478).
- Ab34. Graded-depth bug: "one false twin per large window, exposed by full verification" (L483-486). "recorded and fixed" (L488).

PART 5 (the record, maximal blocked stretch)
- Ab35. Mex (L497-501). "exact (verified to agree with the walk)" (L504).
- Ab36. One-kill lemma "at most `2(floor(L/q)+1)` teeth" (L509). "exact; kernel-checked in R-form as `Gear.R_prefix_le`" (L514).
- Ab37. Maximal stretch of {5..19}: entry 111 [5L,7L,19L]; mid 119 [5R,11R,13R]; exit 134 [5R,7R,11L] (L520-523). "exact (machine {5..19}, full walk recorded)" (L525).
- Ab38. "18 of the 24 blocked columns in the {5..19} maximal stretch die to EXACTLY ONE gear" (L530). exact, one machine (L535).
- Ab39. "Twelve of the 24 blocked columns ... have some gear SHIELDING while another kills" (L540-541). exact (L544).
- Ab40. "gear 5 kills 9 of the 24 columns" (L549). exact (L552).
- Ab41. "`F_k(y) <= (y^2 - y)/6` ... holds with a factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L557-559). "measured" (L561).
- Ab42. "The maximal blocked stretch tracks `~ 0.45-0.49 * log^3(member)/6` columns ..., and stretch/window collapses from 2.1e-2 (y=101) to 6.0e-7 (y=100003 ...)" (L567-569). "measured (y = 101 .. 100003; 27.4M twins generated and verified)" (L573).
- Ab43. Two extremal families; "the L* = 13 landmark at columns 2452-2464, primes 14713..14783, identical at every scale" (L578-584). "measured (y = 1009 / 3163 / 10007 ...)" (L583).
- Ab44. AP of openings: "difference divisible by every gear q < L+2" (L589-590). "full-period verified on machines 13-29, zero violations" (L593).

PART 6 (phases, pins, CRT addresses)
- Ab45. Roots-of-unity law "`36k^2 = 1 mod qq'`" (L602-605). "exact, verified both directions on the full y=47 window" (L608).
- Ab46. Gap-graded split law (L613-615). "exact, verified against brute CRT for all 2850 prime pairs q < q' <= 400, zero fails" (L618).
- Ab47. g = 2 unique pin (L623-627). "exact; kernel-checked as `twin_pin` ..., `twin_pin_le` ..., `twin_split_class_iff` ..., `twin_mirror_slot` ..., `twin_product_slot` ..., and `own_slot_pin_gap_two`" (L630-634); "81 twin pairs to 3000; uniqueness scan ... found 20 own-column pins, ALL g=2" (L636-637); `twin_pin_self_block` (L639).
- Ab48. Tooth-sharing classes "`{+-u', +-u'(p+1)}`" (L643-646). "exact, verified 60/60 twin pairs to 2000" (L650).
- Ab49. Redistribution law "`1 - 2R/P` with `R = K mod P`; over FULL PERIODS sharing changes nothing" (L656-658). "exact / tested (400 draws per config ...)" (L660).
- Ab50. Autocorrelation closed form: "`c_q(g) = q-2` if `q | g` (same tooth), `q-3` if `g = +-2u_q` (opposite teeth), `q-4` otherwise" (L667-668). "exact closed form, brute-force verified over gears 5-31 at ALL lags, zero mismatches" (L673).
- Ab51. Pinning law: "pins the mod-385 address to `<= 4` offsets, UNIFORMLY in y (206/206 words, five machines; gear 5 unique always)" (L681-682). "measured/exact over 206 words across five machines" (L686).
- Ab52. Corridor laws: "`endpoint_law` and `endpoint_law_34` ...; `adjacency_law` with `forbidden_pairs_count = 294` ...; `no_chain_of_forbidden`; `n2_packing`" (L692-694). "kernel-checked (proofs/Corridor.lean, formalist round 10)" (L696).
- Ab53. Onset gate "`onset_gate : (0 < g) -> (q | g) -> (g <= F) -> q <= F`" (L701). "kernel-checked (formalist round 19)" (L705); `padding_three_not_excluded` (L708).

PART 7 (route and spectrum)
- Ab54. Window identity "`survivors(y, K) = T(6K+1) - T(y)`, verified exactly at y = 11 through 1009" (L715-716). "kernel-checked as `BlockedSlots.survivor_iff_twin` (q <= y) and sharper `Horizon.twin_of_no_prime_factor_lt`" (L719-720).
- Ab55. Alignment law: "the alignment law (overlap somewhere in every period) is proven; the localisation is Reduction A, open, kernel-checked equivalent to the conjecture" (L732-733).
- Ab56. "`excess <= F_{k_max+1} - F_2`" - "rigorously" (L741-742); "exact reduction (constructor round 10); flatness measured, later REPAIRED" (L748); "raw flatness FAILS at 5 of 15 machine-depth pairs" (L750).
- Ab57. Suppression law: "`suppression(j) = F_j - qualmax_j ~ lambda*(j-2)*ln(1/p_1)` ... ALL 15 MACHINE-DEPTH PAIRS HOLD (corrected values 4.7-15.1, bounded and non-growing)" (L753-756). "measured/derived (round 19; observed suppression 7, 15, 30 vs predicted 9.0, 21.7, 42.5 ...)" (L759-760).
- Ab58. Q_j: "At 29->31 `F_5 = F+42` fails but `Q_5 = F+28` passes" (L766). "measured, closes every measured step (machines up to 31)" (L769).
- Ab59. "Of 132 stretches attaining `F_j` at machines 19/23/29, ZERO are literal and ZERO are qualifying" (L776-777). "exact census" (L782).
- Ab60. Bridge identity `merged_eq`, `merged_le_spectrum`, `merged_le_of_shallow` (L787-789). "kernel-checked (proofs/Spectrum.lean, formalist round 19); both empirical halves remain hypotheses inside the file" (L792-793).
- Ab61. Envelope: "holds within every step (19/19) but is FALSE as a machine law: at machine 29, span 21 -> max flank 27 (205,068 occurrences) vs span 25 -> max flank 30 (88,548 occurrences, k = 133,490,560)" (L798-800). "exact (machine 29 ...)" (L803).
- Ab62. Par trading: "gain per link = spectrum increment (5-15), loss per link = `lambda*L` (4.2, 5.5, 9.0)"; "at 29->31 the k=3 and k=4 chains TIE at 55 while k=2 wins at 58" (L808-811). "measured/derived (machines up to 31)" (L813).
- Ab63. Holes: "{9}, {17}, {19,24}, {24}, {41,42} at machines 13-29. ABSENCE IS TRANSIENT - 5 of 6 heal at the next gear; only v = 24 survives a step" (L818-820). "measured (machines 13-29)" (L826).
- Ab64. Multiplicative route: "`incr <= 2.5q` at every consecutive step beyond 47 implies twins infinite (verified exactly to y = 10^6, worst ratio 0.656; observed maximum 2.432q at gear 37)" (L844-846). "verified exactly to y = 10^6; the two lemmas measured, not proved" (L851).
- Ab65. "At y = 13/17/19/23 two maximal gaps can NEVER be adjacent - certified by class arithmetic plus one period scan" (L859-860). "exact (machines 13, 17, 19, 23)" (L864).
- Ab66. Fresh-block recursion, lower-triangular cutoff (L870-873). "exact by law L3 (computed over all 10^6 candidate pairs to midpoint 6e6, 168 bands)" (L875).
- Ab67. Gap ledger: "PER-GEAR NEXT TOOTH is closed form; PER-OFFSET OPENNESS is closed form; THE GAP is not closed form and is equivalent to the open problem" (L887-888). "exact reasoning; three implementations cross-checked on 28,000 consecutive odd n with zero disagreements" (L889-890).
- Ab68. Gear-at-infinity: "steps 1-5 proved; step 6 open and equal to Reduction A" (L903).
- Ab69. Route audit, round 19: "(B) fully checked and now UNIVERSAL; (E) checked, off-target; (A) PARTIAL ...; (C) had an unchecked half, now CLOSED by `onset_gate`" (L833-835).

#### c. UNEXPLAINED REGULARITIES (stretch A)

- Ac1. Pinning law: "The neighbourhood word pins the mod-385 address to `<= 4` offsets, UNIFORMLY in y (206/206 words, five machines; gear 5 unique always) ... observed 6-14 classes, flat, while gap counts swing 20-106." (L681-683). 0 exceptions in 206; no mechanism given.
- Ac2. "the L* = 13 landmark at columns 2452-2464, primes 14713..14783, identical at every scale" (L583-584). No mechanism given.
- Ac3. Record growth "`~ 0.45-0.49 * log^3(member)/6` columns across the whole measured range" (L567-568); margin "factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L558-559). Measured; "a trend, explicitly NOT a wall and not a proof" (L575).
- Ac4. Suppression-corrected flatness: "ALL 15 MACHINE-DEPTH PAIRS HOLD (corrected values 4.7-15.1, bounded and non-growing)" (L754-756); "the underlying anti-correlation law (the formula for p_j) was still open at the end of round 19" (L762-763).
- Ac5. Q_j "closes every measured step" (L769), with "the margin collapses from ~0.45q' to 0.10-0.11q' at machines 29 and 31" (L771-772).
- Ac6. "THE ENVELOPE FOLLOWS OCCURRENCE COUNT, NOT SPAN" (L800-801) - stated as a rule; no mechanism.
- Ac7. Par trading: gain per link and loss per link "approximately equal"; "the k=3 and k=4 chains TIE at 55 while k=2 wins at 58 - 'fuel exists and LOSES by 3'" (L808-811). Called "DERIVED, NOT OBSERVED" (L808); the tie itself is reported without mechanism.
- Ac8. Holes: "5 of 6 heal at the next gear; only v = 24 survives a step"; "the residue law does NOT predict the holes" (L819-822).
- Ac9. "`incr <= 2.5q` ... observed maximum 2.432q at gear 37"; the two lemmas "measured `<= 1.24q` and `<= 1.62q` at their separate maxima" (L844-848). Measured, not proved.
- Ac10. "two maximal gaps can NEVER be adjacent" at y = 13/17/19/23 (L859); "uniformity in y still open" (L867).
- Ac11. Fuel non-monotone: "gap 16 next to 31 (the q=47 requirement) never occurs, while 18 next to 35 (q=53) occurs 224 times" (L341-342) - called "pure word-arithmetic", no further mechanism.
- Ac12. Graded depth: "needed depth averages 0.42*sqrt(6y)" (L423); "'the first twin sits close above y' is an empirical input (within 169 of y for all y <= 3163)" (L426-427).
- Ac13. Layer law: "seven of nine owe nothing in-band at all" (L379).
- Ac14. Maximal chains: all 62 k=3 runs are (8,15) or (15,8), "31 of each orientation ... nothing else occurs" (L311-313) - at that one size.
- Ac15. {5..19} maximal stretch: entry and exit are triple kills, mid-run a deep hub; 18 of 24 single-kill (L520-530) - one machine; "the later census found hub-rate at binding loci generic" (L527).
- Ac16. Observed tooth patterns "(a) alternation and (b) consecutive odd differences" that "BREAK at prime gaps of 6 (23->29, 31->37)" (L62-63).
- Ac17. Low-tooth list "1,1,2,2,3,3,4,5,5,6,7,7,8": doubles exactly at twin columns (L66-68) - stated exact to gear 47; mechanism is the self-blocking law (L52-53).

#### d. OWNER'S WORDS (stretch A)

- Ad1. L12: "Vocabulary used throughout (the human's)": machine, gear, openings, window, section, stretch, record, alignment (L12-18). Followed: the document uses it throughout and flags departures - "Where a source says 'window' but means a run of columns, the entry says STRETCH and flags it." (L20).
- Ad2. L725-731: Reduction A in umbrella language - "A twin column is a column standing under every relevant gear's umbrella at once (shield-centre or plain miss). The umbrellas provably overlap somewhere in every period (the ALIGNMENT LAW: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do). The single open question of the programme is WHERE: whether an all-umbrella column always occurs inside the certification window `6k+1 <= y^2`." The document calls this "the exact statement of the alignment question in the human's own vocabulary, and the one place the archive uses the phrase 'the alignment law'" (L730-731). What happened: "the alignment law (overlap somewhere in every period) is proven; the localisation is Reduction A, open, kernel-checked equivalent to the conjecture" (L732-733).
- Ad3. L908-921: the README's original alignment observation ("the oldest record"; "the repository README, predating everything else", L916; not explicitly attributed to the human in the text): "Each new odd prime p has its first multiple after p at 2p, which is even and therefore already blocked by prime 2. This means new primes predominantly ALIGN their blocking patterns with existing blocked positions rather than creating entirely novel constraints." (L909-911). What happened, as written: "the same README records 'No clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions' as an open question, and lists 'Formal analysis of how period expansions (2 -> 6 -> 30 -> 210 -> ...) preserve twin prime configurations' as an area for further investigation" (L918-921).

#### e. CLOSINGS (stretch A)

- Ae1. Tooth patterns (a) alternation, (b) consecutive odd differences: "BREAK at prime gaps of 6 (23->29, 31->37); only the u' identity survives" (L62-63). Class (i).
- Ae2. A universal bound k <= 3 on chain length: "'there is no universal bound k <= 3'; chain length grows with the machine" (L336). Class (i): "at q = 31 there are exactly FOUR qualifying triples, all the same word `(10, 21, 10)`" (L325-326).
- Ae3. Adjacent-window chain condition (the frame trap): "its k=2 count came out exactly `prod(q-4)` (the domino count) for every q, which exposed the error" (L279-281). Class (i).
- Ae4. Deletion spacing / span law as bounds on k: "it bounds k only when F_k(M) < q/2, and the regime that matters has F_k(M) >> q" (L298); "explicitly cannot bound k in the regime that matters; 'gap structure alone cannot bound k'" (L308). Class (ii): stated from the proven span law itself.
- Ae5. Sideways distance: "bounding the SIDEWAYS DISTANCE to the nearest open branch inside the window is Reduction A itself" (L246-247); "this is the target, not a tool" (L253). Class (iii).
- Ae6. Tree never extinct: "existence per PERIOD (~e^y), not per window (~y^2). This is the whole gap." (L239). Class (iii)-like: named as the gap, no instance.
- Ae7. Closeness of first twin above y: "proving that closeness would be STRONGER than Reduction A" (L427). Class (iii).
- Ae8. "Coprime stopper" hypothesis: the square gate "corrects the earlier 'coprime stopper' hypothesis - see refuted list" (L440). Pointer to a refuted list (not in the lines of this stretch).
- Ae9. Umbrella jumping as a bound: "computes the next opening, does not BOUND the distance to it - 'the gap is not closed form, and equivalent to the open problem'" (L469-470). Class (iii).
- Ae10. One-kill cap as a bound on the record: "summed over gears the capacity is abundant from y = 13 on (sum 2/q >= 1), so the cap alone never bounds the record" (L516-517). Class (ii)/(iv): closed by a capacity sum.
- Ae11. Hubs as the mark of binding loci: "the later census found hub-rate at binding loci generic (see refuted list)" (L527; also L185). Class (i) by pointer.
- Ae12. Shield-counting: "it rules out shield-counting as a route to openings" (L543); instance "Twelve of the 24 blocked columns ... have some gear SHIELDING while another kills" (L540-541). Class (i).
- Ae13. Chain analysis at the load frontier: "They merge only at L = maxstride, so chain analysis cannot see the binding region L ~ 14-32." (L580-581). Class (i): measured families.
- Ae14. Tooth-sharing as a source of openings: "both guaranteed wasted kills land on already-decided columns, so this creates zero new openings (see refuted list)" (L652-653). Class (ii)/(i) by pointer.
- Ae15. Counting arguments based on phase: "over FULL PERIODS sharing changes nothing (`prod(q-2)` conservation) ... it is the reason no counting argument based on phase can work; the content is entirely in placement" (L657-663). Class (ii).
- Ae16. Autocorrelation route: "ENDPOINT exposure is a CONJUNCTION so it factorises by CRT; the INTERIOR condition is a DISJUNCTION and does NOT factorise - 'that is why it stopped there'" (L675-676). Class (ii)-type: closed by a structural statement; no refuting instance.
- Ae17. Drift recursion (addresses inherited from the smaller machine): "the drift recursion was REFUTED (reachability 18/20 -> 0/4) - addresses are not inherited from the smaller machine" (L688-689). Class (i).
- Ae18. "`F < q` is precisely the NO-PADDING regime, not 'the onset condition' as an earlier heading had it" (L702-703). Correction of a heading.
- Ae19. Window identity: "it is the definition of the target, not a step toward it" (L722). Class (iii)-like.
- Ae20. Localisation: "the localisation is Reduction A, open, kernel-checked equivalent to the conjecture" (L732-733); "'localisation, not existence'" (L737-738). Class (iii).
- Ae21. Raw spectrum flatness: "raw flatness FAILS at 5 of 15 machine-depth pairs (round 17 refutation)" (L750). Class (i).
- Ae22. The monotone envelope as a machine law: "FALSE as a machine law: at machine 29, span 21 -> max flank 27 (205,068 occurrences) vs span 25 -> max flank 30 (88,548 occurrences, k = 133,490,560)" (L799-800). Class (i).
- Ae23. A covering obstruction behind hole 24: "residual demand vs purchasable supply leaves slack 8-16 at every g, so gap 24's absence is selection plus rarity, NOT a covering obstruction ('don't hunt one')" (L828-830). Class (i)/(iv): closed on a measured supply-demand slack.
- Ae24. Route item (E): "(E) checked, off-target" (L833). Class (v): no reason given in this entry.
- Ae25. Saturation regime for the consecutive chain: "The saturation regime (`q > F(M)`) is already a theorem with alpha = 1, but the consecutive chain never enters it." (L848-849). Class (i) by the regime comparison (see also Be2).
- Ae26. Band-attribution matrix as a bound: "'The matrix quantifies the cascade; it does not bound anything.'" (L877). Class (v)/(iii): stated.
- Ae27. A closed form for the gap: "locating the least element above a given point IS the localisation problem. Anything producing the gap in time polynomial in log n would bound it and settle the question." (L885-886); "THE GAP is not closed form and is equivalent to the open problem" (L888). Class (iii).
- Ae28. Gear-at-infinity step 6: "step 6 open and equal to Reduction A" (L903); "It does not give: it recurs within y^2 of where the gear set was assembled." (L906). Class (iii).
- Ae29. Record growth as evidence: "a trend, explicitly NOT a wall and not a proof" (L575); "measured margin, not a bound" (L564).

#### f. LOOSE ENDS (stretch A)

- Af1. "PLACEMENT is slip arithmetic - which is exactly the programme's open question at pair level" (L141-142).
- Af2. Crossed cloud: "'its placement is the programme's single open question' - the model gives the cloud's cardinality and CRT addresses, not the cloud's distribution inside the window" (L174-175).
- Af3. Fuel table: "'the lumpy increments of the gear recursion would then be readable in advance from the fuel table of the current gap word'" (L331-332); "a hypothesis about the increment anomaly, stated as supported by the data, not proved" (L348).
- Af4. Split law: "pairwise only; the multi-gear (CORR) terms need the master formula" (L620).
- Af5. Corridor: "mod-35 only (gears 5 and 7); scaling needs mod-385 / mod-5005" (L698).
- Af6. Autocorrelation NOTE: "`g = +-2u_q` is exactly the literal-link lag that rounds 12-17 spent on padding, reached here from an unrelated direction" (L677-678).
- Af7. Padding: "the padding COUNT bound is `p <= F/q + 5/6`, which GROWS; `padding_three_not_excluded` records that `F >= (13/6)q` stops excluding three links" (L707-708).
- Af8. "the underlying anti-correlation law (the formula for p_j) was still open at the end of round 19" (L762-763).
- Af9. Q_j: "'the criterion is running out of room exactly where the machines get big'" (L772-773).
- Af10. Bridge identity: "the two empirical halves (k_win <= 3, F_4 <= F + q') are census inputs, not theorems" (L795).
- Af11. "COV(M) was a NAMED NEXT CONSTRUCT at the end of round 19" (L826).
- Af12. Route (A): "PARTIAL - the class-reduction core checked, the list ENUMERATION only computed (the remaining gap)" (L833-835); "this is the round-19 state; the current SUMMARY records a different, later decomposition" (L840).
- Af13. "The two missing lemmas are both gap-word extreme-value statements: TOP-GAP ANTI-CLUSTERING (`F2 - F = O(q)`) and FUEL-MERGE CONTROL (`excess = O(q)`)" - "measured, not proved" (L846-851).
- Af14. Adjacency: "the tier-C residual GROWS (4 at y=13 -> 96 at y=23), so scale needs mod-5005; uniformity in y still open" (L866-867).
- Af15. "Any by-construction argument must control the PLACEMENT of the products q*r against the 1,5 columns - 'a bilinear statement about pairs of machine outputs, not a per-gear statement'" (L877-879).
- Af16. README: open question "No clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions" and the listed area "Formal analysis of how period expansions (2 -> 6 -> 30 -> 210 -> ...) preserve twin prime configurations" (L918-921).
- Af17. Window identity: "Outside it they diverge, and that divergence is where the argument needs the missing bound." (L716-717).
- Af18. Small-n entries left at their size: accumulation model "verified to n = 3" (L168); pair record "n = 2 and n = 3 only" (L196); {5..19}-stretch findings "one machine" (L537, L554); extremal-shape census "at those three machines" (L784).

#### g. CONSTRUCTION ARGUMENTS (stretch A)

- Ag1. Tooth rule: every residue of k mod q "has exactly one role" (L27). Stopped at: "single gear only; says nothing about where two gears' openings coincide" (L39).
- Ag2. Mirror: "One single symmetry `k -> -k` yields all of: teeth summing to q, the shield centred in the short umbrella, the whole opening pattern symmetric about column 0, and a mirror axis at half of every machine's period." (L43-45). Stopped at: "a symmetry of the pattern, not a localisation of any particular opening" (L49).
- Ag3. Twin gears share their low tooth: "they spend their overlap on their own pair, early, inside the window" (L69). Stopped at: "the sharing is a coincidence of TEETH, not of openings; it removes no opening the machine would otherwise have" (L74-75).
- Ag4. Umbrellas: "the arc holding residue 0 is always the SMALL one" (L78-79). Stopped at: "large gears are almost pure opening, so a big gear alone never creates a long blocked stretch" (L86-87).
- Ag5. The +-1 walk: "Every gear and every combination of gears walks the 6-cycle at exactly `+/-1` per rotation, never faster ... since the units mod 6 are closed under multiplication" (L90-93). Stopped at: "a rate statement about presentation, not a statement about where the coincidences fall" (L101).
- Ag6. Column 0: "every gear SHIELDS rather than strikes: column 0 is an opening in every gear set, always, because a gear's teeth sit at `+- 6^{-1} mod q` and `6^{-1}` is never 0" (L104-106). Stopped at: "column 0 is a primorial multiple, i.e. as far from the window as possible - it is the alignment that is useless for the window" (L111-112).
- Ag7. Points and dominoes: "gear 5 blocks one of any three positions spaced 3 apart, so exposed runs have length at most 2" (L116-117). Stopped at: "statements in the h-frame (adjacent frame) about the two fastest gears only" (L123).
- Ag8. Pair coincidences: "exactly 4 double-kill columns - the CRT lifts of the four sign choices" (L130-131). Stopped at: "counts are pair-independent theorems; PLACEMENT is slip arithmetic" (L141).
- Ag9. Accumulation: "the cloud doubles per gear" (L161-162). Stopped at: "the model gives the cloud's cardinality and CRT addresses, not the cloud's distribution inside the window" (L174-175).
- Ag10. Pair record: "'A lone pair of bigger gears covers less; gaps grow only through accumulation of gears, never through the size of one pair'" (L190-191). Stopped at: "n = 2 and n = 3 only" (L196).
- Ag11. Turn law: "ADDING GEAR q SPLITS EACH NODE INTO q CHILDREN ...; the turn law kills exactly 2 of them" (L222-223). Stopped at: "it controls OPENNESS, not POSITION" (L230).
- Ag12. Tree never extinct: "Every node has `>= q-2 >= 3` children, so `prod(q-2) >= 1` always: the machine's openings never vanish." (L233-234). Stopped at: "existence per PERIOD (~e^y), not per window (~y^2). This is the whole gap." (L239).
- Ag13. Sideways step: "The tree provably always has open branches, and one within F_k(y) of any point, but bounding the SIDEWAYS DISTANCE to the nearest open branch inside the window is Reduction A itself." (L245-247).
- Ag14. Chain condition: merges happen "exactly when the k interior openings all lie in `{phi, phi + s} mod q`" (L266-267); "the k-frame teeth are NEVER adjacent (s = +-1 mod q would need q | 2 or q | 4)" (L281-282). Stopped at: "it does not by itself bound k" (L276).
- Ag15. Span law: "same-residue openings are `>= q` apart and alternating distance pairs sum to `>= q`, so a run of k openings has `span >= floor((k-1)/2) * q`" (L301-303). Stopped at: "explicitly cannot bound k in the regime that matters" (L308).
- Ag16. Horizon: "Any composite member strictly inside (y, y^2) has a prime factor `<= sqrt(M) < y`, so the top gear is never the root cause of an interior kill" (L355-356). Stopped at: "beyond y^2 an opening need not be a twin" (L366-367).
- Ag17. Layer law: "The newly activated gear's ENTIRE novel workload is (1) retro-closing the old horizon square ... and (2) the columns `y*c` for primes `c` in `(y, y'^2/y)` ... Everything else in the fresh band is closed by the old gears." (L372-375). Stopped at: "it describes the new gear's kills in the section, not the position of the section's openings" (L384-385).
- Ag18. Shadow law: "A gear supplies nothing below `q^2`" (L388). Stopped at: "'full-set sieving is provably equivalent to graded inside a window'" (L396-397).
- Ag19. Composite root law: "Every squarefree product of set gears acts UNSHADOWED exactly once per window - at its own value - if it fits at all." (L400-401). Stopped at: "same-member (product) coincidences only; the crossed cloud is separate" (L412).
- Ag20. Graded depth: "No subset covers the whole window - every gear's square is an in-window root kill on a candidate (`q^2 = 1 mod 6` always, so gear squares are always right members)" (L415-416). Stopped at: "'the first twin sits close above y' is an empirical input ...; proving that closeness would be STRONGER than Reduction A" (L426-427).
- Ag21. Square gate: "Descending exclusion of gears halts at the first q with `q^2 - 2` prime, because a gear's square is its first root kill (`q^2 < q*r`), met before any coprime." (L430-431). Stopped at: "a fact about which gears are needed, not about where openings sit" (L442).
- Ag22. Mex: "the walk ends at the first forward offset no tooth reaches" (L498). Stopped at: "gives the next opening but no bound on it" (L506).
- Ag23. One-kill lemma: "Long blocked stretches require near-maximal efficiency from EVERY gear." (L510-511). Stopped at: "summed over gears the capacity is abundant from y = 13 on (sum 2/q >= 1), so the cap alone never bounds the record" (L516-517).
- Ag24. AP of openings: "An arithmetic progression of L openings has difference divisible by every gear q < L+2" (L589). Stopped at: "about equal-gap runs only" (L595).
- Ag25. Roots of unity: "a column is DOUBLE iff 6k lands on a nontrivial root of unity mod some active semiprime" - "'doubles are one fixed subset of N'" (L604-607). Stopped at: "it addresses double kills, i.e. the complement of openings, pairwise" (L610).
- Ag26. Twin pin: "g=2 is the UNIQUE gap with `b0 = 1` identically: its split pins at `x = u' <= K` in every window at every scale" (L623-624). Stopped at: "it pins a DOUBLE KILL, not an opening; and it is the machine's blind spot - `twin_pin_self_block` records that the pin column u of twin (p,p+2) has zero composite members yet is never a survivor of any machine with bound >= p ('the machine is blind to its own pair')" (L638-640).
- Ag27. Redistribution: "over FULL PERIODS sharing changes nothing (`prod(q-2)` conservation) - the mechanism is purely POSITIONAL, never cardinal" (L657-658). Stopped at: "the content is entirely in placement" (L662-663).
- Ag28. Autocorrelation: "THE THREE CASES OF THE AUTOCORRELATION ARE THE THREE TOOTH-RELATIONSHIPS" (L668-669). Stopped at: "the INTERIOR condition is a DISJUNCTION and does NOT factorise - 'that is why it stopped there'" (L675-676).
- Ag29. Alignment law: "The umbrellas provably overlap somewhere in every period (the ALIGNMENT LAW: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do)." (L726-728). Stopped at: "The single open question of the programme is WHERE" (L728).
- Ag30. Extremal shape: "The shape is always two near-maximal flanks plus the machine's SMALLEST gaps inside ... and the interior-gap floor `2u'` forbids exactly that shape" (L777-779). Stopped at: "at those three machines" (L784).
- Ag31. Fresh-block recursion: "the machine's blockers in each band are its own output from lower bands, re-entered as structure. Deaths in band h draw root gears only from bands up to the tower-half - a hard LOWER-TRIANGULAR cutoff." (L871-873). Stopped at: "'The matrix quantifies the cascade; it does not bound anything.'" (L877).
- Ag32. Gap without closed form: "By CRT the open offsets are a union of residue classes modulo the primorial, exponential in R, and locating the least element above a given point IS the localisation problem." (L884-885). Stopped there; "the floor on certifying one opening is `pi(R)` consultations" (L892).
- Ag33. Gear at infinity: "The machine is fully constructed to infinity; the gears return to their start after the primorial; at 0 the machine is completely aligned; no gear can outpace the 6-cycle; therefore the structure near 0 recurs." (L896-898). Stopped at: "'... It does not give: it recurs within y^2 of where the gear set was assembled.'" (L905-906).
- Ag34. README: "Each new odd prime p has its first multiple after p at 2p, which is even and therefore already blocked by prime 2. This means new primes predominantly ALIGN their blocking patterns with existing blocked positions" (L909-911). Stopped at: "'No clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions'" (L918-919).
- Ag35. Onset gate: a gear that divides a gap must be at most the record (L700-701). Stopped at: "the padding COUNT bound is `p <= F/q + 5/6`, which GROWS" (L707).

### Stretch B: lines 924-1613 (PART 8 the merge law in full; PART 9 the corridor)

#### a. OBJECTS (stretch B)

- Ba1. Merge transform: "Adding gear q gives period Pq and `E' = { x in [0, Pq) : x mod P in E, x mod q not in {0,1} }`. Lap l keeps the points whose `e mod q` avoids `{ -lP mod q, (1-lP) mod q }`, and THAT PAIR SHIFTS BY `-P mod q` PER LAP." (L928-930).
- Ba2. F2: "largest sum of two adjacent old gaps" (L953).
- Ba3. k-site: "k consecutive OLD openings whose spacing word is a legal killed word of q'" (L986-987).
- Ba4. Legal killed run / mechanic's alphabet: "Spacings `= 0 or +-2u mod q'`, with the NON-ZERO letters ALTERNATING and 0's insertable freely ... `+1 = spacing s = 2u mod q'`, `-1 = spacing q'-s`, `0 = spacing 0 mod q'`" (L997-999).
- Ba5. Padded / literal / illegal link (general gap): "`g = 0 mod q'` is a PADDED link (same tooth), `g = +-e mod q'` is a LITERAL link (opposite teeth), anything else is ILLEGAL" (L1012-1013).
- Ba6. Firing residue: "The spacing word's FIRST entry fixes the orientation and hence a SINGLE firing residue" (L1025-1026).
- Ba7. Firing address: "`j = (fire - p) * P_old^{-1} (mod q')`, position `p + j*P_old`" (L1037).
- Ba8. Word list W(q'), COMPATIBLE word, FS_max: "w is COMPATIBLE if some tooth residue `r in {c, q'-c}` has all partial sums `r + prefix(w)` again in `{c, q'-c}`"; "`FS_max(w;M) = max over occurrences of w of (gap before + gap after)`" (L1057-1061).
- Ba9. T(M, 2u'): "the longest run of consecutive gaps `>= 2u'`" (L1081).
- Ba10. Literal chain: "member positions `r, r+2u', r+q', r+q'+2u', ...` - an interleaved two-phase walk of period 70 mod 35 that must stay inside the 15-residue exposed set" (L1089-1090).
- Ba11. Padded link: "A link is padded iff its two openings share ANY residue mod q' - the same tooth, one lap apart - so its interior gap is `0 mod q'`, hence `>= q'`" (L1114-1115).
- Ba12. Supply: "`supply(M, q') = hist_M[q']` exactly" (L1134).
- Ba13. Tier vs padding: "TIER = how many gaps merge; PADDING = whether the links connect" (L1147-1148).
- Ba14. Padding cost c_d: "`q'` in COLUMN units, `3q'` in halved/adjacent units, `6q'` in member units" (L1186-1187).
- Ba15. Exposed set mod 35: "`exposedSet = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}`" (L1217).
- Ba16. B-classes and saturated run: "Gear pair (5,7) has B-classes `{1, 34}` mod 35 (both members composite there)"; saturated run = "stretch of consecutive columns each carrying at least one prime" (L1225-1228).
- Ba17. Endpoint set: "`A(G) = {r in E : (r+G) mod 35 in E}`" (L1271).
- Ba18. Escape distance: "EVERY `(G1,G2)` is within L1 distance 1 of a corridor-ALLOWED pair" (L1295-1296).
- Ba19. Tier A carrier: "`S_m(w) = {r in E_m : every partial sum r + w_1..w_j in E_m}` (the CARRIER)" (L1320).
- Ba20. Tier B: lifting the modulus "`35 -> 385 -> 5005 -> 85085 -> 1616615`" (L1345).
- Ba21. Correlation ratio: "`Lambda(g1,g2) = prod_q [ c_q(0,g1,g1+g2)*(q-2) / (c_q(0,g1)*c_q(0,g2)) ]`" (L1373).
- Ba22. j (separation of two padded links by literals) and shapes (L1413-1415).
- Ba23. n-point correlation: "`c_q(d_1..d_n) = q - 2n + O`, `O = #{pairs with d_i - d_j = +-2u mod q}`" (L1520).
- Ba24. Interior disjunction: "`density(gap exactly g) = sum over T subset of interior of (-1)^|T| D({0,g} u T)` with `D(S) = prod_q c_q(S)/q`" (L1541-1542).
- Ba25. Side-word, letters L/R, B-columns: "Letter L at position i forbids phase `u_q - i (mod q)`; letter R forbids `-u_q - i`"; "a column where the small machine hits BOTH sides admits no letter at all" (L1556-1559).

#### b. EXACT LAWS (stretch B)

PART 8
- Bb1. Merge transform: "EVERY PHASE OF THE NEW GEAR OCCURS IN EXACTLY ONE LAP and EVERY OPENING OF M IS DELETED IN EXACTLY 2 OF THE q LAPS"; "EVERY NEW GAP IS A SUM OF CONSECUTIVE OLD GAPS" (L931-936). "exact - verified against direct construction for four extensions ..., matching the ENTIRE gap histogram" (L937-938).
- Bb2. Deletion-spacing lemma (adjacent frame, >= q-1) (L943-945). "proved; TIGHT - measured minimum spacing exactly q-1 at q = 13 and q = 19" (L947).
- Bb3. Saturation theorem: "If `q - 1 > F(M)` then `F(M + q) = F2(M)` exactly" (L953). "proved; checked over 48 pairs, zero violations" (L958).
- Bb4. Chain length not boundable mechanically: "`(k-1)(q-1) <= (k-1) F(M)`, VACUOUS whenever `F(M) >= q-1`" (L964-965). "proved-negative" (L969).
- Bb5. Maximising chain anatomy at seven steps; "k never exceeds 3 in any maximum observed; excess `F(M+q) - F2(M)` reads 15, 6, 6, 0, 3, 9, 18" (L975-979). "measured/exact at those steps" (L981).
- Bb6. Exact record algorithm: "`F(M+q') = max over k >= 1, over all k-sites, of (o[i+k] - o[i-1])`"; "Verified at SIX steps: 18, 25, 34, 43, 58, 88 for 13->17 .. 31->37" (L986-991). "exact (six steps), with the corrected legality condition" (L992).
- Bb7. Legal killed-run condition (L997-1002). "exact, re-verified at all six steps; mechanic's validation `N3 = 62` at 19->23" (L1004-1005).
- Bb8. General-gap merge law (L1011-1015). "exact over 14 configurations (d = 2, 4, 6, 10, 12, 30 ...): soundness 0 violations, firing 0 misses, converse 0, IDENTITY 14 of 14 EXACT" (L1017-1019).
- Bb9. Firing law: "Per-window firing density `1/q'`, HALF the naive `2/q'`" (L1024-1028). "derived then verified with ZERO violations over 13,062 sites at 19->23 and 29->31" (L1030).
- Bb10. "EVERY FUEL SITE FIRES EXACTLY ONCE PER NEW PERIOD" with address (L1035-1040). "exact" (L1041).
- Bb11. Firing is binary: "INCOMPATIBLE WORDS NEVER FIRE ANYWHERE" (L1047-1049). "exact" (L1052).
- Bb12. WORD-INDEXED IDENTITY: "`F(M+q') = max( F2(M), max over COMPATIBLE w of [ span(w) + FS_max(w; M) ] )`" (L1060). "exact identity, 6/6; transfers verbatim to every even d (13/13 ...)" (L1065-1066); values 11, 18, 25, 34, 43, 58, binding words (4), (6), (13), (8,15), (10), (10) (L1063-1064).
- Bb13. Compatibility CRT-independent of the mod-35 carrier (L1071-1072). "exact (holds because q' > 7)" (L1074).
- Bb14. Tail-run cap "`k_max(M, q') <= T(M, 2u') + 1`"; T = 3, 2, 4, 3, 4, 5 (L1079-1083). "exact theorem, one line" (L1084).
- Bb15. LITERAL CAP THEOREM: "cap 2 on 24 classes, cap 3 on 4, cap 4 on 14, cap 6 on 6 (`q' = 37, 53, 83, 127, 157, 173 mod 210`). LITERAL CHAINS HAVE AT MOST 6 MEMBERS, FOR EVERY GEAR, FOREVER" (L1091-1093). "kernel-checked (`LiteralCap.no_run_seven`, `literal_chain_le_six`, `s_eq`, `cap_six_classes_sharp`; no native_decide); verified as a class function against every prime to 5000, zero mismatches" (L1095-1097).
- Bb16. "k_max by step = 2, 2, 3, 2, 4 at gears with caps 2, 2, 4, 3, 4" (L1104). "measured agreement at six steps" (L1108).
- Bb17. Padded link witnesses at machine 31, q' = 37 (L1115-1120). "exact, two verified witnesses" (L1122).
- Bb18. Padding onset: "Padding supply > 0 requires `F(M) >= q'`"; kernel `TierA.onset_gate`; "SUFFICIENCY IS FALSE: machine 29 has `F = 43 >= 41` yet `supply(29, 41) = 0 EXACTLY`" (L1129-1132). "necessity kernel-checked ([propext] only); counterexample exact at full period; the histogram identity reproduces the full-period censuses exactly (machine 29: 2090, 84, 0, 2 at q' = 31, 37, 41, 43; machine 31: 26366 at q' = 37)" (L1136-1138).
- Bb19. Padding is tier-blind (L1145-1148). "exact / structural" (L1149).
- Bb20. Gear-37 anomaly: "`z=0` 114,750,740 runs, max flanked span 71; `z=1` 26,366 runs, max 88 - THE TRUE RECORD (k=2: 26,030, max 85; k=3: 336, max 88); `z>=2: 0`" (L1154-1156). "exact, full period 3.343e10, found independently by lateral and by mechanic" (L1163).
- Bb21. PADDING LEMMA: "two padded links require `F_{j+2}(M) >= 2q' + j*L` for some j" (L1171-1172). "exact at every computed step and confirmed over full periods - padded gaps 0, 0, 86, 6, 2090, 26367 at 13->17 .. 31->37, ALL of size exactly q', 0 adjacent padded pairs, max 1 per run" (L1178-1179).
- Bb22. Padded-link cost per gap class (L1186-1190). "proved one line each way; measured (...)" (L1193-1196).
- Bb23. Padding count bound "`p <= F/q + 5/6`" (L1202). "kernel-checked (`padding_count_le` needs NO axioms at all); measured over 8 configurations ..., no violations" (L1206-1207); `padding_three_not_excluded` (L1203).

PART 9
- Bb24. Exposed set mod 35. "kernel-checked (`Corridor.exposedSet`, `exposed_iff_mem`)" (L1220).
- Bb25. HORIZON THEOREM (saturated runs): "every saturated run ... has length `<= 32`, at every scale, forever" (L1227-1228). "PROVED, two lines; kernel-checked as `Corridor.exists_class_in_run`, `both_composite_of_class`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le` ... Escalation-checked: adding gears does NOT lower it through gear 23" (L1230-1234).
- Bb26. Corridor mouth: "the L* = 13 landmark sits at column 2452 = 2 mod 35 - AT THE CORRIDOR MOUTH" (L1241-1242). "exact, verified through gears <= 23" (L1246).
- Bb27. `n2_packing` (L1251). "kernel-checked (uses Classical.choice via `choose` ...)" (L1254).
- Bb28. Load ceiling "`P_run <= L - minB(L)`": "L = 33/50/100/200/252 -> ceiling 0.970/0.920/0.910/0.880/0.873, asymptote `1 - 730/5005 = 0.854`" (L1259-1261). "proved from the B-class census" (L1264).
- Bb29. Endpoint law (L1270-1272). "kernel-checked (`Corridor.endpoint_law`, `endpoint_law_34`); verified at every gap in five full periods" (L1277-1278).
- Bb30. Adjacency law A3: allowed set "EMPTY for 294 of the 1225 length-pairs mod 35" (L1284). "kernel-checked (`Corridor.adjacency_law`, `forbidden_pairs_count = 294` by `decide +kernel`, no `native_decide`, 22 s)" (L1288-1289).
- Bb31. ESCAPE DISTANCE = 1 (L1295-1299). "exact over all 1225 pairs, plus a general argument" (L1302).
- Bb32. Local capacity cap: "`F2_k(11) <= 12` (actual 11, TIGHT); `F2_k(13) <= 54` (actual 16); y=17 VACUOUS; base {5..17} -> `F2_k(23) <= 72` (actual 39); y=31 VACUOUS" (L1310-1311). "exact where the margin is positive" (L1313).
- Bb33. Tier A carrier. "kernel-checked (`TierA.carrier`, `mem_carrier_of_chain`, `no_chain_of_carrier_empty`, `flanked`, `no_maximal_flanks`)" (L1324-1325).
- Bb34. "'Both flanks maximal' is FORBIDDEN machine-free at 14 of 16 word-step pairs; 'one flank maximal' at 9 of 16" (L1331-1332). "exact (14/16); kernel-checked for the listed steps" (L1338); `flanks_17_19`; `flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}` (L1335, L1341).
- Bb35. Tier B: "at all 16 word-step pairs tier B adds EXACTLY ZERO new exclusions" (L1347). "exact (structural argument + 16/16 empirical, verified through gear 19)" (L1352).
- Bb36. COMPLETENESS LEMMA: "A shape with n openings can be blocked by gear q only if `q <= 2n`" (L1358). "PROVED" (L1366).
- Bb37. ADJACENT-GAP EXCLUSION LAW: three consecutive openings with gaps (g1, g2) impossible whenever "`(g1 mod 5, g2 mod 5) in {(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)}` - 6 of 25 classes, 24%" (L1376-1377). "PROVED (a proof, not a statistic); cross-checked against the independent joint gap-pair census over six machines y = 11..29 - at lag 1, 1,589 populated cells, ZERO in a forbidden class" (L1380-1381).
- Bb38. AP LEMMA: "NO RUN OF OPENINGS EVER CONTAINS FOUR OPENINGS IN ARITHMETIC PROGRESSION WITH COMMON DIFFERENCE q', FOR EVERY PRIME q' > 5" (L1391-1392). "PROVED, verified exhaustively over all (r, g) mod 5 with g invertible, zero exceptions; flagged as a two-line kernel target" (L1395-1396).
- Bb39. OPENINGS AP THEOREM (L1401-1404). "PROVED and verified on full periods of machines 13, 17, 19, 23, 29 - zero violations" (L1406).
- Bb40. SHAPE LAW: "`j=0 feasible 50%; j=1 32%; j=2 0% ALWAYS IMPOSSIBLE; j=3 4% of abstract pairs but 0 of 546 actual primes 11..4000; j=4 0% ALWAYS IMPOSSIBLE`" (L1414-1415). "verified for every prime to 4000; `j = 2` and `j = 4` PROVEN outright by the AP lemma" (L1418).
- Bb41. GENERALISED AP LEMMA: (0,0) and (1,1) impossible; (0,1), (1,0) "silent"; survivors "corridor-feasible for 4 of 27 primes tested, FIRST AT `q' = 43` (also 47, 103)" (L1423-1427). "PROVED (the lemma) / computed (the feasibility scan)" (L1430).
- Bb42. 50/50 RESIDUE LAW: "exactly 12 of the 24 invertible classes"; "PERFECT DICHOTOMY" (L1440-1442). "exact; kernel-checked as `TierA.no_adjacent_padded_41 : carrier [41,41] = empty`, `equal_padding_forbidden_classes = {1,4,6,9,11,16,19,24,26,29,31,34}`, `equal_padding_forbidden_card = 12`, and `padding_shape_dichotomy` PROVED AS AN IFF" (L1444-1446).
- Bb43. Gear 3 and adjacent padded links for d = 0 mod 6 (L1452-1454). "proved (one line); computed over all probes q' < 400 - d=2: 34/74 INCLUDING q'=41 ...; d=4: 40/74; d=6 and d=12: 74/74; d=30: 72/72" (L1459-1460).
- Bb44. 37->41 knife-edge: literal 14 variant feasible, literal 27 variant impossible (L1466-1468). "exact" (L1471).
- Bb45. Obstruction table (L1478-1481). "exact/measured" (L1483).
- Bb46. c_q(g) closed form, again (L1489-1494). "derived then brute-force verified over gears 5..31 at ALL lags, zero mismatches" (L1498).
- Bb47. c5*c7 against missing lengths at machine 23; R^2 changes "0.449 to 0.463 (machine 19), 0.856 to 0.896 (23), 0.913 to 0.934 (29)" (L1504-1510). "measured over full periods of machines 19, 23, 29" (L1511).
- Bb48. n-POINT CORRELATION (L1518-1522). "verified brute force, 16,500 checks over gears 5..43 and n = 1..5, zero mismatches" (L1524).
- Bb49. Padded-lag law: "GEAR q IS ENHANCED AT LAG g IFF `q | 3g - 1` OR `q | 3g + 1`" (L1530). "verified, zero mismatches" (L1535).
- Bb50. Interior disjunction (Bonferroni). "exact object, measured convergence against exact full-period counts at machine 19 (g=8 exact 10462, converging by depth 4; g=20 exact 142, depth 6 gives 402)" (L1548-1549).
- Bb51. Word admissibility criterion (L1555-1558). "exact (censused for gears <= 13; the criterion itself is gear-general)" (L1563).
- Bb52. Word language census: "EMPTY FROM L = 33 ON" (L1568-1572). "exact for gears <= 13" (L1575).
- Bb53. Strict-alternation cap = 6 (L1580-1582). "PROVED" (L1586); data "max strict alternation = 6, at column 19125 at BOTH scales" (L1582-1583).
- Bb54. Word recurrence: "divisible by 5 in 86% of duplicate pairs (baseline 20%), by 7 in 63% (baseline 17%), by 35 in 55% (baseline ~3%)" (L1592-1593). "measured (y = 3163, 10007); all 757 observed words are admissible, zero failures" (L1598).
- Bb55. Parity theorem: "ODD-LENGTH SATURATED RUNS ARE NEVER SELF-MIRROR" (L1607). "parity PROVED; the distribution claim measured" (L1610).

#### c. UNEXPLAINED REGULARITIES (stretch B)

- Bc1. Endpoint concentration: "MEASURED CONCENTRATION EXCEEDS THE FORCING: at gears<=19 (F = 25, nine residues allowed) ALL TWENTY records sit at the SINGLE residue 5; at gears<=23 the four record gaps sit at {3, 33} of the three allowed." (L1274-1276). No mechanism given.
- Bc2. Obstruction table: "31->37 j=1 86 F_3 85 short by ONE; 37->41 j=1 96 F_3 >=95 short by ONE" (L1480-1481); "the two one-unit near-misses in a row are flagged as an observation, not a law - 'I have no mechanism for that'" (L1485-1486).
- Bc3. Shape law at j = 3: "4% of abstract pairs but 0 of 546 actual primes 11..4000" (L1414-1415) - verified, not among the cases "PROVEN outright by the AP lemma" (L1418).
- Bc4. L0 = 32 is not lowered by adding gears through gear 23 (L1232-1234); "Whether `lim L0 = 32` over all gears is a Jacobsthal-type question" (L1237).
- Bc5. "41 is not realized as a gap of machine 29 while 43 is (twice)" (L1132) - no mechanism; "Availability is governed by the gap-value SPECTRUM, not by F" (L1132-1133).
- Bc6. "three of the four gap values absent below F across three machines carry the minimum" value of c5*c7 (L1506-1507) - partial account (R^2 gains, L1508-1510); "gap 24's absence is selection plus rarity" (L1515).
- Bc7. Padded-lag law: "`sigma(q')` spans 3.3x while the measured supply share spans 330x, so endpoint arithmetic accounts for roughly a tenth of the erraticity; the rest is the interior" (L1537-1538).
- Bc8. Excess sequence "15, 6, 6, 0, 3, 9, 18" and "k never exceeds 3 in any maximum observed" at seven steps (L978-979) - measured.
- Bc9. Cap and selection: "k_max by step = 2, 2, 3, 2, 4 at gears with caps 2, 2, 4, 3, 4 - saturated at q' = 17, 19, 31" (L1104-1105) - agreement measured at six steps.
- Bc10. The landmark word "RLLRRLLLLRLRL occurs exactly once in 1.67e7 columns; the six L=13 runs have six DISTINCT words at six different residues mod 35 (2, 3, 13, 17, 5, 18)" (L1594-1596) - reported.
- Bc11. Word recurrence rates 86% / 63% / 55% against baselines (L1592-1593) - headed "CRT alignment, not chance"; forced-letter fraction "0.729 measured ... (crude CRT prediction 0.703)" (L1594).

#### d. OWNER'S WORDS (stretch B)

- none.

#### e. CLOSINGS (stretch B)

- Be1. Bounding chain length k mechanically: "Why chain length cannot be bounded mechanically (recorded so it is not retried)" ... "VACUOUS whenever `F(M) >= q-1` - precisely the regime the consecutive chain lives in" ... "nothing - it closes an approach" (L963-968). Class (ii): "proved-negative" (L969).
- Be2. Saturation theorem along the consecutive chain: "'along the CONSECUTIVE chain q is always the next prime and q < F(M) throughout (47 < 354): the compliant regime and the needed regime are DISJOINT.'" (L960-961). Class (i).
- Be3. Literal-only legality: "literal-only MISSES PADDED LINKS (undershoot 71 vs >= 88 at 31->37)" (L999-1000). Class (i).
- Be4. All-spacings-without-alternation legality: "TOO PERMISSIVE ... overshoot 45 vs 43 at 23->29 on the illegal word (10,10)" (L1000-1002). Class (i).
- Be5. Alignment as a count factor: "realized k-chains per NEW period = N_k exactly; ALIGNMENT IS A DENSITY FACTOR, NEVER A COUNT FACTOR" (L1043-1044). Class (ii): from the exact once-per-period firing.
- Be6. Literal cap for padded chains: "LITERAL chains only - explicitly withdrawn for padded chains ('padded links have no analogue')" (L1098-1099). Class (v) in this entry (the instance is in Bb20/Be9).
- Be7. "'cap <= 6 for ALL (t,s) pairs mod 35' is FALSE (spectrum {2,3,4,5,6,8,10,140})" (L1099-1100). Class (i).
- Be8. Padding onset sufficiency: "SUFFICIENCY IS FALSE: machine 29 has `F = 43 >= 41` yet `supply(29, 41) = 0 EXACTLY`" (L1131). Class (i).
- Be9. The gear-37 spike as a fluctuation: "The corpus's unexplained gear-37 spike (2.432q against neighbours 0.22q and 0.84q) is exactly the first step whose winning word carries a padded link - A STRUCTURALLY DIFFERENT TIER SWITCHING ON, NOT A FLUCTUATION." (L1158-1160). Class (i): "LITERAL-ONLY WOULD GIVE 71, NOT 88" (L1156).
- Be10. The padding lemma as a standing ceiling: "it EXPIRES - `F(M)/2q'` climbs 0.32, 0.47, 0.54, 0.59, 0.69, 0.78 then 1.07, and `F2(M)/2q'` 0.47, 0.66, 0.67, 0.67, 0.89, 0.92 then 1.10, so the ceiling dies exactly at 37->41. It bounds the SPAN, not the increment." (L1181-1183). Class (i).
- Be11. `padding_at_most_one`: "was renamed `padding_at_most_one_below_onset` - `F < q` is precisely the NO-PADDING regime, not 'the onset condition'" (L1209-1210). Correction.
- Be12. Residue laws as size caps: "two gears only; residue laws cannot cap sizes (see escape distance)" (L1222); "CORRIDOR ARITHMETIC CONSTRAINS WHERE TOP-GAP CONFIGURATIONS SIT, NEVER HOW BIG THEY ARE - at modulus 35 and, by the same argument, at ANY bounded modulus" (L1297-1299); "proves no size bound can follow from bounded-modulus arithmetic, however many corridor levels are stacked" (L1300-1301). Class (ii): "exact over all 1225 pairs, plus a general argument" (L1302).
- Be13. Local capacity cap: "'the margin `rho - 2 sum 1/q` dies two to three gears above ANY base.'" (L1315). Class (i)/(iv): "y=17 VACUOUS ... y=31 VACUOUS" (L1311); the object is a density count.
- Be14. Tier A at 19->23: "HONEST EXCEPTION, recorded as a theorem rather than omitted - `flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}`. Tier A does NOT close 19->23. And the whole line was later recorded OFF-TARGET (the binding flanks are mid-size)." (L1340-1342). Class (i) for the exception; the "OFF-TARGET" closing has the reason "the binding flanks are mid-size".
- Be15. Tier B / lifting the modulus: "'B is not a tier at all here; the hierarchy is A (machine-free, scalable) versus C (period, unscalable).'" (L1349-1350). Class (ii)+(i): "Structural: `S_m` and `E_m` are unions of lifts" plus "16/16 empirical" (L1348, L1352).
- Be16. Larger moduli for small shapes: "the mod-35 test IS the entire corridor and NO LARGER MODULUS CAN EVER HELP" (L1362). Class (ii): completeness lemma PROVED.
- Be17. Corridor kill of the 37->41 j=1 shape: "the 37->41 j=1 shape (n = 4 openings) is GENUINELY FEASIBLE; no corridor at any modulus kills it" (L1368-1369). Class (ii).
- Be18. Exclusion at separation j >= 2: "At separation `j >= 2` the intervening openings are free, the offsets are not determined, and no exclusion follows." (L1385-1386). Class (i): "at lag >= 2 the SAME classes are heavily populated (up to 35,798,770 counts at y=29)" (L1382).
- Be19. `p <= 2`: "`p <= 2` does NOT follow - p = 3 is structurally permitted from 41->43 on" (L1432). Class (i): survivors "FIRST AT `q' = 43`" (L1427).
- Be20. A smooth model for padding: "this is why a smooth `supply^2/gaps` model cannot predict padding - arithmetic selection beats the smooth law" (L1448-1449). Class (ii): the 50/50 law.
- Be21. "'no smooth law, only the histogram' is not right - the law is multiplicative and arithmetic rather than smooth." (L1513-1514). Class (i): R^2 figures (L1508-1510).
- Be22. A covering obstruction for gap 24 (repeat of Ae23): "gap 24's absence is selection plus rarity, NOT a covering obstruction" (L1515).
- Be23. Interior disjunction as a computable density: "depth needed grows roughly like `g/4` - 'Brun's problem in the machine's own language, quantified'" (L1551-1552). Class (iii).
- Be24. The autocorrelation route (repeat of Ae16 in its home entry): "ENDPOINT half only ... 'That is why it stopped there.'" (L1500-1501).
- Be25. L0 = 32 limit: "Whether `lim L0 = 32` over all gears is a Jacobsthal-type question, finitely checkable per gear set, monotone non-increasing." (L1237-1238). Class (iii).
- Be26. Load ceiling: "reality sits far below (0.52 at L=100), so the ceiling closes the L > 32 frontier without creating a contradiction" (L1266-1267).

#### f. LOOSE ENDS (stretch B)

- Bf1. "`FS_max` is the sole open input." (L1068).
- Bf2. "Prediction: the first literal k = 5 or 6 can only occur at a cap-6 gear." (L1105-1106) - "the prediction is falsifiable and unconfirmed in the archive" (L1108-1109).
- Bf3. "'Bounding k needs the ARITHMETIC of which gaps fall within 1 of a multiple of q.'" (L966-967).
- Bf4. "'the route's tightest constraint is not a length effect but an AVAILABILITY effect: whether M carries a gap of exactly q'.'" (L1165-1166).
- Bf5. Histogram prefix: "a PREFIX bounds the histogram from below - a positive entry is definitive, a zero is not" (L1140).
- Bf6. `n2_packing`: "a `Nat.find` variant would remove it [Classical.choice]" (L1254); "a floor with no matching ceiling" (L1256).
- Bf7. AP lemma "flagged as a two-line kernel target" (L1396).
- Bf8. 37->41: "the census turns on `F_3(37) >= 96` against a measured prefix of 95" (L1468-1469); "the corridor cannot settle the knife-edge itself" (L1473).
- Bf9. One-unit near-misses: "'I have no mechanism for that'" (L1486).
- Bf10. Tier B residual: "a pure period-scan fact (5,005 to 1.08e9 columns; 3.3e10 at 31->37, 'already past kernel reach')" (L1354-1355).
- Bf11. p = 3 shapes: the two survivors (0,1), (1,0) feasible "FIRST AT `q' = 43` (also 47, 103)" (L1427) - no census of them in this stretch.
- Bf12. Padded lag: "the rest is the interior" (L1538).
- Bf13. `lim L0 = 32` over all gears (L1237-1238).
- Bf14. For d = 12 "a padded run WINS at 11->13, the FIRST step tested" (L1195-1196) - recorded, no follow-up here.
- Bf15. Word grammar censused "at gears <= 13" only (L1565, L1577, L1600).

#### g. CONSTRUCTION ARGUMENTS (stretch B)

- Bg1. Merge transform: "Since `gcd(P,q) = 1` the shift generates, so EVERY PHASE OF THE NEW GEAR OCCURS IN EXACTLY ONE LAP and EVERY OPENING OF M IS DELETED IN EXACTLY 2 OF THE q LAPS" ... "EVERY NEW GAP IS A SUM OF CONSECUTIVE OLD GAPS, so the record grows only by merging" (L930-936). Stopped at: "stated in the adjacent frame `{0,1}`; needs gcd(P,q) = 1" (L940).
- Bg2. Saturation: "a chain with k >= 2 needs an interior gap `0 or +-1 mod q` and at least 3, hence at least q-1, and no gap of M reaches q-1" (L954-955). Stopped at: "the compliant regime and the needed regime are DISJOINT" (L961).
- Bg3. Chain length: "`p_k - p_1 = sum h_j >= (k-1)(q-1)` and `<= (k-1) F(M)`" (L964-965). Stopped at: "VACUOUS whenever `F(M) >= q-1`" (L965); "'Bounding k needs the ARITHMETIC of which gaps fall within 1 of a multiple of q.'" (L966-967).
- Bg4. Residues drop out: "Because every site fires exactly once per new period, RESIDUES DROP OUT OF THE RECORD QUESTION ENTIRELY" (L987-988). Stopped at: "costs a scan of the old machine's full period" (L994).
- Bg5. Alternation forced: "a +2u step goes -u -> +u so it is legal only FROM tooth -u" (L1000-1001); "non-zero letters alternate (forced, not assumed)" (L1013-1014). Ran to completion.
- Bg6. Firing law: "Inside a chain, kills sit at the two teeth `{u, -u}` alternately ... The spacing word's FIRST entry fixes the orientation and hence a SINGLE firing residue" (L1024-1026). Stopped at: "literal chains" (L1032).
- Bg7. Once per period: "The new period is `q'*P_old` and `P_old` is invertible mod q', so each site recurs at q' distinct residues across the q' phase windows" (L1035-1036). Stopped at: "ALIGNMENT IS A DENSITY FACTOR, NEVER A COUNT FACTOR" (L1043-1044).
- Bg8. Binary firing: "INCOMPATIBLE WORDS NEVER FIRE ANYWHERE. 'There is no surviving fraction to multiply the ceiling by - which is precisely why the word-indexed statement is an IDENTITY rather than an inequality.'" (L1048-1050). LIMITS "none" (L1054).
- Bg9. Word-indexed identity (L1057-1061). Stopped at: "`FS_max` is the sole open input" (L1068).
- Bg10. Tail-run cap: "A k-chain's k-1 interior gaps are CONSECUTIVE gaps of M all `>= 2u'`" (L1080). Stopped at: "loose (realized k_max 2,2,3,2,4) because chains also need residue alignment" (L1086).
- Bg11. Literal cap: "an interleaved two-phase walk of period 70 mod 35 that must stay inside the 15-residue exposed set. Its maximal run is a function of `q' mod 210` ONLY" (L1089-1091). Stopped at: "LITERAL chains only - explicitly withdrawn for padded chains ('padded links have no analogue')" (L1098-1099).
- Bg12. Padded link: "the same tooth, one lap apart" (L1114-1115). Stopped at: "'the phase decides where they fire, not whether'. SUPPLY is not LINKS" (L1124-1125).
- Bg13. Padding onset: "a gap of exactly q' must fit at all" (L1129). Stopped at: "Availability is governed by the gap-value SPECTRUM, not by F." (L1132-1133).
- Bg14. Tier-blind: "a run of k killed openings merges k+1 gaps whatever its letters" (L1145-1146). LIMITS "none" (L1151).
- Bg15. Padding lemma: "A legal killed run of k kills occupies k+1 CONSECUTIVE gaps of M, so `G <= F_{k+1}(M)`" (L1169). Stopped at: "it EXPIRES ... the ceiling dies exactly at 37->41. It bounds the SPAN, not the increment." (L1181-1183).
- Bg16. Gear 3 and padding cost: "if `3` does not divide e gear 3 blocks two classes so ALL openings lie in ONE class mod 3, every gap is divisible by 3, and the cheapest padded link costs `3q'`" (L1188-1190). Ran to completion.
- Bg17. Padding count: "Each padded link consumes a gap `= 0 mod q'`" (L1201). Stopped at: "A BOUND THAT GROWS" (L1202).
- Bg18. Horizon theorem (saturated runs): "the max cyclic gap between them is 33, so ANY 33 consecutive columns contain a both-composite column" (L1225-1226). Stopped at: "Whether `lim L0 = 32` over all gears is a Jacobsthal-type question" (L1237).
- Bg19. Corridor mouth: "'The landmark lives where it does because that is the widest small-gear corridor.'" (L1243-1244). Stopped at: "through gear 23" (L1248).
- Bg20. Endpoint law: "A gap of length G runs between openings a and a+G, so `a mod 35 in A(G)`" (L1270-1271). Stopped at: "constrains WHERE only" (L1280).
- Bg21. A3: "Adjacent gaps `(G1, G2)` force `a, a+G1, a+G1+G2` into E" (L1283). Stopped at: "931 of 1225 pairs remain allowed" (L1291).
- Bg22. Escape distance: "A near-maximal gap has ~35 candidate lengths in its range, so any residue exclusion is evaded by a +-1 slide in one component ... at ANY bounded modulus (the exposed set's own max gap stays O(1), so escape distance stays O(1))" (L1296-1299). Stopped at: "a negative about the corridor method, not about the machine" (L1304).
- Bg23. Tier A: chain of openings "ALL exposed, hence all in E mod 35 ... Interior non-openings give no tier-A constraint." (L1319-1322). Stopped at: "SIZE-BLIND - it forbids exact value combinations, never a size range" (L1328).
- Bg24. Tier B: "`S_m` and `E_m` are unions of lifts, so a mod-35 feasible configuration stays feasible at every multiple modulus" (L1348-1349). Stopped at: "the residual is a pure period-scan fact" (L1354).
- Bg25. Completeness: "gear q has two teeth, so it forbids at most 2n phases out of q, and if `2n < q` some phase always survives. Constraints from distinct gears are independent by CRT" (L1358-1360). Stopped at: "the 37->41 j=1 shape (n = 4 openings) is GENUINELY FEASIBLE; no corridor at any modulus kills it" (L1368-1369).
- Bg26. Adjacent-gap exclusion: "By the completeness lemma only gears `q <= 6` can do it, so ONLY GEAR 5 EVER DOES ... Forced, at every scale, in every machine containing gear 5, AND THE LIST IS COMPLETE." (L1374-1378). Stopped at: "ADJACENT GAPS ONLY. At separation `j >= 2` the intervening openings are free" (L1385).
- Bg27. AP lemma: "Four terms of an arithmetic progression with common difference coprime to 5 occupy four DISTINCT residues mod 5, and three residues cannot hold four." (L1389-1391). Stopped at: "silent on shapes that are not pure q'-multiples" (L1398).
- Bg28. Openings AP theorem: "an L-term AP with `gcd(d,q)=1` occupies `min(L,q)` distinct residues, so `L > q-2` forces a tooth" (L1401-1402). LIMITS "none stated" (L1410).
- Bg29. Generalised AP lemma (L1423-1426). Stopped at: "`p <= 2` does NOT follow - p = 3 is structurally permitted from 41->43 on" (L1432).
- Bg30. 50/50 law: "feasibility depends only on `q' mod 35`" (L1438-1439). Stopped at: "arithmetic selection beats the smooth law" (L1449).
- Bg31. Gear 3 on adjacent padded links: "`r, r+q', r+2q'` occupy ALL THREE classes mod 3 and gear 3 blocks one" (L1453). Stopped at: "For `3` not dividing e ... gear 3 says nothing, and the exclusion must come from gears 5 and 7 - which is why it holds for only 34 of 74 twin probes" (L1455-1457).
- Bg32. n-point correlation: "n points ... are all exposed to gear q iff the phase avoids the 2n classes `{t - d_i}`; two classes coincide iff `d_i - d_j = 0 or +-2u`" (L1518-1519). Stopped at: "exact only when `q >= 2n`" (L1526).
- Bg33. Interior disjunction: "THE CONSTRUCT PRUNES ITS OWN EXPANSION: `c_5(S) = 0` whenever the point set occupies 4 or more residues mod 5" (L1543-1544). Stopped at: "depth needed grows roughly like `g/4`" (L1551).
- Bg34. Word admissibility: "Each position forbids exactly one residue per gear and the per-gear allowed sets combine freely by CRT, so `w admissible <=> for every q the chosen residues do not cover Z_q`" (L1556-1558). Stopped at: "censused at gears <= 13" (L1565).
- Bg35. Strict alternation: "the offset residues mod 5 cover all of Z/5 at length 7 (L-first) and length 6 (R-first), so gear 5 alone caps strict alternation" (L1581-1582). Stopped at: "the constraint is CRT, not alternation" (L1588-1589).
- Bg36. Parity: "an odd-length word cannot equal its own reverse-complement (its middle letter would equal its own complement)" (L1606-1607). Ran to completion.

### Stretch C: lines 1614-2290 (PART 10 addresses; PART 11 the spectrum, per-J stretches, and how (D) was attacked)

#### a. OBJECTS (stretch C)

- Ca1. LAW A / word-pinning: "The neighbourhood word of a near-top gap (openings within 20 columns each side) determines its address mod 385 almost uniquely" (L1619-1620).
- Ca2. Top stratum and class-level adjacency test: "is any r and r+F both a top-stratum left endpoint mod 385" (L1694-1695).
- Ca3. Chain skeleton: "KILL SIDES STRICTLY ALTERNATE ... and the interior kill spacings are EXACTLY `{2u', q-2u'}` of the new gear" (L1659-1660).
- Ca4. Near-top grammar, three alphabets: flanks, chain interior spacings, neighbourhood word counts; "Top-gap neighbourhood = `[small flank] [medium gaps] [rigid chain skeleton]`" (L1680-1685).
- Ca5. Interior grammar: "EXACTLY 2 CANDIDATES PER k (`(s,q-s,s,...)` or its swap)" (L1721). Boundary grammar: "a machine-independent superset of 3798 half-shapes" (L1731).
- Ca6. Absolute vs machine-relative: "Saturated runs are ABSOLUTE objects (primality-only) ... Record GAPS, by contrast, are machine-relative and their pinned addresses drift." (L1755-1759).
- Ca7. maxload(L): "max prime members per column over twin-free L-stretches" (L1787).
- Ca8. persistence(L): "'every level-y open interior contains a saturated run of length L'" (L1800-1801).
- Ca9. Gap spectrum: "`F_j(M)` = max sum of j consecutive gaps (`F_1 = F`, `F_2 = F2`)" (L1816).
- Ca10. Tier table: "Deleting k openings merges k+1 gaps, so a record `F(M+q')` is realizable only from chains with `F_{k+1} >= F(M+q')`" (L1830-1831).
- Ca11. Flank identity: "An occurrence of a length-`ell` word is `ell+2` CONSECUTIVE GAPS: left flank, the ell letters, right flank." (L1853-1854).
- Ca12. Qualifying spectrum: "`Q_j(M; a) = max sum of j consecutive gaps whose j-2 MIDDLE gaps are all >= a`, with `a = 2u' = 2*round(q'/6)`" (L1877-1878).
- Ca13. Span-resolved envelope: "`H_ell(s)` = max flank sum over ALL runs of `ell` gaps with interior span exactly s (any letters)" (L1924-1925).
- Ca14. k_win: the chain depth that carries the record (L1979-1985).
- Ca15. Rarity null: "2*occ flanks drawn from the machine's OWN gap histogram, max taken; effective null = min(rarity null, ceiling `F_{ell+2} - span`)" (L2032-2033).
- Ca16. (D) in occurrence form: "`span(w) + lambda * ln(occ(w)) <= F + q'` for every compatible w" (L2050).
- Ca17. Suppression: "`suppression(j) := F_j - qualmax_j ~ lambda * (j-2) * L`" with "`L = ln(1/p_1)`" (L2062-2063).
- Ca18. R(lag): "`R(lag) = P(both gaps qualifying at that lag) / p_1^2`" (L2115).
- Ca19. Multi-lag exposure bound and the RENEWAL FACTOR: "the missing factor is exactly the dropped 'no opening strictly between' condition - THE RENEWAL FACTOR" (L2142-2143).
- Ca20. COV(M): "`COV(M) = { L : an interval of L consecutive columns is coverable by the gears 5..M, with both flanking columns spared }`" (L2200-2201).
- Ca21. Route parts (A) WORD LIST, (B) LITERAL SPAN, (C) PADDED SPAN, (D) FLANK BOUND, (E) (L2213-2222).
- Ca22. Tolerance: "`alpha*(y) = [(y^2-y)/2 - 354]/[S(y) - 328]`" (L2267).
- Ca23. The fourth wall: "EXTREME-VALUE CONTROL OF SIEVE PATTERNS - 'a statement about the machine's own gap word'" (L2276-2277).

#### b. EXACT LAWS (stretch C)

PART 10
- Cb1. LAW A: "GEAR 5 IS PINNED TO EXACTLY ONE OFFSET BY EVERY NEAR-TOP WORD - 206/206 across all five machines; gear 7 unique for 94% (never more than 2); gear 11 unique for 90% (never more than 4); gear 13 1-5 offsets; the full mod-385 address is UNIQUE for 87% and `<= 4` ALWAYS" (L1622-1624). "containment exact (0 fails in 206 words, machines 13-29, full periods), tightness 71-85%; UNIFORM in y" (L1628-1629).
- Cb2. Record address pinning: "y=19: all twenty at left = 5, right = 30 = -5; y=23: {3,33}; y=29: {2,25}) and 2-6 classes mod 385 out of 135 available (~30x over baseline ...). At y = 23 and 29 the maximal gap is UNIQUE up to mirror." (L1635-1638). "exact per machine (y = 13..29 ...)" (L1640).
- Cb3. Mirror closure of record stretches (L1646-1649). "exact at every machine tested (full periods to y=23; streamed 1.078e9 for y=29)" (L1651).
- Cb4. Chain skeleton at the maxima: spacings "(17: 6/11; 19: 13; 23: 8/15; 29: 10)" (L1660). "exact, y = 17..29" (L1664).
- Cb5. "Old-gap sizes under new maxima run 0.16-0.68 `F_old` (chains k = 2-3), except two y=19 cases where an old MAXIMAL gap extends by k=1 (18+7)" (L1669-1670). "measured, y = 17..29" (L1673).
- Cb6. Near-top grammar: flanks "in {1,2,3,4,5} columns at every machine tested"; "14-42 distinct 5-gap words per machine, no trend y=13 to 29" (L1681-1684). "measured (y = 13..29)" (L1687).
- Cb7. Two maximal stretches never adjacent at class level (L1694-1697). "exact at machines 13, 17, 19, 23; the tier-A piece kernel-checked as `Machine13.no_11_11_chain`" (L1702-1703).
- Cb8. "the MINIMUM SEPARATION between record gaps is 0.45-2.29% OF THE ENTIRE PRIMORIAL PERIOD (851,695 columns at gears <= 23)" (L1710-1711). "measured (full periods, gears <= 11..23)" (L1714).
- Cb9. Interior grammar "`|shapes(k)| <= 2 c^(k+1)`" (L1722). "exact" (L1725).
- Cb10. Boundary grammar: "CROSS-MACHINE FULL-SHAPE RECURRENCE IS ZERO at every machine (0/24, 0/20, 0/102, 0/30, 0/22); observed halves number 123 = 3.2% of admissible" (L1733-1734). "exact (superset), negative on stabilisation" (L1737).
- Cb11. k=4 fuel-site census: "EXACTLY 4 SITES with spacing word `(10,21,10)` ... and ZERO SITES for the grammar's other permitted k=4 word `(21,10,21)`"; "At 31->37 there are 216 k=4 sites in BOTH orientations" (L1742-1748). "exact (machine 29 and machine 31 full periods)" (L1750); "`N5 = 0` everywhere scanned" (L1752).
- Cb12. Absolute landmarks: "`L* = 13` sits at columns 2452-2464 (primes 14713..14783) at every scale" (L1756-1757). "exact (one absolute segmented scan of k = 1..1.2e10 ...)" (L1761).
- Cb13. Record-run addresses: "THE FIRST `L=14`: `k_start = 46,133,660,494`, members 276,801,962,963 .. 276,801,963,043, word LRRLRLRRRRLLRL" (L1768-1770). "exact, exhaustive scan, independently verified" (L1772).
- Cb14. "`P-rate + n2-rate = 1` per column" inside record runs (L1777). "exact within the examined records" (L1782).
- Cb15. Load-length frontier: "`L 1..13 -> 1.0000; 14 -> .9286; 16 -> .875; 20 -> .85; 25 -> .80; 32 -> .7188; 50 -> .60; 100 -> .52; 200 -> .43; 478 -> .32`. IDENTICAL at y = 1009, 3163, 10007" (L1788-1789). "exact/measured at three scales" (L1793).
- Cb16. Persistence: "`persistence(1)` is a THEOREM (Brun); `persistence(2)` is disjunctive Polignac, OPEN; `persistence(L >= 3)` is disjunctive Hardy-Littlewood at tuple size L" (L1803-1804). "theorem at L=1, conjectural for L >= 2" (L1807).

PART 11
- Cb17. "`F(M+q') <= F_{k_max+1}(M)` and `excess <= F_{k_max+1}(M) - F2(M)`"; full-period spectra: "machine 13: `11 16 23 26 28 31`; 17: `18 25 28 33 35 40`; 19: `25 31 35 38 47 50`; 23: `34 39 50 58 65 77`; 29: `43 55 65 70 85 90`; 31: `58 68 85 90 92 97`" (L1817-1819). "rigorous inequality; spectra exact at full period for machines 13..31 (machine 37 and 41 rows are prefix LOWER bounds)" (L1823-1824).
- Cb18. Tier table: "13->17 needs k=2; 17->19 k=1; 19->23 k=2; 23->29 k=2; 29->31 k=2; 31->37 k=3. At 31->37 the record 88 EXCEEDS `F3(31) = 85` ..." (L1831-1834). "exact, full period" (L1837).
- Cb19. "`Correlation(excess share, N3 per opening) = -0.03` over seven steps" (L1842). "measured, negative result, seven steps" (L1848).
- Cb20. Flank identity "`span(w) + FS(occurrence) <= F_{ell+2}(M)` IDENTICALLY" (L1854). "identity (exact); kernel-checked (proofs/Spectrum.lean)" - `Spectrum.merged_eq`, `merged_le_spectrum`, `merged_le_of_shallow` (L1855-1859).
- Cb21. Ceiling attained: "At machine 19, word `(10,)`, over 9,452 occurrences, address `k = 137,328`, flanks `(21, 4)`: `span + FS = 21 + 10 + 4 = 35 = F_3(19)` EXACTLY." (L1868-1869). "exact, full period, single attaining address" (L1872).
- Cb22. Q_j criterion "`Q_{ell+2}(M; a) <= F(M) + q'`"; margins "11->13 +4, 13->17 +10, 17->19 +9, 19->23 +10, 23->29 +13, 29->31 +3, 29->37 +9" (L1880-1881). "exact at full period ..., machines 11..31" (L1883).
- Cb23. 29->31: "`F_5 = 85 = F + 42` unrestricted - FAILS (42 > 31); `Q_5 = 71 = F + 28` qualifying only - PASSES (28 <= 31)" (L1891-1892). "exact, full period" (L1897).
- Cb24. "`Q_j = 0` exactly when no qualifying word of length `j-2` exists" (L1902). "exact, full period" (L1907).
- Cb25. "`Q_7(31) = 88 = F(31->37)` EXACTLY"; machine 31 "`F_j = 85 90 92 97 104 110` versus `Q_j = 85 90 91 90 88 0` for j = 3..8" (L1913-1915). "exact at machine 31 (full period 3.343e10, 725 s); machine 41 from a 0.08% prefix" (L1919).
- Cb26. H_ell(s) criterion: "Evaluated on all 44 measured (step, compatible word) pairs: IMPLIED AT EVERY ONE" (L1926). "exact on all 44 measured pairs" (L1931).
- Cb27. Interior-gap floor "`>= 2u' = a` (a THEOREM, not a measurement)"; "OF THE 132 MAXIMISERS CENSUSED AT MACHINES 19, 23 AND 29, ZERO ARE LITERAL AND ZERO ARE QUALIFYING" with addresses (L1936-1944). "exact census (132 maximisers) ...; the floor is a theorem" (L1948).
- Cb28. Composition migration: max element / sum at the argmax stretch per machine (L1954-1956). "measured (machines 17, 19, 23, 29)" (L1960).
- Cb29. Par trading: "merged spreads 0% (13->17), 8% (17->19), 6% (19->23), 14% (23->29), 12% (29->31)"; "`k_win <= 3` at all seven measured steps; winning words `(4), (6), (13), (8,15), (10), (10), (37,12)`" (L1966-1970). "measured 7/7; independently confirmed" (L1972).
- Cb30. k_win with addresses: "`k = 137,307` (19->23, word (15,8)); `k = 14,995,460` (23->29, word (10,)); `k = 278,620,515` (29->31, word (10,))" (L1981-1982). "exact, full period" (L1986). "Later: `k_win = 3` at machine 31 and `k_win = 1` at machine 41" (L1989-1990).
- Cb31. "Across all 15 word-steps the largest single flank runs 0.16F to 0.81F and NEVER reaches F." (L1995-1996). "measured across all 15 word-steps" (L1999).
- Cb32. Monotone envelope: "(a) WITHIN a step's compatible word list the largest single flank falls monotonically with span - 19 of 19 measured word-steps, ZERO violations ... (b) AS A PROPERTY OF THE MACHINE it is FALSE - six violations with addresses ... (c) UNCONDITIONALLY it is massively false." (L2004-2011). "exact, all three verdicts, full period where reachable" (L2013).
- Cb33. Flank order-statistic law: "`maxflank(w) ~ 2.05 * ln(occ(w))` (mean 2.05, sd 0.27 over 12 word-steps) and `FS_max(w) ~ 2.77 * ln(occ(w))` (mean 2.77, sd 0.24), and 2.77 matches `lambda = 2.73` fitted INDEPENDENTLY" (L2020-2022). "measured over 12 word-steps" (L2026); "fitted, not derived" (L2028).
- Cb34. Structural suppression: "every well-sampled compatible word sits BELOW the null at p = 0.0000 ... by a deficit that GROWS with the machine: -1..-5 at machines 11-19, -7..-15 at machines 23 and 29. THE EXCEPTION: the word `(10,21,10)` at 29->31 sits at obs = 14 against null 15, `p = 0.4732`" (L2034-2037). "measured, full period; 14-row table" (L2042); "ONLY (i) IS A THEOREM" (L2041).
- Cb35. (D) in occurrence form, four tests: "machine 29 w=(10): ... predicted 53.3 (actual 58, budget 74); w=(21): ... 54.4 (51, 74); w=(10,21): ... 55.0 (55, 74); machine 23 w=(10): ... 29.7 (43, 63)" (L2054-2056). "measured/derived at round 20" (L2057).
- Cb36. Suppression-corrected flatness: 15 machine-depth pairs "ALL 15 HOLD, BOUNDED AND NON-GROWING IN j (4.7 to 15.1), where RAW flatness fails at 5 of 15" (L2065-2068). "constructed/measured" (L2071).
- Cb37. Shallow flatness: "Measured `F_4 - F` = 11, 15, 15, 13, 24, 27, 32 against q' = 13, 17, 19, 23, 29, 31, 37 - ratios 0.57-0.88" (L2081-2082). "measured 6/6 and 7/7; neither half proven" (L2087).
- Cb38. Ordering of lemmas: "Wall V clustering ... ==> SPECTRUM FLATNESS ... ==> (D)" (L2093-2095). "exact implications; the middle one measured FALSE" (L2099).
- Cb39. R(lag) table at machines 11..29; "EXACT ZERO at machines 11-17" at lag 1; "at machine 29 `p_5/p_1^3 = 7.1e-4` against the pairwise prediction `0.148^2 = 2.2e-2`" (L2115-2124). "measured from the joint gap-pair census, machines 11..29" (L2126).
- Cb40. Multi-lag exposure bound "`p_j <= (1/rho) * sum over qualifying tuples ... of prod_q c_q(0, v_1, v_1+v_2, ...) / q`" (L2135-2136). "rigorous inequality; measured SHORT by a factor 2-29" (L2139).
- Cb41. 1/rho correction (L2146-2148). "exact correction, self-reported" (L2150).
- Cb42. Hole list: "machine 11 F=7 holes none; 13 F=11 {9}; 17 F=18 {17}; 19 F=25 {19, 24}; 23 F=34 {24}; 29 F=43 {41, 42} (machine 31, from a separate run: 54, 56, 57)" (L2156-2158). "exact, full period, machines 11..29" (L2163).
- Cb43. Holes heal: "Five of six holes are filled by the very next gear ... NO hole is ever CREATED below the previous machine's F" (L2170-2172). "exact, full period, four transitions" (L2175).
- Cb44. Residue law of the gap histogram (L2180-2185). "measured, full period, machines 11, 17, 23, 29; every entry moves monotonically with the machine and is settling" (L2187-2188).
- Cb45. Route status: "(A) ... PROVEN (rounds 11-12); formally PARTIAL ... (B) ... PROVEN (round 11), and now UNIVERSAL over every even gap (`PolignacCap.capOf_le_twelve`). (C) ... PROVEN (round 14 plus the onset gate, closed in the kernel at round 19). (D) ... OPEN, the sole gap. (E) ... PROVEN (round 13), later recorded OFF-TARGET." (L2213-2222).
- Cb46. "(D) is equivalent to `incr_k <= q'`"; "15 word-steps, margins +7.0 to +26.0" (L2231-2235). "exact equivalence; margins measured" (L2237).
- Cb47. Margin trajectory: "11->13 +12 (0.923q', word (4)); 13->17 +10 (0.588, (6)); 17->19 +12 (0.632, (13)); 19->23 +14 (0.609, (8,15)); 23->29 +20 (0.690, (10)); 29->31 +16 (0.516, (10))" (L2252-2254). "exact, full period, six steps" (L2257).
- Cb48. Tolerance theorem (L2263-2266). "exact conditional theorem; checked at every prime y in [53, 1e6], zero failures, worst ratio 0.6557 at y = 113 (alpha = 3); beyond 1e6 by Rosser-Schoenfeld" (L2269-2270).

#### c. UNEXPLAINED REGULARITIES (stretch C)

- Cc1. Record address concentration: "Maximal gaps concentrate into 1-2 endpoint classes mod 35 ... and 2-6 classes mod 385 out of 135 available (~30x over baseline ...). At y = 23 and 29 the maximal gap is UNIQUE up to mirror." (L1635-1638). No mechanism given.
- Cc2. "The grammar allowed two words; arithmetic selection realizes one" - 4 sites for (10,21,10), "ZERO SITES" for (21,10,21) at machine 29, both orientations at 31->37 (L1742-1748). No mechanism given.
- Cc3. Minimum separation of record gaps "0.45-2.29% OF THE ENTIRE PRIMORIAL PERIOD" (L1710); "measured only - this IS the 'Wall V' statement the route cannot prove" (L1716).
- Cc4. "CROSS-MACHINE FULL-SHAPE RECURRENCE IS ZERO at every machine" (L1733).
- Cc5. `N5 = 0` everywhere scanned (L1752).
- Cc6. Spectrum increments "stay `q/3`-scale (2-17) at every depth, no F-scale jump anywhere" (L1821-1822).
- Cc7. Q_j criterion margins positive at all seven listed steps (L1880-1881), with the collapse "from ~0.45q' to 0.10-0.11q' at machines 29 and 31" (L1885).
- Cc8. H_ell(s): "IMPLIED AT EVERY ONE" of 44 pairs (L1926).
- Cc9. "the shape is always TWO NEAR-MAXIMAL FLANKS PLUS THE MACHINE'S SMALLEST GAPS IN THE INTERIOR (2, 3, 4, 5, 7)" for all 132 maximisers (L1938-1939) - exhibited; why the maximiser takes this shape is not given.
- Cc10. Par trading: "the merged maximum is nearly INDEPENDENT OF DEPTH" (L1966); "`k_win <= 3` at all seven measured steps" (L1969); "winners get SHALLOWER as machines grow" (L1990).
- Cc11. "the largest single flank ... NEVER reaches F" across 15 word-steps (L1995-1996).
- Cc12. Within-step monotone fall of the largest flank with span, "19 of 19 ..., ZERO violations" (L2004-2005) - described as "an ORDERING OF RARITY, not a law of position" (L2015-2016).
- Cc13. Flank order statistic: constants 2.05 and 2.77, the latter matching lambda = 2.73 (L2020-2022) - "fitted, not derived" (L2028).
- Cc14. Structural suppression "of 7-15 gap units", deficit growing with the machine (L2035, L2040) - "ONLY (i) IS A THEOREM" (L2041).
- Cc15. Suppression-corrected flatness holds at 15 of 15 pairs (L2067).
- Cc16. Shallow flatness ratios "FLAT at 0.79-0.88 for six of seven machines with no downward trend" (L2082-2083).
- Cc17. Anti-correlation: "a strong deficit at lag 1 (EXACT ZERO at machines 11-17 ...), a rebound ABOVE independence at lag 2, and independence restored by lag 4-5"; "Higher orders are super-multiplicative" (L2119-2122) - "measured, no closed form" (L2128).
- Cc18. Holes "sit at the TOP of the spectrum - 0.82F, 0.94F, 0.76F, 0.96F, 0.95F, 0.98F - with ONE exception, `v = 24` at machine 23, at 0.71F" (L2158-2160).
- Cc19. "NO hole is ever CREATED below the previous machine's F" (L2171-2172) - four transitions, no mechanism.
- Cc20. Gap-histogram residue law: "it is NOT the naive endpoint-survival count (which predicts `v = 0 mod p` richest and `+s`/`-s` equal; measured, `v = 2 mod 5` at 1.70 beats `v = 0` at 1.16). UNEXPLAINED." (L2190-2191).
- Cc21. Margin trajectory: "the relative margin sits in a flat band [0.52, 0.92]q' with no downward trend over six steps" (L2255).
- Cc22. "`L* = 13` stood from member 1.5e4 to 2.8e11" (L1774); the frontier values "IDENTICAL at y = 1009, 3163, 10007" (L1789) - the latter explained as the same absolute landmarks (L1789-1790).
- Cc23. Old-gap sizes under new maxima "0.16-0.68 `F_old`" (L1669).

#### d. OWNER'S WORDS (stretch C)

- none.

#### e. CLOSINGS (stretch C)

- Ce1. Address inheritance: "the honest law is LOCAL - `address = pin(word)`, NOT `address = f(previous address)`" (L1631). Class (i) via the drift-recursion refutation (Ae17); "it is exactly why the drift recursion fails - no near-top stratum tracks the medium spectrum" (L1675-1676).
- Ce2. Mirror pairing of realized chains: "mirror pairing of SITES does not imply mirror pairing of realized chains - the machine-29 mirror does not commute with gear 31's teeth" (L1654-1655). Class (ii)-type: stated reason.
- Ce3. The {1..5} flank alphabet: "was later SCOPED DOWN to a first-flank fact only - deeper parts track typical gap sizes and the max flank part grows 7 -> 13 with y. No corridor CAP on `F2 - F` was found." (L1689-1691). Class (i).
- Ce4. Non-clustering of records as a provable input: "measured only - this IS the 'Wall V' statement the route cannot prove" (L1716). Class (iii).
- Ce5. A finite interior grammar: "`k_max` grows (2,2,3,2,4 by step), so only the graded form is honest" (L1727). Class (i).
- Ce6. Stabilisation of boundary shapes: "a finite a-priori SUPERSET yes, an a-priori list of OCCURRING shapes no" (L1739). Class (i): "0/24, 0/20, 0/102, 0/30, 0/22" (L1733).
- Ce7. L* = 13 as a wall: "'a record on the curve, never a wall'" (L1774). Class (i): the first L = 14 at k_start = 46,133,660,494 (L1769).
- Ce8. Persistence: "renewability at depth is measured, not forced - persistence is a prime-constellation statement (imported corpus limit)" (L1795-1796); "`persistence(2)` is disjunctive Polignac, OPEN" (L1803); "the frontier is a DESCRIPTIVE upper envelope, never a premise" (L1809). Class (iii).
- Ce9. Excess as a function of fuel population: "Merge availability: excess is not a function of fuel population" (L1841). Class (i): "23->29: `N3 = 0`, share 0.44 ...; 29->31: `N3 = 13000`, `N4 = 4`, share 0.20" (L1843-1844).
- Ce10. A length-only sharpening of the ceiling: "'Any attempt to sharpen `span + FS <= F_{ell+2}` into something smaller must use the word's letters, not just its length.'" (L1869-1870). Class (i): the attaining address k = 137,328.
- Ce11. The isolation law for deep windows: "'This is why the isolation law does not control deep windows: the deep extremal windows never contain the record gap at all.'" (L1956-1958). Class (i).
- Ce12. Both-flanks-maximal line (route part (E)): "makes the both-flanks-maximal theorem off-target" (L1997-1998); "it retires a line of work rather than opening one" (L2001). Class (i): "At 29->31 the maximum `FS = 48` is attained at `(gL, gR) = (18, 30)` with F = 43 - neither flank maximal" (L1993-1994).
- Ce13. Monotone envelope: "kills 'monotone envelope' as a route" (L2012). Class (i): six violations with addresses (L2006-2010).
- Ce14. (D) for long words from the envelope or the ceiling: "'a derivation of (D) for the long words cannot come from the monotone envelope and cannot come from the ceiling (too weak there: 44 vs the needed 33). It has to come from RARITY ...'" (L2044-2046). Class (i).
- Ce15. Occurrence form of (D): "the prediction under-shoots the actual at two of four tests" (L2059). Class (i) (stated as a limit, the form is kept).
- Ce16. The round-8-to-17 ordering of difficulty: "the j=2 case IS lemma 1 (suppression zero), so lemma 1 and the deep-window problem are ONE statement at different depths - AND THE DEEP CASES ARE THE EASIER ONES, reversing what the route assumed from round 8 to round 17" (L2075-2077).
- Ce17. Deep spectrum flatness: "'the round-17 refutation was a refutation of the WRONG DEPTH, not of the flatness idea.'" (L2084-2085); "it refutes deep spectrum flatness" (L2112); "deep flatness gives F+42 where only q'=31 is allowed; the true increment is 15" (L2108-2109). Class (i).
- Ce18. Weakening (D) by dropping position information: "'(D) cannot be weakened further by dropping position information, because the first such weakening is already false.'" (L2095-2097). Class (i).
- Ce19. Need for the anti-correlation law: "'(D) does not need the anti-correlation law - only that p_j is not POSITIVELY correlated by more than ~170x'" (L2129-2130).
- Ce20. Uncorrected exposure bound: "Uncorrected, the bound appeared to clear the requirement everywhere tested; corrected, it does not." ... "'reporting the uncorrected version would have claimed (D) closed word-free; it is not.'" (L2147-2151). Class (i): self-correction.
- Ce21. Naive endpoint-survival model of the histogram: "measured, `v = 2 mod 5` at 1.70 beats `v = 0` at 1.16" (L2191). Class (i).
- Ce22. Residue law as a predictor of holes: "MISSES at 29 (holes 41, 42 rank 7 and 10 of 23) and flatly misses at 17 (hole 17 ranks 10 of 10, the HIGHEST score)" (L2193-2194). Class (i).
- Ce23. (D) as a weaker statement: "(D) is NOT logically weaker than the hypothesis, it IS the hypothesis localised to `<= 6` pinned words per step" (L2231-2233); "still Wall V, no prime input" (L2249). Class (iii).
- Ce24. The fourth wall: "names an obstruction; does not remove it" (L2286). Class (iii).
- Ce25. Shallow flatness as a separate assumption: "subsumed by the suppression law at round 19 - no separate winning-depth assumption needed" (L2090).
- Ce26. Par trading as an exact law: "restated in round 20 as a BAND - 'merged is depth-independent to within ~25%' (machine 31 spread 22.7%, machine 41 9.3%)" (L1974-1975). Class (i).

#### f. LOOSE ENDS (stretch C)

- Cf1. "The remaining open piece is UNIFORMITY OF THE NEAR-TOP WORD GRAMMAR." (L1632).
- Cf2. Adjacency of maxima: "the tier-C residual GROWS (4 at y=13 -> 96 at y=23), so scale needs mod-5005; uniformity in y still open" (L1705-1706).
- Cf3. Upper bounds: "the criterion needs an UPPER bound on F_j, which every prefix row lacks" (L1826); "needs an upper bound on Q_j, so prefixes can only falsify" (L1884); "still needs upper bounds on the underlying envelope at prefix-only machines" (L1933).
- Cf4. Q_j margin: "the word-free margin COLLAPSES from ~0.45q' to 0.10-0.11q' at machines 29 and 31 ... The word-restricted margin does NOT collapse (0.52q' at 29->31)." (L1884-1887).
- Cf5. "'the falsifying event to hunt is a single `k_win >= 4`'" (L1989).
- Cf6. Rarity: "'It has to come from RARITY - an upper bound on the number of occurrences of a long compatible word, times a tail bound.'" (L2045-2046); `occ(w)` "bounded above in closed form by `N x (exposure product)`, i.e. by the multi-lag `c_q`" (L2051-2052).
- Cf7. Suppression law inputs: "lambda is fitted from the tail, p_1 is measured, and the order-statistics step is heuristic" (L2074-2075).
- Cf8. Anti-correlation law: "measured, no closed form" (L2128).
- Cf9. Multi-lag exposure bound "offered as kernel-ready" (L2138); "THE RENEWAL FACTOR, named as the entire remaining gap and not built" (L2143).
- Cf10. Machine 37 hole candidate: "machine 37's prefix has not seen 69, but at 4.85% coverage that is INCONCLUSIVE, not a hole" (L2165-2166).
- Cf11. Gap-histogram residue law "UNEXPLAINED" (L2191).
- Cf12. COV(M): "NAMED CONSTRUCT, proposed at the end of round 17/19, NOT BUILT in the archive" (L2208); "'That is my proposal for the next round ... not a bigger scan, a coverability spectrum.'" (L2210).
- Cf13. Route (A): "the ENUMERATION of the list is computed, not checked (the remaining gap)" (L2215-2216).
- Cf14. "(D) FLANK BOUND ... OPEN, the sole gap" (L2220-2221).
- Cf15. Tolerance: "the open link is the mechanical statement 'no consecutive step ever exceeds 2.5q'; the observed maximum is 2.432q at gear 37" (L2272-2273).
- Cf16. "The two missing lemmas are TOP-GAP ANTI-CLUSTERING (`F2 - F = O(q)`) and FUEL-MERGE CONTROL (`excess = O(q)`)" (L2286-2288).
- Cf17. The single realised k=4 word at machine 29 against the two permitted (L1745-1746) - no account given.

#### g. CONSTRUCTION ARGUMENTS (stretch C)

- Cg1. Word-pinning: "each opening must avoid both teeth of each small gear, forbidding 2 offsets per gear, and the ~10 openings around a top gap leave almost nothing" (L1620-1621). Stopped at: "The remaining open piece is UNIFORMITY OF THE NEAR-TOP WORD GRAMMAR." (L1632).
- Cg2. Mirror closure: "column 0 is a universal opening (the all-gears shield), so no gap straddles 0 and maximal gaps come in PROPER MIRROR PAIRS" (L1647-1648). Stopped at: "the machine-29 mirror does not commute with gear 31's teeth" (L1655).
- Cg3. Chain skeleton: "Every new maximum `M_y -> M_y'` is a merge of old gaps by an alternating chain of the new gear" (L1658-1659). Stopped at: "literal chains only - padded links (spacing 0 mod q') are outside it" (L1666).
- Cg4. Interior grammar: "side-alternating with spacing word alternating ..., so the spacing pattern is determined by its initial type" (L1719-1721). Stopped at: "The interior grammar is finite iff `k_max` is bounded." (L1722-1723).
- Cg5. Boundary grammar: "pruning valid by monotonicity - extensions of inadmissible words stay inadmissible" (L1731-1732). Stopped at: "an a-priori list of OCCURRING shapes no" (L1739).
- Cg6. Absolute landmarks: "Saturated runs are ABSOLUTE objects (primality-only), so every window sees the same integers and a window census is a truncation of the absolute list" (L1755-1756). Ran to completion.
- Cg7. Persistence: "Because tower bands tile - interior(y) is columns `(y/6, y^2/6)` and interior(y^2) starts where it ends - `persistence(L)` ... is EQUIVALENT to ... 'the next run arrives before the square of the last'" (L1799-1802). Stopped at: "`persistence(2)` is disjunctive Polignac, OPEN" (L1803).
- Cg8. Tier: "Deleting k openings merges k+1 gaps, so a record `F(M+q')` is realizable only from chains with `F_{k+1} >= F(M+q')`" (L1830-1831). Stopped at: "a threshold, not a density" (L1839).
- Cg9. Merge availability: "N2 is ubiquitous (2-5% of openings at every step), so k=2 merges are always available and excess MAGNITUDE is set by flank quality; chain length enters as a THRESHOLD ..., never as a density" (L1844-1846). Stopped at: "seven steps" (L1850).
- Cg10. Flank identity: "An occurrence of a length-`ell` word is `ell+2` CONSECUTIVE GAPS" (L1853). Stopped at: "needs an UPPER bound on F_j; scans give lower bounds only" (L1865).
- Cg11. Qualifying spectrum: "Every qualifying word's merged stretch is such a sum, so `span + FS <= Q_{ell+2}`" (L1878-1879). Stopped at: "needs an upper bound on Q_j, so prefixes can only falsify" (L1884).
- Cg12. Interior-gap floor: "A qualifying interior gap is `0 or +-2c mod q'` and positive, hence `>= 2u' = a`"; "the unrestricted maximum is attained by a shape the interior-gap floor forbids outright" (L1936, L1946-1947). Stopped at: "machines 19, 23, 29" (L1950).
- Cg13. Shallow flatness: "A winner with `k <= 3` spans at most 4 consecutive gaps" (L2080). Stopped at: "neither half proven" (L2087).
- Cg14. Multi-lag exposure: "'gap = v' is (both endpoints exposed) AND (no opening strictly between); dropping the second only increases the probability, and exposure is a CONJUNCTION so it factorises by CRT" (L2133-2134). Stopped at: "the missing factor is exactly the dropped 'no opening strictly between' condition - THE RENEWAL FACTOR, named as the entire remaining gap and not built" (L2142-2143).
- Cg15. COV(M): "A gap of exactly v at machine M means `v-1` CONSECUTIVE COLUMNS ALL STRUCK with both endpoints spared. That is not a residue-marginal question about v, it is a COVERING-FEASIBILITY question about the gear set" (L2197-2199). Stopped at: "NAMED CONSTRUCT ... NOT BUILT in the archive" (L2208).
- Cg16. Holes heal: "NO hole is ever CREATED below the previous machine's F, so the spectrum fills in monotonically from below as gears are added" (L2171-2173). Rests on four measured transitions (L2175).
- Cg17. (D) localised: "By the word-indexed identity (D) is equivalent to `incr_k <= q'`" (L2231). Stopped at: "it IS the hypothesis localised to `<= 6` pinned words per step" (L2232-2233).
- Cg18. Tolerance theorem: "If the increment law `F(M+q) - F(M) <= alpha*q` holds at every consecutive-gear step with q > 47 ... then `F(2,y) <= 354 + alpha*(S(y) - 328) < (y^2 - y)/2`" (L2263-2265). Stopped at: "the open link is the mechanical statement 'no consecutive step ever exceeds 2.5q'" (L2272).

### Stretch D: lines 2291-2831 (PART 12 every even gap and the kernel forms; PART 13 frames, the covering view, the counting routes - up to the end of the "helper condition" entry, where this lane's range stops)

#### a. OBJECTS (stretch D)

- Da1. Slot-cap at gap 2d: "an odd prime blocking BOTH members of a gap-2d column forces `q | d`"; teeth per gear "`r_q = 1 if q | e else 2`" (L2295, L2299).
- Da2. "`|E_d| = prod over q in {3,5,7} of (q - r_q)`" (L2305).
- Da3. Walk step: "`u'_d(q') = least positive representative of +-e*6^{-1} mod q'`; the twin case is `round(q'/6)`" (L2337-2338).
- Da4. Single-cycle state space: "`(position mod 105, parity)` is a SINGLE CYCLE OF LENGTH 210" (L2355).
- Da5. W1, W2, W4, W5 (transfer checks of the word identity to every even gap) (L2368-2392).
- Da6. Cov(L) and left-taut: "`Cov(L)` (some offset assignment strikes every column of `[0,L)`) holds IFF there is such an assignment additionally leaving column `-1` unstruck by every gear" (L2429-2431).
- Da7. CRT-tuple scan: "quantify over the CRT TUPLE `forall a < 5, b < 7, c < 11, d < 13` with the opening test `expT a b c d`" (L2458-2459).
- Da8. "`slotOf m = (m+1)/6` - ONE formula recovers the column from EITHER member" (L2470).
- Da9. "`R q S = #{c prime : q <= c, q*c in S}`" (L2481).
- Da10. Same-side, split and two-sided classes (L2502-2508).
- Da11. Three-gear master identity: "`distinct + 12 pair side classes = 6 single side classes + 8 triple side classes`" (L2518).
- Da12. "`SurvivorGap d y m` (the gap-2d opening predicate)" (L2532).
- Da13. Delta-profile: "`delta_q(e) = min(e mod q, q - e mod q)` is the separation between gear q's two struck residues 0 and -e" (L2544-2545).
- Da14. h_2 values and the twin percentile (L2572-2579).
- Da15. CRT collapse: "the uncovered set is a TRANSLATE of the single pattern `{ n : n and n+1 both coprime to P }`" (L2602-2603).
- Da16. Frames: "THE ADJACENT FRAME IS THE COLUMN MACHINE, SCALED BY 3" (L2621-2622); separation family "gear q blocks two residues at arbitrary separation `s_q`" (L2633).
- Da17. Exposure criterion: "`W_q(S) = { s-1, s : s in S } mod q`. Gear q is FORCED to strike one of S exactly when `W_q(S) = Z_q`" (L2643-2644).
- Da18. Minimal forbidden gap words / antidictionary (L2683-2686, L2679).
- Da19. "`w(S) = |{s-1, s : s in S}|` counted over the INTEGERS" (L2703).
- Da20. "`N(L) = sum_j c_j(L) * prod_{L < q <= y} (q - j)`" (L2717); "`N(L) = sum over gaps g of max(0, g - L)`" (L2758).
- Da21. Hazard: "`G(L) = N(L) - N(L+1)` and `h(L) = G(L)/N(L) = 1 - N(L+1)/N(L)`" (L2760).
- Da22. Tight L / block starts (L2745-2747).
- Da23. Pair weight: "`psi(delta) = 3C * prod_{q | delta} (q-2)/(q-4) * prod_{q | delta^2-1} (q-3)/(q-4)` with `C = 0.396880415`" (L2794-2795).
- Da24. Repulsion: "`v(delta) = P(0 and delta both open)`" (L2809).
- Da25. Helpers: "THE HELPERS AT DISTANCE delta ARE EXACTLY THE PRIME DIVISORS OF `3delta - 1` AND `3delta + 1`" (L2823-2824).

#### b. EXACT LAWS (stretch D)

PART 12
- Db1. `slot_cap_gap`, `slot_cap_twin`. "kernel-checked (proofs/Polignac.lean); verified computationally first (d < 20, q < 100)" (L2300).
- Db2. Openings per period = Hardy-Littlewood factor: "15/20/18/30/36/24/40/48 across the eight `gcd(e,105)` classes" (L2306). "exact (measured over every prime `q' <= 1200` coprime to 105, all 8 classes); independently reproduced in the kernel for all eight classes" (L2309-2310).
- Db3. Universal literal cap: "`gcd 1/5/7/3/21/35/15/105 -> cap 6/6/6/6/6/6/10/12`"; "12 IS THE ABSOLUTE CEILING OVER ALL POLIGNAC GAPS" (L2315-2319). "kernel-checked - all eight `cap_gcd_*` AND `capOf_le_twelve` DEPEND ON NO AXIOMS AT ALL; each cap also checked numerically to be SHARP" (L2321-2322).
- Db4. mod-105 = mod-210 (L2328-2330). "exact, exhaustive over every prime `q' <= 1200` coprime to 105" (L2332).
- Db5. Walk step; "`2u' = (q' -+ 1)/3`" (L2337-2339). "exact / kernel-checked" (`LiteralCap.s_eq`) (L2339, L2341).
- Db6. Literal chain = two-phase walk of period 70 mod 35 (L2346-2348). "exact" (L2350).
- Db7. Single-cycle reduction; lemma `exists_mul_mod_eq` (L2355-2358). "reduction verified numerically EXACT ...; the enabling lemma is kernel-checked" (L2361-2362).
- Db8. W1 "Y in 13/13"; W2 "Y in 13/13"; "`tier_1 = F2(M)` EXACTLY in every row" (L2368-2371). "measured exact, 13 configurations" (L2375).
- Db9. W4 realized letters are sums of consecutive frame letters (L2380-2382). "measured, after correcting a wrap-around extraction artefact" (L2384).
- Db10. W5 degenerate gear: one tooth, "`F(M+q') = F2(M)` exactly in both cases" (L2389-2391). "measured, both degenerate cases exact" (L2394).
- Db11. Literal span law "`literal span <= ceil((cap_d - 1)/2) x q'`" (L2401). "exact/verified" (L2405).
- Db12. MOD-3 DICHOTOMY "`3 | F_d(y) for every gear set <=> 3 does not divide e <=> d != 0 mod 6`" (L2410). "kernel-checked (`three_survivors_congr`, `three_dvd_gap`, `three_survivors_adjacent`, `no_mod_law_above_three`, `endpoint_run_mod_three`, `F_zero_mod_three`, `M_two_mod_three`, `not_max_of_mod_three` ...); verified exhaustively over full periods, machines y = 11..23, 15 gap classes ...; all thirteen known F(2,y) values comply" (L2420-2424).
- Db13. Left-taut equivalence (with proof, L2431-2432). "verified exhaustively over ALL offset tuples, y = 11/13/17, at EVERY L from 1 to F+2, zero mismatches" (L2436-2437).
- Db14. Machine certificates: Machine 13 `gap_le`, `pair_sum_le`, `gap11_realized`, `pair16_realized`, `alpha1_certificate`, `lemma1_at_13`, `tierA_forbidden`, `no_11_11_chain`; Machine 17 `gap_le`, `pair_sum_le`, `alpha1_certificate`, `lemma1_at_17` (L2443-2449). "kernel-checked; `Machine13.w11` and `w16` DEPEND ON NO AXIOMS AT ALL, and Machine 17's `w18All`/`w25All` (an 85085-tuple period scan) need ONLY `[propext]`" (L2451-2452).
- Db15. CRT-tuple scan. "technique, kernel-validated" (L2463).
- Db16. Placement: `prime_mod_six`, `sign_law`, `slot_injOn_partners`, `Layer.slot_cap` (L2469-2472). "kernel-checked (proofs/Placement.lean ...)" (L2475).
- Db17. `semiprime_of_fiber` (L2480-2481). "kernel-checked; regime is every member `< q^3`" (L2483).
- Db18. `six_mul_class`, `left_dvd_iff` / `right_dvd_iff`, `card_class_Ico` (L2490-2493). "kernel-checked; verified computationally first over 105 prime pairs" (L2497).
- Db19. `same_left_census` / `same_right_census`, `split_class`, `twoSided_class` (L2502-2508). "kernel-checked; verified first over 105 pairs, 210 ordered pairs, and 60 two-sided triple cases, zero fails" (L2511-2512).
- Db20. `three_gear_master` with `card_marks_eq`, `card_pair_inter_eq`, `card_triple_inter_eq`, `three_sets_ie` (L2517-2523). "kernel-checked; verified first over 5 gear triples x 5 window lengths to t = 5005, zero fails" (L2526-2527).
- Db21. Per-gap reduction: `survivorGap_one_iff`, `survivorGap_iff_pair`, `gapPairs_infinite_iff_survivor_in_window (d)` (L2532-2534). "kernel-checked, standard axioms" (L2538).
- Db22. Delta-profile: "THE TWIN DIFFERENCE HAS `delta_q = 1` FOR EVERY GEAR"; "At gears <= 13 the rule is exactly 'e is extremal iff `(delta_3..delta_13) = (1,1,1,3,6)`', satisfied by 16 of 7507 differences, all 16 attaining F = 75" (L2546-2551). "exact, exhaustive; precision 100% in all three cases, recall 100% up to gears <= 13" (L2553).
- Db23. Extension vs compromise: "maxF x2.27, 33 -> 75" at gear 13, "x1.28, 75 -> 96" at gear 17 (L2562-2563). "exact for the computed machines; PERSISTENCE measured" (L2565).
- Db24. h_2 values: "`y=5: 18; 7: 30; 11: 66; 13: 150; 17: 192` against the Ziller-Morack Conjecture 6 bound `p_n^2 - p_n = 20, 42, 110, 156, 272` - HOLDS at all five"; twins "THE 13.3rd PERCENTILE" at gears <= 13 (L2573-2578). "exact, exhaustive" (L2582).
- Db25. "`F_max/lambda` ... over the 31 `gcd(e,P)` classes at gears <= 13 it ranges `2.88 (gcd = 5005) .. 7.52 (gcd = 3)`" (L2588-2590). "exact over all 31 classes at gears <= 13" (L2593).

PART 13 (to L2831)
- Db26. CRT collapse: "`F(2,y) = 1 + the maximum gap of { n : n, n+1 both coprime to P(y) }`" (L2605). "proved (a short CRT argument); VERIFIED - the all-offsets-1 configuration attains `F(2,y)` exactly at y = 7, 11, 13, 17, 19, 23, 29, ratio 1.000 in all seven cases" (L2609-2610).
- Db27. "`F(2,y) = 3 F_k(y)` and `F2_adjacent = 3 F2_k`" (L2622-2623). "exact, verified for seven gear sets (F) and six (F2): 15, 21, 33, 54, 75, 102, 129 in the adjacent frame against 5, 7, 11, 18, 25, 34, 43 in columns" (L2625-2626).
- Db28. Exposure criterion "`#{m : every position of m + S is open} = prod_q (q - |W_q(S)|)`" (L2646). "exact" (L2649).
- Db29. MINIMAL SIZE LAW: "ANY `(q-1)/2` POSITIONS CAN BE SIMULTANEOUSLY OPEN TO GEAR q, WHATEVER THEIR SPACING" (L2657-2658). "proved with an attaining construction; exhaustive to q = 19, construction checked for all 45 odd primes below 200, zero failures" (L2662-2663).
- Db30. Minimal span "`span = 6, 12, 18, 24, 30, 36, 42, 54, 60`" at q = 5..31; "gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23` (25060, 25270, 25270, ...)" (L2668-2672). "exact minima by bitmask dynamic programme; the gear census exhaustive inside a box of word length 16, letters to 6" (L2675-2676).
- Db31. Minimal forbidden gap words: gear 5 ten, gear 7 seventeen, gear 11 "170, of lengths 5 to 9" (L2683-2685). "exact enumeration" (L2688).
- Db32. Admissibility is factor-closed (L2693-2696). "exact" (L2698).
- Db33. FACTORISATION LAW: "`|W_q(S)| = w(S)` for every gear `q > span(S) + 1`" (L2703-2704). "exact - verified with zero exceptions for L = 9, 12, 15, 18 against gear sets to 31 once the threshold was corrected" (L2710-2711).
- Db34. c_j(L) decomposition with table (L2717-2721). "exact - verified by reassembling `N(L)` at y = 13, 19, 23, 31" (L2723).
- Db35. Per-J recipe: "Visited subsets at `L = 1, 3, 6, 9, 15, 21, 24, 30, 39` are `2, 4, 10, 19, 61, 181, 289, 721, 2548` against `2^39 = 5.5e11`. EVERY VISITED SUBSET CONTRIBUTES." (L2732-2733). "built and measured" (L2736).
- Db36. Tight L: "the tight starts are `1, 6, 3, 21, 15, 9, 24` with 30, 39, 45, 54 behind - THE SAME SMALL ABSOLUTE VALUES FOR EVERY GEAR SET ..., stable from y = 13 through y = 401, and FROZEN in order from y = 199 on" (L2746-2748). "measured (y = 13 .. 401 ...)" (L2751).
- Db37. Gap identity / hazard: "The target `N(L) <= P(1-d)^L` is exactly `h(L) >= d` for every L" (L2760-2761). "exact - verified with zero mismatches for gear sets `{3,5,7}` through `{3,5,7,11,13,17}`" (L2766).
- Db38. Proved hazard cases L = 1, 3, 6, 9; "`{3,5,7}` IS THE EXTREMAL GEAR SET - tight at L = 1, 6 and 9" (L2774-2780). "proved for every y at L = 1, 2, 3 in the column frame" (L2783).
- Db39. psi: "ONLY `delta = 0 mod 3` CONTRIBUTES"; "THE MEAN OF psi IS EXACTLY 3" (L2792-2798). "exact algebra; the closed form checked against direct pattern counts for 150 deltas at y = 19 ... The closing inequality `sum psi <= L - 1` verified over every block start to `L = 5e6` (1.67 million cases), minimum `1.6343` at L = 6 throughout" (L2799-2802).
- Db40. Repulsion: "`v(1) = v(2) = 0` OUTRIGHT"; requirement "`mean psi <= 3 - 3/L`, measured `3 - 104/L` at `L = 5e6`" (L2811-2813). "exact identity; measured margins" (L2815).
- Db41. Helper condition (L2820-2825). "exact - verified with zero mismatches over gears 5 to 299 and delta 1 to 39" (L2827).

#### c. UNEXPLAINED REGULARITIES (stretch D)

- Dc1. Delta-profile rule: "'e is extremal iff `(delta_3..delta_13) = (1,1,1,3,6)`', satisfied by 16 of 7507 differences, all 16 attaining F = 75" (L2550-2551) - 0 exceptions at gears <= 13; no mechanism given.
- Dc2. h_2 margin: "the MARGIN IS NON-MONOTONE WITH A ONE-OFF DIP AT 13 (3.8% against 10.0, 28.6, 40.0, 29.4)" (L2574-2575).
- Dc3. "Maximising differences at y = 13: e = 344, 734, 839, 916, 2164 - all coprime to P, none small, none structured." (L2575-2576).
- Dc4. Champion persistence: "the champions of gears <= 13 land at the 99.3-99.8th percentile at gears <= 17 but none stays maximal, while the champion e = 344 of gears <= 11 becomes THE maximiser at gears <= 13" (L2565-2567).
- Dc5. "`F_max/lambda` ... ranges `2.88 (gcd = 5005) .. 7.52 (gcd = 3)` - a factor 2.6 spread" (L2589-2590) - no mechanism given.
- Dc6. Tight L list: "THE SAME SMALL ABSOLUTE VALUES FOR EVERY GEAR SET ... FROZEN in order from y = 199 on" (L2747-2748) - measured, no mechanism.
- Dc7. Hazard dips: "`h` dips at k = 3, 6, 8, 9 in every set tested" (L2770).
- Dc8. psi: closing-inequality "minimum `1.6343` at L = 6 throughout, no block start below 1" over 1.67 million cases (L2801-2802); mean psi "measured `3 - 104/L` at `L = 5e6`" (L2813).
- Dc9. "EVERY VISITED SUBSET CONTRIBUTES" (L2733).

#### d. OWNER'S WORDS (stretch D)

- none attributed in the text. (Sources named in WHERE lines include `docs/ideas-from-the-session.md` section 3a for the tight-L entry, L2753; the entry does not quote the human.)

#### e. CLOSINGS (stretch D)

- De1. Modelling gear 3 like gears 5 and 7: "gear 3 FILTERS the candidate list rather than breaking runs (modelling it like gears 5 and 7 gives wrong caps 2/4 instead of 6/10/12)" (L2324-2325). Class (i).
- De2. Single-cycle reduction: "not used for the cap in the end (restricting starts to the exposed set was cheaper); kept as a reusable piece" (L2364-2365). Dropped with a stated reason.
- De3. A mod law above gear 3: "For `q >= 5` at least `q - 2 >= 3` classes survive, so NO GEAR ABOVE 3 CAN PIN OPENINGS TO ONE RESIDUE" (L2414-2415); "gear 3 only; no analogue at any higher gear" (L2426). Class (ii): kernel `no_mod_law_above_three` (L2421).
- De4. Mirror-canonical halving with left-taut: "it is UNSOUND combined with the mirror-canonical `o5` halving (reflection maps left-taut to RIGHT-taut coverings); the canonicalisation was removed" (L2439-2440). Class (ii)-type: stated reason.
- De5. Kernel certificates past machine 17: "kernel-evaluation cost, not mathematics, is the barrier past this size" (L2454).
- De6. Master identity for n > 3: "three gears; `n > 3` was assessed and deliberately deferred" (L2529). Class (v): no reason given in the entry.
- De7. Per-gap reduction: "an equivalence, not progress" (L2541). Class (iii).
- De8. "Maximally spread at the top" as the rule for maximisers: "describes some maximisers, not all - the co-winning shape (1,1,2,3,4,3) has top entry 3 against a maximum of 8" (L2555-2556). Class (i).
- De9. Predicting the record from density: "If the Jacobsthal heuristic captured the d-dependence, `F_max/lambda` would be near-constant across classes. IT IS NOT ... TWO DIFFERENCE CLASSES WITH THE SAME MEAN GAP CAN DIFFER BY MORE THAN 2x IN THEIR RECORD." (L2588-2591); "rules out predicting the record from opening density alone" (L2592). Class (i).
- De10. Choosing offsets cleverly: "'the exhaustive offset searches explore TRANSLATIONS, not designs'; ''extremal configurations are efficient' is automatic - they are all the same configuration'; 'the obstruction is not combinatorial fitting'. Any argument appealing to choosing offsets cleverly is appealing to a translation." (L2613-2616). Class (ii): proved CRT collapse.
- De11. `min_L h(L) = h(1)`: "`h(1) = d/(1-d)` is a grid artefact and `min_L h(L) = h(1)` is STRONGER than the conjecture needs" (L2629-2630).
- De12. The gear-3 lemma: "was refuted with an explicit separation vector `(1,3,3,3,3,3)`" (L2635-2636). Class (i).
- De13. A finite antidictionary: "THE ANTIDICTIONARY IS NOT FINITE - at both box widths the longest minimal forbidden word equals the box length and the per-length count is still rising" (L2679-2680). Class (i).
- De14. Factorisation threshold "span": "THE THRESHOLD IS `span+1`, NOT `span`" ... "for `S = {0,12}` and `q = 13`, `W_13 = {0,11,12}` has size 3 while `2|S| = 4`" (L2704, L2713-2714). Class (i).
- De15. c_j outside its validity range: "At y=13, L=21 the formula returns 406008 against a true `N(21) = 312`." (L2726-2727). Class (i).
- De16. The earlier "does not scale" judgement on the per-J recipe: "an explicit REVERSAL of the earlier 'does not scale' judgement, recorded as a method-audit lesson ('a scaling judgement made without building the thing cost a working route for most of the programme')" (L2736-2738). An earlier closing with no instance, reopened by building.
- De17. Per-L conditions as a finite list: "one condition per L, and the tight L do not terminate - the NUMBER of conditions still grows like `F_k ~ 0.055 y^2`" (L2741-2742).
- De18. IHR: "the hazard is NOT monotone - `h` dips at k = 3, 6, 8, 9 in every set tested, so the distribution is not IHR" (L2770-2771). Class (i).
- De19. Proved hazard cases as a general method: "no uniformity in L - 'they are the easy sliver'; the general block-start condition degenerates at the top (`0 >= 0`) exactly where `N(L)` vanishes" (L2786-2787).
- De20. psi expansion: "an expansion in d at fixed L - it controls `L << 1/d`, while the records live at `L*d ~ 8-18 and growing` (THE REGIME GAP). Closing it needs control of an AVERAGE, not a mechanism." (L2805-2806). Class (iv)-type as written ("an AVERAGE").
- De21. Helper condition for the general step: "it governs the L = 2 violation but NOT the general step, which involves every earlier position rather than one distance" (L2829-2830).

#### f. LOOSE ENDS (stretch D)

- Df1. Single-cycle reduction "kept as a reusable piece for any machine out of scan reach" (L2364-2365).
- Df2. Master identity: "`n > 3` was assessed and deliberately deferred" (L2529).
- Df3. h_2: "up to y = 17; y = 19 only a lower bound" (L2584).
- Df4. Forbidden configurations: "gears from 37 up need 18+ letters and are untested at this width" (L2678-2679).
- Df5. Tight list: "'the falsification test is whether the tight list keeps growing with y; the measurement says it has not through y = 29.'" (L2754-2755).
- Df6. "THE REGIME GAP" (L2806).
- Df7. "'the repulsion is measurable but not yet bounded'" (L2817).
- Df8. Extension vs compromise - "three or four machines" (L2569); density vs record - "one machine" (L2595).
- Df9. The delta-profile rule at gears <= 13 (Dc1) - no mechanism and no test beyond gears <= 17 recorded here (L2548-2556).

#### g. CONSTRUCTION ARGUMENTS (stretch D)

- Dg1. Slot cap: "every corpus law whose proof rests on slot-cap holds verbatim for gap 2d at gears coprime to d, and the gears `q | d` collapse to one residue" (L2296-2298). Stopped at: "about one gear's teeth, not about coincidence across gears" (L2302).
- Dg2. Universal cap: "The ceiling breaks only at `gcd = 15` (10) and `gcd = 105` (12), exactly where e absorbs the small gears and enlarges the exposed set." (L2317-2319). Stopped at: "gears 3, 5, 7 only" (L2324).
- Dg3. Single cycle: "two steps advance the position by t and `gcd(t,105) = 1`. So ONE walk of 260 steps from a single start sees every state" (L2356-2357). Ran to completion.
- Dg4. Transfer of the word identity: "'The lower-bound mechanism rests on `gcd(P_M, q') = 1`, which contains NO d at all: it transfers verbatim, and so does the identity's shape.'" (L2371-2373). Ran to completion at 13 configurations.
- Dg5. Degenerate gear: "when `q' | e` gear q' has ONE tooth ..., chains become plain arithmetic progressions, no `k >= 2` tier is needed" (L2389-2391). Ran to completion.
- Dg6. Mod-3 dichotomy: "At `q = 3` that is decisive because `3 - 2 = 1`: when `3` does not divide e gear 3 leaves a SINGLE class, so every opening is congruent mod 3 and every gap ... is a multiple of 3 ... For `q >= 5` at least `q - 2 >= 3` classes survive, so NO GEAR ABOVE 3 CAN PIN OPENINGS TO ONE RESIDUE." (L2411-2415). Stopped at: "gear 3 only; no analogue at any higher gear" (L2426).
- Dg7. Left-taut: "take M >= L maximal with Cov(M); its witness cannot strike `-1`, else the run `[-1, M)` of length M+1 is covered, contradicting maximality. CONSEQUENCE: ... gear q never strikes columns `= -1 mod q`." (L2431-2433). Stopped at: "UNSOUND combined with the mirror-canonical `o5` halving" (L2439).
- Dg8. Placement: "`c -> slotOf (q*c)` is injective on a gear's partner set, so one gear's line occupies exactly `R_q` distinct columns" (L2470-2472). Ran to completion in the regime "members `< q^3`" (L2477).
- Dg9. Semiprime fibre: "m composite with `minFac m = q` implies `m = q*c` with c prime and `q <= c`" (L2480-2481). Stopped at: "the boundary case is the square" (L2486).
- Dg10. Delta-profile: "THE TWIN DIFFERENCE HAS `delta_q = 1` FOR EVERY GEAR: twins are the maximally clustered member of the family, at every scale at once." (L2546-2548). Stopped at: "'maximally spread at the top' describes some maximisers, not all" (L2555).
- Dg11. Extension vs compromise: "the optimum EXTENDS with no concession below. At 17 it cannot" (L2560-2561). Stopped at: "three or four machines" (L2569).
- Dg12. Density: "Opening density is a pure function of which gears divide e, so the mean gap is exactly computable per class." (L2587-2588). Stopped at: "TWO DIFFERENCE CLASSES WITH THE SAME MEAN GAP CAN DIFFER BY MORE THAN 2x IN THEIR RECORD." (L2590-2591).
- Dg13. CRT collapse: "By CRT the offset vector `(o_q)` is exactly a single residue `c mod P`, so the uncovered set is a TRANSLATE of the single pattern" (L2602-2603). Stopped at: "'the obstruction is not combinatorial fitting'" (L2615).
- Dg14. Frames: "rescaling that class by 3 leaves each gear `q >= 5` blocking two residues separated by `3^{-1} mod q` - which IS the column-frame separation" (L2620-2621). Ran to completion.
- Dg15. Exposure criterion: "Gear q is FORCED to strike one of S exactly when `W_q(S) = Z_q`; if `|W_q(S)| < q` there is an offset leaving every position of S open at once." (L2643-2645). Ran to completion; "adjacent (halved) frame" (L2652).
- Dg16. Minimal size law: "A gear only starts constraining once the configuration is half its circumference." (L2658-2659). Stopped at: "existence of a simultaneously-openable set, not its position inside the window" (L2665).
- Dg17. Large gears: "LARGE GEARS FORCE NOTHING NEW" (L2670). Stopped at: "gears from 37 up need 18+ letters and are untested at this width. THE ANTIDICTIONARY IS NOT FINITE" (L2678-2679).
- Dg18. Factor-closure: "a configuration that fails to force has no sub-configuration that forces" (L2693-2694). LIMITS "none" (L2700).
- Dg19. Factorisation: "ALL PLACEMENT DEPENDENCE LIVES IN THE GEARS AT OR BELOW `span(S) + 1`." (L2707-2708). Ran to completion after the threshold correction.
- Dg20. c_j(L): "THE `c_j(L)` DO NOT DEPEND ON y" (L2718-2719). Stopped at: "it describes the machine only when the gear set contains all of them; the hazard at L needs `y >= L + 1`" (L2725-2726).
- Dg21. Head gears: "the product is zero the moment ONE gear has `W_q(T) = Z_q`" (L2730-2731). Stopped at: "the tight L do not terminate - the NUMBER of conditions still grows like `F_k ~ 0.055 y^2`" (L2741-2742).
- Dg22. Hazard form: "A gap of length g contributes to `N(L) - N(L+1)` exactly once when `g > L`" (L2759-2760). Stopped at: "the hazard is NOT monotone" (L2770).
- Dg23. Pair weight: "Gear 3 divides one of the three, and if it divides `delta +- 1` the factor is `1 - 3/3 = 0`. SO ONLY `delta = 0 mod 3` CONTRIBUTES" (L2791-2793). Stopped at: "THE REGIME GAP. Closing it needs control of an AVERAGE, not a mechanism." (L2806).
- Dg24. Repulsion: "`v(1) = v(2) = 0` OUTRIGHT, since gear 3 blocks one of any two positions less than 3 apart" (L2811-2812). Stopped at: "'the repulsion is measurable but not yet bounded'" (L2817).
- Dg25. Helpers: "One offset serves two positions exactly when their distance equals that gear's TOOTH SEPARATION ... NEVER ALL pi(y) OF THEM." (L2820-2825). Stopped at: "it governs the L = 2 violation but NOT the general step" (L2829).

LANE 30 COMPLETE
