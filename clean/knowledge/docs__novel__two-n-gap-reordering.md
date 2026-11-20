# docs/novel/two-n-gap-reordering.md

## Objects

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

## Laws, each with its status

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

## Regularities whose mechanism is open

- none stated as a zero-exception regularity without mechanism. Two number sequences are reported with mechanism: open: the natural-order counts "4, 7, 10, 17, 23" called "irregular" (L12-14), and the dual-measurement counts "5, 25, 95, 368, 1362 at n = 2..6 - it grows" (L143).

## Construction arguments

- g1. Product set / odometer: "Under CRT the opening set is the product set A_1 x ... x A_n, and lex order on phase vectors is exactly the MIXED-RADIX ODOMETER ... The lex successor increments the last non-maximal digit i and resets every digit below it." (L39-42). Ran to completion: (*) at L52-53.
- g2. Teeth never adjacent: "adjacency needs 2u = +-1, i.e. (since 6u = 1) 3 = +-1 mod q, i.e. q | 2 or q | 4, impossible for q >= 5 - and 0 is never a tooth. So every interior run has length 1" (L62-66). Ran to completion: "d_i = 2 for every gear and the count is 2n. []" (L66).
- g3. Free cyclic closure "(this is a fact about the machine, not about product sets in general)": coordinate 1 of the wrap "is 1 when q_1 - 1 is exposed and 2 when q_1 - 1 is a tooth (q_1 in {5,7})" (L68-72). Ran to completion (L72-74).

## The owner's words

- d1. L16-18: "Origin: the human's suggestion (2026-08-31) that the sliding windows, viewed in a suitably SORTED order (a "sort step" per turn), should have an obvious gap pattern. Manager probe confirmed it on contact; routed to Lateral for round 27." (Paraphrase by the document; only "sort step" is in quotation marks.)

## Open leads

- f1. "An exact, sieve-free, O(n)-memory enumeration of the opening set at ANY machine, in phase order ... the natural streaming enumerator for phase-ordered censuses" (L112-114) - stated as a positive implication; no use of it recorded in this document.
- f2. "The whole opening set is specified by 3n integers: the n radices m_i and the 2n strides D(i, d)" (L115-116) - stated; nothing in the document picks it up.
- f3. The dual measurement (lex-index displacements between natural-order neighbours, 5, 25, 95, 368, 1362;
