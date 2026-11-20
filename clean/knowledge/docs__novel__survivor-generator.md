# docs/novel/survivor-generator.md

## Objects

- a1. The Kleene generator (R46): "F(M + q') = L (x) K* (x) R, where the states are (killed opening, tooth), K carries the legal spacings between consecutive killed openings, and L, R are the two flanking old gaps" (L91-95).
- a2. Letters "a = 2u', b = q' - 2u'" with c = 6^{-1} mod q', u' = round(q'/6); cls(v) = "the class of a spacing v mod q' (0, a, b, or none)" (L101-104).
- a3. The SKIP transition "SIGMA[(i,s),(i+2,s')] = d_i + d_{i+1} whenever cls(d_i) is ILLEGAL out of tooth s (so the opening i+1 SURVIVES gear q'), and cls(d_i + d_{i+1}) is LEGAL out of tooth s with landing tooth s'" (L104-109).
- a4. The survivor-extended generator: L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R (L113-115).
- a5. History abstraction A_m of R49, "whose entire machine input is the dictionary of REALISED gap m-tuples of M" (L145-146); A_4: "states are realised gap 3-tuples of M, ordinary edges are realised 4-tuples, and SKIP transitions are COMPOSED from two realised 4-tuples" (L192-194); A_5 (L199).
- a6. The two-gap statement as "layer 0": F_2(M + q') <= F(M + q') + q'' (L142-144).
- a7. Kernel objects at 11 -> 13: `gen` ("a bounded walk over 135 bases x 13 free phases"), `gw11`, `walk`, the SENTINEL 999, `no_truncation` (L12-23, L59-61).
- a8. `proofs/DepAudit.lean`: "computes the transitive constant closure of generator_sound ... with eleven POSITIVE CONTROLS that must be reached" (L65-70).

## Laws, each with its status

- b1. THEOREM (SURVIVOR IDENTITY): F_2(M + q') = L (x) K* (x) SIGMA (x) K* (x) R, "and more generally F_j(M + q') = L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R" (L113-115). Status "PROVED (the survivor identity, all j) + SCRIPT-VERIFIED exactly at j = 2 ONLY, full period, at all six scannable consecutive steps 11->13 .. 29->31" (L3-4).
- b2. Kernel, round 25: `theorem gen_zero : gen 0 = 11`, `theorem gen_one : gen 1 = 16`, `theorem no_truncation`; "axiom footprint [propext] alone" (L12-22).
- b3. Kernel, round 26: `theorem generator_sound` - SpectrumBound Machine13.g13 1 11, 2 16, 3 23, 4 26, "i.e. F_1..F_4(13) <= 11, 16, 23, 26 - the exact values - PROVED" (L36-45); ingredients `Gen11.gAt_succ`, `Machine11.opSeq_shift`, `Gen11.walk_sound` (L47-57); "gen 2 = 23 and gen 3 = 26" (L62).
- b4. DepAudit: closure "3,858 constants"; "none of machine 13's fifteen period-scan constants ... is among them" (L65-69).
- b5. "F_2(29) = 55 INDEPENDENTLY CONFIRMED A THIRD TIME"; "Q_J(29; 10) = 55, 65, 68, 71, 71, 71 for J = 2..7" (L75-80).
- b6. "Machine 29's period carries prod (q - 2) = 3*5*9*11*15*17*21*27 = 214,708,725 gaps, not 214,709,355" (L82-84).
- b7. Step table (L178-184), F(M), F_2(M) | F(M+q'), F_2(M+q') | A_4 bound: 11->13: 7, 11 | 11, 16 | 16 EXACT; 13->17: 11, 16 | 18, 25 | 25 EXACT; 17->19: 18, 25 | 25, 31 | 31 EXACT; 19->23: 25, 31 | 34, 39 | 42; 23->29: 34, 39 | 43, 55 | 57; 29->31: 43, 55 | 58, 68 | 93. Columns asserted against the known ladder and Mechanic's pair census (L186-189).
- b8. A_4 "is exact at the first three steps and loose by +3, +2, +25 at the last three; at every step it clears the next step's two-gap budget F(M+q') + q'' (margins +12, +12, +17, +21, +17, +2)" (L195-197).
- b9. "A_5 (realised 5-tuples) RESTORES EXACTNESS at all three steps where A_4 is loose: 39, 55, 68" ("91,708 states / 14,779 + 20,943 edges"); "the plain system (whose A_4 is exact 7/7, R49)" (L199-203).
- b10. COROLLARY: "the two-gap statement is layer 0, one gear down ... the realised-PAIR sub-dictionary of A_m IS F_2(M)" (L142-149).
- b11. "Machine 11's cyclic gap word is 135 letters over 385 slots and gear 13 kills slot residues 2 and 11" (L13-14).

## Regularities whose mechanism is open

- c1. "order m = 5 IS exact for the survivor system at every step tested (39, 55, 68), as m = 4 is for the plain one - the 'one more order per skip' pattern" (L229-231). mechanism: open.
- c2. A_4 loose "by +3, +2, +25" (L195): sizes not explained.
- c3. A_4 clears the next step's two-gap budget at all six steps, margins +12, +12, +17, +21, +17, +2 (L196-197).

## Construction arguments

- g1. Proof of the survivor identity: "A window of j consecutive gaps of M + q' is exactly a window of consecutive openings of M in which every interior opening is killed by q' except j-1, which survive. All killed openings in the window sit at the SAME q'-phase, so by the two-teeth kill-spacing law ... their consecutive spacings lie in {0, a, b} mod q' with strictly alternating nonzero signs"; "Between the last killed opening of one run and the first of the next there is EXACTLY ONE old opening (any other opening there would itself be killed and would belong to a run, contradicting maximality of the runs)"; "the intermediate opening i+1 survives precisely when d_i alone is NOT a legal transition out of the current tooth, since x_k = ±c forces x_k + d_i = ±c exactly when d_i in {0, ∓2c}"; "Conversely any word accepted by the expression is realised by choosing the CRT copy of q' that kills the required openings" (L119-132). Complete (QED L136); script check
- g2. Endpoint relaxation: "enlarging a window with j-1 interior survivors only enlarges the enclosing j-gap window of M + q', so the maximum is unchanged" (L133-136).
- g3. "the 'extra integer' a certificate at step M -> M + q' needs is not an extra hypothesis, it is a projection of the dictionary that same certificate is already querying" (L147-149).
- g4. "the automaton does not grow with j, only the word does" (L158).
- g5. "gen maximises over all 135 bases and a rotation permutes them" (L50-51); "no_truncation shows the walk's fuel exits by the span cap and never by exhaustion, so these are maxima over ALL windows of span <= 30" (L20-22).
- g6. SKIP transitions "COMPOSED from two realised 4-tuples (so no 5-tuple fact is ever used)" (L193-194).

## The owner's words

none attributed to the human. The entry says it answers "the brief 'what machine-independent fact substitutes for the single integer F_2(29) = 55'" (L6-7), author of the brief not stated.

## Open leads

- f1. "Not yet checked (agent without web access). Terms for the manager: ..." (L236-243);
- f2. "the script verifies j = 2 only - the deeper layers are NOT yet script-checked" (L116-117).
- f3. "whether F_3 needs m = 6 is the next instance, untested" (L231-232).
- f4. Kernel soundness is reported at 11 -> 13 only (L30-31).
- f5. "Polignac (the same automaton with a different letter set)" (L228-229). Not followed.
- f6. "which is what closes an induction that otherwise needs one period scan per rung" (L165-166): the induction itself is not carried out in this document.
