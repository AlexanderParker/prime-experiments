# docs/novel/uniform-order-bound.md

## Objects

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

## Laws, each with its status

- b1. THEOREM (uniform alternation order): "For every machine M with y >= 7, A_relax(M) <= 5, and A_relax(M) <= 4 unless q' = 37, 53, 83, 127, 157 or 173 (mod 210). For the one smaller machine, M = {5} (q' = 7), A_relax = 1 directly." (L27-32). Status: "SCRIPT-VERIFIED (finite and exact) for the computational parts; the theorem itself is a two-line argument on top of Mechanic's phase-saturation theorem" (L90-91); gate `research/uniform_order.py` "all assertions passed" (L3).
- b2. "the whole statement is a function of q' mod 210 with no machine in it" (L33-34); closed form over "all 48 invertible classes: PS-order 2 : 24 classes; PS-order 3 : 16 classes; PS-order 4 : 2 classes (23, 187); PS-order 5 : 6 classes (37, 53, 83, 127, 157, 173)" (L103-106). Gate enumeration.
- b3. "The six exceptional classes are EXACTLY R20's litcap-6 classes - the classes at which the literal chain cap is 6 rather than 2, 3 or 4." (L36-37), with the reason "by CRT a translate of a point set fits inside the exposed sets of gears 5 and 7 separately iff it fits inside E mod 35" (L39-40).
- b5. "the gate sweeps every prime q' < 20000 directly (no classes) with all gears of M up to 100 and reproduces the same distribution and the same exceptional residues" (L110-112).
- b8. "A_relax(M) <= PS-order(q') is asserted pointwise at all nine machines." (L130).
- b9. CORRCAP, "Measured exactly (part 7 of the gate)" (L53-60): 19->23 F=25 F/q'=1.1 CORRCAP 4; 23->29 34 1.2 2; 29->31 43 1.4 3; 31->37 58 1.6 5; 37->41 88 2.1 25; 41->43 91 2.1 25; 43->47 103 2.2 11; 47->53 118 2.2 5; 53->59 145 2.5 INFINITE; "and INFINITE at every larger ratio tested (F/q' = 3.3, 4.5, 7.0, 13.7)" (L62).
- b10. "max(2, A_relax) <= N <= A_res. Measured exactly this round: N = 2, 2, 2, 3, 2, 3, 4, 3 at m11..m37." (L157-158).
- b12. "At the only litcap-6 machine in the corpus, m31, A_relax = 4 in fact - the 4-letter alternation (12,25,12,25) is absent from the exact census" (L163-165).
- b13. "gears 5 and 7 can cover at most ~1.37 q' of the 2q' - 5 interior points of a 4-letter alternation" (L166-167). Stated.

## Regularities whose mechanism is open

- c1. CORRCAP is "INFINITE at every larger ratio tested (F/q' = 3.3, 4.5, 7.0, 13.7)" (L62) - 0 exceptions at four tested ratios; the stated reason is only "since F(M)/q' grows without bound along the chain" (L65-66).
- c2. The CORRCAP values themselves, 4, 2, 3, 5, 25, 25, 11, 5, INFINITE (L55-60): reported as measured; mechanism: open for the individual values.
- c4. "q' = 37 mod 210 is the class of the machine's only known padded step (31 -> 37) AND the class where the order is hardest - the same six residues that R20 found capping literal chains at 6." (L144-146) - the litcap identification is explained (L37-42); the coincidence with the padded step is stated without mechanism.

## Construction arguments

- g1. Phase saturation: "Gear g blocks slots k = +-c_g (mod g) ... so a word with prefix-sum offsets X occurs at slot k0 only if k0 + X lies inside E_g ... If no translate of X fits inside E_g for some gear g of M, the word occurs nowhere." (L93-96). Ran to completion for the alternation: "the maximum over all classes is 5, which is the theorem" (L108).
- g2. Closed form: "X for the m-letter alternation is {0, a, q', q'+a, 2q', ...}, so X mod g is determined by (a mod g, q' mod g); and 3a = q' -+ 1 with the sign fixed by q' mod 6 ... With g in {5, 7} everything is therefore a function of q' mod 210." (L100-103). Ran to completion.
- g3. litcap = phase saturation: "by CRT a translate of a point set fits inside the exposed sets of gears 5 and 7 separately iff it fits inside E mod 35. Phase saturation at {5,7} and the literal cap are the same arithmetic seen from two sides" (L39-41). Ran to completion.
- g4. Order of A_m from gears 5 and 7.
- g5. Cover half for a uniform 4.

## The owner's words

- none. (The quoted phrases at L13-14 are attributed to rounds R67 and R25/R26, not to the human.)

## Open leads

- f1. "Whether N is bounded at all is OPEN and is now the correctly-posed form of R67(i)." (L161-162).
- f2. "the search for a uniform order should be aimed at the COVER half of the realisability CSP, not the exposure half" (L141-142).
- f3. "Is A_relax <= 4 uniformly after all?" (L163) - left as "a uniform 4 will not come from this method" (L168).
- f4. "the order is the depth parameter of the merge law F(M+q') <= max_{j <= order} Q*_j(M), so any uniform bound on it removes a measured input from the project's route to the twin-prime reduction" (L169-171).
- f5. Terms for the checker: ..." (L175-178).
- f6. "If the tropical-abstraction route is written up, this is the statement that says how much memory the abstraction needs" (L150-152).
