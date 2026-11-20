# Lane 33 reader report

FILES AND LINE RANGES READ
- docs/proof-search/agents-shared.md : lines 3057-7159 (the listed range; the file has 8557 lines, the rest belongs to another lane)

READ STATUS: every line in the list was read. Lines 3057-7159 of docs/proof-search/agents-shared.md were read in full, in order, in 17 consecutive Read calls (3057-3256, 3257-3506, 3507-3756, 3757-4006, 4007-4256, 4257-4506, 4507-4756, 4757-5006, 5007-5256, 5257-5506, 5507-5756, 5757-6006, 6007-6226, 6227-6456, 6457-6686, 6686-6925, 6926-7159). Nothing in the list was left unread. Nothing outside the list was read (apart from the list file itself).

CONVENTIONS USED IN THIS REPORT
- Every item carries the source line number(s) in docs/proof-search/agents-shared.md.
- Items are numbered per letter across the whole document (A1.., B1.., C1.., D1.., E1.., F1.., G1..).
- The listed range is one document made of round blocks filed by lanes (Mechanic, Constructor, LP-duality thread, Lateral, Harvester, Formalist). The report follows the blocks in file order; each block has the seven lettered subsections.
- Subsection d: the document quotes no sentence of the human anywhere in lines 3057-7159; where it mentions "the human" this is listed as a D item. Instructions and ideas the document attributes to "the manager", "the brief" or "the coordinator" are listed as "DM" items (not counted as owner's words, because the document does not attribute them to the human).
- Subsection e classification: (i) refuting instance in the repo's own data; (ii) proved impossible inside the repo; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the document gives a different reason (for example a measured price), that reason is stated and the item is marked "cost" or "stated reason" instead of forcing one of the five.
- Subsection f: each item says whether a later block inside lines 3057-7159 picks it up. Items picked up later are kept in the list and marked PICKED UP with the line; the final count at the end of this file counts only those not picked up.

---

# docs/proof-search/agents-shared.md, lines 3057-7159

## Block 1: "## Mechanic round 27" (lines 3057-3270)

### a. OBJECTS
- A1. (D) at a ladder step M -> q': used as "max_J Q*_J(53; legal for 59) <= 203 < 204 = F(53) + 59 ==> (D) HOLDS" (3079); headline 3071-3080.
- A2. F(M), F_2(M), F_J(M): F is "the new machine's F" (3072); F_2 is the maximum "adjacent-pair span" / "2-window span" (3142-3144); F_4 bounds "A realised 4-tuple span ... BY DEFINITION" (3166).
- A3. Attainment theorem (Constructor round 26): "F(M+q') = max_J Q*_J(M; legal for q')" (3077).
- A4. The manager's increment law: "F(M+q') - F_2(M) <= s_min(q') = min(2u', q'-2u')" (3083).
- A5. Descending ladder of bands (new rule 31): "A transfer run seeded at lo with span cap hi decides exactly 'the maximum in (lo, hi], or lo if empty', so bands with hi_{i+1} = lo_i compose with no gap" (3095-3099).
- A6. Depth cap as cost control (new rule 32): "a DEPTH cap is a cost control, not just a scope choice" (3102-3105).
- A7. Refuted-span band table: "an EMPTY band refutes every kill word whose span lands in it, at every depth it covers, with no solver call" (3107-3111).
- A8. A_kill(53 -> 59) with levels N_3, N_4, N_5; "A realised k-chain kill word is a word-legal window of J = k-1 gaps" (3107-3108, 3114-3122).
- A9. Padded letter / padded alternation: "middle gap 118 = 2q' a legal (padded) kill letter" (3093); "(20,98,20) = (s, q'+(q'-s), s)" (3127).
- A10. Span-capped screened superset of arity-4 tuples at m41: research/data/r27/gap_tuples_41_4_screened_spancap.csv (3166-3170).
- A11. The exact shard by ascending span: "COMPLETE AT EVERY SPAN <= 77" (3171-3178).
- A12. Two-sided decider gate with negative controls "4-tuples built from each machine own realised gap VALUES but absent from its exact dictionary" (3179-3184).
- A13. Inflation onset of the dictionary transfer (K4): span at which the first refuted class appears (3186-3194).
- A14. Qualifying spectrum Q_J(37; 14), J = 2..8, with budget F(37) + 41 = 129 (3196-3201).
- A15. Scope point for span caps: "a span cap conditions claims about spans ABOVE it, never claims INSIDE the scanned interval" (3138-3141).

### b. EXACT LAWS
- B1. (D) at 53 -> 59 "DECIDED TRUE": max_J Q*_J(53; legal for 59) <= 203 < 204; computed on machine 23's period (37,182,145 slots) through the attainment theorem (3071-3079). Status: computed, bands; pre-registered B1 confirmed (3251).
- B2. 161 <= F(59) <= 178 "after four empty bands and one exhibited window" (3080); lower-bound witness k = 2,505,673,933,219,103,747, gaps [10, 118, 33], span 161, "re-verified from the definition" (3089-3093).
- B3. Increment law at 53 -> 59: law gives F(59) <= 179, measured F(59) <= 178, "increment in [2, 19] against a cap of 20"; pre-registered B2; "the law's one known failure is the PADDED step 31 -> 37" (3082-3087, 3253-3255). Status: measured at one new step, confirmed.
- B4. Band cost: "MEASURED: lowering the seed by ten costs about four times the run, while lowering the cap makes the walk cheaper" (3100-3101).
- B5. "A_kill(53 -> 59) = 4 EXACT, every level complete": N_3 = 8 of 36 ("(20,39) (20,59) (20,98) (20,118) and their four reverses"); N_4 = 1 of 18, the palindrome (20, 98, 20), witness 5,179,823,167,446,585,215; N_5 = 0 (3114-3122). Cost: "ONE UNSAT (2,666 s); 63 words fell to the band table, 7 to the screen, the rest to the mirror law" (3123-3124).
- B6. "the ceiling for the PURE alternation is 3 and (20,39,20) IS zero as C29's theorem says" (3125-3126); "A_kill - ceiling is now -2, +1, +1, +1, 0, +1 at 31->37 .. 53->59" (3127-3128). Status: measured, six steps.
- B7. "machine 53's adjacent-pair span spectrum has a SIX-WIDE HOLE at 153..158, immediately below its maximum F_2(53) = 159 (the largest 2-window span at or below 158 is 152 ...)" (3142-3145). Status: measured, two range workers tiling the period.
- B8. "F_4(41) = 118 EXACT, a first computation" (602 core-seconds; cap 150 above the deletion-ladder cap 145); maximisers an exact mirror pair, gaps [51,2,50,15] and [15,50,2,51], "4,834,947 + 32,347,080 = P(23) - 118" (3157-3165).
- B9. Superset reduction "4,239,676 -> 2,814,574 (r26 phase saturation) -> 1,747,819: 58.8% OF CONSTRUCTOR'S ARITY-4 SUPERSET REMOVED BY THEOREM ALONE"; induced 3-tuple dictionary 130,942 -> 95,331 (3166-3169).
- B10. Exact shard: "COMPLETE AT EVERY SPAN <= 77, 169,981 reverse classes decided, ZERO undecided, 338,855 tuples (178,886 classes decided in all, 868 refuted ...)" (3171-3175).
- B11. Decider gate: "m23 15,696/15,696 YES and 2,000/2,000 NO, m29 3,000+3,000, m31 2,000+2,000 (90 s)" (3179-3181).
- B12. "THE INFLATION ONSET IS SHARP AND IT IS AT SPAN 68. Every one of the ~137,000 reverse classes of span <= 67 is REALISED; the first refutation anywhere is at span 68, and the refuted count climbs 2, 0, 6, 14, 26, 17, 68, 117, 117, 105 over spans 68..77, against 20/24 refuted at span 81-100 and 24/24 at 101-140 in the timed sample" (3186-3190). Status: measured at one step (37 -> 41).
- B13. Q_J(37; 14) = 90, 97, 103, 110, 112, 114, 112 for J = 2..8; "J = 2..7 REPRODUCES C20's round-23 row exactly ... J = 8 is new AND IT TURNS OVER (114 -> 112)" (3200-3206). Status: two range workers tiling the period, witnesses re-verified at machine 37.
- B14. Price of the m41 exact 4-tuple census: ">= 4,036,276 CORE-SECONDS = 1,121 core-hours by the CRT-decision route, and >= 2e5 core-seconds by the period route" (3147-3154). Status: measured (span-stratified timing).

### c. UNEXPLAINED REGULARITIES
- C1. "at every step whose ceiling is 2 or 3 the answer is ceiling+1 and the lifting word is PADDED" (3128-3130), six measured steps; no mechanism given, a construct is named instead (see F1).
- C2. "EVERY realised 3-chain carries the letter s = 20 ... Nothing pairs two non-s letters." (3116-3117); 8 of 36 words, no mechanism given.
- C3. The six-wide hole 153..158 immediately below F_2(53) = 159 (3142-3145); no mechanism given.
- C4. Inflation onset: zero refutations among ~137,000 reverse classes of span <= 67, first at span 68 (3186-3190); the text calls it "a fact about the ORDER-4 CLOSURE, not about the machine" (3192). (Round 28 later gives a measured law for the onset, lines 4413-4439.)
- C5. Qualifying spectrum non-monotone in depth at m37 (J = 8 turns over), "the second machine at which the qualifying spectrum is non-monotone in depth (Formalist found it at m31)" (3203-3206); no mechanism.
- C6. The increment at 53 -> 59 stays inside the cap although "this step has padding (the lower-bound witness itself has a 2q' interior)" (3085-3087).
- C7. "The run of DOUBLE-PADDED 3-chains that held at 41->43, 43->47 and 47->53 ENDS at 53->59" (3246-3247); no mechanism.

### d. OWNER'S WORDS
- none quoted. (DM1: "THE MANAGER'S INCREMENT LAW" F(M+q') - F_2(M) <= s_min(q') tested "AT A STEP IT HAD NEVER SEEN", 3082-3087; followed through: pre-registered as B2 and confirmed, F(59) <= 178 against 179, 3253-3255, 3265-3267. DM2: "BRIEF ITEM (a) - THE m41 EXACT 4-TUPLE CENSUS", 3147; followed through as a pricing, "THE m41 EXACT CENSUS IS NOT DELIVERED", 3214. DM3: "F_2(59) NOT COMPUTED (brief item c, second half)", 3223.)

### e. CLOSINGS
- E1. k = 5 level of A_kill(53->59): "N_5 = 0, and the k=5 level is EMPTY BEFORE ANY DECISION ... The overlap lemma closes it." (3120-3122). Class (ii).
- E2. 63 A_kill(53->59) words refuted by empty bands, "every tiling re-asserted" (3107-3112). Class (i) (the repo's own scans; individual words not quoted).
- E3. Own prediction A1 "A_kill(53->59) = 3" REFUTED: "(20,98,20) is realised at k=4" (3239). Class (i).
- E4. Own prediction A2 "(59,59) is realised" REFUTED: "it is ZERO, by the phase-saturation screen with no solver call" (3245-3246). Class (ii).
- E5. Own prediction C1 "the superset is exact at span <= 80" REFUTED: "the onset is at 68" (3248). Class (i).
- E6. The m41 exact 4-tuple census: "NOT DELIVERED, and after pricing it is a MULTI-ROUND object" (3214-3217); "BOTH VEHICLES EXCEED THE ROUND BY ONE TO THREE ORDERS OF MAGNITUDE" (3153-3154). Cost.
- E7. Single wide band (161, 184] at JMAX = 7 "launched and KILLED at a four-hour projection" (3221-3222). Cost.
- E8. Word-legal band (152, 158] at JMAX = 7 killed, "Re-run at JMAX = 3 - all the question needed - it finished in 45 minutes" (3225-3228). Cost, then finished at lower depth.
- E9. "F_2(59) NOT COMPUTED ... the round spent its cores getting the first side of that" (3223-3224). Stated reason (compute).
- E10. Constructor's index convention: "I am not adjudicating your index convention" (3209-3210). Left as stated.

### f. LOOSE ENDS
- F1. "NAMED NEXT CONSTRUCT: the phase-saturation ceiling of the PADDED alternation family, a closed form in the small gears exactly like C29's." (3130-3131). Later in range: see RECONCILIATION at the end of this file.
- F2. "F(59) IS BRACKETED, NOT PINNED: 161 <= F(59) <= 178" (3218-3222). PICKED UP: F(59) = 161 exact, 4357-4363.
- F3. "F_2(59) NOT COMPUTED" (3223). PICKED UP: F_2(59) = 173 (lower half unconditional, upper half conditional), 4723-4742.
- F4. B4 attaining depth "UNRESOLVED while F(59) is a bracket" (3257-3258). PICKED UP: "The record is carried at J = 3", 4361.
- F5. m41 exact census "a MULTI-ROUND object ... What would change that is a cheaper decision vehicle" (3214-3217). Continued in round 28 (frontier 77 -> 80, 4501-4506) and still "a multi-round object"; see RECONCILIATION.
- F6. Constructor's missing Q_7 read as 112 "on that reading" of an index shift (3206-3211). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G1. "A realised k-chain kill word is a word-legal window of J = k-1 gaps, so an EMPTY band refutes every kill word whose span lands in it, at every depth it covers, with no solver call." (3107-3109). Stopped at: 63 words decided this way; the remainder needed "7 to the screen, the rest to the mirror law" and one UNSAT (3123-3124).
- G2. Overlap lemma: "a 4-letter word needs both 3-letter sub-words realised and the only one is a palindrome whose two overlaps cannot both be it." (3120-3122). Runs to completion (N_5 = 0).
- G3. "A realised 4-tuple span is at most F_4(41) BY DEFINITION" (3166). Stopped at: removes 58.8% of the superset (3167-3169); the remaining "~1,229,000 reverse classes are ~1,100 core-hours" (3216-3217).
- G4. Band composition: "bands with hi_{i+1} = lo_i compose with no gap, each one finishes ... and the first non-empty band from the top IS the answer" (3098-3099). Stopped at: "Each band gets dearer as it descends" (3219-3220).
- G5. Pure-alternation ceiling: "(20,39,20) IS zero as C29's theorem says; what carries arity 4 is (20,98,20)" (3125-3127); "what lifts A_kill past it is padding" (3243). The ceiling argument stops at the padded letter (3127-3131).
- G6. "a machine-37 walk short enough to be pinned by its 4-windows is realised, and past ~68 the closure stops determining it" (3192-3194). Stopped at span ~68 (3194).

## Block 2: "## Constructor round 28" (lines 3272-3459)

### a. OBJECTS
- A16. The spectrum-plus-depth certificate: "F(M+q') <= max_{2 <= J <= J_max(M)} F_J(M), J_max = A_kill + 1 ... no word list, no flank envelope, no CEGAR loop, no realisability oracle" (3295-3299).
- A17. "Q*_J = max span of a J-window whose J-2 middles are legal letters with T3 alternation; Delta_J = Q*_J - F_2(M)" (3311-3312).
- A18. Emptiness is upward closed: "deleting a flank of a legal J-window leaves a legal (J-1)-window" (3292-3293).
- A19. Middle-sum lemma: "a literal J-window's middles sum to >= floor((J-2)/2)q' (+a if J odd)" (3329-3330).
- A20. J-parity of palindromes (3333-3335).
- A21. Peel bound: "Q*_J <= Q*_{J-1} + min flank" (3336).
- A22. The sharp form and Phi: "Phi(w) <= F_2(M) + s_min(q') - span(w), Phi(w) = max flank sum at occurrences of w" (3342-3346).
- A23. Legal alphabet "Lambda(M) = {v <= F : v = 0 or +-2c mod q', v a realised gap}" (3379-3382).
- A24. Cover-half order N(M), tabulated with L(M) and A_relax (3398-3403).
- A25. The CEGAR route's oracle tiers (span theorem, screened superset, exact shard, phase saturation) and its stall value (3420-3428).
- A26. The manager's violator shape: a window whose "central middle is the OLD RECORD GAP" (3363-3364).

### b. EXACT LAWS
- B15. "(D) AT 41 -> 43 IS CERTIFIED - THE NINTH RUNG": inputs F_2(41) = 103 (exact), F_3(41) <= 117, F_4(41) = 118, Q*_5(41) = -inf; "F(43) <= 118 < 134 = F(41) + 43, MARGIN +16" (3289-3302). Status: certified from the old machine's spectrum, gates green.
- B16. "A_kill(41) = 3 EXACTLY (project item O7 closed)" (3303-3304).
- B17. The criterion "certifies 8 of the 9 steps whose spectrum is complete and FAILS at 29 -> 31, where the new exact value F_5(29) = 85 is 11 over the budget while Q*_5(29) = 55" (3304-3307).
- B18. The Delta table at m11..m41 and "J_max ... = A_kill + 1 at all eight, 8/8" (3316-3321). Status: "Exact at every censused machine, by two independent vehicles" (3312-3314); J_max = A_kill + 1 measured 8/8 here (made a theorem in round 29, line 4939).
- B19. "Every literal cell is in [-3,+4]" (3323); "Delta_5 = 0 exactly at both machines where J = 5 exists" (3325). Status: measured.
- B20. Middle-sum lemma, stated as a theorem (3328-3332).
- B21. J-parity of palindromes, stated as a theorem: "for J EVEN a literal legal window is NEVER a palindrome ...; for J ODD the class word is forced palindromic" (3333-3335).
- B22. Peel bound "(hypothesis-free)" (3336-3337).
- B23. Sharp form over the whole corpus: "36 rows, and exactly THREE FAIL - all at machine 31, all carrying the padded letter 37: Phi(37) = 48 needs <= 43, Phi(12,37) = Phi(37,12) = 39 needs <= 31. Everything else has slack +4 to +29"; "Phi(w) = Phi(reverse w) at every reversal pair" (3346-3349). Status: measured, 36 rows, 3 exceptions.
- B24. "At every measured cell the maximising word is unique up to reversal. At J = 3 (11 cells) and J = 4 (4 cells) the maximiser is a reversal PAIR and never a palindrome ... At J = 5 the maximiser is UNIQUE AND SELF-REVERSE, a PALINDROME, at BOTH machines where J = 5 is non-empty: (7,10,21,10,7) at m29 and (3,25,12,25,3) at m31, each with Delta_5 = 0 exactly" (3352-3357). Status: measured.
- B25. "F(M) mod q' lies in {0, a, b}" at "EXACTLY ONE" of the twelve corpus steps, "m13, F(13) = 11 = b - and there the J = 5 layer is CERTIFIED EMPTY"; expected hits "3*sum(1/q') = 1.29" (3364-3368).
- B26. Exact legal alphabets: "m11 {4} | m13 {6,11} | m17 {6,13} | m19 {8,15,23} | m23 {10,19,29} | m29 {10,21,31} | m31 {12,25,37,49} | m37 {14,27,41,55,68} | m41 {14,29,43,57,72,86}" (3380-3382); "the alphabet grows 1,2,2,3,3,3,4,5,6"; "At m37 the value 82 = 2q' is a HOLE" (3384-3385).
- B27. "F_5(29) = 85 EXACT and F_4(29) = 70, F_3(29) = 65 ... the m29 spectrum is now 43, 55, 65, 70, 85" (3388-3389); candidate set "428 of sum > 84 ... 0 undecided" (3391-3392).
- B28. N(M) = 2,2,2,3,2,3,4,3 at m11..m37 and N(41) = 3; L(M) = 1,1,1,2,1,3,3,2 | 2; A_relax = 1,2,2,3,2,3,4,2 | 2 (3400-3403). Status: scan-free vehicle reproducing "R75's hand-computed values" (3405-3406).
- B29. "N <= 4 at every machine reached, m41 included. NOT SETTLED in general" (3413).
- B30. CEGAR route at 41 -> 43: "stalls at 135 against the budget 134 in 54 s - against R79's 222"; tier counts "20,898 refutations from the SPAN THEOREM alone, 86 from the screened superset, 3 from the exact shard, 0 from phase saturation" (3420-3428).
- B31. "Q*_4(41) <= 100 exact-decided (678 candidates ... 0 undecided) and Q*_3(41) <= 116 independently reproduced" (3446-3449).
- B32. Query cost: "199 s for the six arity-1 words at m41, >50 min and one undecided at m43" (3415-3416).

### c. UNEXPLAINED REGULARITIES
- C8. Delta cells in [-3,+4], "BOUNDED BY A CONSTANT UNIFORMLY IN BOTH M AND J, against s_min growing linearly" (3323-3324); no mechanism given in this block.
- C9. "Delta_5 = 0 exactly at both machines where J = 5 exists" (3325).
- C10. Exactly three failing rows of the sharp form, all at machine 31, all carrying the padded letter 37 (3346-3348).
- C11. Maximiser unique up to reversal at every measured cell; palindrome exactly at J = 5 (3352-3357).
- C12. N <= 4 at every machine reached (3413).
- C13. "Shallow queries dear, deep queries cheap - the opposite of the intuition this project carried for five rounds." (3417-3418).
- C14. Alphabet size sequence 1,2,2,3,3,3,4,5,6 (3384).

### d. OWNER'S WORDS
- none quoted. (DM4: "FOR THE MANAGER - YOUR PALINDROME ROUTE, ANSWERED, AND IT IS A J-ODD ROUTE", 3351; followed through: "your exchange step is TRUE precisely at the deep odd layer ... and FALSE at J = 3 and J = 4", 3357-3359. DM5: "AND YOUR VIOLATOR'S SHAPE, TESTED", 3363; outcome: holds the required residue at exactly one of twelve steps, "arithmetic luck per step, NOT a law", 3364-3369. DM6: the brief's (a) per-J family, 3310; (b) cover-half order N(M), 3398; (c) rung nine by the CEGAR route, 3420 - all three reported.)

### e. CLOSINGS
- E11. R40's M1 ("Every realised legal spacing value is exactly a, b or q'") REFUTED: "M1 FAILS at m31 (49 = a+q'), m37 (55, 68) and m41 (57, 72 and 86 = 2q')" (3375-3384). Class (i).
- E12. R49's identity: "N(41) = 3 > 2 = max(2, A_relax(41)) - the SECOND refutation of R49's identity" (3406-3407). Class (i).
- E13. The manager's palindrome exchange step at J = 3 and J = 4: "FALSE" - maximiser "a reversal PAIR and never a palindrome" at 11 + 4 cells, "for even J the J-parity theorem forbids it outright" (3352-3359). Class (i) at J = 3, class (ii) at even J.
- E14. The violator's shape as a law: "the expected number of hits is 3*sum(1/q') = 1.29 and the observed 1 is exactly typical. This is arithmetic luck per step, NOT a law" (3366-3368); ends as "a statement about 6^{-1} mod q' that no structural theorem sees" (3372-3373). Class (iv).
- E15. The peel bound at J >= 4: "IT DOES NOT REACH J >= 4 ... SHORT BY EXACTLY F_2 - a, which is R55's 2F wall again" (3337-3339). Closed by citing an in-repo wall (R55); no proof of impossibility is given in these lines.
- E16. N(M) in general: "NOT SETTLED in general, and m43 is where this vehicle stops - for a measured reason" (3413-3416). Cost.
- E17. Rung nine by the CEGAR route: "The rung is certified by the other route; this measures the CEGAR route's remaining deficit at exactly one unit" (3428-3430). Stated reason (other route).
- E18. Descent of Q*_3(41) below 116 "stopped because nothing needs the exact maximum" (3450-3451). Stated reason.
- E19. "THE NODE-CAPPED CEGAR CRT RUN DIED OF COMMIT EXHAUSTION" (3451-3453); "Nothing filed depends on that run" (3456-3457). Resource.
- E20. Own prediction "M1 was the teeth-sensitive separator; it is refuted" (3439-3441). Class (i).

### f. LOOSE ENDS
- F7. "F_5(37) and F_5(41) are the same job." (3392). F_5(41) = 128 PICKED UP (4586-4588); F_5(37): see RECONCILIATION.
- F8. Tenth rung shopping list "F_2(43), F_3(43), F_4(43) - none on record - plus one emptiness certificate at J = J_max(43)+1" (3393-3396). PICKED UP: 4389-4411, 4893-4902.
- F9. cover_order.py "drops UNDECIDED words when building the graph ... the pessimistic handling is not built in - it must be before m43" (3441-3443). See RECONCILIATION.
- F10. "at even J the mirror lever has nothing to bite on and the route needs a replacement" (3361-3362). PICKED UP: R90/R91 (4952-4963) and Lateral round 29 (5196-5224).
- F11. "The J >= 4 obligation is genuinely new content, and it is SMALL." (3339-3340). PICKED UP in part: R91 decomposition (4958-4963); what remains open is listed in F-items of Block 9.
- F12. The three failing rows at machine 31 (3346-3348). Carried into round 29 (4991-5000, 5116-5121); see RECONCILIATION.
- F13. N(M) "NOT SETTLED in general" (3413). See RECONCILIATION.
- F14. The CEGAR route's "remaining deficit at exactly one unit" (3429-3430). See RECONCILIATION.
- F15. "killing self-mirror windows would close the deepest member of the finite list outright" (3360-3361). PICKED UP: Lateral round 29 theorem, 5203-5217.

### g. CONSTRUCTION ARGUMENTS
- G7. "EMPTINESS IS UPWARD CLOSED (deleting a flank of a legal J-window leaves a legal (J-1)-window)" plus "Q*_J <= F_J(M) by definition" gives the certificate (3291-3296). Stopped at: "FAILS at 29 -> 31 ... thirty units of real work done by word-legality" (3305-3307).
- G8. Middle-sum: "a literal J-window's middles sum to >= floor((J-2)/2)q' (+a if J odd), so the FLANK ENVELOPE must collapse at rate q' per two levels" (3329-3331).
- G9. J-parity: "the even-length alternating class word reverses to the other class" (3334-3335).
- G10. Peel bound: "at J = 4 the analogue needs g_L + g_R <= F_2 - b and the free reduction gives only 2F_2 - q' - SHORT BY EXACTLY F_2 - a, which is R55's 2F wall again" (3337-3339). Stopped at line 3339.
- G11. Violator's shape: "Its central middle is the OLD RECORD GAP, so the window is word-legal only if F(M) mod q' lies in {0, a, b}" (3363-3364). Stopped at: "arithmetic luck per step, NOT a law" (3368) and "a statement about 6^{-1} mod q' that no structural theorem sees" (3372-3373).
- G12. Padded 2-cycle: "legal at order 2 because a 2-window sees only one nonzero class, ILLEGAL at order 3 where (43,29,43) shows two b's in a row ... T3-TRANSPARENCY IS NOT T3-LEGALITY once the window is long enough to see two literal letters" (3408-3412). Stopped at: "NOT SETTLED in general, and m43 is where this vehicle stops" (3413-3414).
- G13. "a realised 5-tuple has BOTH 4-sub-tuples realised, so your exact 4-tuple census gives an overlap-filtered candidate set" (3389-3391).
- G14. "At m37 the value 82 = 2q' is a HOLE, which is why the padded half survives one machine longer than the literal half." (3384-3386).

## Block 3: "## LP-duality thread (round 28)" (lines 3461-3781)

### a. OBJECTS
- A27. The increment emission: per literal step a layout file, one integer-only certificate per case, a manifest "held-phase tuples + the exhaustiveness assertion", and a witness file "the LOWER half of the increment law as an explicit phase vector with its own CRT re-check recipe" (3465-3470).
- A28. W_inc = F_2(M) + s_min, the increment width (3477).
- A29. The lifted LP and V*: "the loop's limit is the optimum V* of ONE LIFTED LP - the same relaxation written with an atom-distribution variable p_i (2^n - 1 columns) at each position instead of with cuts" (3538-3540).
- A30. The exact dichotomy: "V* < |pos| (or the lifted polytope EMPTY) the cell IS certifiable; V* >= |pos| it is NOT, ever" (3544-3545).
- A31. Decomposition of the deceleration: "lp_max_t - |pos| = (lp_max_t - V*) + (V* - |pos|)", "the convergence" plus "A CONSTANT OFFSET" (3549-3550).
- A32. Interior-point witness construction: "maximise t subject to the recursion row already clearing |pos| and p_{i,x} >= t at the atoms of size <= 2 plus the full atom" (3563-3566).
- A33. Companion mass program and seeded rows: "relax the mass rows to sum_x p_{i,x} = s_i in [0,1], impose the recursion row as a hard constraint, maximise sum_i s_i" (3597-3599).
- A34. "G(y,k,W) = V* - |pos| at the all-zero case" (3604); "W_c(y,k) = min{W : G < 0}" (3623).
- A35. Held-gear count k: "THE HELD-GEAR COUNT IS THE REAL KNOB" (3628).
- A36. In-polytope refutation witness: "rational points with every block summing to 1, every consistency link holding, every position exactly completable, and recursion row" above |pos| (3655-3659).
- A37. Padding excess as seen by certificates: "the smallest width any sound certificate can reach is 88, and the increment law asks for 80. The eight units are the machine's, not the LP's." (3652-3654).

### b. EXACT LAWS
- B33. Increment-law certificates at six literal steps, table of W_inc, k, cases, min margin, witness split: 11->13 15 = 11+4, 13->17 22 = 16+6, 17->19 31 = 25+6, 19->23 39 = 31+8, 23->29 49 = 39+10, 29->31 65 = 55+10 (3477-3483); "120 case certificates + 6 witnesses re-verified FROM THE JSON ALONE" (3472). Status: exact rational certificates, gated.
- B34. "the certificate's slack at the increment width collapses 1 -> 1/384 over six steps" (3485-3486). Status: exact margins per step.
- B35. Gate A: "418 case certificates re-verified from disk ... no float ever enters a verdict" (3500-3505); "450 cells on disk, no contradictory verdict" (3512).
- B36. "THE THEOREM (two lines, in product-measure-frontier.md section 7.1)": loop value >= V* at every pass and = V* at termination; the dichotomy (3534-3545). Status: proved (in the cited doc), asserted on four cells (3506-3511).
- B37. Machine 37, W = 88, k = 2, case (0,0), |pos| = 38: loop "stalls at 40.4834; the lifted LP returns V* = 40.48344218"; excess "GEOMETRIC at ratio ~0.75 per pass"; exact interior witness "t = 6.3139e-4 > 0 ... recursion row 38.5021 >= 38"; "MACHINE 37 AT WIDTH 88 WITH TWO HELD GEARS CAN NEVER BE CERTIFIED BY THIS SPECIES. (It certifies with three, in every case.)" (3552-3570). Status: exact witness, called "a theorem" (3561).
- B38. Machine 43, W = 117, k = 3, case (0,0,0): lifted polytope EMPTY (float measurement, 3573-3576); exact version: "13/13 CERTIFIED, all at ITERATION ZERO, 571,466 exact certificate operations" (3581-3583).
- B39. "SEEDED WITH THOSE ROWS, EVERY CERTIFIABLE CELL MEASURED THIS ROUND CERTIFIES AT ITERATION ZERO" (3599-3602). Status: measured this round.
- B40. The map G(y,k,W) for 22 listed cells plus EMPTY ranges at m41 k=3 (10 widths) and m43 k=4 (12 widths) (3606-3619).
- B41. "W_c(23,1) = 41 exactly (F(23) = 34, budget 48), single crossing confirmed" (3625-3626).
- B42. "At machine 37 the case-0 gap is still +0.98 at the BUDGET width 95 with k = 2, and the polytope is EMPTY at 88 with k = 3. At machine 31, k = 1 is still +3.45 at W = 76, past its budget 74." (3628-3631).
- B43. "AT MACHINE 41 WITH k = 3 THE CASE-0 POLYTOPE IS EMPTY AT EVERY WIDTH DOWN TO 92 = F(41) + 1. A per-case reading only" (3633-3634).
- B44. "F(37) <= 88 exactly, scan-free and hypothesis-free" at k = 3: "385/385 cases CERTIFIED, 8,512,816 exact certificate operations, EVERY case at iteration zero and every case with an EMPTY limit polytope" (3643-3648, 3689-3692); "the vehicle is TIGHT ON F AT A FIFTH MACHINE (19, 23, 29, 31, 37)" (3644).
- B45. "W_inc = F_2(31) + s_min(37) = 68 + 12 = 80, against the true F(37) = 88: the one step where the manager's increment law fails, by +8" (3640-3641).
- B46. At W = 80, k = 2: three exact in-polytope refutation witnesses, "recursion row 36.0606 >= 35 (case (0,0)), 33.9455 >= 33 (case (0,1)), 36.7799 >= 36 (case (0,2))"; "V* - |pos| there is +3.79, +3.65, +2.87" (3655-3662).
- B47. Offsets at machine 37: one held gear "+9.05 (57.046 against 48)"; two held gears "+5.22 (W=70), +4.08 (74), +3.79 (78), +2.91 (82), +2.55 (86), +2.48 (88), +1.31 (90), +0.98 (94)" (3663-3666).
- B48. Lifted LP cost: "n <= 8 costs 5-40 s per cell; n = 9 costs 817 s (machine 43, k = 3)" (3678-3680).

### c. UNEXPLAINED REGULARITIES
- C15. The min-margin column 1, 2/3, 1/5, 1, 1/8, 1/384 (3477-3486); read as "the certificate-side statement of 'the increment law is tight'" with no mechanism for the values.
- C16. "G falls with W and crosses once" (3622), asserted over a nine-wide band at one cell; "NO CLOSED FORM FOR W_c" (3673).
- C17. At machine 37 width 88 with three held gears "in essentially every case THE LIFTED POLYTOPE IS EMPTY - level-2 consistency alone excludes the window, before the recursion row is used at all" (3645-3648).
- C18. Every certifiable cell certifies at iteration zero once seeded (3599-3600); no exception this round (later 877/877, line 5501-5502).
- C19. The vehicle is tight on F at five machines 19, 23, 29, 31, 37 (3644).

### d. OWNER'S WORDS
- none quoted. (DM7: "the one step where the manager's increment law fails, by +8", 3640-3641; outcome reported to the manager at 3738-3744.)

### e. CLOSINGS
- E21. Round 27's "second frontier - convergence, no closed form": "THE ROUND-27 CELL IS EXCLUDED BY EXACT CERTIFICATES ... my 'second frontier with no closed form' does not exist at that cell" (3585-3588); "I had built a frontier out of a symptom" (3698). Class (ii) (theorem 3534-3545 plus 13 exact certificates 3581-3583).
- E22. Certifying machine 37, W = 88 at k = 2: "CAN NEVER BE CERTIFIED BY THIS SPECIES" (3569-3570), exact witness. Class (ii).
- E23. Certifying width 80 at 31 -> 37: "'no fully blocked window of width 80' is FALSE and NO SOUND METHOD certifies it at any k" because "F(37) = 88" (3649-3651). Class (i).
- E24. Closed form for W_c: "NO CLOSED FORM FOR W_c. MEASUREMENT + JUDGMENT: G(y,k,W) is not linear in W ..., the crossing is often a COLLAPSE ..., and the eight (y,k) curves measured here do not share a slope" (3673-3677). Stated reason (the document's own label "MEASUREMENT + JUDGMENT"); no refuting instance of a specific formula and no impossibility proof.
- E25. "THE LIFTED PROGRAM DOES NOT SCALE PAST NINE FREE GEARS" (3678-3681). Cost.
- E26. "THE OFFSET V* - |pos| IS AN INTEGRALITY GAP and bounding it in closed form is the same unsolved problem as bounding Delta, one relaxation stronger. JUDGMENT, NOT RESULT" (3682-3685). Class (iii).
- E27. Own prediction E6 REFUTED: "At W = 117 the limit polytope is EMPTY, so the loop converges there ... THE OBJECT IT NAMED DOES NOT EXIST at that cell" (3693-3698). Class (i).
- E28. E7 (41 -> 43 at the increment width 117 at k = 4): "NOT SETTLED AS A RUNG ... 5,005 cells at ~90 s is ~125 core-hours and was not run" (3699-3704). Cost.
- E29. E8 (m29 F_2 ladder with gear 5 held): "NOT TESTED. Deliberately ... Deferred, not abandoned." (3705-3707). Stated reason.
- E30. The LP route as the way to get rungs: "I am not claiming the LP route as the way to get rungs" (3750). Stated reason (Constructor's certificate does the same rung "at a fraction of the cost", 3749).
- E31. Rerun of round 27's own loop "abandoned at pass 9 once the 13 sub-case certificates made it redundant" (3589-3591). Stated reason.

### f. LOOSE ENDS
- F16. E8 "Deferred, not abandoned" (3705-3707). See RECONCILIATION.
- F17. E7, 41 -> 43 at the increment width 117: "5,005 cells ... not run" (3700-3701). See RECONCILIATION.
- F18. E9-E12 "score them next round" (3769-3781). PICKED UP: 5482-5526.
- F19. "the interior-point construction ... may be reusable wherever an LP optimum has to be turned into an exact witness" (3763-3767). See RECONCILIATION.
- F20. "If Delta_3 = O(1) is the derivation target, the quantity to aim the bound at is ... V* - |pos| at the increment width" (3741-3744). PICKED UP in part: 5046-5051 and 5506-5526.

### g. CONSTRUCTION ARGUMENTS
- G15. "F(37) = 88 means a run of 87 consecutive blocked positions exists, so 'no fully blocked window of width 80' is FALSE and NO SOUND METHOD certifies it at any k ... The eight units are the machine's, not the LP's." (3649-3654).
- G16. "the FULL split must fail below F(y) somewhere, since a blocked window of width F(y) - 1 exists" (3634-3635).
- G17. "a point survives ALL of them at position i exactly when its degree-<=2 moment vector extends to a distribution on the NONEMPTY subsets of the free gears. So the loop's limit is the optimum V* of ONE LIFTED LP" (3535-3539). Stopped at: "V* >= |pos| ... it is NOT, ever" (3545) and "DOES NOT SCALE PAST NINE FREE GEARS" (3678).
- G18. "flooring ALL 2^n - 1 atoms is infeasible, because the pair moments are O(1/q_a q_b)" (3566-3567).
- G19. "level-2 consistency alone excludes a fully blocked window there before the recursion row is consulted at all" (3574-3575; again 3646-3648).

## Block 4: "## Lateral round 28" (lines 3783-3953)

### a. OBJECTS
- A38. The counterfactual family: statistics "defined for every member of the family (same gears, same period, same survivor count), so all are null models"; the real machine is "the twin" (3804-3807).
- A39. Law margin: "s_min - (F(M+q') - F_2(M)) is the slack the increment law actually has at a member" (3816-3817).
- A40. Pinned family: "pinning v_q' = round(q'/6) and letting the OLD machine's teeth range freely" (3823-3824); "the EXHAUSTIVE PINNED family (12,960 members, v_23 at the twin's value)" against "The full V(23) (142,560)" (3840-3841).
- A41. hexc: "Mirror.none_of_at_most_one is machine-free except for hexc : L t0 <> 2F" (3858-3859); the self-mirror depth-j window "is the ball of j+1 openings centred on a mirror centre", span "2 * o_{j/2} (j even, centred on slot 0)" and "P - 2 * o_{M-j/2} (j odd, centred on the antipode)" (3859-3862).
- A42. The lever's exception list: "span_self(j) = F_j exactly, where hexc FAILS" (3868-3869).
- A43. Endpoint coordinates: "C[a][b] = #gaps from an opening at residue a to the next at b (both in the exposed set)" (3881-3882).
- A44. Holes and the U11 threshold (3893-3894); conjecture C-U11 "every g <= 2*#gears is realised" (3898).
- A45. U12(ii)'s candidate: "the effect is localised in (v_5,v_7), since gears 5 and 7 decide every <= 5-point shape" (3845-3846).

### b. EXACT LAWS
- B49. Percentile table of the twin in its counterfactual family for F, F_2, F_3, increment, slack, law margin at m11..m23 / steps 7->11..19->23 (3809-3814). Status: "Exhaustive and exact" (3807); m23 row is the pinned family only (3840-3841).
- B50. "THE TWIN USES LESS OF IT THAN 67-82% OF ITS OWN COUNTERFACTUALS at all four measured steps" (3817-3819).
- B51. "THE INCREMENT LAW IS NOT GENERIC: violated by 13.3 / 13.9 / 14.5 / 21.7 percent of the full family, GROWING with the machine" (3820-3821).
- B52. With the new gear's tooth pinned: violations "0 / 0 / 1.1 / 6.5 percent (5.7% at 19->23)" (3823-3825).
- B53. Budget slack percentile "59.0 / 37.2 / 49.3 percent at the three largest steps: undistinguished" (3827-3829).
- B54. Depth trend: "m19: 17.1 / 12.3 / 6.3 for F / F_2 / F_3; m23: F 11.9%, F_2 3.1%" (3831-3833).
- B55. The increment column "reproduces CONSTRUCTOR's R68 witness table exactly at every overlapping step - 0, 2, 0, 3 against caps 4, 6, 6, 8 at 11->13, 13->17, 17->19, 19->23" (3835-3838).
- B56. Tooth variance: "gear 7 (m13/m17, eta^2 = 0.09) or gear 11 (m19, 0.066) - never gear 5, never monotone in q, never above 9%"; the twin's v_q is "the marginal argmin for 0 of 4, 0 of 5, 1 of 6 gears, and on gears 5 and 7 it is the ARGMAX"; in class (1,1) the twin "sits at the 1.7 / 6.9 / 4.6 percentile" (3846-3852).
- B57. Self-mirror span formulas "exact at every depth j = 1..30 at m7..m23"; at depth 2 "span = 2*d_0 ... d_0 = 2,3,3,5,5,5 against F = 5,7,11,18,25,34 at m7..m23" (3863-3865).
- B58. Exception list: "m7 {3,7,9,11,14} and m11 {11} and EMPTY at m13/m17/m19/m23 for all j <= 30" (3869).
- B59. "reversal-closure EXTENDS to the two CRT TRANSFER supersets (2,435,140 and 4,239,676 tuples, 546 and 874 palindromes)" (3870-3871).
- B60. "WORD REVERSAL IS THE SAME INVOLUTION, NOT A SECOND ONE - the unique odd-multiplicity palindrome at each depth IS the self-mirror window's word, verified cell for cell" (3876-3878).
- B61. In endpoint coordinates "rows and columns sum to exactly N/(p-2) and the mirror acts as C[a][b] = C[-b][-a]"; "GEAR 5 has ONE STABLE, NON-FIXED leading orbit (0,2) at all five machines; GEAR 7's leading orbit MOVES and FROM m17 ON IT IS A MIRROR-FIXED CELL"; "gear 5's a_2 = 2*a_1 EXACTLY at all five machines" (3881-3891).
- B62. "Every hole exceeds 0.70*F at all nine machines with hole data ... (m23 sits at 0.7059, so 0.71 would fail)" (3893-3894).
- B63. C-U11: "every g <= 2*#gears is realised (holds at all ten machines, TIGHT at m13); not proved" (3898-3899).

### c. UNEXPLAINED REGULARITIES
- C20. "THE TWIN IS A LOW-F OUTLIER INSIDE THE HIGH-F CLASS ON EVERY AXIS PROPOSED ... The effect is an INTERACTION, not a main effect of any gear's tooth." (3853-3855); three proposed mechanisms dead, none replaces them.
- C21. The law margin is favourably placed (67-82%) at all four measured steps (3816-3819).
- C22. Placement "STRENGTHENS with depth" at m19 and m23 while "m13/m17 said the opposite" (3830-3834).
- C23. Family violation rate of the increment law "GROWING with the machine" 13.3 -> 21.7% (3820-3821).
- C24. Holes exceed 0.70*F at nine machines, "very nearly sharp" (3893-3894).
- C25. C-U11 holds at all ten machines, tight at m13, "not proved" (3898-3899).
- C26. Gear 7's leading orbit lands on a mirror-fixed cell from m17 on (3886).
- C27. hexc exception list empty at m13..m23 for all j <= 30 (3869); a reason is offered at 3866-3867 (see G22).

### d. OWNER'S WORDS
- none quoted. (DM8: "CHOSE: the brief's own item (a) first and deepest", 3800. DM9: "MANAGER: U13 is yours and I did not work it", 3926.)

### e. CLOSINGS
- E32. U12(ii)'s candidate mechanism for the low-F outlier: "REFUTED. The gear whose tooth explains most variance in F is gear 7 ... or gear 11 ... - never gear 5, never monotone in q, never above 9%" (3846-3848); "THE THIRD MECHANISM FOR THE LOW-F OUTLIER IS DEAD, AND ALL THREE DIED THE SAME WAY" (3844-3845). Class (i).
- E33. Any structural-only proof of the increment law: "violated by 13.3 / 13.9 / 14.5 / 21.7 percent of the full family ... No argument using only 'same gears, same density, symmetric teeth' can prove it." (3820-3822). Class (i).
- E34. Budget slack as the place of the twin's advantage: "HONEST NEGATIVE - THE BUDGET SLACK IS NOT FAVOURABLE ... THE TWIN'S ADVANTAGE DOES NOT SHOW UP IN F(M+q') - F(M) - q'" (3827-3829). Class (i).
- E35. "U7 CLOSED AFTER FOUR ROUNDS - THE GEAR-7 DRIFT MIGRATES ONTO THE MIRROR-FIXED CELLS" (3880-3889). Closed by a stated mechanism (not one of the five classes).
- E36. "U11 ANSWERED" (3893-3894). Closed by measurement at nine machines.
- E37. Sign-group uniqueness: "IT IS A REPLICATION of my own round-26 item 51" (3903-3905); the claim that it closed half of U10 "is WITHDRAWN ... U10 is untouched by this round" (3906-3910). Stated reason.
- E38. Word reversal and the self-mirror window as two assets: "The two assets round 25 listed separately are one." (3876-3878). Closed by cell-for-cell verification.
- E39. Round-25 phrasing "exactly one odd palindrome per depth": "wrong if read as 'one WORD of odd multiplicity' ... (m7 depth 2 has five)" (3911-3915). Class (i).
- E40. The full V(23) family: "did NOT complete" (3841-3842), box commit exhaustion (3942-3953). Resource.

### f. LOOSE ENDS
- F21. "The full V(23) (142,560) did NOT complete ... a scoped next-round item" (3841-3842). Not picked up: round 29 says "the FULL (unpinned) V(23) family, still not measured" (5340-5341); see RECONCILIATION for later rounds.
- F22. "U10 is untouched by this round." (3909-3910). See RECONCILIATION.
- F23. C-U11 "not proved, and the gap in the counting argument is exactly the covering half Constructor's N(M) negative names" (3898-3900). See RECONCILIATION.
- F24. The low-F outlier as "an INTERACTION" (3853-3855): no next step is named. See RECONCILIATION.
- F25. "U13 is yours and I did not work it" (3926). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G20. "No argument using only 'same gears, same density, symmetric teeth' can prove it." because 13-22% of the same-gear family violates the law (3820-3822).
- G21. "Because the window is centred on a fixed point of the geometry rather than chosen for size, its span is a TYPICAL j-window span against F_j's maximum" (3866-3867). Stopped at: a measured exception list, j <= 30, m7..m23 (3868-3869).
- G22. Depth-2 lever: "span = 2*d_0, twice the FIRST gap, so hexc is exactly d_0 <> F" (3863-3865).
- G23. "Since the mirror constrains paired orbits and says nothing about the anti-diagonal, gear 7's drift has migrated exactly onto the cells the parity argument cannot reach - which is why gear 5 is the only parity-obstructed gear." (3887-3889).
- G24. Transfer supersets "are built with no scan and had no reason to inherit the symmetry unless the emission is itself mirror-faithful - it is" (3871-3873).
- G25. C-U11: "the gap in the counting argument is exactly the covering half Constructor's N(M) negative names" (3899-3900). Stopped at line 3900.

## Block 5: "## Harvester round 28" (lines 3955-4114)

### a. OBJECTS
- A46. The k = 2 extremal-search vehicle for h_2 / omega_2: "Exhaustive node counts at k = 2 (each an exact two-sided answer - witness plus infeasibility proof)" (3967-3970).
- A47. j_k and the reduction at every k: "with D = prod_{p<=k+1} p, j_k(P(z)) = D(m+1), m = longest run coverable by k NON-ZERO classes per prime k+1 < p <= z" (4009-4012).
- A48. The canonical form: "reject prime p at position j when an earlier commit (j',p') has j' == j (mod p) and p' > p" (4016-4018).
- A49. The v3 bound: "for EVERY prefix of the residual window, uncovered count <= capacity of the free classes RESTRICTED TO THAT PREFIX" (4019-4022).
- A50. The two growth readings: "(A) the parameter-free random-choice heuristic z(log z)^k, (B) the layered construction (P2') z(log z)^(2k-1)" (4024-4026).
- A51. "delta_k = prod(1 - min(k,p-1)/p) exact, model_k = log(delta_k P)/delta_k (no free parameter) and R_k = j_k/model_k" (4029-4030); "Q_k = R_k/R_1 and f_k = log(Q_k(z1)/Q_k(z0))/((k-1) log(log z1/log z0)) - zero under (A), one under (B)" (4036-4038).

### b. EXACT LAWS
- B64. Node counts at k = 2 for z = 13, 17, 19, 23, 29, 31: 150; 2,577; 53,560; 1,491,366; 55,917,112; 2,367,554,226, ratios 17.2, 20.8, 27.8, 37.5, 42.3 (3972-3974). Status: exhaustive, exact.
- B65. "omega_2(31) = 94, h_2(31#) = 570, EXACT, 2,367,554,226 nodes ... matching Ziller-Morack"; "nine published A288815 values and fourteen published A048670 values reproduced by a DIFFERENT ALGORITHM" (3991-3995).
- B66. Exact j_k: j_3 = 6, 24, 78, 180, 306, 612, 972 at z = 3..19; j_4 = 30, 150, 420, 1230 at z = 5..13; j_5 = 180, 930, 2070, 5490 at z = 7..17 (4002-4005).
- B67. "D = 2 at k = 1 IS Hagedorn's h(n+1) = 2w(n)+2; D = 6 at k = 2 IS ZM's h_2 = 6 omega_2 + 6" (4012-4013).
- B68. Canonical form "worth 125x (476,683 nodes -> 3,801 at k=1, z=29)" (4016).
- B69. "R_1 is FLAT TO 4% over eighteen values z = 23..113" (4031); "R_2 runs 0.821 -> 0.889 on the clean window z = 23..73, a real +8% drift where (A) needs 0% and (B) needs +37%" (4034-4035).
- B70. The f_k table: window 7..13: 1.599, -0.282, -0.104, -0.310; 7..17: 1.116, 0.229, -, 0.014; 7..19: 0.882, 0.251; 23..73: f_2 = 0.257 (4040-4044).
- B71. Fitting j_k ~ z(log z)^a_k: "excess a_k - k = -0.079, 0.614, 0.556, 0.757, 1.724 at k = 1..5 against the k-1 = 0,1,2,3,4 that (B) requires" (4048-4050).

### c. UNEXPLAINED REGULARITIES
- C28. The node ratio "ITSELF grows ~1.25x per step" (3976).
- C29. The R_2 drift of +8% sits between what (A) needs (0%) and what (B) needs (+37%) (4034-4035).
- C30. "f falls steeply as k rises on every matched window" (4046-4047).

### d. OWNER'S WORDS
- D1. "BRIEF ITEM (c): no decision from the human arrived; the submission was not touched in either direction." (4059-4060). A reference to the human with no words quoted; outcome: nothing was done on that item.
- D2. "N4 unchanged (a writing item awaiting the human)." (4093). A reference to the human with no words quoted; outcome: still waiting in round 29 (5943-5944).
- (DM10: "BRIEF ITEM (a) - h_2 BEYOND p_n = 73", 3966; followed through: vehicle built, "NOT REACHABLE", price delivered instead. DM11: "BRIEF ITEM (b) - THE r27 NAMED OPENING IS CLOSED", 3999. DM12: "MANAGER: the r27 memo's one concrete suggestion (ask Ziller and Morack to compute h_2 at p_n = 151) is now costed. It is not a favour to ask", 4105-4107.)

### e. CLOSINGS
- E41. h_2 beyond p_n = 73: "NOT REACHABLE, AND THE ANSWER IS A MEASURED PRICE" (3966-3967); "z = 37 is a ~17-hour job ..., z = 41 is ~59 days, z = 43 is 17 years" (3977-3978); "NOBODY HAS MOVED p_n = 73 IN NINE YEARS" (3985-3986); "7c#4 (h_2 at p_n = 151..251) DEMOTED from the lane's top research item to a PRICED DEAD END - it should not appear in a future brief as a target" (4086-4088). Cost, together with an outside fact (OEIS term counts); "the JUDGMENT part (that no reformulation available to this lane closes it) is labelled as judgment" (4073-4074).
- E42. Own prediction PR3c "REFUTED AS WORDED - R_2 rises but R_3/R_4/R_5 fall" (4064-4066). Class (i).
- E43. Own prediction "PR5 refuted (see the workstream doc)" (4068). Class (i); the instance is not quoted in these lines.
- E44. Using the growth data against (P2'): "(P2') carries a C^k/B^{2k} factor ... and does not exist below log x ~ 300, so NONE OF THIS REFUTES THE THEOREM ... Anyone quoting it against (P2') is misquoting it." (4053-4057). Stated scope limit.
- E45. The lane's own conjecture in docs/novel/jk-family.md "amended against itself in a marked block, because the first finite data ever available points away from its (2k-1) shape on the computed range" (4112-4114). Class (i).

### f. LOOSE ENDS
- F26. "ZM reached z = 73 with a PORTIONED ILP ...; I did not build an ILP and do not know what it would buy." (3986-3989). PICKED UP in part: a SAT encoding is measured in round 29 (5788-5811); a "real ILP" stays untested (5926-5928, 5945-5947).
- F27. "NEW TOP RESEARCH ITEM: the k-axis programme (j_3 at z = 23, 29, 31; j_4 at z = 17, 19 ...)" (4088-4090). PICKED UP: 5687-5699.
- F28. "`jk_run.py` has NO CHECKPOINT. A real defect for multi-hour work." (4081-4082). See RECONCILIATION.
- F29. "N4 unchanged (a writing item awaiting the human)" (4093). See RECONCILIATION.
- F30. Brief item (c): "no decision from the human arrived" (4059-4060). See RECONCILIATION.
- F31. z = 37 for h_2 as "the next purchasable rung" at ~17 hours (3977). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G26. "Every prime p <= k+1 has cap p-1, kills all but one class, and the problem rescales" (4009-4010).
- G27. "Class 0 is excluded BECAUSE A MAXIMAL RUN HAS AN UNCOVERED POSITION ON EACH SIDE - which derives ZM's own a_i,b_i in {1..p-1} normalisation instead of assuming it." (4013-4015).

## Block 6: "## Formalist round 28" (lines 4116-4341)

### a. OBJECTS
- A52. "`AdjPair E a b c` = 'a, b, c are three CONSECUTIVE openings'" (4139); theorems Increment.increment_23_29 and Increment.increment_law_literal_steps (4134-4137).
- A53. Rungs IncCert23, IncCert29, IncCert31, which "carry the upper halves (35 exact dual certificates each ...)" (4141-4143).
- A54. Lower-half realisers: "The LP thread's six witnesses are PHASE VECTORS; CRT turns each into ONE SLOT of the real machine, and that slot is what the kernel checks" (4159-4161).
- A55. `pair_attained`, "which turns three consecutive openings into an index using only `next`'s three properties and `opSeq_surj`" (4176-4178); `SpectrumBound g_M 2 F2`, "an UPPER bound on the old machine's two-gap record" (4174-4175).
- A56. Machine11.opSeq_mirror, Machine11.window2_even, Machine11.adjacent_max_none_of_at_most_one (4192-4196).
- A57. Elaboration-cost runs Econ0 (imports only), Econ1 (one case body), Econ5 (five case bodies) at High and Normal priority (4220-4225).

### b. EXACT LAWS
- B72. "THE INCREMENT LAW IS NOW A KERNEL THEOREM AT ALL SIX LITERAL STEPS, both halves, hypothesis-free, with no period scan anywhere" (4131-4137). Kernel: Increment.increment_23_29 ("exists a b c, AdjPair Machine23.Exposed23 a b c and c - a = 39 and forall n, Machine29.g29 n <= (c - a) + 10"), Increment.increment_law_literal_steps.
- B73. Hypothesis-free kernel bounds improved: "F(23) 47 -> 39, F(31) 74 -> 65, and at machine 29 it is the FIRST hypothesis-free kernel bound at all (49 ...)" (4144-4147). Kernel: IncCert23, IncCert29.F_le, IncCert31.
- B74. Small steps: "11 < 15 at m13, 18 < 22 at m17, 25 < 31 at m19, so `spectrum_one` discharges those outright" (4151-4152). Kernel (existing).
- B75. Kernel lower bounds from one slot each: F_2(11) >= 11 (252, 257, 263); F_2(13) >= 16 (117, 122, 133); F_2(17) >= 25 (110, 117, 135); F_2(19) >= 31 (1118917, 1118927, 1118948); F_2(23) >= 39 (19016898, 19016903, 19016937); F_2(29) >= 55 (858386140, 858386160, 858386195) (4163-4165); "IS NOW REPRODUCED IN THE KERNEL FROM A SINGLE SLOT, in 35 s" (4167-4168).
- B76. Sharpness, kernel: "Increment.f2_19_sharp : not (Spectrum.SpectrumBound Machine19.g19 2 30)", f2_23_sharp (38), f2_29_sharp (54) (4180-4182); increment_23_29_index (4185-4187).
- B77. Mirror at machine 11, kernel: opSeq_mirror "forall n, n <= 133 -> opSeq n + opSeq (133 - n) = 385"; window2_even (for g != 6 the count of depth-2 windows of length g is even); adjacent_max_none_of_at_most_one (4192-4196).
- B78. "machine 11's depth-2 histogram is 3:20, 4:18, 5:40, 6:11, 7:26, 8:8, 10:6, 11:6 - EXACTLY ONE ODD ENTRY, at 6 = g11 133 + g11 134 ... Eight parities predicted, eight correct." (4206-4208).
- B79. Build measurements: batching additive ("predicted T0 + 5(T1-T0) = 213.8 s, measured 216.3 s, +1.2%"), "worth only 1.12-1.24x, CEILING 1.40x" (4227-4230); "RAISING lean.exe TO High IS WORTH 8.9x (432.6 -> 48.4 s)", import phase 1.9x, elaboration-and-kernel phase 11.7x (4234-4236); "k = 3 REPRICED: ~2.6 h at two workers" (4243-4244).
- B80. Cross-codebase check of the certificates "AS EXACT RATIONALS: 120 of 120 agree" (4248-4251); build "1749 jobs", "405 declarations, zero custom axioms", "Zero sorries" (4119-4127).

### c. UNEXPLAINED REGULARITIES
- C31. "THE INCREMENT WIDTH IS SLACK AT THE SMALL MACHINES AND KNIFE-EDGE AT THE LARGE ONES; the crossing is at machine 23" (4152-4154); no mechanism given.

### d. OWNER'S WORDS
- none quoted. (DM13: "Item 3 asked whether case modules can share elaboration (target 2x)", 4216-4217; followed through: measured, "THE BRIEF'S 2x IS NOT AVAILABLE THIS WAY", 4230. DM14: "MANAGER: your increment law's literal-step base cases are now KERNEL-CHECKED, both halves, at all six steps", 4327-4328.)

### e. CLOSINGS
- E46. The three small-step increment certificates: "transcribed and gated those three certificates and deliberately did NOT build them (verdict 32)" because "The corpus already has a strictly tighter kernel bound than the increment width" (4149-4156). Stated reason.
- E47. Batching case modules: "THE BRIEF'S 2x IS NOT AVAILABLE THIS WAY, and I did not adopt batching: 1.2x is not worth losing one-module-per-case resumability" (4230-4233). Measured, stated reason.
- E48. "RUNG EIGHT (37->41): PRECONDITION ABSENT FOR THE THIRD ROUND ... MISSING INPUT, not a judgment and not a will-not-close." (4253-4257). Missing input.
- E49. Own prediction F1 REFUTED: "at High T0 = 13.8 s (below 25, ratio 25.6%), at Normal T0 = 26.7 s (above 25, ratio 6.2%)" (4263-4268). Class (i).
- E50. The induction step of the increment law by this vehicle: "What is NOT there is the induction STEP, and the vehicle cannot supply it: each of these is a finite certificate at one machine and its cost is a primorial in k." (4328-4330). Stated reason (how the vehicle is built).
- E51. The mirror lever at machine 11: "the lever BUYS NOTHING YET, because `F_2(11) <= 11 < 14` already gives the (7,7) count = 0 by a route that never mentions the mirror" (4209-4211). Stated reason.
- E52. "NO NEW docs/novel/ ENTRY, deliberately ...: nothing this round is new mathematics." (4332-4333). Stated reason.

### f. LOOSE ENDS
- F32. "THE ASK FOR ROUND 29 IS ONE THING: 31->37 at the smallest k that certifies, at ANY width, plus the emission." (4307-4308). PICKED UP: 5345-5391.
- F33. "`A_relax(M) <= 5` as 48 classes mod 210 is still unattempted" (4315-4316). PICKED UP: 5989-5991, 6024-6031.
- F34. Verdict 36 "applies to F_2(41) = 103 and F_2(53) = 159 immediately" (4319-4321). PICKED UP on the Mechanic side (4714-4742); kernel "transcription not started" (6057-6058); see RECONCILIATION.
- F35. "The lever is loaded; what it needs to BUY something is a machine where the direct spectrum bound is out of reach." (4325-4326). See RECONCILIATION.
- F36. Rung eight 37 -> 41 in the kernel: dictionary ask "stands but is DEMOTED"; "If the LP thread certifies 31->37 or 37->41 at any width, the Lean side is mechanical" (4258-4260, 4312-4313). See RECONCILIATION.
- F37. "k = 4 (5,005 cases) is ~34 h at two workers - still not one round" (4245-4246). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G28. Set symmetry versus enumeration: "`mirror_exposed11` ... says the opening SET is closed under k -> 385 - k. It does NOT say the ENUMERATION reverses ... The step: `385 - opSeq (132 - n)` is exposed (set-closure), lies above `opSeq n`, and has nothing exposed between (the mirror image of an empty interval is empty) - which is exactly `nextOp`'s defining property. The ONLY finite computation in the chain is the base case `opSeq 133 = 382`" (4198-4205). Stopped at: "at machine 11 the lever BUYS NOTHING YET" (4209-4210).
- G29. "`F_2(M) >= v` is a realisability statement no dual certificate can carry." (4158-4159).
- G30. The induction step: "the vehicle cannot supply it: each of these is a finite certificate at one machine and its cost is a primorial in k" (4329-4330). Stopped at line 4330.

## Block 7: "## Mechanic round 28" (lines 4343-4611) and the manager note at line 4613

### a. OBJECTS
- A58. F(59) = 161 and F(2,59) = 483; "k_win(53 -> 59) = 2" (4357-4361).
- A59. The depth cap as a theorem: "a word-legal window of J gaps has J-1 INTERIOR OPENINGS deleted by one phase, i.e. a realised kill chain of ARITY J-1 - its WORD has J-2 letters, and A_kill counts openings, not letters" (4366-4369).
- A60. Deletion-ladder caps: "F_2(43) <= F(47) = 118, F_3(43) <= F(53) = 145, F_4(43) <= F(59) = 161" (4399-4400).
- A61. The onset law: "onset(M -> q') = min span of [ (D_4(q'') \ D_4(q')) INTERSECT the transfer's own emissions ]", q'' the next prime (4417-4420); nu(41 -> 43) as its out-of-sample value (4435).
- A62. X_5(M) and Y_5: X_5 has "the SAME witness (1,2,3,2,1), which is phase-saturated at gear 5"; "Y_5 (unrealised AND not phase-saturated)" (4440-4444).
- A63. D_m(M) (the exact m-tuple dictionary) and the depth-0 lemma "D_m(M) SUBSET D_m(M + q') for every prime q' > 2(m+1)" (4477-4478).
- A64. The walk screen: "the round-26 phase-saturation screen applied to the object the search actually walks" (4490-4491).
- A65. Peak depth of the qualifying spectrum (4508-4514).
- A66. Residue-based legality: "v is legal iff v mod q' is in {0, +s, -s} - which is an infinite set containing a+q', 2q', q'+(q'-s)" (4519-4521).

### b. EXACT LAWS
- B81. "F(59) = 161 EXACT": "The band (161, 178] at JMAX = 5 is EMPTY at all seven range workers, which tile machine 23's period exactly"; "F(2,59) = 483"; "Q*_J = 161 at EVERY J = 2..5" (4357-4363).
- B82. Depth cap: "A_kill(53 -> 59) = 4 EXACT with N_5 = 0 (round 27) therefore forces J <= 5, so Q*_6 = Q*_7 = 0 and JMAX = 5 is EXHAUSTIVE"; "JMAX = 5 completes in 57 s, JMAX = 7 does not complete in 600 s" (4369-4372). Status: stated as a theorem; general form "Q*_J = 0 for J - 1 > A_kill" (4604).
- B83. "(D) at 53 -> 59 with margin 43, not 26"; "F(59) - F_2(53) = +2 against s_min(59) = 20"; "at machine 53 every Delta_J is +2" (4375-4378).
- B84. "F_2(53) = 159 IS NOW UNCONDITIONAL" because "161 < 200, so the cap excluded nothing" (4382-4385).
- B85. "F_2(43) = 116 NEW AND EXACT", "F_3(43) = 125 the KNOWN exact value, REPRODUCED", "F_4(43) = 132 NEW AND EXACT", "max over J = 132 vs budget F(43) + 47 = 150 -> CERTIFIES, margin 18"; maxima re-verified at machine 43 with gaps [31,85], [67,28,30], [18,24,8,82] (4393-4403).
- B86. "A_kill(43 -> 47) = 3 EXACT (full-period decision, C10/C22) means N_4 = 0, so Q*_5(43; legal for 47) is EMPTY BY THEOREM and J_max(43) = 4" (4406-4409).
- B87. The onset ladder "13, 15, 17, 25, 31, 41, 53, 68 at 11->13 ... 37->41"; "REFINED FORM 31 OF 31 across six output arities (2, 3, 4, 5, 6, 7) and two screens"; the simple form "is 7/8 at arity 4 and only 2/6 at arity 3"; "THE CAUSAL VERSION IS 8/8: every tuple refuted AT the onset span is realised at the next machine"; "nu(41 -> 43) = 68, computed from the m41 shard alone"; "THE LAW TRACKS THE SCREEN ... 6/6" (4425-4439). Status: measured, 31 of 31 with zero exceptions; no proof is stated.
- B88. "X_5(M) = 9 at every machine"; Y_5 = 10, 17, 18, 22, 30, 38 at m13, m17, m19, m23, m29, m31; onset/Y_5 = 1.50, 1.00, 1.39, 1.41, 1.37, 1.40; "At the four largest machines the ratio is 1.389, 1.409, 1.367, 1.395 - a band of width 0.042"; Y_5(31) = 38 with witness (2,3,2,1,30) (4440-4471).
- B89. Machine 29's exact 5-tuple dictionary: "208,668 tuples, reverse-closed", max span 85, induced 4-tuple dictionary "EXACTLY the round-25 full-period census (45,854)"; machine 31: "636,575 distinct 5-tuples, induced 4-tuple dictionary again EXACTLY the full-period census (115,193)" (4455-4475).
- B90. "THE DEPTH-0 LEMMA - PROVED, THREE LINES": checked "at arities 2, 3 and 4 at all six exact pairs 13->17 ... 31->37 and against the m41 shard, and at arities 5, 6, 7 at the small steps"; "THE HYPOTHESIS IS SHARP: at q' = 17 and 19 the first failure is at EXACTLY the first m the proof does not cover (witnesses (5,2,2,1,2,2,1,4) and (2,5,5,2,1,2,5,2,5)); at q' = 11, 13 it has slack 1"; "145,907 of the 874,087 reverse classes of the machine-41 arity-4 superset are YES BY THEOREM" (4477-4488).
- B91. Walk screen: "Sound (asserted at every step), strictly stronger, a prefix prune ..., and it SUBSUMES the emission screen at all six steps. Superset sizes 2,435,140 -> 1,182,475 (emission) -> 1,153,814 (walk) at 31->37"; m41 walk-screened file 1,714,020 tuples (4493-4499).
- B92. m41 exact shard "FRONTIER 77 -> 80 ... 19,292 paid decisions, ZERO undecided ... 395,941 tuples"; "Remaining paid population 711,279 classes; span 81-90 alone is 23 h at five workers" (4501-4505).
- B93. Peak depth: "MONOTONE UP TO VACUUM at every machine <= 23 - the peak is the LAST non-empty depth, 5, 4, 6, 5, 6 at m11..m23 - while at m31 the peak is interior (5 of 7) and at m37 it is interior (7 of 8)"; m29 "a PLATEAU 71, 71, 71 with Q_8 unmeasured" (4509-4514).
- B94. At 53 -> 59 "the letters enumerated were {20, 39, 59, 79, 98, 118, 138}, four of them outside M1's alphabet, and the letters in the REALISED words are {20, 39, 59, 98, 118}" (4521-4524).
- B95. "F_5(41) = 128 (new; the two maximisers are an exact mirror pair ...), F_5 = F_4 + 10"; "F_3(47) = 145 (was '>= 145, <= 263'), whose witness translates to k = 36,068,193,854,725,102 with gaps [28,33,84] - C11's round-24 address EXACTLY" (4585-4591).

### c. UNEXPLAINED REGULARITIES
- C32. onset/Y_5 in "a band of width 0.042" at the four largest machines, "a near-constant FACTOR" (4469-4471); the text heads this "THE MECHANISM, HALF EXPLAINED AND NOW QUANTIFIED" (4440).
- C33. The refined onset law holds 31 of 31 (4429) and the causal version 8 of 8 (4433); it is described ("the transfer first over-generates exactly where the NEXT machine's new repertoire begins", 4422-4424) but no derivation is given.
- C34. "at machine 53 every Delta_J is +2" (4378).
- C35. "the depth-5 record is round 27's depth-4 record with one more gap of 10 prepended, F_5 = F_4 + 10" at machine 41 (4586-4588).
- C36. "the 'peak terminal -> peak interior' transition happens between machine 23 and machine 31" (4512-4513).

### d. OWNER'S WORDS
- none quoted. (DM15: "THE M1 AUDIT (routed in by the coordinator)", 4518; outcome: "NO mechanic claim leans on M1". DM16: "PEAK DEPTH (brief item d)", 4508. DM17: "(Manager note: filed by the manager from the lane's staged append_block.md after the Opus weekly limit terminated the agent mid-filing. Text verbatim.)", 4613.)

### e. CLOSINGS
- E53. Three pre-registered closed forms for the span-68 onset ("F_2 one machine back = 68; 2F two machines back = 68; a constant ratio to F = 0.773"): "ALL THREE FAIL out of sample; each had fitted the single round-27 data point" (4414-4417; again 4535-4537). Class (i) (against the exact onset ladder 4425; the failing values are not quoted).
- E54. The simple onset form (without the intersection): "7/8 at arity 4 and only 2/6 at arity 3 - so the intersection IS the law, not a patch" (4430-4432). Class (i).
- E55. Own headline prediction: "A1 said the band would be non-empty with F(59) >= 165; it is empty. A2 (attaining depth J=4) and A4 (Delta beyond [-3,4]) went with it." (4529-4531). Class (i).
- E56. Own prediction E1 "peak depth non-decreasing in M" "is REFUTED by my own table" (4515-4516). Class (i).
- E57. M1: "NO mechanic claim leans on M1, and this lane's own data is corroboration of its refutation" - realised letters "98 and 118 outside it" (4518-4526). Class (i).
- E58. Y_5 beyond the scans: "Y_5 IS STILL NOT COMPUTED AT m31 OR m37 ... m31 and m37 have periods 3.3e10 and 1.2e12 and no scan reaches them" (4538-4540). Cost. (The same block reports "Y_5(31) = 38 with witness (2,3,2,1,30)" from a streamed pass at 4458-4461 and corrects a wrongly logged kill of that pass at 4547-4552; both statements stand in the text.)
- E59. "THE m29 QUALIFYING-SPECTRUM TURNOVER IS STILL NOT DECIDED ... needs a prefix-sum array of ~1.7 GB" (4543-4546). Resource.
- E60. The first F_2(59) run: "All seven F_2(59) workers - and their launcher - died SILENTLY"; "the rerun is seeded at 172" (4555-4568). Resource, recovered.
- E61. m41 exact census: "stays a multi-round object and is labelled as one" (4505-4506). Cost.

### f. LOOSE ENDS
- F38. "The construct that would is a lap-phase transfer emitting 5-TUPLES instead of extremal values - the same K2 bijection with a different payload - and I did not price it." (4540-4542). See RECONCILIATION.
- F39. m29 qualifying-spectrum turnover / Q_8(29): "It is one pass, and it is the named next item." (4514, 4543-4546). See RECONCILIATION.
- F40. F_2(59) rerun seeded at 172 (4565-4568). PICKED UP: F_2(59) = 173, 4723-4724.
- F41. "FORMALIST: the depth-0 lemma is a clean finite kernel target" (4606-4608). See RECONCILIATION.
- F42. The onset mechanism "HALF EXPLAINED" (4440): the other half (why the ratio onset/Y_5 is near 1.4) is not addressed. See RECONCILIATION.
- F43. Y_5 at m37 (4538-4539). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G31. Depth cap: "a word-legal window of J gaps has J-1 INTERIOR OPENINGS deleted by one phase, i.e. a realised kill chain of ARITY J-1 ... A_kill(53 -> 59) = 4 EXACT with N_5 = 0 ... therefore forces J <= 5, so Q*_6 = Q*_7 = 0" (4366-4370).
- G32. Depth-0 lemma: "a new gear destroys openings and merges gaps, yet every old configuration survives, because the pattern forbids at most 2(m+1) < q' phases and CRT supplies a lap with an admissible one" (4478-4481). Stopped at: the hypothesis q' > 2(m+1); "at q' = 17 and 19 the first failure is at EXACTLY the first m the proof does not cover" (4483-4485).
- G33. Walk screen: "Every point of the transfer's WALK, the deleted interiors included, is an M-opening, so the whole walk needs an admissible phase at every gear q <= M." (4491-4493).
- G34. Onset: "the transfer first over-generates exactly where the NEXT machine's new repertoire begins - it emits, one gear ahead of schedule, the tuples that only become realisable when the following gear is added." (4422-4424). Stopped at: "HALF EXPLAINED" (4440); the ratio to Y_5 is left as "a near-constant FACTOR" (4470).
- G35. "X_5(M) = 9 at every machine with the SAME witness (1,2,3,2,1), which is phase-saturated at gear 5 - that explains the UNSCREENED onset exactly (9 at all eight steps)" (4440-4442).
- G36. Emptiness at J_max(43)+1: "a word-legal 5-window carries a realised kill chain of ARITY 4, and A_kill(43 -> 47) = 3 EXACT ... means N_4 = 0, so Q*_5(43; legal for 47) is EMPTY BY THEOREM" (4406-4409).
- G37. Why the F(59) bet lost: "The reasoning leaned on the k_win census and on a realised 2-letter word having room for flanks; what actually governs is OCCURRENCE COUNT, not span" (4531-4533).

## Block 8: "## Mechanic round 29" (lines 4615-4870)

### a. OBJECTS
- A67. Criterion margin: "the criterion's margin at a step is exactly F(M) + q' - F_{A_kill+1}(M)" (4652-4653).
- A68. Subadditivity ceilings: "F_4 <= 2F_2, F_5 <= F_2+F_3, F_6 <= 2F_3" (4647-4649).
- A69. D_g (anchor-235 section 9f): "longest run of consecutive lower-machine openings whose slot residues mod g lie in one two-class set" (4676-4677).
- A70. The record law on the lower sequence: "max(gap-before + span + gap-after)" over such runs equals F of the target machine (4687-4689); record survivor described by slot, inside openings, profile and phase r (4696-4701).
- A71. The streaming vehicle: "machine 29's opening list built once ..., the {5..31} lower sequence streamed as 31 chunks of it and the {5..37} lower sequence as 31 x 37 = 1147 chunks" (4689-4692).
- A72. CRT slot with blocker certificate: "for every other slot of the span, the smallest gear that blocks it - so '171 interior slots are blocked' is 171 modular equalities on numerals, not one existential" (4714-4719).
- A73. The completeness claim: "a CRT bijection (every J-window of machine y is exactly one pair (machine-23 window, phase tuple); one representative phase per distinct KILL SET is exact) plus two cuts: the SPAN CAP and the DEPTH CAP" (4731-4734).
- A74. New standing rules 38-41 (partial sweeps dump their support; "A SAMPLE AND A CENSUS CAN MEET IN THE MIDDLE"; control versus decision; "RAISE THE SEED TO THE QUESTION, NOT TO THE ANSWER") (4811-4825).

### b. EXACT LAWS
- B96. "F_6(47) = 177 EXACT against the budget F(47) + 53 = 171 ... MARGIN -6": "seven consecutive openings of machine 47 at slot 46,615,676,895,423,125, gap word [42,28,33,4,8,62], span 177, all 171 other slots blocked"; "100% of machine 23's period walked (64 of 64 shards)" (4641-4650).
- B97. "J_max(47) = A_kill(47->53) + 1 = 6 is a THEOREM (C23: A_kill = 5 exact, N_6 = 0)", "Q*_7(47) = 0 is free" (4645-4647).
- B98. The margin table for ten steps 13->17 .. 47->53 (margins +5, +9, +10, +13, -11, +3, +24, +16, +18, -6) (4655-4665); "EVERY A_kill <= 3 STEP CERTIFIES (+10 to +24); both failures and the single +3 squeaker are the A_kill >= 4 steps" (4667-4668). Status: exact integers (research/criterion_margin_r29.py).
- B99. F-ladder level costs "m37 [2,7,8,8,7], m41 [12,7,8,10], m43 [13,9,7], m47 [16,11]" against budget gain "q' - q'_prev = 4 to 6 at this end" (4669-4671). Status: measured.
- B100. "D_g ... is EQUAL to A_kill(M -> g) at every g where both exist: D_17 = D_19 = 2, D_23 = 3, D_29 = 2 in the replication gate, and NEW this round D_31 = 4, D_37 = 4, D_41 = 3. It is an identity" - "7 FOR 7" (4675-4680).
- B101. "THE RECORD LAW HOLDS AT 31, 37 AND 41": "max(gap-before + span + gap-after) = 58 = F(31), 88 = F(37), 91 = F(41)"; survivors m31 slot 21,844,264,615 (profile (18,10,30), r = 14), m37 slot 1,145,973,108,145 (profile (28,49,11), r = 30), m41 slot 7,244,836,295,007 (profile (15,55,21), r = 29) (4687-4701). Scope: "31 and 37 are FULL lower periods; 41 is a DELIBERATE PARTIAL SWEEP" (4702-4705).
- B102. "the attaining run length is k_win at all three - L = 2, 3, 3"; the m31 record's lower-period position 278,620,515 "IS C13's kwin_census winner for 29 -> 31"; "the L = 1 row is F_2 of the lower machine every time (55, 68, 90 = F_2(29), F_2(31), F_2(37))" (4706-4712).
- B103. CRT slots: F_2(41) = 103 at y = 21157523372970, word [7, 28, 75, 4]; F_2(53) = 159 at y = 327666424664536738, word [6, 77, 82, 3]; F_2(59) = 173 at two slots that are "AN EXACT MIRROR PAIR AND SO ARE THEIR FLANKS: y_A + y_B + 173 = P(59) = 320,460,058,359,035,439,845" (4721-4729).
- B104. "F_2(41) = 103 and F_2(53) = 159 are EXACT AND UNCONDITIONAL; F_2(59) splits - '>= 173' is unconditional ..., '<= 173' is conditional on 'no 2-window of machine 59 has span in (173, 220]'" (4737-4740).
- B105. Per-item status: F_2(47) = 134 and F_3(47) = 145 exact-unconditional; F_6(47) = 177 exact-unconditional; F_4(47) bracketed [154, 174]; F_5(47) bracketed [167, 174]; "Q*_7(47) = 0 EXACT-UNCONDITIONAL BY THEOREM"; D_g at 31/37 exact; "D_41 = 3 EXACT (streamed lower bound meets C10's exact upper bound)" (4745-4762).
- B106. Costs as op counts on a 20,000-start-index probe: 111 expansions at seed 171, 3,800 at seed 145, 14,949 at seed 133; "12 units of seed is 3.9x the expansions and 22x the wall"; "WORD-LEGALITY IS NOT FREE - at IDENTICAL expansion count it costs 3.2x" (4769-4780).
- B107. "Q*_2..Q*_5(31) = 68, 85, 88, 68 WITH PADDING INCLUDED, max 88 = F(37) ... the padded letter 37 is exactly what takes 70 to 85" (4838-4843).

### c. UNEXPLAINED REGULARITIES
- C37. The attaining run length equals k_win at all three machines 31, 37, 41 (4706-4707); reported as a cross-vehicle hit with no mechanism.

### d. OWNER'S WORDS
- none quoted. (DM18: "PER-ITEM STATUS (the brief's item b, as asked)", 4744; "THE COMPLETENESS CLAIM, SEPARATED FROM THE WITNESS, WHICH IS WHAT THE BRIEF ASKED FOR", 4730-4731; both delivered.)

### e. CLOSINGS
- E62. Constructor's spectrum-plus-depth certificate at 47 -> 53: "DOES NOT CLOSE 47 -> 53. F_6(47) = 177 EXACT against the budget F(47) + 53 = 171 ... MARGIN -6. Exhibited, not inferred" (4640-4645). Class (i).
- E63. The reading of R81 as "8 of 9 with one exception": replaced by "every A_kill <= 3 step, and it fails again at the next A_kill >= 4 step" (4671-4673). Class (i).
- E64. The word-legal Q*_J(47) run: "launched and then deliberately KILLED: R68's attainment theorem plus the corpus F(53) = 145 already gives max_J Q*_J(47) = 145 <= 171, margin 26, so the run is a CONTROL, not a decision" (4755-4758). Stated reason. (The run is completed in round 30, 6109-6117.)
- E65. Exact F_4(47), F_5(47): "NOT COMPLETED ... It is not needed for the rung: the criterion consumes F_{J_max} only." (4749-4753). Stated reason.
- E66. The g = 41 sweep: "STOPPED AND RECORDED at 423 of 1147 chunks (36.9%) ... What the rest would buy is only the exact per-L Q*_J(37) rows." (4762-4767). Cost, stated reason.
- E67. Own prediction "C5 REFUTED by my own timing" (4804). Class (i); the numbers are not quoted in that line.
- E68. F_2(59) <= 173 as an unconditional statement: "the upper half must travel with its condition until F(61) is a number" (4741-4742). Missing input.

### f. LOOSE ENDS
- F44. "THE CHEAPEST NEXT TEST of the A_kill reading is 53 -> 59: A_kill = 4 so J_max(53) = 5, and F_4(53), F_5(53) are not on record; budget 204." (4844-4845). See RECONCILIATION.
- F45. "is the record survivor of EVERY step a mirror-pair member? It is now checkable cheaply at 31 and 37" (4858-4860). See RECONCILIATION.
- F46. F_4(47) and F_5(47) bracketed, "the seed-145 sharded run is resumable and 12 of 64 shards are on disk" (4749-4752). See RECONCILIATION.
- F47. F_2(59) <= 173 "until F(61) is a number" (4741-4742, 4852). See RECONCILIATION.
- F48. The eleventh rung "needs the WORD-LEGAL refinement"; independent computation "priced at 3.5 core-hours and is resumable" (4832-4837). PICKED UP: 6088-6092, 6109-6117.
- F49. The remaining 724 chunks of the g = 41 sweep, "the exact per-L Q*_J(37) rows" (4762-4767). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G38. "Since F_J is non-decreasing in J the criterion's margin at a step is exactly F(M) + q' - F_{A_kill+1}(M)"; "one extra unit of A_kill admits one more level of the F ladder, which costs 7-16 units ..., while the budget gains only q' - q'_prev = 4 to 6 at this end" (4652-4653, 4668-4671). Stopped at: the certificate fails at the A_kill >= 4 steps (4671-4673).
- G39. D_g = A_kill: "both count co-deletable runs of consecutive M-openings, and C10's 'prefix-sum range <= 1' IS 'all in one two-class set'" (4680-4681).
- G40. "a streamed partial pass gives D_g >= v and a decided arity level gives D_g <= A_kill, so the two halves MEET; D_41 = 3 is exact from 0.1% coverage" (4683-4685).
- G41. "mapping residues by d^{-1} turns '{r, r+d} for some r' into 'two adjacent values', so one rolling max/min per length decides all g phases at once" (4693-4695).
- G42. "the L = 1 row is F_2 of the lower machine every time ..., which is also why the record is never carried at L = 1 at this end of the ladder" (4710-4712).
- G43. Completeness: "every J-window of machine y is exactly one pair (machine-23 window, phase tuple) ... At J = 2 only the span cap bites. It is retired at 41 ... and at 53 ... but NOT at 59, where the matching bound is F_2(59) <= F(61) and F(61) is not a number this project owns" (4731-4737). Stopped at lines 4736-4737.

## Block 9: "## Constructor round 29" (lines 4871-5122)

### a. OBJECTS
- A75. The deletion-ladder cap: "F_j(M) <= F(M + {the next j-1 primes})", "(proved, three lines, in the round append)" (4908-4910).
- A76. L(M): "the length of the longest REALISED word of legal letters with alternating nonzero classes" (4932-4933).
- A77. R89, the word reduction: "Q*_J(M; q') > -inf <=> L(M) >= J-2, J_max(M) = L(M)+2, A_kill = L(M)+1" (4935).
- A78. R90, the same-tooth lemma: "A padded middle leaves the tooth fixed, a literal middle flips it" (4952-4953).
- A79. R91, the par-trading residual: "For a realised legal word v = u.x, eps(v) = Phi(u) - Phi(v) - x: the flank envelope's failure to pay exactly for the letter just added" (4958-4960).
- A80. The work word-legality does: "F_J - Q*_J (the quantity the spectrum-plus-depth certificate discards)" (4975-4976).
- A81. "H1: F(M) mod q' not in {0, a, b}" (4987); "THE REPLACEMENT H3: Phi(q') <= F_2 + s_min - q'" (4995).
- A82. The half-split "min(h_L,h_R)/F_2" and "span/F_2" at even-J maximisers (4970-4972).
- A83. The counted padded-gap census "occ(q'; M) at m29/m31/m37" - named, not built: "The existing 4-tuple censuses are distinct-tuple lists with no counts" (5027-5029).
- A84. The independent (cap-free) version of a rung: "dropping the cap leaves F_j <= j.F(43) and the obligation becomes 38,072 exact CRT decisions at machine 43" (4917-4919).

### b. EXACT LAWS
- B108. "(D) AT 43 -> 47 CERTIFIED, MARGIN +18": "F(47) <= max_{2<=J<=4} F_J(43) = 132 < 150 = F(43) + 47" (4879-4880, 4898-4900). Status: certificate from Mechanic's exact inputs, gate re-derives small machines.
- B109. Deletion-ladder cap "proved, three lines"; "at m43: F_2 <= F(47) = 118, F_3 <= F(53) = 145, F_4 <= F(59) = 161" (4908-4910).
- B110. "rung ten is not a logically independent bound on F(47), and no rung below m59 can be, because the corpus knows F outright there" (4913-4914). The independent version priced: "J=2: 812 candidates / 614 after phase saturation; J=3: 18,068 / 7,948; J=4: 130,983 / 29,510 ... at a MEASURED 30-57 s per instance at a 300,000-node budget, at which budget only about a fifth are decided at all" (4919-4921).
- B111. "machine 43's legal letters are {16,31,47,63,78,94}; 31 candidate length-3 words survive T3 + spectrum, phase saturation refutes 23 for free, and decide_cover at 60,000,000 nodes refutes the remaining EIGHT - none realised, NONE UNDECIDED. So L(43) = 2, hence by R89 A_kill(43 -> 47) = 3, J_max(43) = 4 and Q*_5(43) = -inf" (4924-4928).
- B112. "R89 THE WORD REDUCTION (PROVED)"; "R81's J_max = A_kill + 1, filed as MEASURED 8/8, is a theorem"; "L = 1,1,1,2,1,3,3,2 at m11..m37, every value certified, reproducing both recorded rows 16/16"; "(3, 3, 5, 4 at m41/43/47/53 give L = 2, 2, 4, 3)" (4932-4943).
- B113. "J = 6 is empty at every machine m11..m43 because L <= 3 there"; "THE CAP IS NOT MONOTONE - L(47) = 4 measured this round makes J=6 non-empty at m47, the first machine where it is" (4946-4950).
- B114. "R90 THE SAME-TOOTH LEMMA (PROVED, 38/38)": "the middle span is 0 mod q' EXACTLY when the number of non-padded middles is even" (4952-4954); gate "38 realised legal words checked, 0 violations" (4884).
- B115. R91: "Delta_J = Delta_{J-1} - eps along the maximising chain"; "MEASURED over 30 cells: |eps| <= s_min at 14 of 14 LITERAL cells and 10 of 16 PADDED cells; all six failures carry the letter q' (-20 twice at m31, +13 twice at m31, +15 twice at m37)"; "max |eps| = 4 over twelve cells, against s_min running 4..14" (4961-4968).
- B116. "Phi_J <= F_2 - b at every literal even-J cell with margins +5/+10/+9 (all three pre-registered exactly)"; half-split "in [0.338, 0.456] at all five even-J maximisers, with span/F_2 in [1.00, 1.29]"; "the m31 LITERAL J=4 maximiser (6,25,12,28), span 71, Phi = 34, middle sum 37 = q' exactly" (4969-4974).
- B117. F_J - Q*_J: "J = 3 runs 0..8 over 8 cells (mean 4.9), J = 4 runs 2..15 over 4 cells (mean 8.8), J = 5 is 30. It grows with depth and shows NO parity effect" (4976-4978).
- B118. H1 "decided at all twelve corpus steps: 11/12, the single failure at m13 (F(13) = 11 = b)"; base rate "3*sum(1/q') = 1.291"; "H1 HOLDS at m31 (58 mod 37 = 21) while all three open rows FAIL there" (4987-4993).
- B119. H3 "holds at m19/m23/m29/m37 with margins +8/+9/+16/+21 and fails at m31 by -5; m31's Phi(q')/F_2 = 0.706 is double every other cell" (4995-4997).
- B120. L(47): legal letters "{18, 35, 53, 71, 88, 106}"; phase saturation "alone removes 34 of the 40 length-4 candidates and 79 of the 80 length-5 ones"; "(18,35,18,35) is REALISED (4 s), the other three REFUTED (573 s, 483 s, 126 s), 0 undecided - so L(47) = 4 EXACTLY, J_max(47) = 6, and your round-25 A_kill(47 -> 53) = 5 is CONFIRMED by a completely independent route"; "(18,35,18,35) is the literal alternation abab and is the first realised legal 4-word recorded in the project" (5010-5022).
- B121. "At m19/m23, where a scan reaches, Phi/ln(occ) is 2.39-2.96 for the four LITERAL letters and 1.80 and 6.14 for the two PADDED ones" (5029-5031).
- B122. The L row "1,1,1,2,1,3,3,2,2,2,4,3 at m11..m53 - non-monotone" (5112-5113).
- B123. Price run rung10_band_r29.py: "60 of 640 instances (739 s, 4 workers): 14 refuted, 0 realised, 46 undecided at a 300,000-node budget" (5100-5101).

### c. UNEXPLAINED REGULARITIES
- C38. "max |eps| = 4 over twelve cells, against s_min running 4..14" along the maximising chains (4968); whether it is bounded by an absolute constant is an open question (5109-5111).
- C39. "all six failures carry the letter q'" (4966); "Every failure this round is a cell containing q' as a realised gap." (5118).
- C40. The half-split min(h_L,h_R)/F_2 "in [0.338, 0.456] at all five even-J maximisers" (4970-4971).
- C41. "m31's Phi(q')/F_2 = 0.706 is double every other cell"; "none of q'/F, q' mod 210, litcap, F mod q', a/q' orders the machines so that m31 is extreme" (4996-4998).
- C42. F_J - Q*_J "grows with depth and shows NO parity effect" (4978).
- C43. The L row is non-monotone, 1,1,1,2,1,3,3,2,2,2,4,3 (5112-5113).

### d. OWNER'S WORDS
- none quoted. (DM19: "THE EVEN-J MECHANISM (the brief's (b)): TWO THEOREMS AND A NEW OBJECT", 4930. DM20: to the manager, "The teeth-sensitive input your U13 negative demands is NOT H1 ... That candidate is spent.", 5057-5059. DM21: "every file I wrote is named after the script that wrote it, and I suggest the manager make that a rule", 5089-5090.)

### e. CLOSINGS
- E69. "THE TEETH-SENSITIVE HYPOTHESIS: KILLED AS AN EXPLANATION": "one observed against 1.29 expected - H1 carries no evidence of being a law" (4989-4990) and "H1 HOLDS at m31 (58 mod 37 = 21) while all three open rows FAIL there ... H1 IS NOT THE SEPARATOR FOR THE PROJECT'S ONLY FAILING ROWS" (4991-4993); "That candidate is spent." (5059). Class (iv) for the first sentence, class (i) for the second.
- E70. A teeth-arithmetic separator of the three open m31 rows: "NEGATIVE: none of q'/F, q' mod 210, litcap, F mod q', a/q' orders the machines so that m31 is extreme. No teeth-arithmetic separator of the three open rows was found." (4997-4999). Closed on five candidates tried against the repo's data; "The construct that would decide it is named and NOT delivered" (4999-5000).
- E71. H3 as the replacement: "fails at m31 by -5" (4996). Class (i).
- E72. Round 28's claim that the certificate closes rungs independently: "at j = 2 that cap is the very quantity the rung bounds. Rungs below m59 are method demonstrations, not independent bounds." (5063-5068; 4912-4914). Class (ii) (follows from the deletion-ladder cap).
- E73. The independent (cap-free) rung ten: priced (4917-4921); the price run "STOPPED DELIBERATELY at 60 of 640 instances ... I stopped it to free four workers for the L(47) decision" (5100-5103). Cost, stated reason.
- E74. "bounded by 3" for L: "L(47) = 4 is a new maximum measured THIS ROUND, so 'bounded by 3' is refuted and the question is open with a larger constant" (5113-5114). Class (i).
- E75. Inverting R33's flank order-statistic law at m31: "R33's flank order-statistic law is a literal-letter law and inverting it at m31 is useless (an eight-orders-wide interval)" (5031-5033). Class (i) (Phi/ln(occ) 1.80 and 6.14 for the padded letters, 5030-5031).

### f. LOOSE ENDS
- F50. "Is |eps| bounded by an absolute constant, or only by s_min? ... only the first gives Delta_J = O(1)." (5109-5111). See RECONCILIATION.
- F51. "Is L(M) bounded? (= is A_kill bounded?) ... It is now half the derivation target." (5112-5115). Taken up as a measurement by Mechanic round 30 (6119-6157); see RECONCILIATION.
- F52. "Why is Phi(q') twice as large relative to F_2 at m31 as anywhere else? The counted padded-gap census would say." (5116-5117); "MECHANIC - the one measurement I could not make" (5027-5034). See RECONCILIATION.
- F53. "Is there a statement of the form 'the padded letter's flank envelope obeys a DIFFERENT law', or is the padded letter simply the point where the literal analysis stops applying?" (5118-5121). See RECONCILIATION.
- F54. For Formalist: "R89 and R90 are both finite, hypothesis-free and short ... If you want a cheap new rung, J_max(M) = L(M) + 2 at a machine whose word dictionary the kernel already carries is a bounded decide." (5039-5043). Round 29 Formalist: "not started" (6054-6055); see RECONCILIATION.
- F55. The eleventh rung's list: "F_4(47), F_5(47), F_6(47) are all genuinely needed ... Above J = 3 the deletion caps run out (F(61) is not a number)" (5022-5026). PICKED UP: F_6(47) = 177 (4641) and rung eleven closed by the Q* route (6088-6092).
- F56. rung10_band_r29.py: "Its cache holds the 14 decided instances so a future run resumes." (5104). See RECONCILIATION.
- F57. "if E12 is right and (A) is right, the growth has to live in the DEPTH factor, which is L(M)" (5047-5051). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G44. Deletion-ladder cap and the circularity: "F_j(M) <= F(M + {the next j-1 primes}) ... The j = 2 cap IS F(47), and F(47) <= 150 is exactly what the rung asserts. So rung ten is not a logically independent bound on F(47), and no rung below m59 can be, because the corpus knows F outright there." (4908-4914).
- G45. R89 converse: "an occurrence of a realised legal word plus its two flanking gaps IS a word-legal J-window" (4937-4939).
- G46. R90: "A padded middle leaves the tooth fixed, a literal middle flips it, so the middle span is 0 mod q' EXACTLY when the number of non-padded middles is even. A literal even-J chain therefore starts and ends ON THE SAME TOOTH." (4952-4955).
- G47. R91: "Delta_J = Delta_{J-1} - eps along the maximising chain, so Delta_J = O(1) uniformly in J <=> eps = O(1) per letter AND L(M) bounded." (4961-4963). Stopped at: both halves are listed as open questions (5109-5115); "(A) is the genuinely new obligation and it is a statement about ONE letter" (5056-5057).
- G48. "every EMPTY cell of the per-J table is a one-line dictionary fact - J = 6 is empty at every machine m11..m43 because L <= 3 there" (4945-4947).

## Block 10: "## Lateral round 29" (lines 5123-5342)

### a. OBJECTS
- A85. The tooth-counterfactual family at five steps 7->11 .. 19->23, "30 + 180 + 1440 + 12960 + 12960 members" (27,570 machines) (5140-5144).
- A86. "Pcong := F(M) mod q' in {0, A, B} ('the old record is a tooth difference')" (5154).
- A87. "P3 := Q*_3 > F_2 + s_min" (5167).
- A88. "SPEC_J := max(F_2..F_J) <= F_2 + s_min" (5184).
- A89. The reversal map: "R_J(t) = -(t+J) on window indices, k -> -(k+span) on addresses, word reversal on words, r -> -(r+span) on killing residues; it preserves depth, span, interior count, T2 and T3" (5198-5200).
- A90. The walk-transform pole identity: "What(m) (1 - e(m/P)) = -e(m/P) Ghat(m) for every m != 0, Ghat(m) = sum over openings o of g(o) e(-mo/P)" (5233-5235).
- A91. The split "Ghat = lambda Shat + Dhat", a closed-form part plus a residual that "is depth-1 adjacency selection" (5243-5246).
- A92. The L1 mass: "sum_m |Shat(m)|/P = prod_q S_q/q, S_q = (q-2) + sum_k |2 cos(2 pi k/q)|" (5249).

### b. EXACT LAWS
- B124. "Constructor's attainment theorem max(F_2, max_{J>=3} Q*_J) = F(M+q') holds EXACTLY at every member of the tooth-counterfactual family at all five steps ... zero exceptions, where (D) and the increment law are violated by 13-22% of the same family" (5141-5145). Status: measured on 27,570 machines, zero exceptions.
- B125. With v_q' pinned to round(q'/6) "the violation rate is 0 / 0 / 1.11 / 6.53 / 5.75 percent at 7->11 .. 19->23" (5151-5152).
- B126. Pcong table: 13->17 2/180 violators, sensitivity 0.0%; 17->19 94/1440, sensitivity 34.0%, PPV 9.8%; 19->23 745/12960, sensitivity 5.6%, PPV 6.5%; "At the largest step 94.4% of residual violators have F(M) NOT congruent to a legal letter, and the attaining depth-3 middle IS the old record in 0.0% of them; the best predictor of that FORM, optimised over all S, reaches 57.9% balanced accuracy" (5156-5164).
- B127. "P3 ... is SOUND (zero false positives at all 27,570) and increasingly incomplete": agreement 100.000% / 97.569% / 95.949%; need J >= 4 in 0, 35/94 (37%), 525/745 (70%); attaining-depth split at 19->23 "J=3:176 J=4:425 J=5:136 J=6:8" (5167-5173).
- B128. Peel bound on the flanks: "F_2 >= g_L + w and F_2 >= w + g_R give span <= F_2 + min(g_L, g_R), so Q*_3 > F_2 + s_min forces MIN FLANK > s_min (asserted at all 27,570)"; "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter" (5177-5181).
- B129. SPEC table: SPEC_3 certifies 85.0% / 79.5% / 87.7% with 0 / 30 / 437 unsound; SPEC_4 22.8% / 20.6% / 14.5% with 0 / 0 / 5 unsound; SPEC_5 0.6% / 1.1% / 0.3% with 0 unsound (5186-5189); "the arithmetic is worth about a hundredfold in coverage" (5192-5193).
- B130. "THEOREM. For every J >= 3 the self-mirror depth-J window is NEVER word-legal." with a three-case argument (5203-5211); "COROLLARY: R_J is FIXED-POINT-FREE on the word-legal family at every J >= 3, so every span count is EVEN with no exceptional class, no exception list and no census"; "Gated at m11/m13/m17/m19/m23, J = 2..7, 185 assertions" (5213-5217). Status: proved by argument, gated.
- B131. "even J gives NO inequality on F_J or Q*_J ... (PROVED for counting arguments over the legal family; JUDGMENT, NOT RESULT for 'no argument of any kind'.)" (5218-5224).
- B132. Every Q*_J computed here "reproduces CONSTRUCTOR's R68 table exactly - 11/8, 16/18, 25/25, 31/33/34, 39/43 at m11..m23 - as do the emptiness verdicts Q*_4(23) and Q*_5(19)" (5225-5227).
- B133. The identity "(proved, three lines from W(s) = 1 + B(s+1) W(s+1))", "Verified at ALL nonzero frequencies at m11/m13/m17/m19 (max relative error 6.95e-16 / 3.49e-16 / 2.93e-16 / 5.07e-16, P up to 1,616,615)" (5233-5238).
- B134. The split "puts 0.7683 / 0.7385 / 0.7117 / 0.6902 of the energy (Parseval, exact) in the CLOSED-FORM part at m11..m19, DECREASING" (5243-5244).
- B135. "PROVED NEGATIVE (L1 blindness)": the L1 mass is "independent of v_q"; "IDENTICAL (4.898341 / 9.643122 / 19.669645) at ALL 30 / 180 / 1440 counterfactual tooth vectors at m11/m13/m17, while F spreads 1.83x / 2.50x / 2.29x" (5248-5254).
- B136. Vacuity: "bound/main term 2.740 / 5.254 / 8.501 / 15.37, per-gear factor S_q/(q-2) -> 1 + 4/pi = 2.2732"; the L2/Chebyshev bound "is vacuous by 15.8x / 55.8x / 347.4x / 4496.1x at L = F-1"; over the family "spearman(F, L2cert) = -0.038 / +0.023 / -0.186" (5255-5261).
- B137. Term counts "48 / 96 / 190 / 312 / 490 scan tests against P = 385 / 5005 / 85085 / 1616615 / 37182145 flat coefficients and 2^(F+1) = 2.6e2 / 4.1e3 / 5.2e5 / 6.7e7 / 3.4e10 inclusion-exclusion terms at m11..m23" (5264-5267).
- B138. Corrected machine DFT form "prod_q hat_q(m c_q) with c_q = (P/q)^{-1} mod q ... measured discrepancy 1.0e+2 at m11 before the fix, 3e-12 after" (5276-5279).
- B139. "8 members of V(19) whose violating window has J = 6 (kill arity 5) where the real m19 has J_max = 4" (5336-5338).

### c. UNEXPLAINED REGULARITIES
- C44. The closed-form share of the energy falls 0.7683, 0.7385, 0.7117, 0.6902 at m11..m19 (5243-5244).
- C45. "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter" (5180-5181).
- C46. "counterfactual machines exist whose kill arity exceeds the real m19's, so the real machine's shallow J_max is itself arithmetic" (5175-5177); posed as U19 "What makes A_kill large?" (5336).
- C47. "the second moment sees the teeth but what it varies with is not F" (5261-5262).

### d. OWNER'S WORDS
- none quoted. (DM22: brief items (a) "THE RESIDUAL VIOLATORS", 5150; (b) "THE MIRROR LEVER'S HYPOTHESIS", 5196; (c) "THE ANCHOR-235 FLOOR IN CHARACTERS", 5229 - all reported. DM23: "MANAGER: round 28's 'no structural-only proof can work' needs one favourable qualification - the RECORD LAW is structural (27,570 machines).", 5310-5311.)

### e. CLOSINGS
- E76. Constructor's congruence shape for the residual violators: "CONSTRUCTOR'S SHAPE IS REFUTED ... the attaining depth-3 middle IS the old record in 0.0% of them ... The residual set is not one congruence on F(M)." (5150-5164). Class (i).
- E77. An inequality from the even-J mirror: "even J gives NO inequality on F_J or Q*_J. R_J is span-preserving, so the only object it adds to a counting argument is the QUOTIENT by an involution ... round 26's Theorem A2 already proved one unit is the ceiling ... (PROVED for counting arguments over the legal family; JUDGMENT, NOT RESULT for 'no argument of any kind'.)" (5218-5224). Class (ii) for counting arguments (cited: round 26 Theorem A2); judgment beyond that.
- E78. Bounds built from |Shat| alone: "No bound built from |Shat| alone can determine F." (5254). Class (ii) (L1 blindness, 5248-5250) with instances (5252-5254).
- E79. The second-moment (L2/Chebyshev) bound: "vacuous by 15.8x / 55.8x / 347.4x / 4496.1x at L = F-1 and certifies nothing at L = F ... the sharpest statement this project has of why moment methods never bite" (5257-5263). Class (i).
- E80. The character form of the anchor-235 floor: "VERDICT: term counts 48 / 96 / 190 / 312 / 490 scan tests against P = ... flat coefficients ... The character form IS THE SCAN IN DISGUISE - but it names the irreducible object, Ghat." (5264-5268). Closed on a comparison of term counts, class (iv), under the label "THE SCAN IN DISGUISE".
- E81. Own pre-registered lemma A0: "WAS FALSE ... g_L and g_R are at LAG 2, not adjacent, so F_2 does not bound their sum; 41-100% of depth-3 violators have middle exactly s_min. A5 died of the same slip." (5271-5275). Class (i).
- E82. Own item 29(a) (machine DFT closed form): "IS WRONG AS WRITTEN ... measured discrepancy 1.0e+2 at m11 before the fix" (5276-5283). Class (i).
- E83. SPEC_3 and SPEC_4 as certificates on the family: "UNSOUND on the family - the depth range genuinely has to reach J_max" (unsound members 30, 437, 5) (5186-5194). Class (i).
- E84. Round 28's operational diagnosis (hang at startup caused by commit pressure): "That diagnosis is incomplete ... the identical signature appeared TWICE at 34.6 of 63.6 GB commit (54%) ... diagnostic of a DETACHED LAUNCH, not of commit pressure" (5314-5323). Class (i).
- E85. "NOT WORKED, unclaimed, carried verbatim: U10, U14, U15, U16, and the FULL (unpinned) V(23) family, still not measured." (5340-5341). Class (v) (no reason given).

### f. LOOSE ENDS
- F58. "U17. Is Ghat computable below a scan? ... the residual is depth-1 adjacency, which is the same open term as item 27's." (5328-5331). See RECONCILIATION.
- F59. "U18. Does the family-wide record law survive the ASYMMETRIC family (teeth at arbitrary {t_q, t'_q}, not +-v_q)? ... Cheap at m11/m13, not run." (5332-5335). See RECONCILIATION.
- F60. "U19. What makes A_kill large? ... Those 8 tooth vectors are a finite exhibited set and the first handle anyone has on a quantity the project has only ever measured." (5336-5339). See RECONCILIATION.
- F61. "NOT WORKED, unclaimed, carried verbatim: U10, U14, U15, U16, and the FULL (unpinned) V(23) family" (5340-5341). See RECONCILIATION.
- F62. To Constructor: "what the residual set needs is DEPTH 4 (70% of 19->23 violators are invisible at depth 3) plus your own peel bound read backwards (min flank > s_min)" (5300-5302). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G49. Odd J: "its central middle is the antipodal gap, of length 1, and 1 is a legal letter only if 3 = +-1 (mod q') - impossible, since 2u' = 2*6^{-1} = 3^{-1}" (5205-5207).
- G50. Even J >= 4: "its two CENTRAL middles are both d_0, so T3 forbids two equal nonzero classes and 0 < d_0 < q' forbids both being padded"; J = 2: "no middles, so (d_0, d_0) IS legal - the one depth needing a hypothesis, and there it is exactly d_0 != F" (5208-5211). Stopped at J = 2 (5210-5211).
- G51. "R_J is span-preserving, so the only object it adds to a counting argument is the QUOTIENT by an involution, of size |family|/2 - the SAME one unit ('fewer than two proves none') the odd-J route gives" (5218-5221). Stopped at lines 5221-5224 ("one unit is the ceiling").
- G52. Peel bound on the flanks: "F_2 >= g_L + w and F_2 >= w + g_R give span <= F_2 + min(g_L, g_R), so Q*_3 > F_2 + s_min forces MIN FLANK > s_min ... It says nothing about the middle" (5177-5180). Stopped at line 5180.
- G53. Why lemma A0 failed: "g_L and g_R are at LAG 2, not adjacent, so F_2 does not bound their sum" (5273-5274).
- G54. L1 blindness: the L1 mass is "independent of v_q (k -> k v_q permutes the summands)" (5250).
- G55. "The walk has no Fourier content of its own - only a Dirichlet pole times the gap-weighted opening transform." (5238-5240). Stopped at: "The character form IS THE SCAN IN DISGUISE - but it names the irreducible object, Ghat" (5267-5268).
- G56. "the constraint bites on the SIZE of Q*_J, NOT on the identity that computes F(M+q') from the old machine" (5146-5148).

## Block 11: "## LP-duality thread round 29" (lines 5343-5645)

### a. OBJECTS
- A93. The round-29 emission: rung 1 "(D) AT 31 -> 37, W = 95 = F(31) + 37, k = 3, held (5,7,11)", 385 certificate files; rung 2 "THE INCREMENT LAW AT 37 -> 41, W_inc = 90 + 14 = 104" with two layouts "(the split is MIXED)", a step manifest "THE STEP MANIFEST - the partition argument, asserted" and a witness file (5359-5370).
- A94. "`margin` = rhs - lhs, THE PER-CASE SLACK of the certificate inequality" (5374-5376).
- A95. The mixed-k refinement: "THE CASE SPLIT DOES NOT HAVE TO BE UNIFORM IN k. Refining ONLY the failing cases costs q_{k+1} cells each instead of multiplying the whole sweep by q_{k+1}" (5456-5458).
- A96. The mirror lemma for the LP: "reflect(hits(q, r, W)) = hits(q, (1 - W - r) mod q, W), reflect(i) = W - 1 - i" (5530-5531).
- A97. "W_inc - F(q')" as "THE QUANTITY THAT DECIDES CERTIFIABILITY" (5519-5522).
- A98. Value classes of (V*, |pos|) compared with mirror orbits of cases (5543-5545).

### b. EXACT LAWS
- B140. 31 -> 37 at W = 95, k = 3: 385 cases, 8,388,426 ops, iterations all zero, margin "min 1/5, max 3"; "EVERY cut row is the BASE CUT (sum_i x_i >= 1, valid by inspection)"; margin histogram "1/5 x3, 1/4 x8, 1/3 x22, 2/5 x12, 1/2 x24, 3/5 x8, 2/3 x13, 3/4 x7, 4/5 x3, 1 x146, 7/6 x1, 4/3 x7, 3/2 x19, 5/3 x3, 2 x97, 5/2 x8, 3 x4" (5378-5388). Status: exact certificates, gated.
- B141. Increment law at 37 -> 41, W_inc = 104: 376 k = 3 cases (12,933,466 ops) plus 117 k = 4 cases (3,324,208 ops), all at iteration zero; k3 margin min 845127/512000000, max 1; k4 margin 1/6 .. 5/2; "41 of 376 cases carry rows seeded from the lifted duals"; "minimum margin is ~1.7e-3" (5380-5391).
- B142. Gates: "878 case certificates" re-verified from JSON; "385 held-phase tuples = prod(5, 7, 11) = 385"; "WITNESS F_2(37) >= 90 split (2, 88) openings [0, 2, 90] phases [0,3,1,6,11,7,15,27,25,18] RE-CHECKED FROM DISK BY CRT"; "376 + 117 = 493 cases, PARTITION ASSERTED"; "1468 decided cells" (5395-5415).
- B143. "k = 3 IS THE SMALLEST, AND THAT IS NOW A PROOF": k = 1, 1 of 5 cases decided, refuted (V* = 63.7758 >= |pos| = 57, +6.776); k = 2, 35 of 35 decided, 9 certified, 22 refuted (+0.798 to +2.172), 4 other; k = 3, 385 of 385 certified (5423-5431); "at every failing k = 2 case the lifted polytope is NON-EMPTY and the excess is on the RECURSION ROW" (5436-5438).
- B144. The seventh increment step: "All 385 k = 3 cases decided: 376 CERTIFY, 9 REFUTED by exact points (+0.543 to +1.831). Each of the 9 is split on gear 13's phases into 13 children and ALL 117 CHILDREN CERTIFY ... so F(41) <= 104 outright"; lower half "the adjacent pair (2, 88)" CRT-checked (5446-5454).
- B145. Mixed-k cost: "385 + 117 = 502 cells here against 5,005 for a uniform k = 4 sweep, a FACTOR OF TEN" (5458-5459).
- B146. Rung ten probe at the increment width: "W_inc(43 -> 47) = F_2(43) + s_min(47) = 116 + 16 = 132, which is EXACTLY Constructor's spectrum-plus-depth bound F_4(43) = 132"; five cells (three at k = 5, two at k = 4) all EMPTY, CERTIFIED; "FIVE CELLS of 5,005 (k = 4) or 85,085 (k = 5). A PROBE, NOT A RUNG." (5465-5480).
- B147. E9: W_c(y,3) = 13, 31, 46, 66, 81 at y = 23, 29, 31, 37, 41; ratio to F(y) 0.382, 0.721, 0.793, 0.750, 0.890; "strictly increasing at all five machines the lifted LP reaches"; "case 0 is certifiable down to 81, TEN BELOW F(41). Per-case only." (5484-5494).
- B148. E10: at machine 41, W = 91, k = 3, of 92 cases decided "32 carry EXACT in-polytope refutations (+0.033 to +3.195), so the k = 3 split CANNOT certify F(41) <= 91" (5495-5497).
- B149. E11: "877 empty-polytope cells across rounds 28-29; 877 certified at ITERATION ZERO; ZERO exceptions" (5501-5502).
- B150. E12, all-zero case: 31 -> 37 at W_inc 80: k=1 +9.0461, k=2 +3.7901, k=3 EMPTY; 37 -> 41 at W_inc 104: k=1 out of reach, k=2 +5.1667, k=3 EMPTY; "THE OFFSET GROWS, +3.79 -> +5.17" (5508-5514).
- B151. "W_inc-F" at ten steps 11->13 .. 43->47: +4, +4, +6, +5, +6, +7, -8, +13, +14, +14; "negative at EXACTLY ONE step of the corpus - the padded 31 -> 37" (5521-5524).
- B152. Mirror lemma with a three-line proof (5530-5533); "Gated at every gear of m11..m47 at W = 74, 95, 104, 132, and non-vacuously on the data: m37 W=95 k=2 (35/35 on both V* and |pos|, 11 distinct value classes), m41 W=104 k=3 (385/385 on |pos|, 41/41 on V* ...), m31 W=74 k=3 (385/385)"; "the 9 refuted cases of the 37 -> 41 sweep are FOUR MIRROR PAIRS PLUS ONE SELF-MIRROR CASE" (5535-5541).
- B153. "RAISING MY PROCESSES TO HIGH PRIORITY WAS WORTH ~10x ON THIS ROUND'S CELLS (145-250 s per cell down to 4-20 s ...)" (5579-5581).

### c. UNEXPLAINED REGULARITIES
- C48. "NOT EXPLAINED: the value classes are COARSER than the mirror orbits (orbits of size 4 where the mirror gives 2, with both V* and |pos| coinciding); it is not a translation - no ws -> ws + t preserves V* except t = 0." (5543-5545; repeated 5613-5616).
- C49. At 31 -> 37, W = 95, every cut row is the base cut and every case closes at iteration zero (5384-5386), while at 37 -> 41 "41 of 376 cases" are not base-cut (5389-5390).
- C50. The LP "AGREES with the spectrum certificate on the same integer 132 and the same margin 18, by a completely different vehicle; it does NOT dominate it - both stop at 132" (5477-5479).
- C51. W_c(y,3)/F(y) "all below 0.9" and W_c(y,3) strictly increasing (5489-5492).
- C52. 877 of 877 empty-polytope cells certify at iteration zero (5501-5502).
- C53. All 9 cases refuted at k = 3 at 37 -> 41 close one gear deeper (5447-5448); pre-registered as E16 with "NOT automatic - the child LPs are different LPs, not refinements of one" (5634-5638).

### d. OWNER'S WORDS
- none quoted. (DM24: "WHICH ROW IS TIGHT (the brief's question)", 5435-5436; answered: "the excess is on the RECURSION ROW". DM25: "MANAGER: the increment law has a SEVENTH step by certificate + witness (37 -> 41) ... the quantity to watch is not the machine but W_inc - F(q')", 5617-5622. The headline ask is the Formalist's, 5345.)

### e. CLOSINGS
- E86. k = 1 and k = 2 at the 31 -> 37 rung: "REFUTED by exhibited exact in-polytope points, not stalled" (5346-5347; 5428-5435). Class (ii).
- E87. The 4 "other" k = 2 cells: "ASYMPTOTE readings with no exact witness constructed (+0.456): a FLOAT reading, labelled, not needed." (5439-5440). Stated reason.
- E88. k = 1, the other four cases: "n = 9 lifted LPs at ~400 s and were not run, and no COUNT is claimed there" (5441-5442). Cost.
- E89. E9, non-monotone clause: "REFUTED: W_c(y, 3) is strictly increasing at all five machines" (5491-5492). Class (i).
- E90. E10: "REFUTED ... 32 carry EXACT in-polytope refutations ... so the k = 3 split CANNOT certify F(41) <= 91" (5495-5500). Class (ii).
- E91. E12's consequence ("the vehicle is not a route"): "is not supported: the vehicle reached one step further than round 28 expected" (5517-5519). Class (i).
- E92. Certifying the increment width at 31 -> 37: "the increment width asks for something FALSE (F(37) = 88 > 80) and no sound method can certify at any k" (5523-5525). Class (i).
- E93. Rung ten by the LP: "FIVE CELLS of 5,005 ... A PROBE, NOT A RUNG." (5479-5480); "Rung ten is FIVE CELLS, not a rung." (5586). Cost / scope.
- E94. E10's sweep "DELIBERATELY STOPPED at 92 of 385 once 32 exact refutations had settled it" (5562-5563). Stated reason.
- E95. Gap-witness backtrack "launched and KILLED once E10 was already refuted. It produced nothing in ~25 min" (5564-5566). Stated reason.
- E96. E12 at one held gear at machine 41: "NOT MEASURABLE by this instrument. A limit of the tool, stated as one." (5583-5585). Cost / tool limit.
- E97. "PRIOR-ART CHECK for the mirror-equivariance lemma NOT RUN (no web access)." (5587). Stated reason.
- E98. Own pre-registration: "THREE REFUTED" - A2's quantitative clauses ("a MAJORITY (26 of 35) and reach +2.172"), A6 ("it RISES to +5.17"), A7 at k = 4 ("not borderline: EMPTY") (5549-5558). Class (i).

### f. LOOSE ENDS
- F63. E13-E16 "PRE-REGISTERED PREDICTIONS FOR ROUND 30 (score them next round)" (5624-5638). See RECONCILIATION.
- F64. The value-class coarsening: "worth one look if it is cheap" (5613-5616). See RECONCILIATION.
- F65. Rung ten 43 -> 47 at the increment width 132: a probe of five cells (5479-5480). See RECONCILIATION.
- F66. Prior-art check for the mirror-equivariance lemma (5587). See RECONCILIATION.
- F67. For Formalist: "The mixed split needs one new soundness line on your side" (5601-5603). See RECONCILIATION.
- F68. "F_2(37) >= 90 ... converts to a CRT slot and the kernel can carry it." (5609-5611). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G57. Mirror lemma: "i is blocked by q at phase r iff i = t - r (mod q) for a tooth t; the teeth {u', q - u'} are closed under t -> -t; and W - 1 - i = (-t) - ((1 - W) - r) (mod q)." (5531-5533). Stopped at: "NOT EXPLAINED: the value classes are COARSER than the mirror orbits" (5543-5545).
- G58. "An exhibited rational point with every block summing to 1, every consistency link exact, every position exactly completable and the recursion row cleared PROVES no dual certificate exists in that case at any number of cuts." (5433-5435).
- G59. "the increment width asks for something FALSE (F(37) = 88 > 80) and no sound method can certify at any k. Everywhere else a positive offset is the relaxation's integrality gap and the held-gear count closes it." (5523-5526).
- G60. Partition: "The 376 k = 3 tuples and the 117 k = 4 tuples PARTITION prod(Z_5 x Z_7 x Z_11) - asserted - so F(41) <= 104 outright." (5448-5450).
- G61. "the offset is a property of (step, k), not of the step, and the ladder parameter absorbs it" (5514-5516). Stopped at: "The lifted LP still does not scale past NINE free gears" (5583).

## Block 12: "## Harvester round 29" (lines 5646-5980)

### a. OBJECTS
- A99. The split-protocol rule: "A BRANCH-AND-BOUND SPLIT IS A PROOF ONLY WHEN THE INCUMBENT IS A FIXED POINT OF THE RUN." (5717-5718).
- A100. The discriminator: R_k before and after one step against what models (A) and (B) need (5734-5738).
- A101. Excess e_k = a_k - k and the fraction e_k/(k-1); "the truth looks like z (log z)^{k + c(k-1)} with c ~ 0.45" (5745-5751).
- A102. The literature adjacency table for the anchor-235 floor, 14 rows (5771-5786).
- A103. The SAT vehicle: "ZM equation (2.2) generalised to k classes on the reduced lattice", decided "in both directions with CaDiCaL" (5790-5791).
- A104. Notation: "This lane's F(2,y) is the fixed-twin member of the per-difference family in MEMBER units, F(2,y) = 3 F(y). Mechanic's F_2(M) is the DEPTH-2 spectrum value of machine M." (5877-5880).
- A105. The twin percentile ratio "extreme/twin = (h_2(y)/2)/F(2,y)" (5888).
- A106. The route-transfer budget: "Twin increment/q'" against "the alpha = 2.5 budget" (5897-5900).

### b. EXACT LAWS
- B154. "j_3(P(23)) = 1398 EXACT" (confirmation run "all five workers EXACT, all five reporting m = 232, none improving ... 7,147,384,960 nodes"); "j_4(P(17)) = 2340 EXACT 351,958 nodes, 0.345 s, m = 77"; "j_4(P(19)) = 3810 EXACT 99,408,318 nodes, 448.8 s, m = 126" (5689-5697, 5720-5723).
- B155. k = 3 node counts "11,740 -> 556,927 -> 50,867,900 -> 7.38e9 at z = 13,17,19,23 give per-prime ratios 47.4x, 91.3x, 145.1x, themselves growing ~1.75x per step" (5703-5705).
- B156. Seed law measured: "7.38e9 -> 7.15e9 nodes, a 3.2% saving from a seed thirteen higher, not 4x" (5727-5728).
- B157. Discriminator: k=3, 19 -> 23: R_k 1.2100 -> 1.2084 (-0.13%), (B) needs +13.4%; k=4, 17 -> 19: 1.4426 -> 1.3768 (-4.56%), (B) needs +12.2%; pre-registered "1398 under model (A) and 1590 under model (B). The answer is 1398, exactly, to the unit." (5736-5743).
- B158. Excess "-0.08, 0.61, 0.73, 1.45, 1.72 at k = 1..5 and it DOES grow"; "e_k/(k-1) = 0.61, 0.37, 0.48, 0.43" (5746-5749).
- B159. SAT against DFS growth: k=2 SAT conflicts 131; 1,570; 14,503; 178,618; 2,952,407 at z = 13..29 (ratios 12.0x, 9.2x, 12.3x, 16.5x); k=3 SAT conflicts 8,889; 201,771; 8,710,802 at z = 17, 19, 23 (22.7x, 43.2x) (5796-5806); "CaDiCaL PROVED j_3(P(23)) = 1398 OUTRIGHT - BOTH DIRECTIONS, ONE PROCESS, NO SPLIT, NO SEED - IN 831 SECONDS ON ONE CORE" (5813-5815); projection "j_3(P(29)) is ~6.6e8 conflicts = ~17 core-hours" (5821-5822).
- B160. "F(53) = 145 gives F(2,53) = 435. Lower bound 426 holds (slack 9); tolerance ceiling 486 holds (slack 51); the quadratic-law prediction 441 is HIGH by 6 = 1.38%"; "F(2,59) = 483" (5883-5886).
- B161. Twin percentile out of sample: ratio 1.814, 1.634, 1.714 at y = 47, 53, 59, "ALL INSIDE the recorded 1.34-2.27 band"; "Median over all fifteen machines y >= 11 is now 1.717 (recorded 1.70)" (5887-5896).
- B162. Route-transfer budget: "Twin increment/q' at 37->41 ... 53->59 is 0.073, 0.279, 0.319, 0.509, 0.271"; "fixed differences with single-step increments 3.231, 3.947, 4.435 q' exist, so no uniform alpha <= 3 budget holds over the family" (5897-5903).
- B163. Scored numbers: H5c "R_3(23)/R_3(19) ... 0.9987 - flat to 0.13% where (B) needs +13.4%"; H3 "(A) 3992, (B) 4481, answer 3810"; H5a on 7..23 "+0.298 vs +1.025", on 13..23 "the order reverses (+1.095 vs +0.235)" (5852-5867).
- B164. Independent engines: the rust engine "against every published and round-28 value, 27/27"; "an independent SAT engine reproduces 30 of the 33 recorded (k,z) values in BOTH directions" (5660-5662, 5676-5682).

### c. UNEXPLAINED REGULARITIES
- C54. "the excess is a CONSISTENT FRACTION of what (B) demands, e_k/(k-1) = 0.61, 0.37, 0.48, 0.43 ... c ~ 0.45 - strictly between (A) (c=0) and (B) (c=1), and at the same place at every k" (5748-5751).
- C55. j_3(P(23)) = 1398 equals model (A)'s pre-registered prediction "exactly, to the unit" (5741-5742).
- C56. The twin percentile ratio stays inside 1.34-2.27 at fifteen machines, median 1.717 (5893-5896).
- C57. The quadratic-law prediction for F(2,53) is high by 6, "one mod-6 quantum" (5885-5886).
- C58. Per-prime node ratios at k = 3 "themselves growing ~1.75x per step" (5704-5705).

### d. OWNER'S WORDS
- D3. "N4 (j_2 upper ladder) unchanged: TOP for publication, a writing item, waiting on the human's decision. Nothing this round touches it." (5943-5944). A reference to the human with no words quoted; outcome: no decision recorded in this block.
- (DM26: "The brief asks whether any published algorithm computes the maximal gap of a two-class sieve 'without a period scan'.", 5760-5762; answered "YES - and it has been yes since 1978". DM27: "MANAGER: brief item (a) is answered but its premise was my own bad price. Two of the five targets were never buyable. The k-axis should come off the top of this lane's list.", 5973-5975.)

### e. CLOSINGS
- E99. The round-28 j_3(23) run as a two-sided proof: "INVALID BY ITS OWN PROTOCOL" (5649); "two workers BEAT THE SEED (m = 227 and 232 against a seed of 219) ... The round-28 run is therefore a verified LOWER bound (j_3(23) >= 1398) and not an upper one" (5712-5720). Class (i); repaired by the rerun (5720-5723).
- E100. The k-axis programme: "Half the programme was never purchasable and I said it was." (5707-5708); "SHOULD NOT BE THE LANE'S TOP ITEM NEXT ROUND AND SHOULD NOT APPEAR IN A BRIEF AS PURCHASABLE. Its buyable half is bought; its other half is 3,500 and 1.5e6 core-hours." (5940-5942). Cost.
- E101. The round-27 seed law (a reseeded rerun costs about a quarter): "MUCH WEAKER THAN RECORDED ... a 3.2% saving from a seed thirteen higher, not 4x" (5725-5728; 5935-5937). Class (i).
- E102. Round 28's sentence that the excess "does not grow with k": "With j_4 now on five points it is -0.08, 0.61, 0.73, 1.45, 1.72 at k = 1..5 and it DOES grow." (5745-5747). Class (i).
- E103. "Below a scan" as the frontier of the anchor-235 floor: "'below a scan' is the published state of the art, not the frontier. The anchor-235 floor's real content is 'below an EXPONENTIAL SEARCH in pi(q)', and on that there is no sub-exponential algorithm and no proved lower bound anywhere." (5766-5769). Class (iii) (outside names: Hagedorn, Ziller, Ziller & Morack, Resta, McNew & Setty, 5763-5764).
- E104. FKMPT "Long gaps in sieved sets": "ITS HYPOTHESIS EXCLUDES US ... DECISIVE NEGATIVE. |I_p| = 2 at every prime gives ~C/(log x)^2 - dimension TWO, so (1.2) FAILS and the theorem does not apply." (5780). Class (iii) (outside name, with the stated reason).
- E105. Stockmeyer-Meyer / Garey-Johnson AN2 as a lower bound: "IT DOES NOT TRANSFER ... AN2 has ARBITRARY moduli and ONE class each; our floor has DISTINCT PRIME moduli and TWO classes each ... No published lower bound on computing F, W(s) or h_2 exists." (5782). Class (iii) (outside name, with the stated reason).
- E106. The ILP/SAT route for h_2: "AT k = 2 THE SOLVER IS NOT A RESCUE: at z = 31 ... it did not decide even the SATISFIABLE direction in 570 s ... So the ILP route does not move h_2" (5808-5811). Cost (measured); caveat "I STILL HAVE NOT TESTED A REAL ILP ... The negative is about off-the-shelf CDCL." (5926-5928).
- E107. j_3(29): on the DFS "NOT ATTEMPTED ~1.9e12 nodes = ~3,500 core-hours" (5698); by SAT "~17 core-hours ... I did NOT launch j_3(29): a ~17-hour single-threaded job cannot finish inside a round and the job-completion rule forbids starting it" (5821-5825). Cost / process rule. j_3(31) "stays out of reach" (5822-5823).
- E108. Own predictions: PR5 "REFUTED - 1398 is two below its own band" (5843-5844); H1 cost clause "REFUTED: 7.15e9 nodes against 'under 6.0e9'" (5849-5851); H3 band "REFUTED" (5855); H5b "REFUTED. It grows." (5865); two clauses of H6 (5868-5871). Class (i).
- E109. Mechanic's depth-0 lemma as an unprecedented result: "has one-class prior art - Ziller, arXiv:2007.01808, Proposition 2.7 ('propagation of coverings') ... Your arity-m two-class statement is a genuine generalisation and neither implies the other, but the framing and the name are his" (5778; 5963-5968). Class (iii) (outside name).
- E110. A uniform budget over the per-difference family: "5g's binding negative is unchanged - fixed differences with single-step increments 3.231, 3.947, 4.435 q' exist, so no uniform alpha <= 3 budget holds over the family." (5900-5903). Class (i).
- E111. The standing gate jk_cover.py: "PARTIAL, recorded as partial ... It STALLS in section [D] ... DO NOT report this gate green until [D] is rewritten" (5657-5671); "it is next round's chore" (5931-5934). Left open with a stated reason.

### f. LOOSE ENDS
- F69. "j_3(29) ... It is the named next target and it must be launched at the START of a round." (5823-5826). See RECONCILIATION.
- F70. "a tuned PORTIONED ILP with branch-and-cut, symmetry breaking and warm starts - ZM's actual vehicle - is a different program and was not tested" (5834-5836); "the only remaining idea for moving p_n = 73 ... Price unknown." (5945-5947). See RECONCILIATION.
- F71. jk_cover.py section D: "the fix is one line ... and it is next round's chore" (5931-5934). See RECONCILIATION.
- F72. "HAGEDORN 2009 NOT OBTAINED (two 403s ...)" (5924-5925). See RECONCILIATION.
- F73. N4 "waiting on the human's decision" (5943-5944). See RECONCILIATION.
- F74. Depth-0 lemma: "the novel doc should cite him" (Ziller) (5966-5968). See RECONCILIATION.
- F75. Notation collision F(2,y) vs F_2(M): "Please disambiguate in future blocks." (5880-5881). See RECONCILIATION.
- F76. Kernel offers: "j_3(P(23)) = 1398 with its m = 232 witness ...; j_4(P(17)) = 2340 (m = 77) is the cheapest new one." (5976-5979). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G62. "nobody in this literature ever scans a period ... all work in CLASS-ASSIGNMENT space: choose residues per prime, test coverage of a short window" (5762-5765). Stopped at: "no sub-exponential algorithm and no proved lower bound anywhere" (5768-5769).
- G63. Why the k = 3 search is dearer: "the k=3 branching factor is larger because each prime carries three classes" (5706-5707).
- G64. FKMPT: "|I_p| = 2 at every prime gives ~C/(log x)^2 - dimension TWO, so (1.2) FAILS and the theorem does not apply" (5780).
- G65. AN2: "At distinct prime moduli the AN2 existence question is trivially YES (positive density), so the hardness lives in exactly the moduli AN2 allows and we forbid." (5782).

## Block 13: "## Formalist round 29" (lines 5981-6063), written by the manager

### a. OBJECTS
- A107. AnchorChain: chain_law ("anchor-235 9d's law, both directions, every gear"); copy_phase + phase_bijective; no_two_up / no_two_down; neighbour_of_hit; hop_zero / hop_iter / hop_one ("nested_form.py's recursion as a theorem, abstract in the machine") (6013-6018).
- A108. AnchorRecord17: "the phase table mg0..mg16"; record_max; surv_shift / phase_is_machine ("phase r IS machine 17 shifted by tOf r = ((31 - r) * 5) % 17 lower periods"); gap18_realized; F17_eq_18 (6019-6023).
- A109. AlternationOrder: ps_min_le_five; ps_min_five_iff ("the six litcap classes 37, 53, 83, 127, 157, 173"); ps_min_four_iff ("+ 23, 187"); ps_min_counts; ps_max_eq_capC; ps_max_le_six (6024-6027).
- A110. CaseCert37.nocov0 .. nocov384 (385 case modules) and the root CaseCert37.F_le / D_31_37_case (6028, 6033).
- A111. arelax_le_five / arelax_le_four "with hred : A_relax q <= psMin (q mod 210) - R74's own reduction - as the hypothesis" (6030-6031).

### b. EXACT LAWS
- B165. Kernel-checked, axiom-clean (AnchorChain): chain_law; "copy_phase + phase_bijective (the g copies realise every phase once, when P_M is a unit mod g)"; "no_two_up / no_two_down (a run in a two-class set never steps the same way twice)"; "neighbour_of_hit (d_g = 2u = 3^-1 is never +-1 for g >= 5, from 6u = 1 alone)"; hop_zero / hop_iter / hop_one (6013-6018).
- B166. Kernel-checked (AnchorRecord17): "mg0..mg16 = 16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18 on the 1485 openings of {5,7,11,13} (period 5005)"; record_max "(all <= 18, mg 2 = 18)"; phase_is_machine; gap18_realized "(117 and 135 exposed, nothing between)"; F17_eq_18 (6019-6023); "the ATTAINMENT F(17) = 18 is now kernel-checked" (5991).
- B167. Kernel-checked (AlternationOrder): "ps_min_le_five at all 48 classes; ps_min_five_iff ...; ps_min_four_iff ...; ps_min_counts 24/16/2/6; ps_max_eq_capC (= LiteralCapTable.capC at all 48 classes, two vehicles sharing no code); ps_max_le_six" (6024-6027).
- B168. Kernel-checked: CaseCert37.nocov0 .. nocov384, with axioms "propext, Classical.choice, Quot.sound only" on the audited three (5999-6000, 6028).
- B169. Hypothesis-explicit: arelax_le_five / arelax_le_four with the named hypothesis hred; "no sorry file was written" (6029-6031).
- B170. NOT in the kernel: "CaseCert37.F_le / D_31_37_case (the root). Root elaboration hit 53.7 GB ... The 31 -> 37 rung's kernel status therefore stays at R25.6 (qualifying dictionary)." (6032-6034).
- B171. "the phase reduction's saving does NOT transfer to a slot-walk kernel encoding (86,173 vs 85,085 slot tests, 1.01x)" (6038-6039).
- B172. Cost law: "a case module's elaboration scales with |pos|, not the case count (27 -> 34 positions, 48 -> 154 s); round 28's '385 cases ~2.6 h' was 3.2x optimistic (verdict 41)" (6046-6048).
- B173. Build: "lake build (default targets, with the CaseCert37 root removed from them) -> 'Build completed successfully (2536 jobs)'" (6003-6004); cross-check of the LP emission "385/385 as exact rationals" (6052).

### c. UNEXPLAINED REGULARITIES
- C59. "the phase-reduction identity at 17 is verified at both ends in the kernel, not derived one from the other" (6037-6038).

### d. OWNER'S WORDS
- none quoted. (DM28: the block is "(WRITTEN BY THE MANAGER from docs/proof-search/formalist.md ... The lane's session was killed twice - first when its root build pushed VS Code out of memory, then when the manager's resume message relaunched the same root build and it crashed Windows", 5983-5986. DM29: "CORRECTIONS ON RECORD: the brief's 'F(17)+1 = 25 against chain_depth.py's F_17 = 24' was the layer-19 line, and '1485 openings on 15015' is 5005 - the lane ran the script first and moved the target by one machine (verdict 37).", 6041-6043.)

### e. CLOSINGS
- E112. The 31 -> 37 case-split rung in the kernel: "385/385 case modules in the kernel and 0/1 roots - the root's single-process elaboration reached 53.7 GB and crashed the machine" (5992-5993); "kernel status therefore stays at R25.6" (6034). Resource.
- E113. Chain depth as algebra: "chain DEPTH D_g is not an algebraic consequence (a run alternates freely; D_g is a fact about lower gap sizes)" (6036-6037). Stated boundary ("honest boundaries filed by the lane"); no proof cited.
- E114. Carrying the phase reduction's saving into the kernel: "does NOT transfer to a slot-walk kernel encoding (86,173 vs 85,085 slot tests, 1.01x)" (6038-6039). Class (iv) (a count of slot tests).
- E115. Round 28's price "385 cases ~2.6 h": "was 3.2x optimistic (verdict 41)" (6047-6048). Class (i).
- E116. The brief's stated target at machine 17: "was the layer-19 line ... the lane ran the script first and moved the target by one machine (verdict 37)" (6041-6043). Class (i).

### f. LOOSE ENDS
- F77. "Constructor: R89 (J_max = L + 2) and R90 (same-tooth lemma) are noted as next-round kernel targets; not started." (6054-6055). See RECONCILIATION.
- F78. "Lateral: hexc discharged by arithmetic at every J >= 3 - noted, not started." (6056). See RECONCILIATION.
- F79. "Mechanic: verdict 36 CRT slots received (F_2(41), F_2(53), F_2(59) x2); transcription not started" (6057-6058). See RECONCILIATION.
- F80. "Harvester: j_4(P(17)) = 2340 with its m = 77 witness is the cheapest new decide offered." (6059). See RECONCILIATION.
- F81. The CaseCert37 root: "Tier it (35 sub-roots of 11, then a root of 35)." (6060-6061). See RECONCILIATION.
- F82. The hypothesis hred of arelax_le_five / arelax_le_four (R74's reduction) is registered as a hypothesis, not discharged (6029-6031). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G66. neighbour_of_hit: "d_g = 2u = 3^-1 is never +-1 for g >= 5, from 6u = 1 alone" (6016-6017).
- G67. no_two_up / no_two_down: "a run in a two-class set never steps the same way twice" (6015-6016).
- G68. copy_phase + phase_bijective: "the g copies realise every phase once, when P_M is a unit mod g" (6014-6015).
- G69. "chain DEPTH D_g is not an algebraic consequence (a run alternates freely; D_g is a fact about lower gap sizes)" (6036-6037). Stopped at this line.
- G70. phase_is_machine: "phase r IS machine 17 shifted by tOf r = ((31 - r) * 5) % 17 lower periods" (6021-6022). Stopped at: "verified at both ends in the kernel, not derived one from the other" (6037-6038).

## Block 14: "## Mechanic round 30" (lines 6064-6273)

### a. OBJECTS
- A112. The word-legal spectrum of machine 47 for gear 53, Q*_J(47; legal for 53), computed on machine 23's period, with its witness "lifted by CRT to a machine-47 slot and then to a machine-53 slot" (6068-6069, 6088-6092).
- A113. "V1 = longest run of consecutive gaps of M with residues in {0,+-d} mod g; V2 = V1 + alternation = L_g(M) = D_g - 1; occ_L = # legal alternating L-windows" (6120-6121).
- A114. "MODEL-U = ln N/ln(g/3) (the brief's); MODEL-D = independent letters with the REAL class densities of M's exact cyclic histogram (longest run ln N/ln(1/lam), lam = p0+p+ +p- raw or p0 + sqrt(p+ p-) with T3; E[occ_L] by a 3-state DP)" (6122-6124).
- A115. V3 "(alphabet + spectrum + phase saturation, no cover)" and V4 (L_g(M) by CRT) (6146-6151).
- A116. The killer profile of word extensions: "SAT = gears whose single-gear free set is empty; y* = the OPEN-CONSTRAINT KILLER PREFIX - R(S) is the realisability CSP with the open constraint (teeth of the L+3 open points) imposed only on the gears in S, every other gear's phase FREE but still covering; R is monotone in S; y* = 0 means R(empty) is already infeasible" (6160-6165).
- A117. Record genealogy: for each step the record, its ancestor window of M, phase ("slot mod q'"), teeth ("the tooth of each deleted M-opening in order"), rank against F_J(M), whether the largest gap is inherited or merged, and "gens = consecutive levels down the largest gap at which it is merged" (6199-6210).
- A118. The cheap-ends ladder "R(empty) < R({5}) < R({5,7}) < R({5,7,11}) < R({5..13}) < R(all but the top)" (6242-6243).
- A119. Named, not built: "the counted occurrence list of every realised legal word by CRT enumeration at m41..m47, with the flank sum per slot - Constructor's occ(q'; M) as a list of addresses" (6228-6230).

### b. EXACT LAWS
- B174. "RUNG ELEVEN IS CLOSED WITHOUT F(53)": "Q*_2 <= 144 Q*_3 <= 144 Q*_4 = 145 Q*_5 <= 144 Q*_6 <= 144 (seed 144, cap 290, JMAX 6 = L(47)+2, floor 18, word-legal; 64/64 shards tile 7,952,175 start openings) max_J Q*_J(47; legal for 53) = 145 <= 171 = F(47) + 53, margin 26"; witness machine-47 slot 82,799,441,296,736,535, openings [0,70,105,123,145], word [70,35,18,22]; machine-53 slot 4,182,064,658,553,345,935 "= a gap of exactly 145" (6088-6092, 6109-6117). Status: "EXACT-UNCONDITIONAL".
- B175. The model table at eight machines (6126-6135); "an independent-letter model predicts the longest legal run to within one unit at every scanned machine (3.7/3, 4.0/3, 4.0/2)" (6094-6095). Status: measured; m37 row a 1.05% sweep.
- B176. Counts of legal windows against the model: "4 against 279 at m29 (L = 3), 216 against 1,610 and 0 against 2.5 at m31, 27 against 10,500 already at length 2 at m37 (1% sweep), 0 against 3,900 at length 3" (6097-6100); "ratio measured/model by length 1.00, 0.86, 0.014 (m29); 1.00, 0.41, 0.13, 0 (m31); 1.00, 0.0026 (m37 ...)" (6141-6142).
- B177. "The drops along MODEL-U -> MODEL-D(raw) -> MODEL-D(T3) -> measured at q' are 2.4/2.1/0.7 (m29), 3.4/1.6/1.0 (m31), 4.6/1.4/2.0 (m37): the ALPHABET step is the largest everywhere"; "Alternation costs at most one letter (V1 - V2 = 0 except m23)" (6137-6140).
- B178. L_g(M) for every prime g <= 130: "m29 L_31 = 3 > L_37 = 2 > 1; m31 L_37 = 3 > L_41 = L_53 = 2; but m23 L_31 = 2 > L_29 = 1 and m37 L_53 = 3 > L_41 = 2"; "V4 = V2 at all 8 cells where both exist" (6146-6149).
- B179. "V3 ... = V4 + 1 at 7 of 8 next-prime cells (m19 3/2, m23 2/1, m29 3/3, m31 5/3, m37 3/2, m41 3/2, m43 3/2, m47 5/4)" (6150-6153). (As printed, the list in the same sentence shows m29 at 3/3 and m31 at 5/3.)
- B180. Attaining runs with slots: "m19 q'=23 RAW 1,297 [8,8] / T3 9,382 [8,15]; m23 q'=29 RAW 16,363 [10,10] / T3 77 [10]; m29 q'=31 RAW = T3 220,171,102 [10,21,10] classes (-,+,-); m31 q'=37 RAW 115,954,443 [25,12,12] / T3 143,358,780 [25,12,25]; m37 q'=41 (sweep) 109,580,398 [14,41] classes (+,0)" (6154-6157).
- B181. The killer-profile table at six steps 19->23 .. 41->43 (extension classes 4, 4, 2, 4, 15, 19; y* = 0 in 4, 3, 2, 3, 8, -; y* = 5 in 5 at m37 and 9 at m41; y* = 7 in 1 at m23 and 1 at m31; bracket 2 at m37, 10 at m41) (6167-6173); "every extension refuted at the full machine, 0 undecided, 0 realised" (6174).
- B182. "NO extension at any machine was attributed to the open constraint of a gear above 7; the unattributed ones (2 at m37, 10 at m41) are refuted but their relaxed instances did not decide." (6184-6187).
- B183. The genealogy table at eight steps 23->29 .. 53->59 (6200-6208); ancestor rank "m13 12, m17 60 (J=3)/0 (J=2), m19 218, m23 8, m29 18" (6210-6212); "the largest gap is merged one machine down in 12 of 12" (6212-6213); the m31 record's tree "58 <- m29 [18,10,30] <- 30 = m23 [7,23] <- 23 = m19 [5,15,3] <- 15 = m17 [2,6,7] <- m13 [5,1] and [5,2]: five generations, every level a runner-up by 7-13" (6213-6215); new record slots m43 426,824,541,409,250 (103), m47 34,905,861,380,755,417 (118), m53 4,182,064,658,553,345,935 (145), m59 73,115,517,300,464,200,662 (161) (6215-6217).
- B184. "'RECORDS RECRUIT RECORDS', as pre-registered: FALSE in the spectrum sense (C1: 1 of 8), TRUE in the depth sense (C2: 7 of 8; C3: >= 2 generations at all 7 steps from 29->31, >= 3 at 5; C5: 12 of 12; C4: a top-3 gap value of M inside the ancestor 0 of 8)" (6218-6220).
- B185. "F(M+q') = max over the 1-4 realised legal words w of max over the OCCURRENCES of w of (before + span + after)"; "the occurrences are few (4 for (10,21,10) at m29; 216 3-windows for gear 37 at m31)"; "F(M+q') is scan-free exactly when the record is carried at depth >= 3 - which it is at 31->37, 37->41, 47->53, 53->59" (6221-6228).
- B186. Gates: "V2 = A_kill - 1 at m11..m31"; "V2 = D_g - 1 against anchor235/chain_depth.py at g = 7..29" (6073-6076).

### c. UNEXPLAINED REGULARITIES
- C60. "the free screens leave exactly one length that only the cover decision removes" (6152-6153); "V3 = V4 + 1 at 7 of 8 machines: the free screens are always exactly one length short" (6261-6262).
- C61. The independent-letter model with the real class densities predicts L "to within one unit at every scanned machine" (6093-6095).
- C62. The count of legal windows "tracks independence at the short lengths and collapses at the top" (6097-6098); attributed to "The cover half" (6140) with no derivation.
- C63. Killer profile "bimodal at the two ends and EMPTY in the middle" (6178); no kill attributed to a gear above 7 (6184-6185).
- C64. "the largest gap is merged one machine down in 12 of 12" (6212-6213); "at 7 of 8 its largest gap was itself merged one machine down" (6106).
- C65. "at 7 of 8 steps the ancestor window is a runner-up of M (deficit 2-14)" (6105-6106); in the m31 tree "every level a runner-up by 7-13" (6215).
- C66. "a top-3 gap value of M inside the ancestor 0 of 8" (6220).

### d. OWNER'S WORDS
- none quoted. (DM30: "MODEL-U = ln N/ln(g/3) (the brief's)", 6122, and "the brief's naive 13-18", 6096; outcome: "the naive 13-18 was never the right null - the right null with the real alphabet is 4.0 at m31 and m37, against 3 and 2", 6265-6266. DM31: "FOR CONSTRUCTOR (the decision the brief asked for): neither proof half is 'the wrong one'.", 6190-6191. DM32: "The resume message 'nothing of yours is on disk' was stale; nothing was relaunched.", 6085-6086.)

### e. CLOSINGS
- E117. "RECORDS RECRUIT RECORDS" in the spectrum sense: "FALSE in the spectrum sense (C1: 1 of 8)" (6218); table rows "runner-up by 7", "runner-up by 2", "runner-up by 14" (6201-6206). Class (i).
- E118. Ancestry as a top-k statistic: "IS ANCESTRY DETERMINISTIC? No, not by any top-k statistic of M (ranks 9-219)." (6220-6221). Class (i).
- E119. Own predictions: "A3 REFUTED (the length model is within a unit; the deficit is in occ_L); A4 REFUTED as worded (q' is the maximum at 3 of 5 scanned machines); A5 REFUTED (the alphabet step is the largest drop, not the cover); ... B3 REFUTED the other way (y* = 0, not >= 13)" (6232-6236). Class (i).
- E120. MODEL-U (the brief's naive null) as the null for L: "the naive 13-18 was never the right null" (6265); model columns 6126-6135. Class (i).
- E121. R75's CORRCAP outside the alternations: "R75's CORRCAP is about the right word set for alternations and the wrong one for everything else" (6256-6257). Class (i) (killer-profile table, 6167-6173).
- E122. The first m37 killer run "killed at 4.5 core-hours" and "replaced by the cheap-ends ladder" (6239-6243). Cost.
- E123. The full m37 residue-run sweep: "~90 core-hours on this loaded box and was not started" (6243-6245). Cost.
- E124. "Killer profiles at m43 and m47 are NOT DELIVERED ... both are next-round items with the vehicle on disk" (6245-6249). Cost.
- E125. "B4 UNRESOLVED (m41: 9 of 19 decided as gear-5 kills, 10 unattributed; m43/m47 not attempted)" (6188-6189). Left unresolved, stated.

### f. LOOSE ENDS
- F83. "NAMED, NOT BUILT: the counted occurrence list of every realised legal word by CRT enumeration at m41..m47, with the flank sum per slot" (6228-6230). See RECONCILIATION.
- F84. Killer profiles at m43 and m47, "next-round items" (6245-6249). See RECONCILIATION.
- F85. The unattributed extensions "(2 at m37, 10 at m41) are refuted but their relaxed instances did not decide" (6185-6187); B4 unresolved (6188-6189). See RECONCILIATION.
- F86. The full m37 residue-run sweep, not started (6243-6245). See RECONCILIATION.
- F87. "the second is the cover half, and it is where the proof must go" (6196-6197); "if you want a bound on L(M), bound the class densities of the legal alphabet in M's gap histogram (a density statement) and then the top-length occurrence collapse (the eps object) buys the last unit" (6258-6261). See RECONCILIATION.
- F88. In the genealogy table: "F_4(47) unknown", "F_3(53) unknown" (6207-6208). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G71. Cover-only kills: "the one-letter extensions of the length-L words are refuted because NO SLOT OF M BLOCKS THE PUNCTURED INTERIOR (R(empty) infeasible)" (6101-6102); "y* = 0: the blocked pattern does not occur in M at all - the kills by the LARGE letters 29, 37, 49, 55, 68, 82" (6179-6180).
- G72. Corridor kills: the pure alternations (10,19) at m23 and (12,25,12,25) at m31 "are killed by gears 5 and 7 jointly (the corridor mod 35) - never by a large gear's teeth" (6103-6104); their "blocked pattern DOES occur ... and which gears 5 and 7 exclude jointly" (6181-6183).
- G73. Gear-5 kills: "y* = 5 from m37 on for the literal-letter and doubly-padded extensions ..., where five open points leave gear 5 no phase at all" (6183-6184).
- G74. "The L bound therefore splits: L is capped by the corridor on the alternation and by 'no window of M blocks this punctured interior' on everything else - the second is the cover half, and it is where the proof must go." (6195-6197). Stopped at line 6197; the unattributed cases are at 6185-6187.
- G75. "every realised 2-word carries the padded letter 41 and the pure alternation (14,27) is unrealised" as the reason for the ratio 0.0026 at m37 (6142-6143).
- G76. "What sets L_g is the alphabet size, which q' usually maximises" (6149-6150).
- G77. "F(M+q') = max over the 1-4 realised legal words w of max over the OCCURRENCES of w of (before + span + after). For the long words the occurrences are few ... and each is a CRT solution ...; for the short words (8e6 occurrences of (10) at m29) the flank order statistic Phi(w) is a scan quantity. So F(M+q') is scan-free exactly when the record is carried at depth >= 3" (6221-6228). Stopped at lines 6226-6227 (short words).
- G78. "the record is not a top-k window at any level, it is a chain of ordinary merges aligned at the top" (6271-6272).

## Block 15: "## Harvester round 30" with its three follow-ons (lines 6274-6730)

Sub-ranges: main block 6274-6444; "### Follow-on: Holt-Rudd in two classes" 6445-6555; "### Follow-on: the null model for L, done exactly" 6556-6683; "### Follow-on: the anchor-2,3,5 laws in docs/novel/" 6684-6730.

### a. OBJECTS
- A120. Terminology "used here exactly as validated": "L(M) = longest REALISED legal word of M; A_kill = L + 1; J_max = L + 2 (R89); D_g = A_kill; Delta_J = Q*_J - F_2(M) where F_2(M) is the DEPTH-2 spectrum (max sum of two consecutive gaps of M); this lane's F(2,y) = 3F(y) is the fixed-twin MEMBER-unit ladder and is a different quantity" (6282-6286).
- A121. Five prior-art adjacency tables for the round-29 objects, each row with a statement, a source and a label READ / SECONDARY / NOT OBTAINED (6288-6349).
- A122. The gate lift: witnesses from the reduced engine lifted "to the unreduced covering restatement by CRT in plain Python (lift_reduced_witness: D = prod_{p<=k+1} p, small-prime survivors in the class c = 1 mod D, reduced position x <-> n = c + Dx, run length L = D(m+1) - 1 = j_k - 1)" (6370-6375).
- A123. The collision list of F(2,y) against F_2(M), with a third spelling "F2_k(2,y) (constructor.md:1113)" (6387-6407).
- A124. Holt-Rudd in the project's terms: the q' copies of the lower period; "copy i IS the deletion phase r_i = iP_M mod q'"; a "closure of adjacent gaps" is "one hit of the new gear on a lower opening (two lower gaps merge)" (6455-6464).
- A125. Two-class Theorem 2.3: "each lower opening is hit in EXACTLY TWO copies, one per tooth (r in {u' - o, -u' - o})" (6466-6468).
- A126. The sparing count and its threshold: "a window of j+1 consecutive lower openings with offsets X is SPARED in exactly q' - |X u (X+s)| copies (mod q'), and if its span is < s_min(q') = min(s, q'-s) then |X u (X+s)| = 2(j+1)" (6470-6474).
- A127. The survival factor "q' - 2(j+1) below the threshold - which IS the project's paired-Holt recursion", with the depth-0 lemma as "its 'at least one sparing copy' clause, q' > 2(m+1)" (6479-6485).
- A128. "PROPOSITION (multiplicity of a chain)": the number of copies in which a run of k >= 2 consecutive lower openings is hit entirely is "0 if the gap word is illegal, 1 if it is legal and contains a literal letter, 2 if it is legal and every letter is padded" (6500-6505).
- A129. The nulls for L: "I-eq: i.i.d. gaps, each of the three classes {0, +s, -s} mod q' with probability 1/q' ... (the manager's estimate, made exact). I-eqA: the same with T3 alternation. I-act: i.i.d. gaps from the machine's EXACT full-period gap histogram ... I-actA: the same with alternation - the null N0 the brief asked for. M1-A: order-1 Markov chain on the gap classes"; "E[L] = the exact expected longest legal run over N steps"; "ER = Erdos-Renyi log N / log(q'/3); mgr = the manager's q'/log(q'/3)" (6571-6580, 6595-6596).
- A130. The legal-class probability "pL = p0 + p+ + p- under the machine's own gap distribution" (6616-6617).
- A131. The anchor-2,3,5 layer laws as written into docs/novel/anchor-235-layer-laws.md: (L1) chain law, (L2) neighbour-of-hit, (L3) phase-reduction record law with "F_bc the blocked count (corpus max-gap F = F_bc + 1)", (L4) D_g = A_kill (6689-6715, 6727-6729).

### b. EXACT LAWS
- B187. Prior-art verdicts: (1) the word reduction "NOVEL AS FAR AS SEARCHED" (6300-6302); (2) the par-trading residual "NONE FOUND ... NOVEL AS FAR AS SEARCHED" (6316-6321); (3) "KNOWN in mechanism; the first-passage identity for a two-residue sieve and the L1-blindness obstruction NOVEL AS FAR AS SEARCHED" (6333-6335); (4) the certificate "PARTIAL OVERLAP in the one-class shadow; the certificate and its scope NOVEL AS FAR AS SEARCHED" (6338-6340); (5) Ziller's Prop. 2.7 written into the depth-0 doc, "PARTIAL OVERLAP for (a), NOVEL AS FAR AS SEARCHED for (b)" (6351-6361). Status: literature search, labelled per source.
- B188. The repaired gate: "Four cells (1,19), (2,17), (3,7), (3,11): every lifted witness VERIFIES and L + 1 = 34, 192, 78, 180"; two negative controls rejected; "Sections [A]-[C2] unchanged, 59 cells green" (6376-6381).
- B189. Two-class Theorem 2.3: "Checked A: 2N hits at every machine m11..m23" (6466-6468).
- B190. Two-class Lemma 3.1: "Checked B (exhaustive at m11/13/17: 945 / 10,395 / 155,925 windows, j <= 7; 140,000 sampled at m19 and m23) and C (2,067 / 26,871 / 30,794 / 34,305 windows below the threshold). THE THRESHOLD IS SHARP: the smallest span at which two points of one window are hit in one copy is 4, 6, 6, 8, 10 at m11..m23 = the smallest realised legal letter each time." (6474-6478).
- B191. The multiplicity proposition, with a proof (6500-6507); "Checked D on every maximal run of >= 2 hits in the q'-copy concatenation: m11 8 runs, m13 72, m17 1,088, m19 11,722 (86 of them all-padded, letter 23, multiplicity 2; 62 of length 3), m23 243,816 (6 all-padded, letter 29)"; "E: the longest run in the concatenation is 2, 2, 2, 3, 2 at m11..m23 = the recorded A_kill = L + 1" (6509-6515). Status: "PROPOSITION (three-line CRT arguments, script-verified exactly at m11..m23)" (6546-6549).
- B192. "The only global inequality counting gives is sum over runs of k * (multiplicity) <= 2N (total hits), which bounds the NUMBER of k-runs per new period by 2N/k, not their existence." (6524-6527); "F(M) = 7, 11, 18, 25, 34 >= s_min at m11..m23, and F/q' grows to 2.5 by 53 -> 59" (6532-6533).
- B193. The null table at m11..m47 (columns N, log N, 3/q', pL, p0, p+, p-, ER, mgr, I-eq, I-eqA, I-act, I-actA, M1-A, L, N0/L) (6582-6593). Status: "SCRIPT-VERIFIED, exact (finite automaton, N-step expectations; two independent routes agreeing to 3 decimals where both are valid ...)"; the m41..m47 rows "PROXY, labelled" (6658-6663).
- B194. Suppression factors on E[L]: alternation 0.866, 0.870, 0.862, 0.870, 0.881, 0.878, 0.880, 0.881; class probability 0.376, 0.478, 0.481, 0.510, 0.396, 0.491, 0.517, 0.460; dependence (all) 1.00, 0.61, 0.47, 0.75, 0.43, 0.88, 0.76, 0.51; order-1 dependence 1.00, 0.61, 0.47, 0.97, 0.43 at m11..m23 (6600-6609). Status: "MEASURED (a product of exact factors, but the attribution ... is a decomposition of one number, not a mechanism)" (6661-6663).
- B195. The five findings: "log N = sum log(q-2) = 37.3 at m47, not 53, so the Bernoulli estimate is log N / log(q'/3) = 13.0, and the exact equidistributed null is 12.4 (10.9 with alternation)" (6611-6614); pL "is 0.19, 0.27, 0.31, 0.24, 0.30, 0.39, 0.23, 0.105 of 3/q' at m11..m37 - a factor 2.5 to 9.5 BELOW equidistribution" (6616-6618); "Alternation costs 12-14%" (6625); dependence factor "0.43-1.00, and it is NOT monotone in the machine" (6628-6629); "N0/L = 1.14, 1.31, 1.96 at m29, m31, m37 against 4.3-5.2 for the equidistributed proxy" (6636-6638).
- B196. The literature half on runs: "Verdict: NONE FOUND - no published result addresses runs of consecutive gaps of a finite sieve {5..y} in residue classes modulo a prime larger than every sieving prime." (6676-6678); the analogue that survives: an all-padded word, which "the machine realises ... at length 1 (86 runs at m19, 6 at m23 ...), never longer below m47" (6670).
- B197. Status of the layer laws: (L1) "KERNEL-CHECKED for every g (AnchorChain.chain_law, teeth_eq_phase, no_two_up, no_two_down); the admissible-gap realisation table SCRIPT-VERIFIED on full periods {5..23}"; (L2) "KERNEL-CHECKED (neighbour_of_hit)"; (L3) "SCRIPT-VERIFIED exact at {5..7}..{5..29} (anchor ladder 4..42 = corpus 5..43) and at 31/37/41 (58, 88, 91 ...); KERNEL-CHECKED at machine 17 AT BOTH ENDS ..., NOT derived one end from the other; the nested formula's recursion is a theorem (hop_iter)"; (L4) "D_g = A_kill(M -> g), 7 for 7 ... SCRIPT-VERIFIED ... D_g bounded: OPEN" (6693-6715).
- B198. Pre-registration H1-H5 scored: "Scorecard 3 confirmed, 1 split, 2 refuted" (6644-6656).

### c. UNEXPLAINED REGULARITIES
- C67. The legal-class probability is "a factor 2.5 to 9.5 BELOW equidistribution" at every machine m11..m37 (6616-6618); a reason is offered at 6619-6623 (see G86).
- C68. "p0 = 0 at seven of eight machines" and one literal class dominates the other at each machine ("at m37 the class -s carries 0.0003 against 0.0074 for +s"), described as gap values that "sit on the 'wrong' values" (6621-6623; columns p+, p- at 6583-6590).
- C69. The alternation factor is 0.86-0.88 "uniformly" (6625; column at 6602-6609).
- C70. The dependence factor is "NOT monotone in the machine: 1.00 at m11, 0.88 at m29, 0.51 at m37" (6628-6630).
- C71. At m13, m17, m23 "the alternating literal pair (+s, -s) simply never occurs as adjacent gaps, so the whole 'dependence' there is a lag-1 exclusion" (6631-6633); no mechanism for the exclusion is given.
- C72. "Along the ladder, the corrected null tracks L closely: N0/L = 1.14, 1.31, 1.96 at m29, m31, m37" (6636-6637).

### d. OWNER'S WORDS
- none quoted. (DM33: "Manager's follow-on (same round): does Holt-Rudd's Theorem 2.3 / Lemma 3.1 argument (arXiv:1408.6002) extend to the two-class gear machine, and does its counting bound runs of k consecutive hits, i.e. L(M)?", 6447-6449; followed through: "the argument EXTENDS verbatim as a counting statement", 6487, and "A bound on L(M) from Holt-Rudd's counting: NONE FOUND", 6552. DM34: "anchor-235.md 9d/9f/9g read as instructed", 6452-6453. DM35: "Manager's follow-on (1)" - the null model for L, 6558; "the manager's estimate, made exact", 6573; outcome: "The manager's 18 at q' = 53 is an artefact of log N ~ theta(q) ~ q'", 6611. DM36: "Manager's follow-on (2)" - docs/novel had no entry for the anchor-2,3,5 layer laws, 6686-6689; outcome: the doc and its index line written. DM37: "THE GATE LINE (brief item b)", 6369, and "THE COLLISION LIST (brief item c)", 6387; both delivered.)

### e. CLOSINGS
- E126. A bound on L from Holt-Rudd's counting: "Does this give an inequality on the number of copies carrying a run of length k, hence on L? NO - and provably not from the count alone ... The multiplicity does not decrease with k ... the count converts 'M realises this word' into 'it dies in 1 or 2 copies' and NEVER decides realisation, which is where L(M) lives." (6517-6524); "A bound on L(M) from Holt-Rudd's counting: NONE FOUND, with the reason above - the count is agnostic to chain length by construction once the span exceeds s_min, and L(M) is a dictionary fact the count takes as input." (6552-6554). Class (ii) (from the multiplicity proposition, 6500-6507); the route closed is a counting route.
- E127. The manager's estimate of 18 at q' = 53: "is an artefact of log N ~ theta(q) ~ q'" (6611-6614). Class (i).
- E128. Transfer of prime-side results on runs (Shiu 2000; Banks-Freiberg-Turnage-Butterbaugh 2015; Maynard 2016; Erdos-Turan 1948): "NO" with four listed reasons; "They do not transfer" (6669-6682). Class (iii) (outside names, each with a stated reason).
- E129. The pole identity and L1 blindness as new mechanisms: "The MECHANISMS are textbook; the identity as stated is not in print." (6323-6324); "Identity 1 ... is discrete Abel summation and should be presented as such; Identity 3's mechanism is dilation invariance of the L1 norm." (6435-6437). Class (iii) (outside labels for the mechanisms; the reduction to Ghat and the null-family obstruction are kept as the lane's).
- E130. Own predictions: "'I-actA(37) in [5, 9]' REFUTED (3.91 ...), 'eq no-alternation at q' = 53 under 12' REFUTED by 0.4 (12.41)"; "H4 REFUTED at m29 and m31 (ratios 1.14, 1.31 < 1.5)"; H5 "REFUTED at m19 (3% of the way)" (6644-6653). Class (i).
- E131. The round-29 price of the gate fix: "The fix is ~40 lines, not the one line I priced in round 29" (6383-6385). Class (i).
- E132. The suppression decomposition as a mechanism: "the attribution 'class probability / alternation / dependence' is a decomposition of one number, not a mechanism" (6661-6663). Stated limit.
- E133. The first matrix-power run "printed 28.6 at m47 - a rounding artefact ..., caught by the cross-check and replaced, recorded here rather than dropped" (6567-6569). Class (i).
- E134. "Hagedorn 2009 still NOT OBTAINED (TCNJ copy 403 to a direct fetch; no browser session tried)" (6411-6412). Left, stated reason.

### f. LOOSE ENDS
- F89. "RECOMMENDATION (not applied - other lanes' docs): write the member ladder as F_tw(y) or 3F(y) in every new block and retire the one-equation form." (6408-6409). See RECONCILIATION.
- F90. "FOR LATERAL: say so in the doc's section 2 when you next touch it" (Identity 1 to be presented as elementary) (6335-6336). See RECONCILIATION.
- F91. For Constructor: Holt-Rudd Theorem 2.3 and Lemma 3.1 - "Cite both when the certificate is written up." (6430-6434). See RECONCILIATION.
- F92. The null at m41..m47: "no full-period histogram exists (the m41 census is a multi-round object; m43/m47 have none), so only the proxy is exact there" (6638-6639). See RECONCILIATION.
- F93. At m19 "the dependence that limits L there is beyond lag 1" (6633-6635), and the lag-1 exclusion of the pair (+s, -s) at m13/m17/m23 (6631-6633): no next step is named. See RECONCILIATION.
- F94. "(L4) ... D_g bounded: OPEN (Formalist's honest boundary in the AnchorChain.lean header)" (6714-6715). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G79. "copy i IS the deletion phase r_i = iP_M mod q' - a bijection because P_M is a unit mod q'" (6460-6461).
- G80. "each lower opening is hit in EXACTLY TWO copies, one per tooth (r in {u' - o, -u' - o})" (6467-6468).
- G81. "A coincidence - two points of one window hit in the SAME copy - is exactly 'their distance is = 0 or +-s mod q'', i.e. a LEGAL LETTER (T2)" (6491-6493); below span s_min "all 2(j+1) hitting copies are distinct" (6472-6474).
- G82. The depth-0 lemma "needs NO span hypothesis because coincidences only shrink the forbidden set" (6483-6485).
- G83. Multiplicity: "a copy kills the whole run iff its phase lies in every point's two-element set; a literal letter forces one tooth pattern, a padded letter allows both" (6505-6507). Stopped at: "The multiplicity does not decrease with k ... NEVER decides realisation, which is where L(M) lives" (6520-6524).
- G84. "The term that breaks the one-class argument is the minimal in-copy hit distance. Holt-Rudd's 'distinct copies' rests on that distance being 2p_{k+1} ... and exceeding the constellation's span; in two classes it is s_min(q') = min(2u' mod q', q' - 2u') - about q'/3 at best ... and every window that matters has span above it ... Above the threshold their lemma is silent by construction." (6527-6534). Stopped at line 6534.
- G85. "the survival count q' - 2(j+1) ... is an inequality in the OTHER direction - it guarantees copies in which a window is NOT touched - and says nothing against long chains" (6534-6537).
- G86. Class probability: "the gap values pile up below the smallest legal letter s_min(q') (the classes +-s need a gap of size a, q'-a, q'+a, ..., and the padded class needs a gap >= q'; p0 = 0 at seven of eight machines)" (6619-6622). Stopped at: "above s_min, sit on the 'wrong' values" (6622).
- G87. Alternation: "padded letters are transparent and, where both literal classes are populated, a T3 violation merely restarts the run" (6625-6627).
- G88. Why prime-side run theorems do not transfer: "the fixed machine is ONE finite period with fixed density prod(1 - 2/q)"; "here the modulus q' is the next prime, larger than every sieving prime, and grows with the machine"; "the fixed machine has no x to send to infinity" (6669-6670).
- G89. (L3): "the g copies of the lower period realise every deletion phase once" gives the record law on one lower period (6701-6705). Stopped at: "KERNEL-CHECKED at machine 17 AT BOTH ENDS ..., NOT derived one end from the other" (6708-6711).

## Block 16: "## Constructor round 30" (lines 6731-6882)

### a. OBJECTS
- A132. R99, the implication chain: "if (A) |eps_J| <= c_A for every 3 <= J <= L+2 and (B) L(M) <= c_B, then max_J Delta_J <= sum_j max(0,-eps_j) <= c_A c_B and F(M+q') <= F_2(M) + c_A c_B. (D) follows IF ALSO (D2) S_2(M) := F(M) + q' - F_2(M) >= c_A c_B." (6757-6760).
- A133. "eps_lit = max |eps| along the LITERAL chain (R91's 4); eps_all = along the OVERALL chain, padded letters included" (6775-6776).
- A134. R100, the counter ladder: "A_m (abstract T3 words, closed form) >= S_m (the EXPOSURE half: words whose prefix-sum set has a slot with all points open = phase saturation at every gear = R43's depth-0 term >= 1) >= S_m^(2) >= S_m^(4) >= D_m (realised; D_m > 0 iff L >= m)" (6786-6789).
- A135. "EXPCAP(M) = max{m : S_m > 0}", tabulated with CORRCAP "(gears 5,7; R75 row reproduced)" (6792-6797).
- A136. The sub-machine lemma: "exposure at length m is decided by the gears <= 2m+2 alone" (6791-6792).
- A137. R101's lemma: "eps(v) = d - g_out with d = Phi(u) - x - g_kept >= 0" (6813).
- A138. The F_3 wall: "Phi(q') + q' <= F_3(M) trivially" (6824).
- A139. R102, the counted word census: "occ(w), Phi(w) with argmax flanks and the whole flank-sum distribution for every legal word to length 4, plus the full single/pair/triple tables" (6843-6846).
- A140. The pre-registered order-statistic mechanism: "eps tracks the letter's conditional frequency after u", measured by an association value (6816-6820).
- A141. First-moment threshold of the counter (6803, 6850-6851).

### b. EXACT LAWS
- B199. R99: "THEOREM ... Proof: telescoping. 'Delta_J = O(1)' is F(M+q') <= F_2 + C and NOTHING MORE; (D) is that plus the depth-2 half, which is R55's 2F wall." (6757-6762).
- B200. The R99 table: L, S_2, eps_lit, eps_all, max_J Delta_J at m11..m37 (S_2 = 9, 12, 12, 17, 24, 19, 27, 39; max_J Delta_J = -3, 2, 0, 3, 4, 3, 20, 1) and L, S_2, maxDelta at m41..m59 (S_2 = 31, 34, 37, 45, 49; maxDelta 0, 2, 11, 2, ?) (6765-6773).
- B201. "AT m31 THE PADDED FIRST LETTER HAS eps = -17 (Phi(37) = 48 against F_2 - 37 = 31), so (A) with c_A = 4 is a LITERAL-letter statement and the product bound c_A c_B = 51 is lossy there (S_2 = 27, (D) true with max Delta = 20)" (6776-6778).
- B202. "(D2) is measured 9..49, grows roughly with q' (it is q' - (F_2 - F), F_2 - F running 4..16), and no instrument on record supplies it" (6781-6782).
- B203. R100: "THEOREM: exposure at length m is decided by the gears <= 2m+2 alone (asserted every cell)"; table at m11..m53: L = 1,1,1,2,1,3,3,2,2,2,4,3; CORRCAP = 1,1,1,4,2,3,5,25,25,11,5,INF; EXPCAP = 1,1,1,4,2,3,5,18*,13,10,5,21 "(* 12 with the hole 82 removed)"; EXPCAP-L = 0,0,0,2,1,0,2,16,11,8,1,18 (6791-6798).
- B204. "FIXED-DEPTH BONFERRONI KILLS NOTHING: depth-2 and depth-4 bounds stay >= 1 at every exposure survivor at 21 cells (m19..m37), while the exact count sits below the depth-0 term by 6..16 (m = 1), 845..10,742 (m = 2), 145,158 / 312,151 (m = 3 at m29/m31) and 4,344,055 (m37, m = 2). First-moment threshold (observation) 4, 5, 6, 6 at m19..m31 against L = 2, 1, 3, 3." (6800-6804). Status: "gated for fixed depth" (6804).
- B205. R101 "LEMMA (proved, 30/30)"; "d = 27, g_out = 28 at m31 (12,25)" (6813-6816).
- B206. At the m31 padded failure cells: "the eps = -20 cells have association 0.32 (37 is RARER after a 12) and their letter frequency is exactly on the exponential tail (ln(occ(12)/occ(12,37)) = 13.5 vs 37/2.77 = 13.4); the flank half is what breaks - Phi(12,37) = 39 on 150 occurrences (Phi/ln occ = 7.8) and Phi(37) = 48 on 26,366 (4.72) against 2.2-3.7 for every literal word" (6820-6823).
- B207. C6 "(pre-registered mid-round, CONFIRMED)": "Phi(q') + q' <= F_3(M) trivially, and at m31 it is EQUALITY - the F_3(31) = 85 maximisers are (18,37,30)/(30,37,18), THE OLD MACHINE'S DEPTH-3 RECORD HAS THE PADDED LETTER AS ITS MIDDLE; at every other machine m11..m29 the F_3 maximiser's middle is not a legal letter (6; 5; {5,7,18}; {2,7,10}; 4; {3,20}; at m37 the nine F_3 = 97 maximisers incl. (37,23,37) have middles 3,5,10,21,23, none legal, and Phi(41) + 41 = 83 sits 14 below the wall)" (6823-6829).
- B208. "The excess F_3 - (F_2 + s_min) is +1,+1,-3,-4,+1,0,+5,-7 at m11..m37: four machines exceed the increment budget at depth 3 and only m31's exceeding window is word-legal." (6829-6831).
- B209. "R83's three failing rows, R91's six eps failures and R96's unexplained Phi(37)/F_2 = 0.706 are ONE EVENT - 'the F_3 maximiser has a padded middle' ... Phi(12,37) = 39 and Phi(37) = 48 each rest on ONE occurrence (a mirror pair; next-largest flank sums 16 and 40), so with that one window removed par trading holds at the padded letter too (eps = +3)." (6831-6836).
- B210. R102 counts: "occ(23;19) = 86, occ(29;23) = 6, occ(31;29) = 2,090, occ(37;31) = 26,366 (4.2e-6 per gap), occ(41;37) = 61,460 (2.8e-7) - which is MECHANIC'S r26 PADDING-SUPPLY COUNT 61,460 EXACTLY ...; also occ(14,41;37) = 1,525 (Phi 36) and occ(27,41;37) = 1 (Phi 7, a single mirror pair). First-moment thresholds 4,5,6,6,6 at m19..m37 vs L = 2,1,3,3,2."; cross-checks "(12,25,12) = 188 and (25,12,25) = 28 at m31", "(12,12,25) = 139, (12,25,25) = 7", "occ(10;29) = 7,815,766 and occ(21;29) = 205,068" (6847-6853). Status: streamed full-period vehicle, gated against whole-period scans and recorded histograms (6735-6741).
- B211. Gates: "count = prod(q-2), weighted sum = P, max = F, max pair = F_2"; "every table mirror-symmetric, 0 violations"; "closed form A_m == enumeration (m <= 6) at 12 machines; R75's CORRCAP row 4,2,3,5,25,25,11,5,INF reproduced 9/9 by an automaton"; "R91 telescoping identity and R68 attainment asserted at every chain; the C0 lemma (d >= 0, d - g_out = eps) asserted 30/30" (6735-6750).

### c. UNEXPLAINED REGULARITIES
- C73. "(A) is data-bounded by 4 for literal letters" (6780); "(A-lit) |eps| <= 4 per literal letter (measured)" (6856).
- C74. "eps = O(1) IS A CANCELLATION: d = 27, g_out = 28 at m31 (12,25)" (6815-6816); the mechanism pre-registered for it "IS REFUTED" at the padded cells (6816-6817) and no other is given for the literal cells.
- C75. "the v-maximiser is a DIFFERENT occurrence at every cell" (6814-6815).
- C76. (D2): S_2 "measured 9..49, grows roughly with q'" (6781-6782).
- C77. EXPCAP - L = 0,0,0,2,1,0,2,16,11,8,1,18 (6798): the exposure cap equals L at four machines and sits 16-18 above it at m37 and m53.
- C78. Phi/ln occ lies in "2.2-3.7 for every literal word" (6823); the padded letter's frequency "is exactly on the exponential tail" (13.5 vs 13.4) (6820-6821).
- C79. "Why are the flanks around the padded letter at m31 F-scale (30 and 18)" (6878); posed as an open question.

### d. OWNER'S WORDS
- none quoted. (DM38: "In the residue-run form (manager's addendum): S_m counts length-(m+1) residue-run PATTERNS with a slot, D_m those realised as CONSECUTIVE openings, L = D_{q'} - 1.", 6789-6791.)

### e. CLOSINGS
- E135. "THE COUNTER CANNOT BOUND L": "FIXED-DEPTH BONFERRONI KILLS NOTHING ... VERDICT (gated for fixed depth; 'no counter of any kind' is JUDGMENT): the exposure count E_0(w) is P-scale and the depth-s terms are bounded-ratio corrections of it, so E_s < 1 needs E_0 = O(1) ... A uniform L bound needs the cover half at FULL depth (2^|Y| per word) on a candidate set that is itself unbounded in M." (6785, 6800-6809). Class (i) for fixed depth (21 cells, 6800-6803); judgment beyond that; the route closed is a counting route.
- E136. The pre-registered order-statistic mechanism for eps: "IS REFUTED at the m31 padded failure cells, 4 of 6 against" (6816-6820). Class (i).
- E137. Reading "Delta_J = O(1)" as (D): "'Delta_J = O(1)' is F(M+q') <= F_2 + C and NOTHING MORE; (D) is that plus the depth-2 half, which is R55's 2F wall." (6761-6762); "Nobody should read 'Delta_J = O(1)' as (D): R99's theorem lists the missing half." (6859). Class (ii) (R99), citing R55.
- E138. (A) with c_A = 4 for all letters: "AT m31 THE PADDED FIRST LETTER HAS eps = -17 ... so (A) with c_A = 4 is a LITERAL-letter statement" (6776-6777). Class (i).
- E139. The F_3-wall event: "A residue event on the middle of the F_3 maximiser (not on F(M): H1 was killed in round 29), base rate 3/q', which will recur." (6836-6837). Class (iv) (a base rate); the same event is left as an open question at 6878-6881.
- E140. Own predictions: "B1 wrong in value at m19/m23/m31 (4, 2, 5 against my 2, 1, 4)" (6809-6810); "C2a, C2b (12/14 each), C2c (2/6) REFUTED, C2d half" (6840); "A3 untestable" (6783). Class (i).
- E141. The counted census at m41: "the same vehicle at m41 is ~40x m37 and not a one-round job here" (6862-6863). Cost.

### f. LOOSE ENDS
- F95. "Does the F_3-wall event recur, and when it does, does the increment law fail by exactly F_3 - F_2 - s_min? (Testable at the next machine whose F_3 maximiser has a padded middle.)" (6875-6876). See RECONCILIATION.
- F96. "Is L(M) bounded? Still open; the cover half at full depth is the only supplier found." (6877). See RECONCILIATION.
- F97. "Why are the flanks around the padded letter at m31 F-scale (30 and 18) - is the F_3 maximiser's middle being 0 mod q' arithmetic luck (3/q' per step) or does the padded gap q' sit preferentially inside deep-spectrum maximisers? One more machine with F_3's middle known decides nothing; five would." (6878-6881). See RECONCILIATION.
- F98. "the F_3 maximisers at m41..m53, with their middles, decide the C6 separator at four more steps" (6863-6864); prediction on record for F_3(37), F_3(43), F_3(47) (6838-6839). See RECONCILIATION.
- F99. (D2): "no instrument on record supplies it" (6782). See RECONCILIATION.
- F100. For Formalist: "R100's sub-machine lemma ... is a one-line finite statement per (M, m); the A_m closed form is elementary; C0 is a two-line lemma about maxima." (6865-6867). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G90. R99 by telescoping (6757-6761). Stopped at: "(D) is that plus the depth-2 half, which is R55's 2F wall" (6761-6762) and "(B) L bounded - the only one whose failure breaks both routes, and R100 shows only the cover half can supply it" (6778-6780).
- G91. R100: "the exposure count E_0(w) is P-scale and the depth-s terms are bounded-ratio corrections of it, so E_s < 1 needs E_0 = O(1) - the exposure half must already have killed the word - and the exposure half's own cap is EXPCAP, 16-18 above L at m37 and m53." (6805-6807). Stopped at lines 6808-6809 ("cover half at FULL depth (2^|Y| per word) on a candidate set that is itself unbounded in M").
- G92. Sub-machine lemma: "exposure at length m is decided by the gears <= 2m+2 alone" (6791-6792).
- G93. R101: "the extension-side flank of u's maximiser is replaced by the letter, and the v-maximiser is a DIFFERENT occurrence at every cell" (6813-6815). Stopped at: "eps = O(1) IS A CANCELLATION" (6815).
- G94. F_3 wall: "Phi(q') + q' <= F_3(M) trivially, and at m31 it is EQUALITY ... THE OLD MACHINE'S DEPTH-3 RECORD HAS THE PADDED LETTER AS ITS MIDDLE" (6824-6826). Stopped at: "A residue event ..., base rate 3/q', which will recur" (6836-6837).
- G95. (D2): "it is q' - (F_2 - F), F_2 - F running 4..16" (6782). Stopped at: "no instrument on record supplies it" (6782).

## Block 17: "## Lateral round 30" (lines 6883-7056)

### a. OBJECTS
- A142. L on the counterfactual family, "computed in the residue-run form (manager's addendum): the longest run of consecutive gaps of M with residues mod q' in {0, +d, -d}, d = 2 v_q', nonzero classes strictly alternating" (6908-6910).
- A143. Admissibility of the bare alternation: "call (a,b,a) admissible if some residue mod 5 (and mod 7) carries r, r+a, r+a+b, r+2a+b outside the gear's tooth pair" (6934-6936).
- A144. The depth-2 slack over the family: "slack = F(M) + q' - F_2(M) over V(y)" (6958).
- A145. The wrap pair: "by the mirror the two gaps around slot 0 are (d_0, d_0), so F_2 >= 2 d_0" (6972-6973); "wrap-pair members" (6976).
- A146. The record-mirror theorem: "Window (address k, span s, interior offsets o_i) of machine y: k' = P - k - s (mod P) is an opening whose interior offsets are the reversed s - o_i, whose flanks are the reversed flanks, whose residues mod any q'' not dividing P map r -> P - r, and k + k' + s = P."; in transfer coordinates "(k, c_q) -> (P0 - k - s, (P0 - c_q) mod q)" (6989-7000).

### b. EXACT LAWS
- B212. L on the family: max L (full) = 1, 3, 3, 3, 5 at 7->11 .. 19->23 and 3 on a 23->29 sample; max L pinned = 1, 2, 1, 3, 4, 3; real L = 0, 1, 1, 1, 2, 1 (6915-6922); "The L = 5 member: V(19) teeth (1,2,5,2,1,5), v_23 = 9 (letters 18, 5), word [5,18,5,18,5] at openings 808282..808333, residues mod 23 alternating 16, 21" (6926-6928); "Every deepest word at every step is LITERAL (0 padded letters in 2,000 max-L rows)" (6928-6929). Status: exhaustive at 7->11 .. 19->23 (142,560 rows, "NEW, full"); 23->29 "SAMPLE, 601 of 142,560 members x 14 v_29" (6920-6921).
- B213. Admissibility table: P(L>=3 | admissible) = 0.0061, 0.1008, 0.2724, 0.3196; P(L>=3 | NOT admissible) = 0.0000, 0.0000, 0.0001, 0.0000; L>=3 bare-letter words not admissible "0 of 4", "0 of 605", "0 of 19,408 (15 more use a+q')", "0 of 1,340" at 13->17, 17->19, 19->23, 23->29 (S) (6938-6942). Status: "OBSERVATION (near-perfect necessary condition, one exception class)" (7023-7024).
- B214. "THE REAL MACHINE's alternation is NOT admissible at 13->17 (6,11,6), 17->19 (6,13,6) and 23->29 (10,19,10) ... and IS admissible at 19->23 (8,15,8)" (6944-6946).
- B215. "gear 5's tooth explains 17.3% of L's variance at 17->19 (more than the incoming tooth's 12.5%; all 22 pinned L = 3 rows have v_5 = 2) while every old gear above 7 explains < 1% at every step; the incoming tooth ... is the largest single factor at the other steps (eta^2 0.07 / 0.22 / 0.27)"; "letter COUNTS are a weak predictor (spearman 0.2-0.4)" (6947-6953).
- B216. Depth-2 slack over the family at six steps: min 7, 6, 6, 5, -1, 9; median 8.5, 9.5, 12.0, 14.0, 17.0, 22.0; real slack 9, 9, 12, 12, 17, 24 (6960-6966); "the tail reaches zero EXACTLY ONCE: V(19) teeth (1,1,4,3,5,2), F = 26, F_2 = 50 - exhibited ...; there F(M+23) = F_2 = 50 for 10 of its 11 new-tooth values" (6969-6971).
- B217. "F_2 >= 2 d_0 at every symmetric two-tooth sieve (gated at 15,217 machines)"; "The failing member has d_0 = 25 against F = 26. EXCLUDING wrap-pair members the minimum slack is 8 / 6 / 6 / 5 / 4 / 9 - positive at every step. The real machine's d_0 = 2,3,3,5,5,5 ... sits at the 16-40 percentile of the family's d_0 (max 4 / 7 / 10 / 15 / 25 / 20)." (6973-6978). Status: "THEOREM: ... F_2 >= 2 d_0" (7021-7022) plus measurement.
- B218. "(D) fails at 0 / 1 / 1 / 36 / 203 rows of 30 / 180 / 1,440 / 12,960 / 142,560 (0.00-0.56%; 1 of 8,414 sampled at 23->29); the INCREMENT LAW fails at 13.3 / 13.9 / 14.5 / 21.7 / 22.3%. The depth-2 half carries 0/0/0/0/11 of the (D) failures." (6983-6986).
- B219. The record-mirror THEOREM, "GATED on all 24 exact record windows on file, 150 assertions, partner always a distinct slot"; transfer-coordinate form "gated on F_6(47) (K = 26216680 -> 10965288, (3,21,29,26,26,27) -> (23,8,3,20,29,9), lifting to exactly P(47) - x - 177), the F_5(41) pair and the F_2(59) pair" (6989-7003).
- B220. Scorecard "(17): 9 CONFIRMED ..., 5 HALF ..., 2 REFUTED ..., 1 JUDGMENT" (7011-7018).

### c. UNEXPLAINED REGULARITIES
- C80. Mod-{5,7} admissibility of (a,b,a) as a necessary condition for L >= 3 on the family: 0 non-admissible among 4 / 605 / 19,408 / 1,340 bare-letter words, with "15 more use a+q'" (6938-6942); labelled "OBSERVATION" (7023).
- C81. "The family's maximum is non-decreasing in the step (1,3,3,3,5)" (6924).
- C82. "Every deepest word at every step is LITERAL (0 padded letters in 2,000 max-L rows)" (6928-6929).
- C83. "the real machine is at or below the family median everywhere and in the bottom 1.2% at 23->29" (6924-6926); "The twin tooth is never the minimiser of mean L; at 23->29 its letter class has the third-highest mean L while the real old teeth sit at the bottom of it - the low-outlier-inside-the-high-class pattern of rounds 27/28, now for L" (6954-6956).
- C84. "Deep words need one SMALL common letter (b = 3 or 5 maximises mean L from 13->17 on)" (6951-6952); "all 22 pinned L = 3 rows have v_5 = 2" (6948).
- C85. Excluding wrap-pair members the minimum depth-2 slack is positive at every step, "8 / 6 / 6 / 5 / 4 / 9" (6975-6977); posed as U20.
- C86. At 19->23 the real alternation (8,15,8) is admissible, so "L = 2 is a fact about the higher gears" (6946-6947); no mechanism is given for that case.

### d. OWNER'S WORDS
- none quoted. (DM39: "L computed in the residue-run form (manager's addendum)", 6908-6909. DM40: "MANAGER: ... (2) The SUMMARY's '(D) and the increment law fail at 13-22%' should read 'the increment law fails at 13-22%; (D) fails at 0.0-0.6%' (item 82).", 7028-7030. Brief items (a), (b), (c) at 6908, 6958, 6988 all reported.)

### e. CLOSINGS
- E142. (B) as a structural consequence: "VERDICT (a negative, measured): (B) 'L(M) bounded' is NOT a consequence of the structural theorems - CRT, the mirror, T2/T3, R89/R90 and the record law hold at every member, and the family's L is 1.5-2.5x the real machine's. Any proof must use the teeth." (6930-6933); refuting member at 6926-6928. Class (i).
- E143. The round-29 summary's rate for (D): "'(D) and the increment law fail at 13-22%' conflates two rates ... (D) fails at 0 / 1 / 1 / 36 / 203 rows" (6981-6985). Class (i).
- E144. Own predictions: "A5: letter frequency is not the mechanism, spearman 0.2-0.4; B1: the real machine's depth-2 slack is ordinary, 34.9 / 54.8 percentile, not >= 60%" (7015-7017). Class (i).
- E145. An inequality from the record mirror: "NO inequality on Q*_J or F_J (item 74's ceiling; JUDGMENT, NOT RESULT for 'no argument of any kind')." (7007-7008). Cited to the lane's item 74; judgment beyond it.
- E146. "U19 closed by item 79" (7050): closed by the admissibility observation (6934-6957), not by one of the five classes.
- E147. The LP thread's value-class question: "was not looked at; unclaimed" (7047-7048). Class (v).

### f. LOOSE ENDS
- F101. "U20. Is d_0 the whole depth-2 story? ... is F_2 <= max(2 d_0, F + c) for a small c on the family? Cheap to extend to the full pinned 23->29 (~6 core-hours)." (7051-7053). See RECONCILIATION.
- F102. "U21. The {5,7} admissibility cap at the corpus rungs"; "A one-page table of the corpus rungs at which the twin alternation is {5,7}-admissible to length k, against L = 1,1,1,2,1,3,3,2,2,2,4,3, is the next step (backlog U21, unclaimed)." (7037-7039, 7054). See RECONCILIATION.
- F103. For Formalist: "F_2 >= 2 d_0 is one line ...; the record-mirror statement is Mirror.mirror_gear applied to a window" (7044-7046). See RECONCILIATION.
- F104. For Mechanic: "every transfer sweep can halve ... A sweep that finds one maximiser at J >= 3 has a second at P - k - s." (7040-7043). See RECONCILIATION.
- F105. For the manager: the SUMMARY's sentence "should read 'the increment law fails at 13-22%; (D) fails at 0.0-0.6%'" (7029-7030). See RECONCILIATION.
- F106. At 19->23 "L = 2 is a fact about the higher gears" (6946-6947); "R75's 'infinite from 53 -> 59' says where the higher gears must take over" (7036-7037). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G96. "(B) 'L(M) bounded' is NOT a consequence of the structural theorems - CRT, the mirror, T2/T3, R89/R90 and the record law hold at every member, and the family's L is 1.5-2.5x the real machine's. Any proof must use the teeth." (6930-6933).
- G97. "THE REAL MACHINE's alternation is NOT admissible at 13->17 (6,11,6), 17->19 (6,13,6) and 23->29 (10,19,10) - so its L <= 2 there is decided by gears 5 and 7 alone - and IS admissible at 19->23 (8,15,8), where L = 2 is a fact about the higher gears." (6944-6947). Stopped at lines 6946-6947 (19->23) and 7036-7037 ("where the higher gears must take over").
- G98. "by the mirror the two gaps around slot 0 are (d_0, d_0), so F_2 >= 2 d_0 at every symmetric two-tooth sieve ... and the depth-2 half fails by that window alone when 2 d_0 > F + q'." (6972-6975). Stopped at: U20, "Is d_0 the whole depth-2 story?" (7051).
- G99. Record mirror: "(k + t open iff P - k - t open: the tooth pair is closed under negation.)" (6993); "maximisers of Q*_J at J >= 3, and of F_J wherever span_self != F_J, come in pairs: a search that has found one is provably incomplete and the partner's address is P - k - s" (7005-7007). Stopped at: "NO inequality on Q*_J or F_J" (7007).

## Block 18: "## Formalist round 30" (lines 7057-7159)

### a. OBJECTS
- A147. The tiered root: 35 tiers CaseCert37T0..T34 of 11 cases each and a root importing the 35 tiers with a "35-way rcases" (7064-7065, 7076-7077, 7098).
- A148. The bridge: "`rw [...] at h3; exact h3` (the residue rewrites make the hypothesis DEFINITIONALLY the goal)" (7062-7064).
- A149. WordLegal: legal_iff_noRepeat ("Alt = 'nonzero classes strictly alternate'"), alt_iff_prefixSum ("= Mechanic's 'prefix sums of range <= 1'"), killable_iff ("a residue list is on the teeth of one phase <-> its differences are a legal word"), chain_iff_word ("a (k+1)-chain = a legal word of length k, R89's A_kill half"), word_of_window, window_of_word, realisedWord_mono, akill, sum_eq_tooth_sub, endTooth_eq_iff, middle_span, val_injective, two_mul_ne_zero (7108-7113).
- A150. WordLegal11: L11, jmax11, akill11 (7114).
- A151. MachineUp: "Exposed41..59 with exposed_q_iff (the residue test)" (7115).
- A152. CrtSlots: f2_37, f2_41, f2_53, f2_59_A, f2_59_B ("AdjPair lower halves"), five_37 .. five_59_B ("five consecutive openings incl. the outside neighbours"), mirror_59, period_59 (7116-7118).

### b. EXACT LAWS
- B221. Kernel-checked, axiom-clean: "CaseCert37.F_le / D_31_37_case (the 31 -> 37 rung by 385 exact certificates, no census, no period; second kernel proof of the rung after R25.6's dictionary proof); nopair0..34, nocov0..384, blocked, no_run" (7105-7107).
- B222. Kernel: R89 and R90 "are kernel theorems over an abstract opening enumeration, hypothesis-free except R89's periodicity of the gap residues ... and R90's `2c != 0` (discharged from `6c = 1`)" (7066-7068); WordLegal theorems listed at 7108-7113; hypothesis-explicit "WordLegal.qstar_iff_word and jmax [hper ...]" and "WordLegal.same_tooth / same_tooth_window / literal_even_span [2c != 0 ...]" (7119-7123).
- B223. Kernel: "L(11) = 1, J_max(11) = 3, A_kill(11 -> 13) = 2 - R81's first table row as a kernel fact" (7069; WordLegal11 at 7114).
- B224. Kernel realisers "of F_2(37) >= 90, F_2(41) >= 103, F_2(53) >= 159, F_2(59) >= 173 (two mirror slots, `y_A + y_B + 173 = P(59)` proved), each as FIVE consecutive openings of the real machine; the F_2(59) <= 173 span condition is in the file header and in no theorem" (7070-7073).
- B225. Build and audit: "lake build (default, 671 targets) -> Build completed successfully (2616 jobs)"; "AxiomCheck.lean -> 468 declarations, sorryAx 0, native_decide / ofReduceBool 0, errors 0" (7078-7083).
- B226. Memory measurements: imports only for 0 / 11 / 35 / 385 case modules "2.22 / 2.21 / 2.36 / 3.63 GB"; a tier with the round-29 bridge 6.58 GB, 157 s; with the round-30 bridge 2.78 GB, 82 s; root 4.01 GB, 83 s (7087-7101); "eleven round-29-style `nocase` bridges cost 4.4 GB, i.e. 0.4 GB and ~100 s EACH, so the flat root was ~150 GB of work killed at 53.7 GB" (7061-7062).
- B227. "not attempted / not done: f2_37_sharp ...; R89 at m13..m37 ...; any statement of F_2(59) <= 173" (7124-7127).

### c. UNEXPLAINED REGULARITIES
- none.

### d. OWNER'S WORDS
- none quoted. (DM41: "MANAGER: verdict 45's prescription (tier the root) is confirmed and its mechanism corrected (imports 1.4 GB for 385 modules; bridges 0.4 GB each with the round-29 tactic script, ~0.05 GB with the round-30 one).", 7130-7132.)

### e. CLOSINGS
- E148. The round-29 reading of the crash: "THE 53.7 GB CRASH WAS THE BRIDGE PROOF TERMS, NOT THE IMPORTS" (7059-7062). Class (i) (measured probes, 7087-7094).
- E149. Own pre-registration for a tier with the round-29 bridge: "pre-registered 2.5-4 GB: REFUTED" (6.58 GB) (7091-7092). Class (i).
- E150. f2_37_sharp: "needs Machine37.opSeq37_surj, absent from the ledger" (7125). Missing input.
- E151. R89 at m13..m37: "each needs its realised words of length L+1 in the kernel" (7125-7126). Missing input.
- E152. Any statement of F_2(59) <= 173: "carries the span condition until F(61) is a number" (7126-7127). Missing input.
- E153. Removing the replayed linter warnings: "not done this round: it would rebuild all 385 modules, ~16 core-hours" (7136-7137). Cost.

### f. LOOSE ENDS
- F107. f2_37_sharp, not attempted (7125). See RECONCILIATION.
- F108. R89's other table rows in the kernel: "at m13 and m17 the m11 argument (every gap too small for any letter but one) may repeat and is untested" (7143-7145). See RECONCILIATION.
- F109. "If you want F_6(47) = 177 at slot 46615676895423125 in the kernel ... the same `decide +kernel`-over-offsets file shape does it in an hour." (7149-7151). See RECONCILIATION.
- F110. For Constructor: "Two things to sign off" - that `Chain` is parts (A)+(B) and that the only hypothesis in R89 is the periodicity of the gap residues (7139-7143). See RECONCILIATION.
- F111. "the census hypotheses bind from 37 -> 41 on" (7132-7133). See RECONCILIATION.
- F112. "the default build replays ~117,000 cached linter warnings from the case modules and can take 10 minutes on a loaded box while rebuilding nothing" (7134-7137). See RECONCILIATION.

### g. CONSTRUCTION ARGUMENTS
- G100. R89 in the kernel: "hypothesis-free except R89's periodicity of the gap residues (used only to put a gap before a word at index 0)" (7067-7068); "used exactly where your proof says 'plus the gaps immediately before'" (7142-7143).
- G101. R90: "`2c != 0` (discharged from `6c = 1`)" (7068); "discharged by two_mul_ne_zero from 6c = 1 and 1 < q" (7122-7123).
- G102. killable_iff: "a residue list is on the teeth of one phase <-> its differences are a legal word"; chain_iff_word: "a (k+1)-chain = a legal word of length k" (7110-7111).
- G103. "`Chain` is Mechanic's parts (A)+(B) - M-openings on the teeth of ONE phase - and R68's CRT step (part C, joint realisability at M + q') is not used anywhere" (7140-7141).
- G104. "at m13 and m17 the m11 argument (every gap too small for any letter but one) may repeat and is untested" (7144-7145). Stopped at this line.

---

# RECONCILIATION OF SUBSECTION f (loose ends), for lines 3057-7159

Scope note: "later" means later inside lines 3057-7159 only. Lines 7160-8557 of the same file belong to another lane and were not read, so an item marked NOT PICKED UP here may be picked up there. The round-30 blocks are the last blocks in this range, so their loose ends cannot be picked up inside it.

## Picked up later in the range (fully or in part), or duplicates of another item (43 of 112)
- F2 (F(59) bracket) -> 4357-4363. F3 (F_2(59)) -> 4723-4742. F4 (attaining depth) -> 4361. F8 (tenth rung list) -> 4389-4411, 4893-4902. F10 (even-J replacement) -> 4952-4963, 5196-5224. F11 (J >= 4 obligation) -> in part, 4958-4963. F12 (three failing m31 rows) -> 6831-6836 ("ONE EVENT"). F15 (self-mirror windows) -> 5203-5217. F18 (E9-E12) -> 5482-5526. F20 (offset at the increment width) -> in part, 5046-5051, 5506-5526.
- F21 (full V(23) family) -> 6920 ("19->23 142,560 (NEW, full)") and 6981-6985. F22 (U10) -> duplicate of F61. F26 (ILP) -> in part, 5788-5811. F27 (k-axis programme) -> 5687-5699. F32 (31->37 at smallest k) -> 5345-5391. F33 (A_relax <= 5) -> 5989-5991, 6024-6031. F34 (verdict 36 slots) -> 4714-4742 and kernel 7070-7073. F37 (k = 4 sweep) -> in part, the mixed-k refinement 5456-5461. F40 (F_2(59) rerun) -> 4723-4724. F45 (record survivor a mirror-pair member) -> 6988-6999.
- F48 (rung eleven by the word-legal route) -> 6088-6092, 6109-6117. F50 (|eps| bound) -> in part, 6756-6783 and 6812-6841 (data-bounded by 4 for literal letters, padded exception named; no proof). F51 (L bounded) -> taken up at 6119-6157, 6556-6663, 6785-6810, 6898-6957; carried forward as F96. F52 (Phi(q') at m31, counted census) -> 6823-6836, 6843-6853. F53 (padded letter's flank envelope) -> 6831-6837. F54 (R89, R90 for the kernel) -> 7066-7069, 7108-7114. F55 (eleventh rung list) -> 4641, 6088-6092. F57 (growth in the depth factor) -> in part, R99 at 6756-6762. F60 (U19) -> "U19 closed by item 79", 7050. F68 (F_2(37) >= 90 as a slot) -> 7070-7071, 7152-7153.
- F71 (jk_cover.py section D) -> 6369-6385. F73 (N4 waiting on the human) -> duplicate of F29. F74 (cite Ziller) -> 6351-6363. F75 (notation collision) -> 6387-6409 (list made; the recommendation is F89). F77 (R89, R90 kernel targets) -> 7066-7069. F79 (CRT slot transcription) -> 7070-7073. F80 (j_4(P(17)) decide) -> duplicate of F76. F81 (tier the root) -> 7059-7065. F86 (full m37 sweep) -> in part, the full-period m37 counted census 6843-6850. F87 (bound class densities / cover half) -> in part as measurements, 6556-6663, 6785-6810, 6898-6957; no bound proved. F94 (D_g bounded: OPEN) -> same question as F96. F99 ((D2) has no instrument) -> in part, the family measurement 6958-6980; carried forward as F101. F111 (census hypotheses bind from 37->41) -> same as F36.

## NOT picked up inside the range (69 of 112)
- F1 (3130-3131): closed form for the phase-saturation ceiling of the padded alternation family. No such closed form appears later; the nearest later objects are the killer profile (6159-6197) and EXPCAP (6792-6798).
- F5 (3214-3217): the m41 exact 4-tuple census. Frontier moved 77 -> 80 (4501-4506); still "a multi-round object" at 6638-6639 and 6862-6863.
- F6 (3206-3211): Constructor's Q_7 = 112 under the index-shift reading. Not confirmed later.
- F7 (3392): F_5(37). No value is stated later (4670 lists level costs "m37 [2,7,8,8,7]" only).
- F9 (3441-3443): pessimistic UNDECIDED handling in cover_order.py before m43.
- F13 (3413): N(M) "NOT SETTLED in general".
- F14 (3429-3430): the CEGAR route's one-unit deficit.
- F16 (3705-3707): E8, the m29 F_2 ladder with gear 5 held ("Deferred, not abandoned").
- F17 (3700-3701): 41 -> 43 at the increment width 117.
- F19 (3763-3767): reuse of the interior-point construction outside the LP lane.
- F23 (3898-3900): C-U11 not proved.
- F24 (3853-3855): the low-F outlier as an "INTERACTION"; the same pattern is reported again for L at 6954-6956, with no mechanism.
- F25 (3926): U13 (the manager's); mentioned again only as "your U13 negative" at 5057-5058.
- F28 (4081-4082): jk_run.py has no checkpoint.
- F29 (4093; again 5943-5944): N4 awaiting the human's decision; "RANKING: unchanged" at 6421.
- F30 (4059-4060): brief item (c), no decision from the human on the submission.
- F31 (3977): h_2 at z = 37.
- F35 (4325-4326): a machine at which the mirror lever buys something.
- F36 (4258-4260, 4312-4313; 7132-7133): the 37 -> 41 rung in the kernel.
- F38 (4540-4542): a lap-phase transfer emitting 5-tuples.
- F39 (4514, 4543-4546): the m29 qualifying-spectrum turnover / Q_8(29), "the named next item".
- F41 (4606-4608): the depth-0 lemma as a kernel target.
- F42 (4440): the unexplained half of the onset mechanism (the ratio onset/Y_5).
- F43 (4538-4539): Y_5 at m37.
- F44 (4844-4845): F_4(53), F_5(53) and the A_kill reading at 53 -> 59.
- F46 (4749-4752): exact F_4(47), F_5(47) ("F_4(47) unknown" at 6207).
- F47 (4741-4742): F_2(59) <= 173 until F(61) is a number (still conditional at 6770-6771, 7126-7127).
- F49 (4762-4767): the remaining chunks of the g = 41 sweep.
- F56 (5104): resuming rung10_band_r29.py.
- F58 (5328-5331): U17, is Ghat computable below a scan.
- F59 (5332-5335): U18, the asymmetric family.
- F61 (5340-5341): U10, U14, U15, U16 "carried verbatim".
- F62 (5300-5302): the residual violators need depth 4 plus the peel bound read backwards.
- F63 (5624-5638): E13-E16 (no LP-thread round-30 block inside the range).
- F64 (5613-5616): value classes coarser than mirror orbits; "was not looked at; unclaimed" at 7047-7048.
- F65 (5479-5480): rung ten 43 -> 47 at the increment width, beyond the five-cell probe.
- F66 (5587): prior-art check for the mirror-equivariance lemma.
- F67 (5601-5603): the soundness line for the mixed split on the kernel side.
- F69 (5823-5826; again 6421-6422): j_3(P(29)) by SAT, not launched.
- F70 (5834-5836, 5945-5947): a tuned portioned ILP.
- F72 (5924-5925; again 6411-6412): Hagedorn 2009 not obtained.
- F76 (5976-5979; noted at 6059): the j_3 / j_4 witnesses as kernel decides.
- F78 (6056): hexc at every J >= 3 in the kernel.
- F82 (6029-6031): the hypothesis hred of arelax_le_five / arelax_le_four.
- F83 (6228-6230): the counted occurrence list at m41..m47 (the m41 census is priced at "~40x m37" at 6862-6863).
- F84 (6245-6249): killer profiles at m43 and m47.
- F85 (6185-6189): the unattributed extensions at m37 and m41; B4.
- F88 (6207-6208): "F_3(53) unknown" (and F_4(47), which overlaps F46).
- F89 (6408-6409): the notation recommendation, "not applied".
- F90 (6335-6336): present Identity 1 as elementary in Lateral's doc.
- F91 (6430-6434): cite Holt-Rudd when the certificate is written up.
- F92 (6638-6639): the null for L at m41..m47 beyond the proxy.
- F93 (6631-6635): dependence beyond lag 1 at m19; the lag-1 exclusion at m13/m17/m23.
- F95 (6875-6876): does the F_3-wall event recur.
- F96 (6877): "Is L(M) bounded? Still open". (Lateral round 30, later in the file, adds the admissibility observation 6934-6957 and "Any proof must use the teeth" 6933; the question stays open.)
- F97 (6878-6881): why the flanks around the padded letter at m31 are F-scale.
- F98 (6863-6864): the F_3 maximisers at m41..m53 with their middles.
- F100 (6865-6867): the sub-machine lemma, the A_m closed form and C0 for the kernel.
- F101 (7051-7053): U20.
- F102 (7037-7039, 7054): U21.
- F103 (7044-7046): F_2 >= 2 d_0 and the record-mirror statement for the kernel.
- F104 (7040-7043): halving every transfer sweep.
- F105 (7029-7030): correcting the SUMMARY's sentence on (D) and the increment law.
- F106 (6946-6947, 7036-7037): where the higher gears take over (19->23, and from 53->59).
- F107 (7125): f2_37_sharp.
- F108 (7143-7145): R89's other rows in the kernel; the m11 argument at m13 and m17 "is untested".
- F109 (7149-7151): F_6(47) = 177 in the kernel.
- F110 (7139-7143): Constructor's sign-off on the kernel statement of R89.
- F112 (7134-7137): the replayed linter warnings.

---

# TOTALS

- Documents: 1 (docs/proof-search/agents-shared.md, lines 3057-7159), reported in 18 blocks.
- a. OBJECTS: 152 (A1-A152)
- b. EXACT LAWS: 227 (B1-B227)
- c. UNEXPLAINED REGULARITIES: 86 (C1-C86)
- d. OWNER'S WORDS: 3 (D1-D3). All three are references to "the human" with no words quoted (4059-4060, 4093, 5943-5944). No sentence of the human is quoted anywhere in lines 3057-7159. Separately listed and not counted: 41 items the document attributes to the manager, the brief or the coordinator (DM1-DM41).
- e. CLOSINGS: 153 (E1-E153)
- f. LOOSE ENDS: 112 listed (F1-F112); 69 not picked up inside the range (the count reported for this lane), 43 picked up or duplicates.
- g. CONSTRUCTION ARGUMENTS: 104 (G1-G104)

LANE 33 COMPLETE
