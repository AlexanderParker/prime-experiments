# research/proof/recursive_walk.md

## Objects

- a1. Origin: "The home pair (-1, 1): column 0, open to every gear" (L11).
- a2. Levels: "Bounds b_0 = q, b_1 = floor sqrt q, b_2 = floor sqrt b_1, ... while b_k >= 5" (L15); later level rule "levels continue while b_k >= 11" (L81).
- a3. Base and gears of a level: "base_k = the lowest gears with product at most b_k / 2, always holding 2 and 3 (product P_k, 6 | P_k), and gears_k = the primes in (b_{k+1}, b_k] outside base_k, taken descending" (L16-18).
- a4. One level's spiral: "From the previous landing n, one flip per gear g of the level about the mirror {base_k, g}, first flip up, alternating. Each flip moves the column by 2 P_k g in its direction." (L23-24); `A_k` "the alternating sum of the level's gears" (L25).
- a5. Landings: "E_1 = -1 + sum over levels j >= 1 of 2 P_j A_j" (L38); "E_0 = E_1 + 2 P_0 A_0 (gears above sqrt q)" (L39).
- a6. The final flip: "From a landing E, one flip about {3, h}, h a gear, landing (E + 6h, E + 6h + 2) (or E - 6h)" (L45).
- a7. Target zone: "The machine's window (q, q^2]; one level down, the sub-machine's window (b_1, b_1^2]" (L59).
- a8. Rows over the columns of h: "Row g paints the columns of h in two classes, a_g = -E_1 6^{-1} and b_g = -(E_1 + 2) 6^{-1} modulo g" (L107-108); the stretch (q, 7q] (L100).
- a9. The pattern "(h, E_1 + 6h, E_1 + 6h + 2) in place of (n, n + 2)" (L119-120).
- a10. Locating flip: "Candidates n = E + 2kMd, h'' every gear of the sub-machine from 5; accepted when n is a gear of q in range and E + 6n a twin" (L140-141).
- a11. Two chained flips: "n = E_1 + 6 d1 h1 + 6 d2 h2" with mirrors {3, h}, or {2, 3, h} with 12h steps (L157-158).
- a12. Primorial descent, up flip: "Mirror = every gear of the machine, size q#; one period; landing (2 q# - 1, 2 q# + 1)" (L182).
- a13. Primorial descent, down flips: "Mirror = the partial primorial q#/q, then q#/(q q'), ..., each a real primorial axis, k_i periods each, direction down. Landing after the list: -1 + 2 (q# - sum k_i P_i)"; "The descent stops at P_s, the first primorial above q/2"; "the landing is 2 t P_s - 1 for an integer t" (L188-192).
- a14. The t-line and stripes: "A gear g above the base strikes the left member iff 2 P_s t = 1 (mod g), the right iff 2 P_s t = -1 ...: two teeth per gear, t_0 and -t_0 ..., gap between them P_s^{-1} mod g" (L200-203); "One drawing per primorial P_s serves every machine 2 P_prev <= q < 2 P_s" (L207-208); "the first gap of the stripes" (L213).
- a15. The settle walk: "the full-memory settle walk (descending, K = 15, flex rule, no repairs)"; a step's moves are "the thirty (fifteen periods, up and down, inside the range)"; "The walk takes the move with the fewest gears on a tooth" (L247-252). Keeping move: one "that keeps every visited gear off its teeth" (L249-250).
- a16. Free regime: "the mirror shrunk to {2, 3, g} at every step (5 and 7 visited as gears) and forty periods each way" (L263); "the eighty spaced columns L +- 12 g k" (L266); "the free regime (the top i gears all above 2i)" (L285).
- a17. `cand c s k = c + s k` ("the candidate columns of a step (s = 2 g columns for the mirror {2, 3, g}, either sign)") and `StepOpen G c s K P`: "some candidate within K periods is a column of the window (1 <= m, 6m + 1 < P^2) that no gear of G strikes" (L297-300).

## Laws, each with its status

- b1. `home_open` (MirrorWalk.lean): the home pair is open to every gear. Kernel (L11, L178).
- b2. "Exact: base_{k+1} is contained in base_k, so P_{k+1} | P_k" (L19).
- b3. `spiralP_eq` (MirrorWalkLevels.lean, round 53): "the landing is n + 2 P_k A_k". Proved (L25-26).
- b4. `spiralP_modEq`: "the landing is congruent to n modulo P_k". Proved (L27).
- b5. `spiralP_left_member`: "a left member lands on a left member, since 6 | P_k". Proved (L28).
- b6. `spiralP_le` (from `altSum_le_head`): "the landing is at most n + 2 P_k g_1". Proved (L31-32).
- b7. "Deepest level (base {2, 3}, gears {5} or {5, 7}): landing 59 or 23. Exact, both twins." (L36).
- b8. E_1 "in the sub-window (sqrt q, q] at 288 of 294 machines to 2000; itself a twin at 99 of 294 (measured)" (L37-38).
- b9. E_0 "in the window at 299 of 299, itself a twin at 25 (measured). E_0 = E_1 (mod P_0)" (L39-40).
- b10. `strikes_landing_iff`, `final_step_twin`, `own_landing_iff` (MirrorWalkFinal.lean). Proved (L46-48).
- b11. `final_flip_below_square` ("from E <= q with h <= q the landing stays below q^2 once q >= 8"), `final_flip_above_q` ("it enters the window iff 6h > q - E"). Proved (L49-50).
- b12. Measured final flip: "from E_1 directly with h above sqrt q: a passing h at all 294 machines with a sub-machine"; "From E_0 with h above sqrt q: all 299 machines"; "From E_1 with a sub-machine gear h at most sqrt q, landing in the sub-machine's window: 292 of 294 (the two failures have b_1 = 5 ...)" (L51-55).
- b13. With the level rule b_k >= 11, machines 11 to 2000: "top-level final flip passes at all 299; of the 273 machines with a sub-machine, E_1 lies in the sub-window at 273, is itself a twin at 113, the final step one level down ... passes at 273, and the direct final flip from E_1 with h above sqrt q passes at 273. No failure of any part at any machine tested." Measured (L84-88).
- b14. Fields reading at q = 499 (E_1 = 71): painted h listed with row and field id; "9 of 87 pass"; q = 1999 (E_1 = 239): "16 pass" (L89-95).
- b15. "The landings E_1 + 6h are at most 7q, in the first stretch of the window, where the products:j orders are 2 and 3 only and the painting rows are the small gears 5, 7, 11, 13" (L96-98).
- b16. "A composite member of a landing at most 7q has its smallest gear at most sqrt(7q) ... Larger rows appear only as the cofactor of a smaller row's kill (the lower:g reading), never as the first painter." (L103-106).
- b17. "the final flip from E_1 is exactly: a gear h in ((q - E_1)/6, q] standing in none of the two classes of any row up to sqrt(7q)" (L115-116).
- b18. Pattern one level down: "a valid h for q located at 25 of 273 machines" (L126-127); sub-machine as locator "135 of 273; with the mirror {2, 3, h''} ... 232 of 273" (L129-130). Measured.
- b19. Wider mirrors: "{3, h''} k = 1: 135; k = 1..3: 242. {2, 3, h''} k = 1: 232; k = 1..3: 254. ... {base_0, h''} (P_0 = 210): 0 ... Any of these: 264 of 273; the nine failures are 127, 131, 137, 139, 149, 151, 157, 163, 167"; "From E_0 ...: 0 for every mirror" (L142-147). Measured.
- b20. Two chained flips: {3, h}: "264 of 273, the failures again 127 to 167. With {2, 3, h} (12h steps): 263, failures 367 to 421 instead. Either family: 273 of 273"; "From the deeper landing E_2: none exists below q = 14641"; "From E_1 with the top machine's three smallest high gears as h'', k up to 3: 63" (L157-161). Measured.
- b21. Kernel MirrorWalkDescent.lean ("round 54, built, 0 sorries, standard axioms"): `descent_open_base`, `descentEnd_eq`, `descentEnd_form`, `descent_in_window`, `descent_strikes_iff`, `descent_teeth_symmetric`, `descent_reflect`, `descent_gap`, `descent_gap_one` (L173-203).
- b22. "every t in the window's range is reachable (exact: choose the k_i greedily)" (L192-193).
- b23. Primorial descent, measured: "A twin among the landings at all 299 machines 11 to 2000" (L212).
- b24. "The first gap of the stripes at t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 for P_s = 5# to 37#, against reaches at the smallest machine of 2, 8, 38, 355, 3534, 53740, ..." (L213-214). Measured.
- b25. "Below the first gap every painter is a gear whose tooth sits exactly at t, a prime factor of 2 t P_s +- 1 above the base; no periodic tooth reaches before the first gap at any primorial to 31#" (L215-217). Measured.
- b26. Kernel MirrorWalkInWindow.lean ("round 56, built, 0 sorries, standard axioms"): `in_range_move`, `window_move`, `base_fits`, `stays_in_range` (L229-240).
- b27. Settle defects: "on 210 machines to 3947. At 27 machines some step has NO move among the thirty ... that keeps every visited gear off its teeth: q = 11, 13, 17, 23, 61, 67, 73, 79, 83, 89, 127, then 431 (7 such steps), 443, 461 (8), 479, 499 (6), 521, 547, 569, ..."; "the landing is a twin at all but the three smallest of those machines" (L248-253). Measured.
- b28. Free regime, measured: "the walk never lacks a keeping move at any step of any machine 29 to 2000, and every landing is a twin (294 machines)" (L264-265).
- b29. Kernel MirrorWalkSettleFree.lean ("round 57, built, 0 sorries, standard axioms"): `strikes_iff_offA`, `resA_card_le`, `keeping_move_free` ("if every gear of G exceeds 2 |G| (and is coprime to s), some k at most 2 |G| gives a candidate open to every gear of G") (L269-276).
- b30. Coverage of the free regime: "q = 101: 15 of 24 steps (down to gear 37); 499: 64 of 93 (to 131); 997: 117 of 166 (to 239); 1999: 219 of 301 (to 439); 4999: 501 of 667 (to 1009); 9973: 940 of 1227 (to 1889). About three quarters of the steps are proved" (L285-288).
- b31. Kernel MirrorWalkConditional.lean ("round 58, built, 0 sorries, standard axioms"): `walk_twin_of_stepOpen`: "with G holding every prime from 5 below P, StepOpen gives a twin prime pair inside the window" (L296-302).
- b32. "StepOpen at the last step: measured at every machine to 2000, margin four to fourteen of eighty candidates; open" (L307-308).

## Regularities whose mechanism is open

- c1. The final flip's h exists at every machine tested: 294 of 294 / 299 of 299 (L51-53), 273 of 273 under the level rule (L87, L134). mechanism: open: "Part 5, existence ... Open" (L65-68).
- c2. E_1 lies in the sub-window at 273 of 273 (L85); itself a twin at 99 of 294 / 113 of 273; E_0 itself a twin at 25 of 299 (L38, L40, L86).
- c3. Two-flip locating walk works at 273 of 273 "but the mirror family that works differs by machine" (L164-165).
- c4. Failure clusters: the nine failures 127..167 "where the sub-machine is {5, 7, 11} over {2, 3}" (L144-145); with {2, 3, h} "failures 367 to 421 instead" (L158-159). The second cluster has reason: open.
- c5. Primorial descent: a twin among the landings at all 299 machines (L212).
- c6. First gap of the stripes at t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 against reaches 2, 8, 38, 355, 3534, 53740 (L213-214).
- c7. "no periodic tooth reaches before the first gap at any primorial to 31#" (L216-217).
- c8. The settle walk "succeeds by recovering, not by never failing" - one or two gears left on a tooth and "later steps re-settle them; the landing is a twin at all but the three smallest of those machines" (L251-255).
- c9. Free regime: never lacks a keeping move at any step of any machine 29 to 2000 (294 machines), including the open tail "with eighty candidates against up to three hundred visited gears: far beyond what the free-regime count gives ... which means the struck classes overlap heavily there" (L289-292).
- c10. StepOpen margin "four to fourteen of eighty candidates" at every machine to 2000 (L307-308).
- c11. Pass counts of the final flip: 9 of 87 gears at q = 499, 16 at q = 1999 (L93-95).

## Construction arguments

- g1. "a left member lands on a left member, since 6 | P_k ... This is why 2 and 3 must sit in every level's base: without 3 in the deepest base the landings came out as right members and no final flip passed (measured ...)" (L28-30). Proved (`spiralP_left_member`).
- g2. "The base gears of the machine no longer need E = -1 mod P_0; the alignment needed is only E = 5 mod 6, carried by 2 and 3 at every level (proved)." (L76-77).
- g3. "The landings are low: E_1 <= q, so the final flip's landing E_1 + 6h sits in the first sixth of the window's length and the flip enters the window iff 6h > q - E_1 (proved)." (L74-75).
- g4. Final flip: "gear g strikes the landing iff 6h = -E or -(E + 2) mod g ...; a landing every gear up to q misses, below q^2, is a twin prime pair" (L46-48).
- g5. Level rule: "a level needs a window long enough for a flip of 6h with h a gear of the level above: at b = 7 the window (7, 49] is shorter than 6 * 5 from the landing 23, at b = 5 the level over the single gear 5 overshoots" (L81-83).
- g6. Rows of the stretch: "A composite member of a landing at most 7q has its smallest gear at most sqrt(7q) ... The rows that decide a column are therefore the gears up to sqrt(7q)" (L103-105), giving "Three conditions on h per row g of the sub-machine (h itself not 0 mod g, since h is a gear; h not a_g; h not b_g), two per row between sqrt q and sqrt(7q)" (L116-118).
- g7. The recursion: "The same statement one level down is the sub-machine's window statement, reached by the same walk, which is where the recursion would close if the final flip's existence were proved from the parts." (L66-68).
- g8. "a locating flip has to start from a landing at most q" because from E_0 "n = E_0 + ... exceeds q" (L146-147).
- g9. Primorial descent: the up flip "Carries every residue: open to every gear of the machine" (L182-183); "Every P_i and q# are multiples of P_s, so the landing is 2 t P_s - 1 for an integer t" (L191-192); "the residues of the base are carried from home to the landing by construction" (L197-198); teeth "Fixed by g and P_s alone" (L203).
- g10. Piece 1: "if the mirror fits (4 P g <= q^2 - 2) then one period up or one period down stays in [0, q^2 - 2]" and `window_move`: "the walk can always end inside the window" (L230-235).
- g11. Piece 2: "the walk succeeds by recovering, not by never failing. Piece 2 cannot be a one-step lemma" (L255-256).
- g12. Free regime: "each gear strikes at most two of 2|G| + 1 consecutive candidates because its period exceeds their span" (L275-276).
- g13. The walk's theorem as one implication: "[the walk stays in the window: proved, round 56] + [every step of the free prefix has a keeping move: proved, round 57, a fraction ln q / (ln q + 2) of the steps] + [StepOpen at the last step: measured ...; open] => a twin prime pair in (q, q^2]" (L303-309).

## The owner's words

- d1. Section heading: "Wider mirrors for the locating flip (owner: keep going; 2026-09-14, later)" (L138).
- d2. "2026-09-14, owner's construction: a walk that carries every residue from an open pair (the primorial does) and still converges in the window: flip on the machine's primorial, then flip back on partial primorials." (L171-173).
- d3. "Owner: one piece at a time; the walk needs to be proven in the window." (L228).

## Open leads

- f1. "Part 5, existence: that from the level landing some gear h of the level above gives a landing no gear strikes. ... Open." (L65-68).
- f2. "no walk of the level below locates it by a fixed rule yet. The open item is unchanged in content: existence of a gear h in ((q - E_1)/6, q] outside the two classes of every row up to sqrt(7q)." (L134-136).
- f3. Which mirror family works at which machine (L164-166): not characterised.
- f4. The deeper landing E_2 for q >= 14641 (L160): not tested.
- f5. Primorial descent: "That the stripes of P_s have a gap at some t at most (q^2 - 1)/(2 P_s)" (L221-222). Open.
- f6. The first-gap values and "no periodic tooth reaches before the first gap" (L213-217): measured, nothing later in the file picks them up.
- f7. Piece 1: "What the piece does not cover: the gears g with 2g + 3 > q (the top few, visited first from home, where the column is low and the up move fits anyway)" (L241-242) - the parenthesis is the only treatment.
- f8. "the remaining quarter, the gears below roughly q / 4.5 down to 5, is the open tail" (L288-289).
- f9. "the struck classes overlap heavily there; that overlap is the joint behaviour the twin statement asserts" (L291-292) - the overlap in the tail is named, not measured or worked.
- f10. "StepOpen at the last step: ... open" (L307-308).
- f11. E_0: "the machine's base gears 5, 7 do NOT see column h at the final flip here (E_0 is not -1 mod P_0); the walk passes without that" (L40-41) - noted, not followed.
