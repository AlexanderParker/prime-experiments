# docs/proof-search/anchor-235.md

## Objects

1. Cycle `j` (L10-11): "the numbers 30j+11, 30j+13, 30j+17, 30j+19, 30j+29, 30j+31 - three whole twin slots 11|13, 17|19, 29|31 - i.e. slots k = 5j+2, 5j+3, 5j+5 (numbers 6k +- 1)".
2. Anchor-open slots and numbers (L12): "anchor-open slots = k mod 5 in {0, 2, 3}; anchor-open numbers = 1, 11, 13, 17, 19, 29 mod 30".
3. A gear's hits and their cycle index (L13-14): "gear q's hits = the anchor-open multiples q x m, m in 1..29 with q x m open, repeated every 30q; the cycle index of a hit n is (n - 11) div 30."
4. The anchor 30 (L18-24): "30 is the smallest anchor with untouched-cycle structure at every gear and the largest where that structure starts at the very next gear".
5. The four classes by `q mod 30` (L28-31): "q = +-1 : m = 1, 11, 13, 17, 19, 29 ... q = +-13 : m = 1, 7, 13, 17, 23, 29".
6. Clean end zone (L45-47): "the window +-h_q around every multiple of 30q, h_q = q for the classes +-1, +-11, +-13 and 7q for the class +-7".
7. Slot sharing classes (L60-63): "two gears share a slot in exactly 4 residue classes mod q x q' - two where both sit on the same number (multiples of q x q'), two where each takes one number of the slot (double kill)".
8. Section (L67): "Per section (q^2, q'^2), nothing from lower windows".
9. Untouched-cycle residue sets (L76-80): "Cycle j is untouched by gear q iff j mod q avoids six residues, ((q x m - 11) div 30) mod q over q's six m (five residues for q = 7)".
10. Open-cycle pattern (L82-83): "a fixed pattern of period prod q with prod (q - 6) open cycles per period".
11. Walk to the next open cycle (L91-93): "start at the cycle holding q^2, step j, test j mod q against the residue sets of every prime q <= sqrt(30j + 31), smallest first; no primality test anywhere."
12. Open slots and the slot walk (L108-110): "two forbidden residues per gear instead of six (the teeth +-u_q). Open slots under 7..Q: period prod q, prod (q - 2) x 3/5 per period, never zero."
13. The kernel's window (L117-119): "numbers (y, y^2], i.e. slots (q/6, W], W = (q'^2 - 1)/6) is the opening stretch of that pattern."
14. Full-period words in blocked-slot counts (L124-125): "the corpus F is these plus one".
16. Record decomposition (L155-157): "an old stretch of consecutive openings x_0 < ... < x_J with every interior opening killed by q' and both end openings surviving; kills = J - 1."
17. Section-9 conventions (L176-177): "F, F_2, F_3 are blocked-slot counts (corpus F minus 1); F_m is the largest sum of m consecutive gaps of the old word {5..q} minus 1; F' = F(M + q')."
18. Counterfactual teeth (L204): "Teeth {a, a + delta}: only delta matters".
19. 3-sparse stretch and `G_t` (L214-216): "a stretch of the old word in which every q'-window holds <= 2 openings (\"3-sparse\"). Let G_t(M, q') be the longest stretch in which every q'-window holds <= t openings (G_0 = F once F >= q')."
20. Counting criterion and q'-window criterion (L232-235): "min openings in an F + q' + 1 stretch against the two-progression capacity 2 ceil((F + q' + 1)/q')"; "some q'-window of every F + q' + 1 stretch holds >= 3 openings".
21. Covering form (L257-260): "F + 1 is the longest interval [0, L) that offsets (c_g) can cover with every i congruent to c_g or c_g + d_g (mod g) for some g; F_2 and F_3 allow one and two holes; G_2 allows at most two holes per q'-window."
22. Search instruments (L260-265, L359-360): "ea_cover.py is a genetic algorithm on the offset genome"; "ils_cover.py is best-response coordinate ascent with sideways moves and random kicks"; "memetic.py: the genetic algorithm with every child polished by the best-response sweep".
23. Hole-price model (L290-293): "the number of gaps >= L in one period falls like exp(-lambda L) with lambda between 0.46 and 0.69".
24. GP components (L300-302): "a_g = (u_g - s) mod g, b_g = (-u_g - s) mod g (distance from start s to gear g's next tooth)".
25. Walk `W(s)` and layered hop `H_g` (L306, L314-315): "W(s) (distance to the next opening)"; "H_g(s) = W_g(s) - W_{g-}(s), the hop the top gear adds at the lower walk's landing x".
26. Layered closure (L327-329): "W_g(s) = W_{g-}(s) + sum over hits of (1 + W_{g-}(landing + 1))".
27. Hit law, chain law, `d_g` (L371-374).
28. Chain depth (L380-386 table; L457-458): "D_g is the layer's chain depth (longest run of consecutive lower openings on the teeth)."
29. Survivors `S_g` of the record stretch (L397-398).
30. Nested residue formula (L452-455): "W_g(s) = W_M(s) + h1 (1 + W_M(x + 1)) + h1 h2 (1 + W_M(x1 + 1)) + ... (D_g terms)".
31. Gap-sequence form (L470-471): "Layer g's gap sequence is the lower gap sequence with consecutive gaps merged at every prefix sum = +-u_g (mod g)."
32. One-lower-period record computation (L480-481): "D_g = longest run of consecutive lower openings with residues in one set {r, r + d_g}; F_g+1 = max over such runs of (gap before) + (run span) + (gap after)."
33. Three exact forms of the walk (L498-502): nested, flat ("W(s) = min over the openings o of (o - s) mod P"), scan ("W(s) = sum_{j >= 1} prod_{i < j} B(s + i)").

## Laws, each with its status

1. L18-19: "a single gear q >= 7 hits 6 numbers per run of 30q and leaves q - 6 cycles untouched (2 for q = 7, two hits share a cycle)." Stated; checked per item 2.
2. L33-37: "Checked for every prime 11 <= q <= 5000: six distinct hit cycles, q - 6 untouched. Clean ends ... from q = 37 on, no exception above; exceptions below: 11, 13, 17, 19 both ends hit; 29, 31 first cycle hit (the gear's own prime q x 1); 7 and 23 clean at both ends."
3. L39-41: "Forced, no favourite slot type: ... every gear hits each slot type (11|13, 17|19, 29|31) exactly twice per run - once on the lower number, once on the upper."
4. L47-48: "Two zones drift by 30(q' - q) per period and realign exactly at 30qq'; a set of zones stacks exactly at 30 x prod q; the joint zone density is prod (2h_q / 30q)."
5. L50-53: end-zone alignment, "exact search over n in [1369, 10^7] - ZERO solutions. Closest calls: missing one gear's zone never past n = 1680 ..., missing two never past 2478, missing three never past 3550."
6. L58-59: "Hit points of two gears q, q' coincide only at multiples of q x q' (first 1517 = 37 x 41). Nine gears 37..71 below 300000: untouched numbers 50141 against prod (1 - 1/q) x anchor-open = 50165."
7. L60-65: "At slot level ... the sharing is exact ... 12/5 of these per q x q' are anchor-open; three gears share a slot only mod q x q' x q''. Tooth density sum 2/q over 7..47 is 1.257 against a blocked fraction 0.745: 0.512 of the teeth land on already-blocked slots, and that waste is entirely this rigid sharing."
8. L67-72: per section "to q = 5000: every section holds an aligned slot (a twin); minimum per section rises 2, 3, 6, 7, 19, 21, 42, 51, 68 ...; the longest blocked run ... grows like q^0.51 (fit q >= 100) ...; Aligned count = anchor-open x prod_{7<=g<=q}(1-2/g) x 0.66-1.0." Measured.
9. L76-89: the cycle rule; "Below 10^8: 156 such cycles ..., all on the rule and none off it; 15350 cycles with two of the three twin slots; 409142 with one; 2908685 with none."
10. L91-95: cycle walk "lands at j = 601, 601, 13075, 33411, 833056, 3390372, 333444712 (all six numbers prime, checked afterwards)".
11. L97-100: "1226 sections, 1088 with no open cycle, 121 with one, 16 with two, 1 with three".
12. L102: "for any finite gear set open cycles exist for ever (prod (q - 6) per period, CRT)."
13. L108-113: slot walk from `q^2`: seven landings listed, "All twins."
14. L124-136: full-period table for q = 7..23 (period, worst run, window W, open in window, run entering the window), "matching the ladder 7, 11, 18, 25, 34 exactly"; "144 runs >= W covering 2.3% of the period" at q = 17.
15. L137-140: "to q = 5000: at most 0.663 of the section, q = 137; first twin a median 18 slots past q^2, max 264 at q = 4637"; "The worst runs sit deep in the period in mirror pairs ..., never at the window".
16. L142-149: "F(q) < W(q) - q/6 forces a survivor in the window whatever the pattern does at q^2. Measured F/W = 0.25 flat from q = 5 to 53"; "(D) ... holds at every computable rung through 59 (203 against budget 204 at 53 -> 59)"; "If (D) holds at every rung then ... twins infinite."
17. L149-151: "The increment law is not generic (lateral.md 1699: violated in 5-40% of counterfactual tooth placements)".
18. L159-164: table of record decompositions at four rungs and 53 -> 59.
19. L171-172: "Extensions realised: +4, +7, +7, +9 against allowances 13, 17, 19, 23; +16 of 59 at 53 -> 59."
20. L180-189: decomposition table at rungs +7 .. +29; "All figures are exact over the full period, rungs {5}+7 through {5..23}+29 (P = 37182145)" (L177-178).
21. L193-195: "Lower side, forced with no computation: F' >= F_2(M). ... The best one-kill run equals F_2 at every rung."
22. L196-199: "Upper side: F' - F_2 = 1, 0, 0, 2, 0, 3, 4 against s_min = 2, 4, 4, 6, 6, 8, 10 - the increment law, over every kill chain, not only the record".
23. L200-202: "Interior gaps of the record chain are exactly +-2u' mod q', never a multiple of q' ... a chain of m kills spends at least (m - 1)(q' - 1)/3 slots on its interior."
25. L213-221: "F_2 <= F'(real teeth) <= max over delta F'(delta) <= G_2, and F_3 <= max over delta F'(delta)" (argument given in the text).
26. L224-229: table of `F, F_2, F_3, G_1, G_2, F + q'` and margin `F + q' - G_2 = 4, 5, 4, 9, 13` at rungs +13 .. +29.
28. L241-243: "F_3(M) - F(M) <= q' ...; measured 3, 6, 9, 12, 10, 10, 16 against q' = 7 .. 29".
29. L245-248: "Record gaps are isolated ... F_2 - F = 2, 2, 4, 5, 7, 6, 5 against q' - s_min = 5, 7, 9, 11, 13, 15, 19."
30. L262-275: search results past rung 29, "Everything below is therefore a lower bound (exact corpus F in brackets)"; table for {5..29} .. {5..53}.
32. L283-288: tooth spacing at rungs 41 -> 43, 43 -> 47, 47 -> 53: "No delta approaches F + q' at any of the three rungs; the real spacing is never the worst one."
33. L290-295: hole-price prediction against measurement;
34. L306-312: GP direct target "plateaus at 55.6% (baseline \"always 0\" is 29.7%)".
35. L314-325: GP layered target "at 90.8% (92.2% on the unseen rung)"; "the fraction of starts with no hit is exactly 1 - 2/g (0.8182, 0.8462, 0.8824, 0.8947, 0.9130 at g = 11, 13, 17, 19, 23)".
36. L338-342: "H = hit0 (hit0 + L1), i.e. 1 + W_{g-}(x + 1) on a hit, at 99.80% exact (99.66% on the unseen rung)".
37. L348-354: 667 layered walks, "every landing is a twin prime pair; walk length median 19, maximum 265 at q = 4637"; "Total hops equal the walk length in every walk. That is an identity"; "gear 5: 7564 of 18743 hops = 0.404 against 2/5; gear 7: 0.175 against 0.171; gears <= 13 make 71%".
38. L359-362: memetic search "reaches F = 99, 99, 100 at {5..43} (exact 102) and 114, 114, 116 at {5..47} (exact 117)".
39. L371-388: hit law and chain law with the chain table; "The law holds without exception (every realised double-hit gap is in its class)." Scope "Over the full period of every machine {5..23}".
40. L400-410: survivor tables of the record stretch against random stretches, {5..11} .. {5..23}.
41. L418-424: top-layer residues of each record stretch.
42. L431-438: "P(x + 1 open | x is a g-hit) = P(open) x g / (g - 2), measured 0.2342 = 0.2139 x 23/21 at {5..23} for g = 23, 0.2390 for g = 19 ..., 0.2994 for g = 7 ..., all exact to four places."
43. L446-461: nested formula; "the capped formula equals the true walk at every slot of the full period for {5,7}, {5..11}, {5..13}, {5..17}, {5..19} (periods 35 to 1616615; all exact)."
44. L463-465: size "prod (1 + D_g) bottom evaluations: 3, 6, 18, 54, 162, 648, 1944 for the machines up to {5..29}."
45. L470-478: gap-sequence form, "deletes exactly 2/g of the lower openings (6 of 21, 30 of 165, 270 of 1755, 2970 of 25245, 44550 of 423225 - exact, not approximate), leaves prod (g - 2) gaps per period"; "the g copies of the lower period ... realise every deletion phase r in Z_g exactly once".
46. L483-486: "chain_depth.py computes both on one lower period: F = 4, 6, 10, 17, 24, 33, 42 for {5..7} through {5..29}, all equal to the corpus, the last from 7952175 lower openings instead of a 6.5e9-slot period (819 times smaller ...)".
47. L498-504: static sizes of the three exact forms at {5..19}: 162, 378675, and "F + 1 = 25 terms of pi(q) = 6 gear tests".
48. L506-514: lazy cost "exactly 1 + (crossed slots not on 5's teeth) bottom evaluations - checked at every slot of every machine to {5..19}"; means 1.37 .. 2.36, maxima 3, 4, 7, 11, 15.
49. L516-524: GP simplification "327 -> 65 nodes in 1253 generations, exact on all 35 slots".
50. L526-529: per-layer hop forms "hit0 (L1 + hit1 L2) at layers 13 and 19 (exact on the full periods 5005 and 1616615) and hit0 (L1 + hit1 (L2 + hit2 L3)) at 23 (exact on 37182145)".

## Regularities whose mechanism is open

1. L35-36: "Clean ends (first and last cycle of the run untouched) from q = 37 on, no exception above" (to 5000).
2. L59: "untouched numbers 50141 against prod (1 - 1/q) x anchor-open = 50165."
3. L67-72: "every section holds an aligned slot (a twin)"; minima rising; run "grows like q^0.51"; the factor "0.66-1.0".
4. L87-89: "Survivors split 78/78 between j = 0 and j = 6 mod 7.
5. L95: "Gear 7 makes ~71% of the rejections, 7 + 11 + 13 ~93%."
6. L98-100: "longest dry stretch 50 sections (q = 7079..7549); position inside a section uniform (quartiles 0.24, 0.48, 0.74)."
7. L110-113: every slot-walk landing from `q^2` a twin (seven starts); L349: "every landing is a twin prime pair" (667 walks).
8. L137-140: "the run the pattern has AT q^2/6 is short (to q = 5000: at most 0.663 of the section ...)"; "The worst runs sit deep in the period in mirror pairs ..., never at the window".
9. L143: "Measured F/W = 0.25 flat from q = 5 to 53".
10. L146-147: (D) "holds at every computable rung through 59 (203 against budget 204 at 53 -> 59)."
11. L168-169: "old gaps are mixed parity (odd slightly ahead: 69/66, 793/692, 12193/10082, 210051/168624)".
12. L196: "F' - F_2 = 1, 0, 0, 2, 0, 3, 4 against s_min = 2, 4, 4, 6, 6, 8, 10".
15. L224-229: `G_2 = F_3` at rungs +13, +17, +29 (15, 22, 49) and margins 4, 5, 4, 9, 13.
16. L234-236: "the q'-window criterion ... holds at all eight rungs, exactly 3 at 13, 17, 19, 29."
17. L242-243, L280-281: `F_3 - F` "about half of q' with no clear trend (0.43, 0.55, 0.69, 0.71, 0.53, 0.43, 0.55)"; past rung 29 "ratios 0.71, 0.73, 0.22, 0.44, 0.43, 0.51, 0.27."
18. L245-249: "the neighbours of every record gap are (1,2) at {5,7}; ... <= 7 at {5..29}"; "This is the part with no teeth in it at all: why a record-size gap of a CRT word has only small neighbours."
19. L290-294: gap tail "falls like exp(-lambda L)"; predictions 2.6, 3.9, 6.2, 6.6, 6.2 against 4, 5, 7, 6, 5.
20. L323-325: "one hit 18%, 15%, 11%, 10%, 8.6%, two hits 0.2-0.3%, three hits essentially never"; "Given one hit the hop is ... 1 (11-26%), 2 (27-54%), 3, 5, up to the lower record."
21. L353-354: "Hops by gear come out at the density rates".
22. L362-363: "The record covers past rung 41 sit in narrow optima that neither crossover nor local sweeps reach reliably".
23. L380-390: realised double-hit gaps equal the whole admissible list at layers 7, 13, 17, 19, 23, and "Layer 11 never hops twice: the only admissible gap 4 is never presented at a hit".
24. L407-411: "At the bottom layers the record stretch is an ordinary stretch ...; the record is made at the top three or four layers"; "The three longest gaps of every machine share the same profile to within one survivor."
25. L428-429: "The records of {5..13} through {5..19} start at slots 123, 118, 111 (numbers about 670-740), i.e. right after 19^2 the periodic word already shows its record."
26. L509-512: lazy-cost means "1.37, 1.61, 1.87, 2.11, 2.36" and maxima "3, 4, 7, 11, 15".
27. L520-521: "at {5,7} a chain of two hits happens on one tooth of 7 only".

## Construction arguments

1. L18-24: "The anchor 30 has 6 open numbers per cycle, so a single gear q >= 7 hits 6 numbers per run of 30q and leaves q - 6 cycles untouched ... So 30 is the smallest anchor with untouched-cycle structure at every gear and the largest where that structure starts at the very next gear".
2. L39-41: "q x m runs over the six residues 1, 11, 13, 17, 19, 29 mod 30 exactly once, so every gear hits each slot type ... exactly twice per run".
3. L45-48: end zones "drift by 30(q' - q) per period and realign exactly at 30qq'; a set of zones stacks exactly at 30 x prod q".
4. L58-65: "Hit points of two gears q, q' coincide only at multiples of q x q'"; "gear q hits k = +-u_q mod q, so two gears share a slot in exactly 4 residue classes mod q x q'"; "0.512 of the teeth land on already-blocked slots, and that waste is entirely this rigid sharing."
5. L76-85: "Cycle j is untouched by gear q iff j mod q avoids six residues"; "A cycle open under every gear q <= sqrt(30j + 31) has all six numbers prime."
6. L108-109: "two forbidden residues per gear instead of six ... prod (q - 2) x 3/5 per period, never zero."
7. L117-119: "At gear q the gears in play are 7..q, their untouched slots are a known periodic pattern, and the kernel's window ... is the opening stretch of that pattern."
8. L142-149: "F(q) < W(q) - q/6 forces a survivor in the window whatever the pattern does at q^2"; "If (D) holds at every rung then F(y) <= sum_{q<=y} q ~ y^2 / (2 ln y) against W ~ y^2 / 6, so F/W <= 3 / ln y < 1 for y > 20, a survivor in every window, twins infinite."
9. L155-157: "The new record of machine M + q' is an old stretch ... with every interior opening killed by q' and both end openings surviving; kills = J - 1. Consecutive kills differ by 0 (same tooth) or +-2u' (opposite teeth) mod q'".
10. L166-171: "the two openings bordering a big old gap both sit on teeth - same tooth when the gap is a multiple of q' (118 = 2 x 59), opposite teeth when it is +-2u' mod q'"; "since q' is odd the two opposite-tooth differences 2u' mod q' and q' - 2u' have opposite parity, so any gap parity has a tooth arrangement." Same stop, L171.
12. L200-202: "kills alternate teeth at the minimum stride.
14. L213-221: "Two teeth are two step-q' progressions, so within any q' consecutive slots they kill at most 2 openings. Hence a run of the new word is a stretch of the old word in which every q'-window holds <= 2 openings (\"3-sparse\")"; "three consecutive gaps d_0, d_1, d_2 - take delta = d_1 mod q' and kill both middle openings".
15. L232-234: two-progression capacity counting.
16. L290-295: "each allowed hole multiplies the number of admissible configurations by about the number of hole positions, so it buys about ln(F)/lambda slots".
17. L319-321, L327-333: "the hop is zero unless the top gear hits the landing, and then it is the lower word's walk again from x + 1"; "W_g(s) = W_{g-}(s) + sum over hits of (1 + W_{g-}(landing + 1)), with at most a handful of hits".
18. L351-353: "each traversed slot is counted once, at the layer of its smallest blocking gear."
19. L371-377: "the two teeth are d_g apart, so two hits on the same tooth differ by a multiple of g and hits on different teeth by +-d_g. Since a lower gap is at most F_{g-} + 1, the lower gap sizes that can carry a second hop at layer g are the short list {d_g, g - d_g, g, g + d_g, 2g - d_g, ...} cut at F_{g-} + 1, and the hop chain of g from x is exactly the maximal run of consecutive lower gaps after x lying in those classes."
20. L411-414: "So the behaviour that defines a record is: an ordinary lower stretch whose last few survivors sit exactly on the teeth of the last few gears".
21. L431-435: "the neighbour of a g-hit is g-free (the two teeth are d_g apart and d_g is never 1), and the other gears do not see g at all, so exactly P(x + 1 open | x is a g-hit) = P(open) x g / (g - 2)".
22. L440-441: "openings repel, since k and k + 1 must both miss every gear's tooth pair".
23. L451-461: "So the walk IS a closed nested residue expression of bounded depth per layer, built from the listed interactions only."
24. L474-478: "Because P_M is invertible mod g, the g copies of the lower period inside the full period realise every deletion phase r in Z_g exactly once ..., each phase deleting the lower openings with residue r or r + d_g. Hence the layer needs the lower opening residues mod g once, not the full period".
25. L506-514: "Entered lazily ..., the nested form costs at slot s exactly 1 + (crossed slots not on 5's teeth) bottom evaluations ... So the exponential static size is not a cost".

## The owner's words

The document names the human seven times. None of the seven is a verbatim quotation; each is the
manager's report of what the human asked, said or ruled.
1. L1: "The anchor 2,3,5 line (the human's line of enquiry)".
2. L299-300: "The human asked for a genetic algorithm hunting a closed form for the walk, in the machine's own parts."
4. L368-369: "The human's rule: a law defines behaviour, a density measures it. Two laws decide every hop, and one of them fixes the recursion depth per layer exactly."
5. L431: "Either side of a hit (the human's question)".
6. L470: "Gap-sequence form (the run-level meta-sieve the human described)."

## Open leads

1. L238-243: "What must be proved for every rung, both about the CRT word {5..q} only: sufficient: G_2(M, q') <= F(M) + q' ...; necessary for the delta-uniform form: F_3(M) - F(M) <= q'". The sufficient form is reported failing from rung 47 (L277); the necessary form "holds everywhere" on search lower bounds (L280) and is not taken further.
2. L206-211, L287-288: "(D) itself is teeth-free on every computed rung"; "No delta approaches F + q' at any of the three rungs". The delta-uniform statement `max over delta F'(delta) <= F + q'` is observed and nothing later picks it up.
3. L248-249: "This is the part with no teeth in it at all: why a record-size gap of a CRT word has only small neighbours."
4. L251-253: "extending F_3 and G_2 past rung 29 needs the ladder's stratified dictionary (the full period is too large)." Section 9a gives search lower bounds only ("Everything below is therefore a lower bound", L265).
5. L286-287: "real delta = 18 gives 129 (exact 144; the search is weak here)."
7. L332-333: "A closed form for W_g would need a closed form for W_{g-} at the shifted landings; none has been found."
8. L356-357: "what has not been found is a formula that collapses the recursion."
9. L363-364: "the F_2, F_3, G_2 entries at rungs 47 and 53 in the table above are probably a few slots low."
10. L389-390: "Layer 11 never hops twice: the only admissible gap 4 is never presented at a hit" (reason: open, not returned to).
11. L391-393: "the depth grows with the number of admissible gaps, i.e. with F_{g-} / g" (not taken further).
12. L428-429: "right after 19^2 the periodic word already shows its record." (not returned to)
13. L467-468: "No cross-layer cancellation was found that shortens it; none is claimed absent."
15. L531-532: "P3 not tested by this run: hit_i were free primitives, cheaper than the residue tests that would replace them, so the GP had reason: open to rediscover the chain law."
16. L536-538: "none is known here and none was found."
17. L102-104: the sextuplet question "open, stronger than twin primes."
18. L242-243: "about half of q' with no clear trend".
