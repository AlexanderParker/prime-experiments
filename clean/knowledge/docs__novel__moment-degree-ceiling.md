# docs/novel/moment-degree-ceiling.md

## Objects

1. Covering question and coverable width - "is there a window of W consecutive slots in which every slot is blocked by some gear?" (L51-52); "max coverable width  =  F(M) - 1        (EXACT, not a model)" (L69).
2. A_q(i) - ""gear q blocks slot i"" (L66).
3. Degree-l cut - "any polynomial g of degree <= l in the indicators with 1{union A_q} <= g pointwise" (L71-72).
4. Degree-l relaxation at width W - "keeps, per l-subset of gears, a joint phase distribution, and imposes E[g] >= 1 at every position for every degree-l cut g" (L72-74).
5. Uniform product measure - "every gear's phase independent and uniform" (L59-60).
6. S1(y) - "the expected number of gears blocking a slot, S1(y) = sum_{5<=q<=y} 2/q" (L60-61).
8. Sharp (multivariate) ceiling machine and aggregated ceiling machine - "AGGREGATED ceiling machine (binomial moments only; a LOWER bound on the sharp one - the aggregated relaxation is weaker)" (L90-97).
9. Chain / Kounias cut family and its slope - "s(chain)  =  S1 * prod_{k in chain} (1 - 2/q_k)  +  beta(chain)" (L114-118).
10. Rung width B(y) - "a certificate of width exactly B(y) = F(prev) + y, i.e. an integrality gap no worse than B(y)/F(y)" (L21-22).
11. Consistent degree-l relaxation - "the Sherali-Adams-style consistent hierarchy at that degree" (L44-46).
12. Farkas vector lam - "lam.m > 0 and sum_{S subset x} lam_S <= 0 for every nonempty atom x" (L170-171).
13. Composed Costello-Watts row and its width threshold W_u(y) - "E_uniform[f](y, W)  =  W * Pi(y)  -  Delta(y, W), Pi(y) = prod_{5<=q<=y} (1 - 2/q)" (L285-295).

## Laws, each with its status

1. IP exactness - "CRT realises every phase tuple, so max coverable width = F(M) - 1. Asserted against period sieves at machines 7..19." (L161-162).
2. Relaxation validity - "LP infeasibility at W implies F(M) <= W" (L163-164). Status: proved (validity chain (b)).
3. Vacuity criterion - "if the uniform product measure's degree-<=l moments admit a completion nu with nu(empty) = 0, then for every degree-l cut g, E_product[g] = E_nu[g] >= E_nu[1{union}] = 1" (L165-168). Status: proved; "The completion is exhibited as an exact rational vector and all its moments are asserted equal" (L168-169).
4. Status: "SCRIPT-VERIFIED with EXACT rational arithmetic, both directions" (L3-7).
5. Aggregated ceilings: 1 -> 13; 2 -> 19; 5, 6 -> "between 3000 and 5000"; 7, 8 -> "> 12000" (L96-102). Status: exact computation of a relaxation; lower bounds on the sharp ceilings (L185-186).
6. THE DEGREE LAW - "l(y)  ~  2 * S1(y)  ~  4 log log y            (measured, exact points)"; S1 at the aggregated ceiling "1.02 (l=1), 1.24 (l=2), 2.12 (l=3,4), 3.14 (l=5,6)" (L104-108).
7. Chain slope identity "s = S1 * prod + beta" (L118). Status: "exact closed form" (L114); "asserted equal to the term-by-term chain slope for chains of depth 1..3 at machines 19..37" (L176-177).
8. Chain death machines - "depth t: 0 1 2 3 4 5 6 / dead from y: 13 53 277 1553 13997 156131 > 10^6" (L125-126). Status: "a rigorous death machine for EVERY depth-t chain" (L123).
9. "the chain must reach z ~ exp(sqrt(2A log log y)) - an EXPONENTIALLY higher degree than the sharp requirement 4 log log y" (L130-131). Status: stated.
10. Round 23 (1) - B(y)/F(y) "Measured exactly at the steps 7->11 ... 37->41: 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42"; "asymptotically 1, since B(y)/F(y) = 1 + (y - (F(y) - F(prev)))/F(y) and y/F(y) -> 0" (L22-26). Status: measured exactly at 9 steps; the limit is asserted with that identity.
11. Round 23 (2) - Costello-Watts transferred to the two-teeth machine: "F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322, i.e. 3.2x to 7.5x above the true F, where the dual certificate is at 1.14x-1.82x and proves the rungs" (L37-41). Status: measured (`research/cw_transfer.py`).
12. Round 23 (3) - "every ceiling machine below is also the ceiling machine for the Sherali-Adams-style consistent hierarchy at that degree. Consistency buys WIDTH, not MACHINES." (L42-47). Status: argued (product measure is a feasible point).
14. "for weights 4/(q_i q_j) the maximum spanning tree is the star at the smallest gear, so Hunter-Worsley collapses to Kounias with k = 5 here" (L253-255). Status: "Noted in passing".
15. Round 25 - composed Costello-Watts row: "E_uniform[f](y, W)  =  W * Pi(y)  -  Delta(y, W) ... Delta >= 0, Delta = o(W)"; "NO CEILING MACHINE AT ALL - only a width threshold W_u(y), exactly 10 / 48 / 83 / 135 / 211 / 362 / 558 at y = 29 / 31 / 37 / 41 / 43 / 47 / 53" (L290-296). Status: closed form; "proof of the identity ... in `product-measure-frontier.md`" (L297-299).
16. "its Farkas extraction is itself checked on 400 random systems with exact verification of every certificate" (L156-158). Status: script check of the LP core.
17. Cited measurement: "the arity Constructor measured going 3 (m19/23) -> 4 (m29)" (L198-199).

## Regularities whose mechanism is open

1. "measured c ~ 2" (L220). Four measured points (L105).
2. B(y)/F(y): "After the first step it never again exceeds 1.48 and it dips to 1.08 at 31->37 - it is NOT monotone" (L24-25). The dip at 31->37 has reason: open.
3. The aggregated ceiling is listed jointly for degrees "3, 4", "5, 6", "7, 8" (L100-102), and S1 at the ceiling jointly for "(l=3,4)", "(l=5,6)" (L105). reason: open for the pairing is stated.

## Construction arguments

1. "By CRT, choosing the window position is exactly choosing one phase per gear independently, so max coverable width  =  F(M) - 1 (EXACT, not a model)." (L66-69). Complete.
2. "the expected number of gears blocking a slot, S1(y) = sum_{5<=q<=y} 2/q, diverges, so low-order inclusion-exclusion overshoots 1 and every degree-l inequality is satisfied with room to spare." (L60-63).
3. "Because a cut is a pointwise inequality, that happens exactly when the product measure's degree-<=l coverage moments ... extend to SOME distribution nu ... with nu(empty atom) = 0." (L79-82). Complete (validity chain (c), L165-169).
4. Because beta >= 0 and (1 - 2/q) increases in q, s >= S1 * prod_{t smallest gears}" (L120-123). Complete.
5. Rungs: "B(y)/F(y) = 1 + (y - (F(y) - F(prev)))/F(y) and y/F(y) -> 0. So the certificate must be near-tight at every step, and the rung-proving range ends FAR below the vacuity ceiling." (L26-28).
6. Costello-Watts: "its pair term is the EXACT survivor count of a smaller machine, obtained by recursion, so its effective degree is unbounded. The ceiling therefore does not apply to it" (L33-35).
7. Consistency: "The uniform product measure is a global distribution, hence a feasible point of the CONSISTENT degree-l relaxation too, so every ceiling machine below is also the ceiling machine for the ... consistent hierarchy at that degree." (L43-46). Complete.
8. "a mechanism whose required arity grows cannot be a fixed rule." (L201). Stated; no further step.
9. Recursive row: "its margin is positive at EVERY machine once the width is large enough. It therefore has NO CEILING MACHINE AT ALL - only a width threshold W_u(y)" (L293-294).

## The owner's words

none attributed to the human. (Two prompts are quoted without attribution: "The seed's "the moment degree needed grows with the machine" is right, but the growth rate it exhibits is an artefact of the chain family, not of the problem." L132-134; "the round-22 spine question "does the truncation arity stabilise?": IT DOES NOT" L196-197.)

## Open leads

1. "Open: is the sharp ceiling machine finite for EVERY degree l?
2. "Open: the exact asymptotic constant in l(y) ~ c * S1(y); measured c ~ 2." (L220).
3. Sharp ceiling for degrees 3 and 4 known only as ">= 151" (L93-94); "The sharp (multivariate) ceiling test costs 2^n, so it is computed only to y = 37 (n = 10)." (L181-182).
4. Aggregated ceilings not pinned: "5, 6     between 3000 and 5000"; "7, 8     > 12000" (L101-102); chain depth 6 "> 10^6" (L126).
5. "its rung-proving range ends much earlier" (L28-29) - the machine is not given here.
6. "NOT independently confirmed." (L276).
8. "It gives a cheap pre-flight check for any future certificate scheme of this type: compute S1(y), read off the degree it must carry." (L202-203) - no use reported.
9. "the STAR-k family that pushes the threshold down, in `product-measure-frontier.md`" (L298-299) - pointer only.
