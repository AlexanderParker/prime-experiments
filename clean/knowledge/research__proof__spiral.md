# research/proof/spiral.md

## Objects

1. The spiral (L5-8): "Machine q, gears the primes up to q. Odd gears descending: g_1 = q, g_2 = p', ..., g_r = 3. The spiral is the walk from home (-1, 1) with one flip per odd gear, in that order, each about the axis one period of the mirror {2, g_i} from the current column (axis = current centre + d_i · 2 g_i), the direction d_i alternating: up, down, up, ... (d_i = (-1)^(i+1))."
2. Endpoint and alternating sum (L11-15): "E(q) = -1 + 4 A(q), A(q) = g_1 - g_2 + g_3 - ... ± g_r".
3. Carried gears (L16-17, L31): "the endpoint is open to every gear dividing A(q) (it sees such a gear as home does)".
4. The window (L26): "measured above q, proved below q²".
5. The {2, 3, g} spiral (L64-65): "gears 5 .. q descending, each step with the mirror {2, 3, g}, moving 12 d g; endpoint E3 = -1 + 12 A5".
6. Variants by order, gear set and base (L80-95): "Endpoint E = -1 + 2 P_base A, A the alternating sum of the spiral's gears in the chosen order."
7. Stacking (L97-98): "stages with bases {2}, {2,3}, {2,3,5}, ... while the base's product stays below q; the endpoint is the sum of the stage moves".
8. The primorial spiral (L129-132, L151-152): "the base is every lower gear whose running product stays at most q/2 ...; the spiral runs over the remaining gears, descending, each step with the mirror {base, g}, directions alternating; endpoint E = -1 + 2 P A".
9. Base flip (L155-157): "flips about the base mirror land at E + 2kP and E - 2kP, all open to the base by construction."
10. The final step / phase 2 (L177): "The final step {3, h} from the spiral's landing E lands at L = E + 6h (up) or E - 6h (down)"; forbidden classes of h per gear (L181); passing h.
11. The killer map (L204-208): each landing "either passes (a twin) or is charged to the one field that strikes it: higher:g with g the smallest gear factor of the struck member, the member (left L or right L + 2) and the order j of the composite."
12. Fields named (L211-225): higher:g ("g times the survivors of the gears below g, kernel FieldsC"), the multiples field of g, the square field.
13. The sub-machine (L236): "gears up to sqrt q".
14. Gear roles on the high-gear line (L270-273): "base (2, 3, and the gears with primorial at most q/2; classes fixed, = column h), sub non-base (from the next prime to sqrt q; classes depend on E and direction), high (above sqrt q; strike only as g | L or g | L + 2, order 2 or 3)". Band gear (L288): "non-base, up to sqrt q".
15. Column h (L266): "column h = (6h - 1, 6h + 1)".
16. Field type (L321-325): "(g, member, order j) = the t of the class at which c is a product of j - 1 primes all at least g"; "one class of h, one cofactor line, one factor shape of c".
17. Teeth on the h-line (L388-390, L477-479): positions "a_g + g t and b_g + g t".
18. The own gear (L426): "h strikes its own landing E + 6h iff h | E (left) or h | E + 2 (right)".
19. Type spirals (L521-531, L555-558, L567-568): all, coltwin ("gears whose own column is a twin"), sqin ("only gears above sqrt q"), sqout ("only gears at most sqrt q above the base"), twinmem, solo; left / right gears, leftsq, rightsq, lefthi, righthi, twinL, twinR; groups open, by5, by7, by57.
20. The sub-machine's own primorial spiral and the sub-window (L550-551): "base_s with product at most sqrt(q)/2, gears up to sqrt q"; "the sub-window (sqrt q, q]".
21. Levels (L572-575): "b_0 = q, b_1 = floor sqrt q, b_2 = floor sqrt b_1 while at least 5; level k has base_k = the lowest gears with product at most b_k/2, always holding 2 and 3 ..., and gears in (b_{k+1}, b_k] outside base_k."
22. The primorial descent (L609-613): "from home flip up on q# (one period), then down on q#/q with k_1 periods, on q#/(q q') with k_2, ..., stopping at the first primorial P_s above q/2 ... The landing is 2 t P_s - 1 with t chosen by the periods".
23. The t-line and its teeth (L622-623, L698): "t_0 = (2 P_s)^{-1} mod g"; column t "is the pair (2 t P_s - 1, 2 t P_s + 1)" (L722-723).
24. The t-line grid (L662-664): "rows = gears above the base, columns = t, L/R where the gear divides the left/right member; the twin columns are the unpainted ones".
25. First gap and reach of a primorial (L702-704): "P_s serves the machines 2 P_prev <= q < 2 P_s; at the smallest, q_min, the reach on the t-line is (q_min^2 - 1)/(2 P_s)".
26. Stack = layers over each other; hole = slot no layer marks; true hole = twin." Span 0 (L747): "window start to the first landing".
27. The stack locator (L769-771): "walks the slots upward from q and stops at the first slot no layer marks".
28. Slip, three readings: step slip (L788-790) "the signed overshoot of its move d_i = +-2 P g_i past whole cycles of another gear", summed as S_A, S_B, S_C; "Slip = the difference between the products of two gear sets" (L800); "cycle slip = the difference of two periods ...; machine slip = a period mod a new gear" (L813-815, docs/handover.md 0.3).

## Laws, each with its status

Kernel (Lean) statements, as named in the document:
1. "One step moves the column by 4 d_i g_i. PROVED [MirrorWalkSpiral.spiral_step]" (L10).
2. Closed form `E(q) = -1 + 4 A(q)`. "PROVED [spiral_eq, spiral_home]" (L11-15).
3. Endpoint open to every gear dividing A(q). "PROVED [spiralEnd_open_of_dvd]" (L16-17).
4. "It never overshoots: A(q) ≤ q, so E(q) < 4q ≤ q² for q ≥ 5. PROVED [altSum_le_head, spiralEnd_lt]" (L18-19).
5. Primorial spiral ceiling (L134-135): "A <= q (altSum_le_head) and P <= q/2 give E < q^2." Proved.
6. The landing law (L179-182): "(MirrorWalk.struck_flip_iff): g strikes L iff 6h = -E or -(E + 2) (mod g) for the up flip, 6h = E or E + 2 (mod g) for the down flip. So each gear forbids exactly two residue classes of h". Checked "at every machine 11 to 199 ... 0 mismatches" (L183-185).
7. MirrorWalkColumn.lean (L260-269): "round 51, built, 0 sorries, standard axioms": base_strikes_up_iff, base_strikes_down_iff, landing_open_base_iff, primorialEnd_modEq. "E = -1 modulo P"; "The landing IS column h"; "a base gear strikes the landing iff it strikes column h"; checked machines 11 to 2000, "0 mismatches".
8. MirrorWalkFieldType.lean, order 2 (L340-347): "built, 0 sorries, standard axioms": left_class_iff, left_member_on_line, left_order_two_iff, cofactor_taken_by_iff, order_two_excludes_smaller.
9. Order 3 (L354-358): left_order_three_iff, quotient_on_line: "order 3 of g = for some p_1 >= g, the order-2 shape on the quotient line".
10. Right member, down step, high gear (L369-376, L383): right_class_iff, right_member_on_line, down_class_iff, down_member_on_line, high_gear_no_order_four ("g^4 <= g c <= q^2 < g^4"). "All built, 0 sorries, standard axioms."
11. Pair (5, 7) (L398-401): teeth_five, teeth_seven, pair_five_seven: "column h open to both iff h avoids 1, 4 mod 5 and 1, 6 mod 7: fifteen classes mod 35, the same at every machine with 5 and 7 in the base".
12. own_landing_iff (L418-419, L426-427): "built, 0 sorries".
13. triple_five_seven_iff (L435-437): "built, 0 sorries".
14. tooth_unique, tooth_at_most_two (L463-465): "built, 0 sorries".
15. MirrorWalkDescent.lean (L633-639): "round 54, built, 0 sorries, standard axioms": descentEnd_eq, descentEnd_form, descent_open_base, descent_strikes_iff, descent_in_window.
16. descent_teeth_symmetric, descent_reflect (L659-661); descent_gap, descent_gap_one (L685-687): "the gap between a gear's two teeth is the inverse of P_s modulo g". "Built, 0 sorries."
17. section_twin_of_unstruck (L772-773): "a slot below q^2 that no gear up to q strikes is a twin prime pair".
18. FieldsC (L214, L223-224): "the higher:g field is g times the survivors of the gears below g". Measured statements:
19. The spiral lands above q (L20-22): "E(q) between 1.40 q and 2.71 q, mean 2.003 q, machines 5 to 20000. This is A(q) > (q + 1)/4 ... MEASURED, open."
20. Column class (L27-28): "E mod 6 is 1, 3 or 5 in equal shares (759, 753, 748 of 2260 machines)".
21. Carried gears (L31-32): "on average 1.6 per machine (q = 7: 5; q = 13: 7; q = 17: 5; q = 5, 11, 19: none)".
22. Distance to the nearest twin (L33-34): "within 6 at every machine to 29, then 7 of 15 to 100, 47 of 143 to 1000, 113 of 501 to 5000; median 14, largest 100 to 5000."
23. Endpoints (L37-38): "q = 5: 7; 7: 19; 11: 23; 13: 27; 17: 39; 19: 35; 23: 55; 29: 59 (a twin); 31: 63; 37: 83."
24. Strike rates at E (L56-60): ten gears listed against 2/h, e.g. "5: 0.380 vs 0.400"; "E is itself a twin at 22 of 666 machines"; machines 7 to 5000.
25. The {2, 3, g} spiral (L65-70): "E3 lies between 3.3 q and 9.7 q (mean 6.0 q), inside the window; E3 = 5 mod 6 always"; "a twin inside the window at 60 of 666 machines".
26. Variant table (L83-95), 235 machines 11 to 1500: descending inside 235 of 235; ascending 117; by tooth 81; tooth + gear 109; striking order 95; random 560 of 1175; gears below sqrt q 0; base {2,3,g} descending 235 of 235 with E a twin at 32.
27. Stacking (L98-100): "E/q mean 219 (5.6..306), a twin at 3 of 299 machines, carried gears 1.34".
28. Base = all gears below sqrt q (L119): "inside the window 9 of 299, twins among those 3".
29. Alternating-start stacking (L121): "inside the window at 36 of 299 ..., a twin at 2, carried gears 1.32".
30. Base {2,3,5} (L123): "inside the window at 658 of 665 ...; E a twin at 65 of the 658, rate 0.099, against 0.102 for a random slot column open to 5"; "base {2}: 2q, twin rate 0.033; base {2,3}: 6q, rate 0.090".
31. Base {2,3,5,7} (L125): "inside the window at 622 of 665, the first at q = 181 ...; E a twin at 67 of the 622, rate 0.108, against 0.116".
32. The primorial spiral (L134-142): "Inside the window at every machine 11 to 20000 (2258 of 2258)"; "The lower end (E > q) is measured; the landing sits at 0.20 q^2 on average, at most 0.56 q^2"; base sizes "1 gear at q = 11; 2 from 13; 3 from 61; 4 from 421; 5 from 4621"; "E a twin at 205 of 2258 (0.091) ...; nearest twin median 42 away, largest 768; gears carried beyond the base 1.17 per machine."
33. Base flips (L159-162): "A twin at E itself or one base flip away: 546 of 2258. Within three base flips: 1062. Every machine reaches a twin within 400 base flips (largest needed 34)"; "median 4, mean 5.5. First hit up 1077, down 976, at E 205".
34. Stacking the spiral and the primorial spiral (L170): spiral alone twin at 68; primorial spiral alone twin at 205; spiral then primorial twin at 29; primorial then spiral (down) inside at 2257 with 24 twins.
35. Final step with the plain spiral's E (L198-199): "98 of 100 machines to 569 have a passing h with the mirror {3, h}; the two exceptions have passing subsets of other shapes".
36. Killer map, machines 11 to 2000 (L210-219): "Candidates 86,396; pass 3,639; kills 82,757"; kills by field (higher:5 42,041 ... higher:37 691); by order "2: 34,924; 3: 32,439; 4: 12,483; 5: 2,554; 6: 324; 7: 33 ... orders above 7 never appear"; "Left and right members struck equally (41,509 and 41,248). The square field never strikes a landing (0 of 82,757)".
37. Phase 2 stage totals (L235-240): "in reach 86,396; left by higher:5 44,355; left by higher:5 and higher:7 29,771; left by every gear of the sub-machine ... 13,334; left by every gear up to q (twins) 3,639"; "A passing gear exists at every machine except 11."
38. After the sub-machine (L241-244): "order 2 ... in 9,139 cases, order 3 ... in 556, never higher."
39. Totals with the column reading (L274-277): "in reach 86,396; column h open to the base 30,710; left by the whole sub-machine 13,382; pass 3,639. High gears whose own column is a twin prime pair: 8,825, of which 1,076 pass".
40. Band residues (L291-295): "E mod g takes every residue, with no shape" (counts for g = 11, 13, 17); "E itself is struck by g in about 2 of g cases (11: 53 of 273; 13: 40 of 264; 17: 23 of 242)".
41. Pair (5, 7) measured (L402-405): "the high gears the pair leaves occupy exactly the classes 2, 3, 12, 17, 18, 23, 32, 33 mod 35 at all three machines" (q = 499, 997, 1999).
42. Third and fourth pairs (L411, L420-425): pair (11, 13) at q = 499 "leaves 58 of the high gears in reach, spread over 51 classes mod 143"; "Same E mod 13 gives the same teeth, whatever the machine."
43. Triple (L438-442): q = 499 leaves 26 high gears, "6 twins among them (37, 47, 173, 227, 313, 467)"; q = 997 leaves 41; q = 1999 leaves 76.
44. One gear at a time, q = 499 (L447-456): 87 in reach; 44, 31, 26, 20, 16, 15 remain after gears 5, 7, 11, 13, 17, 19; "passing gears: 37, 47, 173, 227, 313, 467."
45. Approach A (L511-519): "Candidates 86,396 become 30,710"; "Drops 320 more: 30,390"; band takes 17,158, high takes 9,593, "3,639 pass"; "Among survivors whose own column is a twin (8,703), 1,076 pass."
46. Approach B (L523-531), in window / landing a twin / passing final step: all 299 / 39 / 298; coltwin 299 / 62 / 298; sqin 299 / 42 / 299; sqout 292 of 295 / 135 of 295 / 295 of 295; twinmem 299 / 32 / 298; solo 295 / 43 / 293.
47. More constructions (L544-558): "only descending order with the first flip up keeps the landing in the window, for every gear set"; "sqin then sqout with the second flip down returns exactly the primorial spiral's E"; sub-machine's own primorial spiral "lands in the sub-window (sqrt q, q] at 297 of 299 and ON A TWIN at 112 of 299", final step passes at 276; left gears 299 / 52 / 297; right 299 / 36 / 298; leftsq 270 / 39 / 281 of 281; rightsq 287 / 79 / 288 of 288.
48. Groups and levels (L567-583): open 286 / 46 / 286, by5 286 / 42 / 286, by7 222 / 22 / 222, by57 222 / 40 / 222; "Level 2 ... lands at 59 or 23, twins"; level 1 "in the sub-window ... at 288 of 294, itself a twin at 99 of 294, passing final step at all 294"; level 0 "in the window 299 of 299, twin 25, passing final step at ALL 299, 11 included".
49. One level down (L589-601): A "passes at 292 of 294. The two failures, 29 and 31"; B "landing in the window 292 of 294, itself a twin 9, passing final step at all 294"; C "passes at all 294".
50. Primorial descent (L614-625): "A twin among the landings at all 299 machines 11 to 2000"; at q = 499, 997, 1999 "the failing t and their striking gears are the same list at all three machines"; "a gear g outside the base strikes 2 t P_s - 1 iff t = (2 P_s)^{-1} (mod g) and 2 t P_s + 1 iff t = -(2 P_s)^{-1} (mod g)".
51. Teeth on the t-line (L643-655): standing t at P_s = 210 (t = 1..60): 1, 8, 14, 15, 18, 21, 22, 25, 43, 52; at P_s = 2310 (t = 1..100): 20 standing t listed; "right tooth = -(left tooth) mod g".
52. Grid facts (L673-681): "Each row is a stripe of period g with two marks per period, L at t_0 and R at -t_0"; "gears with P_s = 1 (mod g) have the two teeth adjacent"; "The whole picture for a given P_s serves every machine q with q/2 < P_s <= q^2/2".
53. First gaps (L705-715): first gap t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 at P_s = 30, 210, 2310, 30030, 510510, 9699690, 223092870, 6469693230, 200560490130, 7420738134810; "The first gap sits at t <= 12 at every primorial to 37#".
54. Small t (L723-737): "Below the first gap every painting gear has its tooth exactly at t"; "the stripes (periodic teeth) only begin to matter once t passes the smallest gear above the base ..., which is beyond the first gap at every primorial to 31#."
56. Stack locator (L774-778): "Every machine 11 to 5000 (665): a twin located at all 665. Slots walked: 5 at the median, 29 at most."
57. Step-slip run (L792-795): "E itself: twin at 39 of 299. E + S_A 17, E - S_A 18, E + 6 S_A 22, E - 6 S_A 26; S_B variants 23, 26, 20, 21; S_C variants 18, 29, 18, 13".
58. Mirror-size slip run (L801-807): at q = 31 mirrors 186, 174, 138, 114, 102, 78, 66, 42, 30, slips 12, 36, 24, 12, 24, 12, 24, 12; "the landing itself 39; landing + sum 29; landing - sum 48 of 182 in the window; landing + signed sum 39; landing - signed sum 35; ..."; "The plain sum of consecutive slips is the first mirror minus the last".
59. Machine-slip run (L818-827): four readings with their counts; "The columns at twice the sum reach 50 and 51 for two readings; everything else is at or below the landing's own rate."

## Regularities whose mechanism is open

1. `A(q) > (q + 1)/4` at every machine 5 to 20000 (L20-22): "MEASURED, open."
2. The primorial spiral's lower end (L134-136): inside the window at 2258 of 2258; "The lower end (E > q) is measured".
3. "A passing gear exists at every machine except 11." (L239-240; L518 "A passing h exists at every machine but 11"), machines 11 to 2000. mechanism: open; the document calls the general form "the open statement" (L228).
4. The sqin spiral (L526-527, L547): "a passing final step at EVERY machine, 11 included"; "299 / 42 / 299, no failure".
5. The small-gear spirals (L559-562): "every set of gears at most sqrt q (sqout, leftsq, rightsq) gives a passing final step at every machine where the set is nonempty"; their landings "are twins themselves far more often (sqout 135, rightsq 79 of 288, sub-machine 112 of 299)". The low landing is explained (L529-530); the pass at every machine and the twin landings have mechanism: open.
6. Groups (L570): "Every group passes wherever it exists."
7. Levels (L576-581): "Level 2 ... lands at 59 or 23, twins"; level 1 passing at all 294; level 0 "passing final step at ALL 299, 11 included".
8. C of the one-level-down section (L598-601): the step E_1 + 6h "passes at all 294"; "the sub-machine's landing plus one flip with a high gear reaches a twin of the machine's window at every machine tested."
9. The primorial descent (L614): "A twin among the landings at all 299 machines 11 to 2000."
10. The first gap (L715-718): "The first gap sits at t <= 12 at every primorial to 37# ... the gap's existence is the open item."
11. The stack locator (L774): "a twin located at all 665. Slots walked: 5 at the median, 29 at most."
12. Span 0 (L755-758, L763-765): holds a twin at every machine 11 to 5000 except 27 machines "just below 2 P_s, where span 0 is short or empty".
13. "Carried gears stay near one per machine in every variant" (L113-114); reason offered at L61-62: "A modulo h is the alternating sum of the other gears, which h sees as a random residue."
14. "Left and right members struck equally (41,509 and 41,248)" (L218). mechanism: open.
15. Distance from the plain spiral's endpoint to the nearest twin "within 6 at every machine to 29" (L33). mechanism: open.

## Construction arguments

1. The step and the closed form (L10-15): "One step moves the column by 4 d_i g_i"; "the spiral ends at E(q) = -1 + 4 A(q)". Complete (kernel).
2. What the endpoint carries (L16-17): "the endpoint is open to every gear dividing A(q) (it sees such a gear as home does)."
3. The ceiling (L18-19): "A(q) ≤ q, so E(q) < 4q ≤ q² for q ≥ 5."
4. Column class (L27-28): "E mod 6 is 1, 3 or 5 in equal shares ..., because the mirrors {2, g} do not carry 3." Stopped there.
5. No residue trace (L60-62): "E = -1 + 4A and gear h strikes it iff h divides 4A - 1 or 4A + 1, and A modulo h is the alternating sum of the other gears, which h sees as a random residue."
6. Why descending (L104-105): "Descending is the only order whose alternating sum is pinned (0 <= A <= q, proved)". Stopped there.
8. Stacking (L98-100): "the endpoint is the sum of the stage moves, so the stage order does not matter"; "the carried set is the divisors of E + 1, and the stages' sums do not share divisors".
9. Base below sqrt q (L119): "its product must stay below q^2 / 2, and the primorial of sqrt q does not."
10. The primorial spiral's ceiling (L134-135): "A <= q (altSum_le_head) and P <= q/2 give E < q^2."
11. Base flips (L156-157, L167-168): "all open to the base by construction"; "The base mirror keeps the base carried exactly; it does not steer the other gears." Stopped there.
12. Stacking loses the base (L170): "E + 1 = 4 A1 + 2 P A2 is divisible by the base only when the base divides A1, so the carried set falls back to the plain spiral's and the endpoint leaves the slot grid."
13. The final step (L177-182, L190-193): "It is open to 2 and 3 by construction, and to h itself iff E is open to h (the mirror carries h) ... So each gear forbids exactly two residue classes of h"; "The landing is a twin by the landing law and the square-root rule (every gear up to q consulted, L below q^2). No primality is tested; residues are."
14. The fields link (L221-225): "the two forbidden classes of h modulo g are the trace of the multiples field of g on the landing family {E +- 6h} ... a high gear passes exactly when its landing escapes every field's trace."
15. Order ceiling and squares (L216-219): "orders above 7 never appear, as the order ceiling says (5^j <= q^2)"; "The square field never strikes a landing ...: the landings E +- 6h are not squares."
16. After the sub-machine (L241-246): "What takes a sub-machine survivor is always a high gear g above sqrt q dividing L or L + 2, and the struck member is then g times a number free of the gears below sqrt q ... So after the sub-machine the only killers left are the higher:g fields of the high gears themselves".
17. The landing is column h (L263-267): "E = -1 modulo P ... L = E + 6h = 6h - 1 and L + 2 = 6h + 1 modulo every base gear. The landing IS column h ... The base gears' forbidden classes of h are +-6^{-1} modulo g: fixed by the gear, independent of E and of the direction."
18. The band is forced by the window (L301-305): "a landing E in the window with E = -1 modulo every gear up to sqrt q would need the primorial of sqrt q to divide E + 1, and that primorial exceeds q^2 ... once sqrt q >= 11. So any phase 1 that lands in the window leaves a band of gears between the primorial bound and sqrt q whose classes on the landing are not chosen."
19. One field type in three parts (L340-347): class, line, shape; "a prime cofactor at least g has no such divisor (order_two_excludes_smaller): the two never overlap." Complete (kernel).
20. Order 3 is order 2 one level down (L356-358, L364-365): "the type is the last type, one level down"; "Order j in general is the same descent j - 2 times ... Nothing new appears past order 3."
21. A high gear has orders 2 and 3 only (L374-376): "with g^2 > q and the member at most q^2, the cofactor cannot be three primes at least g (high_gear_no_order_four: g^4 <= g c <= q^2 < g^4)." Complete (kernel).
22. The (5, 7) pair (L399-405): "fifteen classes mod 35, the same at every machine with 5 and 7 in the base (E = -1 mod 35)"; "the other seven open classes ... are multiples of 5 or 7 and hold no gear. So for gears the pair leaves eight classes of 35, fixed."
23. The own gear (L426-427): "h strikes its own landing E + 6h iff h | E (left) or h | E + 2 (right) (own_landing_iff), so the step's gear tests only E."
24. A high gear's teeth are positions (L457-459, L477-479): "with h < g the tooth is the single gear h = a or h = b, so a high gear can take only the gears standing exactly on its two teeth"; "it kills only where such a position is a gear still standing."
25. The whole line from E (L500-502): "A gear passes iff it stands on none of the positions. Nothing implicit remains at a given machine."
26. Approach A's exclusions (L511-515): "base gears (E = -1 mod g) bite the landing iff they bite column h itself"; "the axis gear bites iff h | E or h | E + 2".
27. Why sqout lands low (L529-530): "because A' is an alternating sum of gears below sqrt q."
28. Levels need 2 and 3 (L582-583): "Without 3 forced into the deepest base the levels lose the column alignment (E = 1 mod 6) and the final step never passes: the base must carry 2 and 3 at every level."
29. The descent's landing (L611-613, L622-625): "it carries residue -1 at every gear of P_s (open to the base by construction)"; "two classes of t fixed by g and P_s alone, no landing-dependent residue anywhere. The E-dependence of the spiral's classes is gone; the classes are the gear's own against the primorial."
30. Teeth on the t-line (L652-655, L674-681): "each gear's two teeth on the t-line are t and -t: the descent's landing family is symmetric under t -> -t modulo every gear, the mirror property of the primorial P_s seen on the t-line"; "The gap from the L tooth to the R tooth inside a period is P_s^{-1} mod g"; "the twins are the columns no row reaches."
31. The first gap (L715-718): "So the descent's landing on a twin at every machine reduces to: the stripes of P_s have a gap at some t at most (q_min^2 - 1)/(2 P_s), which the first ten primorials meet at t <= 12. Exact statement, no landing in it; the gap's existence is the open item."
32. Small t (L723-725, L733-737): "Below the first gap every painting gear has its tooth exactly at t (g > t, so t is on a tooth iff the tooth is t): no periodic small gear reaches these columns, because every gear above the base is larger than the first gap's t (at most 12)."
33. "a hole is a twin as long as every layer is still active; false holes come only from layers that have ended."
34. The locator (L771-773, L779-783): "Every layer is active on span 0, so the first hole is a twin ... nothing new to prove for correctness."
35. The slip sum telescopes (L806-807): "The plain sum of consecutive slips is the first mirror minus the last (186 - 30 = 156 at q = 31), so 'landing - sum' is the landing minus that difference."
LANE 19 COMPLETE

## The owner's words

Every place the document attributes something to the owner, in document order.
1. L1: "(owner's find, 2026-09-13; formalised the same day ...)". The spiral itself.
2. L29-30: "The closing flip of 2 or 3 the owner used moves it onto a slot."
3. L52-54: "Owner: stepping through every gear may pick up and rule out residues, placing the endpoint in a specific position relative to all the residues; and try the spiral with 2 and 3 in every step."
4. L77: "Orders, gear sets, bases and stacking (owner's ideas, tested separately; 2026-09-13)".
5. L119: "Base = all gears below sqrt q (owner's correction, 2026-09-13)".
6. L121: "Stacking with the initial direction alternating per layer (owner, 2026-09-14)".
7. L123: "Base {2,3,5} (owner, 2026-09-14)".
8. L125: "Base {2,3,5,7} (owner, 2026-09-14)".
9. L127-132: "The primorial spiral (owner's rule, 2026-09-14; named 2026-09-14)". "Rule: the base is every lower gear whose running product stays at most q/2 ...".
10. L154-155: "Owner's suspicion: the jump from the endpoint to a twin is a flip about the base's own mirror (2, 3, ... whatever the base is), up or down." Tested, machines 11 to 20000.
11. L170: "Stacking the spiral and the primorial spiral (owner, 2026-09-14)".
12. L172-175: "Phase 2 as residue avoidance (owner, 2026-09-14)". "Owner: the high gear's period must be an open residue and get lucky with the composite killers; if we know the killers we pick an upper gear that is not one."
13. L201-204: "The forbidden classes as fields (owner, 2026-09-14)". "Owner: the forbidden values have the known, proved shape of each field type (squares, products of j gears, ...); link the residue test to those findings."
14. L311-314: "Each field type of the band as its own object (owner, 2026-09-14)". "Owner: the band is an aggregate with conditional members; solve each field type in it, not the band as one object."
16. L504-508: "Approaches A and B by field type (owner, 2026-09-14)". "Owner: the crux is the residues carried across the flip; know which field types can bite at the mirrored position from the mirror size and the carried residues; (A) exclude the dangerous types at the final step and pick a safe axis; (B) build the spiral from gears of one type."
17. L539: "More spiral constructions by type (owner: keep trying; 2026-09-14)".
18. L585: "The final step one level down; sqout at level 0 (owner: both; 2026-09-14)".
19. L603-607: "The primorial descent (owner, 2026-09-14)". "Owner: a walk that carries all residues from an open pair (the primorial does) but converges in the window: from the first pair flip on the machine's primorial, then flip back on partial primorials (without q, without q - 1, ...) one or more times."
20. L739: "The one-mirror stack across machine sizes and base sets (owner, 2026-09-15)".
21. L767: "The stack locator (owner, 2026-09-15: can we build a locator)".
22. L782-783 (inside item 21): the owner "ruled out" a slot-by-slot scan "as a mechanism on 2026-09-13 (the repair walk)". Recorded here as an earlier ruling; the locator is filed against it.
23. L785: "The spiral with the slip (owner's idea; run 2026-09-15)".
24. L798-800: "Slip as the difference of mirror sizes (owner's definition, 2026-09-15)". "Slip = the difference between the products of two gear sets."
25. L811-815: "The spiral with the machine slip, as recorded in the handover (2026-09-15)", quoting docs/handover.md 0.3 and 2.1 for cycle slip and machine slip (not marked "owner" in this heading).

## Open leads

1. "A(q) > (q + 1)/4 ... MEASURED, open." (L20-22).
2. The primorial spiral's lower end: "The lower end (E > q) is measured" (L135).
3. "Explorations that start from its endpoint (the closing move, other pairings, other orders, k varying with the gear)" (L44-46). The closing move, pairings and orders are run later; "k varying with the gear" does not appear again in this document.
4. "the two exceptions have passing subsets of other shapes" (L199). Not followed.
5. "a reason the traces of all the fields on the high-gear line never cover it, which is the open statement." (L227-228).
6. The split (L251-256): "(a) the sub-machine's traces on the high-gear line leave survivors ...; (b) among those survivors the high gears' own fields, each striking two classes, do not take every one." Neither part is taken further as a statement.
7. "Standing: the open item is exactly the band and the high gears together: from a column E in the window, some high gear h has E +- 6h open to the band and to the high gears' fields." (L306-309).
8. "Order 2 of g on the h-line is two coupled prime conditions in t: h = a + g t prime (h is a gear) and c = c_0 + 6 t prime." (L334-335).
9. "The joint pattern of the pair is the alignment of the two anchors: column h against E." (L393-394).
10. "Two leads from B" (L535-537): sqin passing at every machine; sqout landing on a twin at 135 of 295. Later sections add counts (L547, L559-562, L595-597); mechanism: open or kernel statement follows.
11. The sub-machine's own primorial spiral landing "ON A TWIN at 112 of 299" (L551).
12. Levels: "passing final step at ALL 299, 11 included" (L579).
13. C (L598-601): "The level-0 spiral is not needed for the final step to pass".
14. The descent: "the gap's existence is the open item." (L718).
16. Slip: "open to another pairing of the sets if the owner has one." (L808-809).
17. Span 0 fails at 27 machines "just below 2 P_s" (L757-758); the locator section changes the base rule (L769-770) and reports no failure, without comparing the two.
18. Two totals for the sub-machine stage, given without comment: "left by every gear of the sub-machine (gears up to sqrt q) 13,334" (L236) and "left by the whole sub-machine 13,382" (L275); likewise twin-column candidates 8,825 (L275) and 8,703 (L519).
19. The position tables are written at q = 499 (and one table at 997) only (L446-447, L465, L483-484).
20. "Not a function of whether q is itself a twin member (research/proof/walk_parts.md)." (L34-35). Pointer only.
