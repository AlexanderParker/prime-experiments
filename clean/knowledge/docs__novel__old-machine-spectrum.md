# docs/novel/old-machine-spectrum.md

## Objects

1. Laps - "the new period consists of q' "laps" of the old one, each lap being the old opening set with two residue classes mod q' deleted; which two shifts from lap to lap and every phase occurs in exactly one lap" (L10-13).
2. Phase tuple - "a window of the old machine plus a TUPLE of r phases, one per new gear, all r free and independent" (L14-15).
3. F_j(M) - "largest sum of j consecutive gaps" (L23).
4. Qualifying spectrum - "Q_J(M; a) = max sum of J consecutive gaps whose J-2 MIDDLE gaps are all >= a (the qualifying spectrum; the interior floor a = 2u'' = 2*round(q''/6) is the residue necessity threshold of the gear after next)" (L25-28).
5. M' and P' - "M' = M + q_1 + ... + q_r, with period P' = P * q_1 * ... * q_r" (L28-29).
6. Q^[J](M) - "Formalist's round-22 construct Q^[J](M) drops the survival requirement on the marked openings and on the endpoints, keeping only "every unmarked interior is killed"" (L57-59).
7. Survival regimes - "R0 (no survival = the round-22 relaxation), R1 (endpoints survive), R2 (endpoints and marks survive = Corollary A)" (L95-97).
8. S(m) - "the true minimum survivor count S(m)" (L126).
9. Span cap - "windows longer than the cap are not examined, so a certification is conditional on "no admissible window of span above the cap"" (L130-132).
10. Budget - "budget F(new)+q''" (L64); "max_J Q_J(M; 2u') <= F(M) + q'" (L241).
11. Dictionary transfer and order-m closure - "walking its ORDER-m CLOSURE (every contiguous m-window of the walk realised) against the free phase yields a certified SUPERSET of machine (M+q')'s m-tuple dictionary" (L213-216).
12. Word-legal criterion Q*_J - "max span of a J-gap window of machine M whose J-2 middle gaps g_1..g_{J-2} satisfy (i) g_i mod q' in V = {0, +s, -s}, s = 2u' mod q', and (ii) the induced letter word (0 / +1 / -1) has prefix-sum range <= 1 ... i.e. the middle gaps form a KILL WORD" (L260-265).
13. k_win, k_max, A_kill - "a chain of k kills merges k+1 gaps" (L298-299); "the merge law consumes depths j <= k_max + 1" (L340-341); "A_kill(47->53) = 5 EXACT - the first 5-chain anywhere in the project" (L336).
14. Kleene star form - "Constructor's qualmax_J = LAYER J-2 OF THE KLEENE STAR K* (R46, round 22)"; "F(M + q')  =  L (x) K* (x) R" (L350-355).
15. Descending-band sweep - "a run seeded at `lo` with span cap `hi` answers exactly "the largest word-legal span in (lo, hi], or lo if none", and bands run in descending order stop at the first non-empty one" (L471-473).
16. Candidate increment law - "F(M+q') - F_2(M) <= min(2u', q'-2u')" (L466).

## Laws, each with its status

1. THEOREM (lap-phase transfer) - "k is an opening of M' iff k mod P is an opening of M and, for each i, k mod q_i is not a tooth of q_i" (L31-37). Status: "PROVED (elementary, above)" (L91).
2. COROLLARY A (exact qualifying spectrum from below) (L39-46). Status: proved; R2 "asserted at 11->13, 13->17, 17->19, 19->23, 23->29" against known exact Q_J (L97-100).
3. COROLLARY B - "F_{r+1}(M) <= F(M + q_1 + ... + q_r)" (L48-52). Status: proved; "asserted at all 32 (M, j) pairs where both sides are known exactly ... All pass; one attained with equality (F_2(17) = 25 = F(19)); tightest non-equality F_2(37) = 90 vs F(41) = 91" (L137-139).
4. Status: measured, 30 entries, 0 exceptions.
5. r >= 2 transfer table - max_J Q_J: 71 (budget 74) at Q_J(29;10); 91 (95) at Q_J(31;12); 114 (129) at Q_J(37;14); 132 (134) at Q_J(41;14) (L112-116). Anchors: "the r = 2 row reproduces machine 31's full-period ladder 68/85/90/91/90/88 entrywise; the r = 3 row reproduces ... F_2(37) = 90 and F_3(37) = 97" (L118-122). Status: script-verified, witnesses CRT'd and asserted at the target machine (L105-110).
6. Soundness trap - "with r >= 2 gears that bound is not monotone in the window length ... the correct stop is on the RUNNING MAXIMUM of the lower bound" (L123-129).
7. Controls - "295,763 (window, phase, J) triples at machines 19 and 23 ... asserted equal to the scan's" (L133-136).
8. Free caps - "F_2(41) <= F(43) = 103, F_3(41) <= F(47) <= F(53) = 145, F_2(47) <= 145"; "PINS F_2(41) = 103 with no descent at all" (L151-154).
9. Word-free criterion failures - "43->47: max_J Q_J(43;16) = 152 vs budget F(43)+47 = 150, witness Q_7 >= 152 at machine-43 address k = 110,350,776,715,218, gaps [35,20,20,17,20,17,23]; 47->53: max_J Q_J(47;18) = 177 vs budget F(47)+53 = 171, witness Q_7 >= 177 at machine-47 address k = 41,120,916,229,562,503, gaps [14,20,36,19,20,45,23]" (L162-165). Status: exact failures, witnesses asserted at the target machine.
10. 7(a) floor-1 transfer - "Q_J(M'; 1) = F_J(M')"; "F_2, F_3(31) = 68, 85 (exact match, 181 s)"; "F_2, F_3(37) = 90, 97 (exact match, 289 s)"; "F_3(41) = 110 EXACT"; "F_3(43) = 125 EXACT" (L196-208). Status: script.
11. 7(b) dictionary transfer - "23 -> 29: contains all 45,854 true tuples, inflation 4.15x"; "29 -> 31: contains all 115,193 true tuples, inflation 6.21x"; "31 -> 37: 2,435,140 tuples emitted" (L221-225). Status: measured.
12. 7(c) junction repair - "worst straddling 6-window is 61, far under F_6(37) = 120, so the published spectrum stands unconditionally" (L235-236).
13. "the smallest positive legal value IS a (18 at q' = 53, 16 at 47, 12 at 37, 10 at 31)" (L256-257).
14. Q* soundness - "F(M + q')  <=  max_{J <= k_max(M -> q') + 1}  Q*_J(M; legal for q') <=  max_J Q_J(M; 2u')" (L273-274). Status: "PROVED (soundness, elementary)" (L331).
15. Anchors - "max_J Q*_J(31; legal for 37) = 88 = F(37)  EXACTLY, attained at J = 4" (plain 91) (L284-286); "max_J Q*_J(29; legal for 31) = 58 = F(31) EXACTLY, at J = 3, against the plain criterion's 71" (L295-296). Status: script, two-sided.
16. Repairs - "43->47 152 150 <= 149 CERTIFIES"; "47->53 177 171 <= 170 CERTIFIES" (L312-316). Status: "SEEDED at budget-1"; conditional on "the span cap, here 200" (L324-329).
18. Section 9 theorem - "max_J Q*_J = F(M + q')" via "R46's identity F(M + q')  =  L (x) K* (x) R (proved BOTH ways in round 22)" (L349-357). "VERIFIED EXACTLY AT EIGHT STEPS ... max_J Q*_J = 11, 18, 25, 34, 43, 58, 88, 91 = F(M+q') at 11->13 .. 37->41, attained at J* = 2, 3, 2&3, 4, 3, 3, 4, 4 - i.e. J* = k_win + 1" (L367-372).
19. "J = 2 is the deletion ladder F_2(M) <= F(M + one gear); the theorem is its extension to every depth." (L364-365).
20. "max_J Q*_J(43; legal for 47) = F(47) = 118 and max_J Q*_J(47; legal for 53) = F(53) = 145. Both steps certify with margins 32 and 26, not +1, and no span cap is involved." (L376-378). Status: by the theorem; section 10 measures both with two-sided seeds: "43->47 117 200 118=F(47) 118"; "47->53 144 171 145=F(53) 145" (L401-403); four witnesses re-verified from the definition (L408-416); control "window counts sum to 178,542,615, digit for digit the round-25 serial total" (L425-426).
21. Section 11 - "F(59) = max_J Q*_J(53; legal for 59) <= 203 < 204 = F(53) + 59 ==> (D) HOLDS AT 53 -> 59." (L456-457); "161 <= F(59) <= 178" (L463); "`F(59) >= F_2(53) = 159`" (L441). Status: "SCRIPT-VERIFIED"; "a CERTIFICATION is conditional on the span cap - here 260 against a budget of 204" (L488-491).
22. Candidate increment law - "it predicts F(59) <= 179 and the measured bound is 178" (L466-467). Status: "the manager's candidate"; one new step consistent.
24. The word-free criterion "certifies (D) at every step up to 41->43" (L241).

## Regularities whose mechanism is open

1. "THE RELAXATION IS EMPIRICALLY FREE ... mechanism: open.
2. Corollary B: "one attained with equality (F_2(17) = 25 = F(19)); tightest non-equality F_2(37) = 90 vs F(41) = 91" (L138-139). Listed, not explained.
3. "The 47->53 maximiser's middle word is (35, 18) = (q'-s, s), THE PURE ALTERNATION ... The attainment theorem and the arity ceiling meet on a single window." (L420-423). Stated as a coincidence of two results; reason: open.
4. The candidate increment law holds at the unseen step: "it predicts F(59) <= 179 and the measured bound is 178" (L466-467). mechanism: open.
5. Dictionary inflation "4.15x", "6.21x": "It grows with the step" (L222-227) - two measured points; the stated cause is "the price of order-m closure" (L226), no growth law.
6. Word-free failures "confined to depths 6 and 7" (L159-160, L169) - the failure is later explained (word legality, L245-256); why depths 6 and 7 specifically is not addressed.

## Construction arguments

1. "the new period consists of q' "laps" of the old one ... every phase occurs in exactly one lap. So a window of the NEW machine is nothing but a window of the OLD machine plus a lap number - and if you add r gears at once, a window of the old machine plus a TUPLE of r phases, one per new gear, all r free and independent." (L10-15). Complete (Theorem, L31-37). Stated limit: "the window must stay short relative to the added gears" (L173-174).
2. Corollary B: "take the window realising F_{r+1}(M); it has exactly r interior M-openings; choose the (unique) phase tuple that puts interior i on a tooth of gear q_i. All r interiors die. "r new gears buy r rungs of the F_j ladder, one designated kill each, because the r phases are independent" (L53-55). Complete.
3. "The window can never be merged: no phase of gear 53 deletes those five interior openings, because gear 53 deletes only slots lying in its two teeth, and two deleted slots differ by 0 or +-s mod 53." (L250-253). Leads to "the merge law's real requirement is the LEGALITY of the middle-gap word, and ">= a" is only its shadow" (L255-256).
4. Soundness of Q*: "Every gap of machine M + q' is a window of J consecutive M-gaps whose J-1 interior M-openings are all deleted by gear q'; those deleted openings lie in the two teeth, so consecutive ones differ by a legal letter and the whole word obeys (i)+(ii)." (L267-271). Section-8
5. Attainment: "if the J-2 middle gaps of a window of M form a legal kill word, a tooth assignment exists, hence a residue r mod q' killing every interior; since the joint period is P(M) q' with gcd(P(M), q') = 1 some translate of the window sits at that residue, so its span is contained in a single gap of M + q' and is therefore <= F(M + q')." (L359-363).
6. Survivor bound: "with r >= 2 gears that bound is not monotone in the window length (it can lose r per step and gain 1) ... What is monotone is the true minimum survivor count S(m) - the optimal phase tuple for a long window leaves at most as many survivors in any prefix" (L124-127). Complete.
7. Dictionary transfer: "a realised walk has all its m-windows realised, so nothing realised is ever missed." (L216-217).
8. "Because the merge law consumes depths j <= k_max + 1, this raises the depth 47->53 needs from 5 to 6, and Q_6(47; 18) = 174 > 171" (L340-342).

## The owner's words

none attributed to the human. (Attributed to project roles, not to the human: "the manager's candidate INCREMENT LAW F(M+q') - F_2(M) <= min(2u', q'-2u')" L465-466 - tested at 53->59, "it predicts F(59) <= 179 and the measured bound is 178" L466-467; "the hypothesis-shape Formalist requested for A_4" L218-219 - supplied by the dictionary transfer.)

## Open leads

1. "THE RELAXATION IS EMPIRICALLY FREE" (L57) - 30/30 equality, no proof; nothing later in the document picks it up.
2. "these two runs PRE-REGISTER k_win(43->47) = 2 and k_win(47->53) = 3 - a prediction no census has tested, since C13's k_win census stops at 37->41." (L430-431).
3. Exact F(59): the document gives "161 <= F(59) <= 178" (L463) and says "The exact value is then pinned by a DESCENDING-BAND SWEEP (`research/f59_sweep_r27.py`)" (L469-470); the pinned value is not stated in this document.
4. "the manager's candidate INCREMENT LAW" (L465-466) - remains a candidate here.
5. Span-cap conditionality: "a CERTIFICATION is conditional on the span cap - here 260 against a budget of 204" (L490-491); also L130-132, L327-329.
6. 31->37 dictionary inflation: "exact target delivered separately this round - inflation measured there" (L224-225) - number not given here.
10. "The attainment theorem and the arity ceiling meet on a single window." (L423) - nothing follows.
11. "F_2(47) <= 145" (L152) - a cap only; no exact value given here.
