# docs/proof-search/killer-spec.md

## Objects

- a1 (9-13) The killer word: "what a gap word would have to DO, mechanically, to block twin-prime candidates for ever"; "the contrapositive of the (D) route, but it is weaker than (D) - it tolerates occasional (D) failures - and it names the quantity to watch."
- a2 (18-19) The slot window: "(q/6, W(M)], W(M) = (q_next^2 - 1)/6. Every survivor in that window is a twin prime pair."
- a3 (20) The origin gap: "g_0(M) for the origin gap (slot 0 to the first survivor k_0 >= 1)."
- a4 (23-34) The specification K1-K5: K1 size "g_0(M) > W(M)"; K2 placement "the window-sized gap must be the ORIGIN gap, every rung, for ever"; K3 mechanism (fusion at the origin front); K4 accumulation "W grows by (q_next'^2 - q_next^2)/6 per rung; the killer must keep pace on average, for ever, with no rung where it falls behind"; K5 anatomy "the only (D)-violating configuration ever observed".
- a5 (23; 42-43) The record F(M) and the ratio F/W ("THE QUANTITY TO WATCH IS F/W", 49).
- a6 (31-32; 52-53; 66; 72) The counterfactual tooth family V(y): members are tooth placements with the same gears; sizes "6, 30, 180, 1440, 12960" at y = 7, 11, 13, 17, 19 and "m23 = all 142,560 members".
- a7 (33) The record-window shape of a violator: "[a, s_min, F_old, s_min, a'] (round 28, slack +1)".
- a8 (72-80; 108) (D), its budget and "slack" per step (the document does not restate (D); the envelope line uses "E(y') - E(y) - q'" as the slack form, 108).
- a9 (62) "origin-front fusion depth" - the number of leading openings the incoming gear kills at the origin.
- a10 (107; 137) The envelope: "E(y) = max_V F".
- a11 (86-89) The chaining test "(P-K3/P-K6)": "every violator at step n was tested at step n+1 with every possible next tooth".
- a12 (91-95) Two-rung slack "(P-K4)" and the lineage of a member, e.g. "(1,3,1,2,5,8,5)" with "F = 5, 8, 13, 15, 27, 61 at m7..m23".

## Laws, each with its status

- b1 (17-19) Kernel: "twins_infinite_iff_survivor_in_window: twins are finite iff there is a Q such that for every machine M with largest gear q >= Q the word has no opening in the slot window (q/6, W(M)]". Status: kernel name given.
- b2 (23) "g_0 <= F(M)". Stated without separate status.
- b4 (40-46) F/W on the real machine, "every rung with a corpus record value": q = 5, 7, 11, 13, 17, 19, 29, 31, 37, 41, 43, 47, 53 -> .250 .250 .250 .229 .300 .284 .269 .254 .314 .295 .280 .252 .250. "The record sits at ONE QUARTER of the reduction window, flat from q = 5 to q = 53." Status: measured, 13 rungs.
- b5 (47-48) "(D)-uniform would force F/W <= ~3/ln q -> 0, but slowly (0.76 at q = 53)".
- b6 (52-55) Family worst: "F = 11, 25, 32, 43 at y = 11, 13, 17, 19 against W = 28, 48, 60, 88 - W/maxF = 2.55, 1.92, 1.88, 2.05." Status: measured (exhaustive family).
- b7 (59-63) "Real machine, q <= 200: g_0(M) is the slot of the first twin prime above q (gate: 44/44). g_0/W falls from 0.25 (q = 5) to 0.0053 (q = 191). The origin gap moved at 13 of 44 rungs, and at EVERY rung that moved it, the incoming gear killed exactly ONE leading opening (origin-front fusion depth = 1, never 2, against the arity ceiling 5)." Status: measured, 44 rungs, 0 exceptions to depth 1 in 13.
- b8 (65-68) "the number of members whose record gap IS the origin gap is 1, 1, 0, 0, 0 at y = 7, 11, 13, 17, 19 (out of 6, 30, 180, 1440, 12960). Worst origin gap in the family: 7, 10, 15, 25 against W = 28, 48, 60, 88. Every violator's record (38 of 38 across the four steps) is away from the origin." Status: measured.
- b9 (72-84) Single-rung (D) violators table: 7->11: family 30, violators 0, max slack -5, family max F 11, W 28; 11->13: 180, 1, +1, 0.56%, 25, 48; 13->17: 1440, 1, +1, 0.07%, 32, 60; 17->19: 12960, 36, +6, 0.28%, 43, 88; 19->23: 142560, 203, +11, 0.14%, 61, 140. Status: measured, exhaustive ("m23 = all 142,560 members").
- b10 (86-89; 97-98) Chaining: "NOT ONE violator has a violating parent, and not one has a violating child. Every m23 violator's parent was UNDER budget by 4 to 18."; "consecutive violations do not occur (0 of 241 violators at five steps), and every violation is preceded by an under-budget rung." Status: measured; "157,140 machines sieved" (119).
- b12 (100-102) "violating parents are at or below the family median (F_old 14..19 at m17, median 19; 27 at the extreme m19 case, median 28), and violating children land at the top of the next family (35..43 at m19, max 43; 61 at m23 = the maximum)." Status: "Measured" (121).
- b13 (107-109) "The envelope E(y) = max_V F itself obeys (D) at four of five steps: E steps 11 -> 25 -> 32 -> 43 -> 61 give E(y') - E(y) - q' = +1, -10, -8, -5." Status: measured (1 exception, the 11 -> 13 step at +1).
- b14 (115) K2 "never observed in 14,616 machines beyond m11". Status: measured.

## Regularities whose mechanism is open

- c1 (42-50) F/W "flat" at one quarter from q = 5 to q = 53 (values .229-.314; exactly .250 at q = 5, 7, 11, 53). "both are quadratic at these sizes and the gap between them is a constant." mechanism: open for the constant 1/4.
- c2 (52-55) "Even the extremal symmetric sieve with these gears sits at half the window; the twin machine at a quarter. Neither is diverging from the window at these sizes." mechanism: open.
- c3 (60-63) "at EVERY rung that moved it, the incoming gear killed exactly ONE leading opening (origin-front fusion depth = 1, never 2, against the arity ceiling 5). The origin is the quietest place in the word." 13 of 13; mechanism: open.
- c4 (65-68) The record gap is the origin gap in 0 members at y = 13, 17, 19; "Every violator's record (38 of 38 across the four steps) is away from the origin."
- c5 (86-89; 97-98) "NOT ONE violator has a violating parent, and not one has a violating child" (0 of 241).
- c6 (82-84) "The violator count and the worst single-rung slack both grow with the machine (+1, +1, +6, +11) while the rate stays around 0.1-0.6%."
- c7 (107-109; 137-139) The envelope E obeys (D) at four of five steps "with margins 5-10": "The worst placement's record grows slower than the budget once the machine has three gears."
- c8 (89) "Every m23 violator's parent was UNDER budget by 4 to 18." (203 of 203.)

## Construction arguments

- g1 (17-23) "twins are finite iff there is a Q such that for every machine M with largest gear q >= Q the word has no opening in the slot window (q/6, W(M)] ... The killer word must satisfy, at every rung past Q: K1 size g_0(M) > W(M). Since g_0 <= F(M), the record must reach the window."
- g2 (24; 59-63) K2: "the window-sized gap must be the ORIGIN gap, every rung, for ever."
- g4 (29-30) K4: "W grows by (q_next'^2 - q_next^2)/6 per rung; the killer must keep pace on average, for ever, with no rung where it falls behind."
- g5 (45-48) "It is not the case that the window runs away from the record; both are quadratic at these sizes and the gap between them is a constant. (D)-uniform would force F/W <= ~3/ln q -> 0, but slowly".
- g6 (100-105) "Why, mechanically: ... A (D) violation is a typical-or-better old machine whose next record jumps to the family's extreme - it is measured against F_old, and an unremarkable F_old is what makes the budget beatable. The child then carries a large F_old and the next rung is comfortably under budget."

## The owner's words

- d1 (9-11) "The human's framing (2026-09-02): instead of proving (D) rung by rung, write down what a gap word would have to DO, mechanically, to block twin-prime candidates for ever; then ask whether the machine-building rules can produce such a word." (Reported in the manager's words, not as a verbatim quotation.)

## Open leads

- f1 (48-50) "the data at q <= 53 cannot distinguish 'flat at 1/4' from 'decaying like 3/ln q'. THE QUANTITY TO WATCH IS F/W. A rung where it rises toward 1 is the only kind of rung that could ever hurt."
- f2 (113-114) K1: "NOT excluded by rate; excluded so far by the constant. Open in general."
- f3 (115-116) K2: "Open in general (no theorem)."
- f4 (120) K4: "Single-rung worst slack grows (+1, +1, +6, +11)."
- f5 (125-127) "(i) The proof target can be stated as F(M)/W(M) < 1 for all M, or even just g_0(M) <= W(M) - weaker than (D)-uniform, and monitored by a single ratio that is flat at 0.25."
- f6 (132-136) "The surviving family-wide statement is weaker and must be phrased as a conditional: a rung that violates (D) is always preceded by a rung that under-ran it.
- f7 (137-140) "(iv) The envelope E(y) = max_V F is a new object worth tracking ... If E obeys (D) uniformly the twin machine does too, trivially".
- f8 (60-63) The origin-front depth-1 observation ("never 2, against the arity ceiling 5") is stated and not taken further in the document.
