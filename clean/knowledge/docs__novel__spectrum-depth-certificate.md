# docs/novel/spectrum-depth-certificate.md

## Objects

- a1. Q*_J(M; q'): "the word-legal J-window maximum (defined in per-j-window-analogues.md)" (L17-18).
- a2. F_j(M): "the j-th spectrum value (max sum of j consecutive gaps)" (L18-19).
- a3. J_max(M) = "the largest J with a word-legal J-window ( = A_kill(M) + 1 )" (L21).
- a4. The spectrum-plus-depth certificate: "how long a run of j consecutive gaps can be (its spectrum F_j), and how deep a merge can go at all (one emptiness certificate)" (L12-14).
- a5. Upward-closed emptiness of word-legal windows (L35-38).
- a6. THE DELETION-LADDER CAP: F_j(M) <= F(M + {the next j-1 primes}) (L116-119).
- a7. THE HYPOTHESIS LEDGER: "H1 merge law + T2/T3; H2 the attainment theorem; H3 Q*_J <= F_J; H4 upward-closed emptiness; plus the three F_J(43) values and A_kill(43 -> 47) = 3" (L112-114).
- a8. margin(M -> q') = F(M) + q' - F_{A_kill(M -> q') + 1}(M) (L161).
- a9. SUBADDITIVITY ceiling "F_{a+b} <= F_a + F_b" (L152).
- a10. "fuel census" / shallow steps: "it certifies exactly the steps whose fuel census is shallow" (L175-176).
- a11. Mechanic's screened superset of realised 3-tuples (L47-49); the overlap-filtered candidate set of 5-tuples (L87-89).
- a12. The machine-47 maximiser "exhibited as a SLOT, not a phase vector" (L153-156).

## Laws, each with its status

- b1. THEOREM (spectrum-plus-depth certificate): F(M + q') <= max_{2 <= J <= J_max(M)} F_J(M) (L23-27). "PROVED from R68 + two elementary lemmas" (L207); proof L29-40.
- b2. R68's attainment theorem "(proved both ways, round 22; verified at eight steps): F(M + q') = max_J Q*_J(M; q')" (L31-32).
- b3. "Q*_J <= F_J by definition" (L33-34).
- b4. "Emptiness is upward closed" - "PROVED (one line from T2/T3)" (L35-38, L208).
- b6. "A_kill(41) = 3 exactly - Q*_5(41) = -inf gives <= 3, R45's realised padded 2-words give >= 3" (L61-62). SCRIPT-VERIFIED (L210). "F(43) <= 118 (... the true value is 103)" (L60-61).
- b9. Tenth rung (L100-107): F_2(43) = 116, F_3(43) = 125, F_4(43) = 132, "EXACT, unconditional"; J_max(43) = 4; "F(47) <= max(116, 125, 132) = 132 < 150"; "(D) AT 43 -> 47 IS CERTIFIED, MARGIN +18".
- b10. DELETION-LADDER CAP "(proved, three lines)"; "At m43: F_2 <= F(47) = 118, F_3 <= F(53) = 145, F_4 <= F(59) = 161." (L116-120).
- b11. Price of the independent version: J = 2: 812 candidates, 614 survive phase saturation; J = 3: 18,068 / 7,948; J = 4: 130,983 / 29,510; "TOTAL 38,072 exact CRT decisions at a measured 30-46 s per instance at a 300,000-node budget, at which budget only about a quarter are decided at all" (L134-140).
- b13. Margins sorted by A_kill (L165-168): A_kill = 2: +5, +9, +13; A_kill = 3: +10, +16, +18, +24; A_kill = 4: -11 (29->31), +3 (31->37); A_kill = 5: -6 (47->53). "EVERY A_kill <= 3 STEP CERTIFIES" (L170).
- b14. Measured increments F_{J+1} - F_J: "m37 [2,7,8,8,7], m41 [12,7,8,10], m43 [13,9,7], m47 [16,11]"; budget gain q' - q'_prev "4 to 6 at this end of the ladder" (L172-175).
- b15. "R68's attainment theorem plus the corpus value F(53) = 145 gives max_J Q*_J(47) = 145 <= 171, margin 26" (L181-182).
- b16. "F_J is non-decreasing in J" (L158-159); "F(47) = 118 <= F(43) + 47 = 150; F(53) = 145 <= 171" (L223-224).

## Regularities whose mechanism is open

- c1. Word-legality "is doing thirty units of real work" at 29 -> 31 (F_5 = 85, Q*_5 = 55; L81-82) and "32 units of work" at 47 -> 53 (L182-183). Sizes reported, mechanism: open for them.
- c2. A_kill "is arithmetic-selected and not monotone (C10)" (L176): the values 2, 3, 4, 5 per step are given, their selection is by citation only.
- c3. Level increments of the F ladder "7-16 units" (L172-174): measured lists, no law.
- c4. Maximisers come as mirror pairs (L90-92); attributed to "Lateral's mirror theorem".
- c5. "the single +3 squeaker" at 31 -> 37 (bound 92, budget 95; L76, L170-171).

## Construction arguments

- g1. "a word-legal J-window IS a window of J consecutive gaps of M, so its span is at most the j = J spectrum value" (L33-34). Complete.
- g2. "deleting either flank of a word-legal J-window leaves a word-legal (J-1)-window - the surviving middles are a sub-sequence of the old ones, so T2 holds pointwise and T3's nonzero-class alternation is inherited. Hence if no word-legal J_0-window exists, none exists at any J >= J_0" (L35-38). Complete.
- g3. "a superset of the realised 3-tuples, so its max is an upper bound on F_3" (L48-49).
- g4. "a realised 5-tuple has both of its 4-sub-tuples realised, so Mechanic's exact 4-tuple census gives an overlap-filtered candidate set" (L87-88).
- g5. Deletion-ladder cap: "by CRT some translate x + t.P(M) has x_i + t.P(M) = c_i mod q'_i for every interior i at once, so every interior opening is killed and F_j(M) <= F(M + {the next j-1 primes})" (L117-119). Complete; its consequence stops the rung's independence at L123-126.
- g6. "The criterion ... discards legality, and at one step in nine that costs too much." (L82-84).
- g7. "Since F_J is non-decreasing in J, the criterion's margin at a step is exactly ..." and "one extra unit of A_kill admits one more level of the F ladder, which costs 7-16 units ..., while the budget gains only q' - q'_prev, which is 4 to 6 at this end of the ladder" (L158-175).
- g8. "what is needed is that the depth RANGE terminate, which is a combinatorial fact about the two-tooth alternation and can be certified with no census" (L195-197).
---

## Open leads

- f1. "Cheapest next test of the reading: 53 -> 59, where A_kill = 4, J_max(53) = 5, budget F(53) + 59 = 204, and F_4(53), F_5(53) are not on record." (L184-185).
- f2. The independent (cap-free) version of rung ten "was not bought this round" (L140-141).
- f3. F_3(41) is only an upper bound, "<= 117" (L47-49).
- f5. "project items O7 (closed) and O2" (L239): O2 is named, not described.
- f6. "Hagedorn 2009 ... NOT OBTAINED (two HTTP 403s, re-tried 2026-09-03)" (L259).
- f7. Section 4 (round-28 text) says "53 -> 59 decided by Mechanic in round 27" (L224) while section 1.4 names 53 -> 59 as the next test of the criterion with F_4(53), F_5(53) "not on record" (L184-185).
