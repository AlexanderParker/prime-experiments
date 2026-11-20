# docs/novel/pole-phase-law.md

## Objects

1. H_5(1), H_p(k) - "the DFT of the full-period gap-value histogram at gear 5, H_5(1) = sum_v W1(v) e(2 pi i v/5)" (L12-13); "H_p(k) = sum_{g>=1} W1(g) omega^g" (L22).
2. The bracket B_p(k) - "B_p(k) = W1(1) + sum_{g>=2} (W1(g) - W1(g-1)) omega^{g-1}" (L25), "the difference transform" (L31).
3. Pole phase - "arg( omega/(1-omega) ) = 90 + 180 k/p degrees, EXACTLY" (L27).
4. N_r - "the residue-class counts N_r = #{gaps == r mod 5}" (L51).
5. Reflection - "v -> 1 - v (mod 5), the reflection that swaps classes 0 <-> 1 and 2 <-> 4 and fixes 3" (L54-55).
6. What_j(omega) - "sum over j-windows of omega^{window sum}" (L59).
7. Closed-form predictor - "W1_pred(g) = N2(g) prod_t (1 - N3(0,t,g)/N2(g))" (L74).
8. Models M0/M1 and M2 - "Model M2 (corridor-hardness beta-model as the sole mechanism)" (L115-117).
9. The plateau - "the pole phase plus a PLATEAU where the bracket's phase crosses zero" (L81-82).
10. Amplitude ratio - "|H_5(1)|/H_0 * mean_gap" (L88).

## Laws, each with its status

1. Pole identity - "H_p(k) = [omega/(1-omega)] * B_p(k)" and "arg( omega/(1-omega) ) = 90 + 180 k/p degrees, EXACTLY" (L24-27). Status: "PROVED (Abel summation ...)" (L109-110).
2. "arg H_5(1) = 126 deg  <=>  the difference transform B_5(1) is REAL > 0" (L31).
3. Measured arg B_5(1): "+3.63, +3.65, +1.82, +0.33, +0.35, +0.06, -0.23 at machines 11..31 full period; -0.34 at the machine-37 12.9% prefix. From machine 19 on, 100.00% of the frequency-1 energy of the residue-class deviation vector lies in the 126-degree direction." (L36-39). Status: MEASURED (exact integer class counts, float angles).
4. Second frequency - "Measured arg B_5(2): -31.7, -22.6, -17.4, -13.9, -11.2, -9.0, -7.0, -5.7 - monotone toward 0 at every step" (L42-43). Status: measured.
5. Gear 7 - "arg B_7(1) = -3.1, +5.1, +9.6, +12.7, +14.3, +15.4, +16.2, +17.0 - the bracket is NOT real and drifts" (L44-45). Status: measured.
6. GOLDEN CONSTRAINT - "phi^2 (N_0 + N_1) = (N_2 + N_4) + 2 phi N_3" as an "Equivalent exact reformulation" of arg H_5(1) = 126 (L49-52).
7. REFLECTION ANTISYMMETRY - "the frequency-1 component of the deviation vector is antisymmetric under v -> 1 - v (mod 5)" (L53-56). Status: equivalent reformulation.
8. Anchor sum rule - "sum_{j>=1} What_j(omega) = |sum_a omega^a|^2 - N = (2 - phi) prod_{q != 5} (q-2)^2  -  prod_q (q-2), a REAL number" (L61-64). Status: "PROVED, verified exactly" (L58); "class-count integer assertions green at machines 13-23" (L112).
9. Openings "EXACTLY uniform over A_5 = {0,2,3} mod 5 (CRT; asserted as integers at machines 13-23: class counts prod_{q!=5}(q-2), 0, prod, prod, 0)" (L65-67).
10. "W_2's arm climbs toward the pole phase as machines grow: 66.5 -> 87.7 -> 113.2 deg at 17/19/23" (L70-71). Status: measured.
11. Predictor - "reproduces the measured phase within 1.5 deg at every machine 11-31 (gear 7: within 2.5 deg, including the drift)" (L74-76). Status: MODEL (floats).
12. Model sweep - "it crosses 126 between machines 31 and 47 and drifts slowly on (-0.1 deg/machine there; 124.6 at y = 97, 117.6 at y = 499)" (L78-80); "the model predicts arg H_5(1) = 125.5-125.9 at machines 41/43" (L84-85). Status: model.
13. Amplitude - "|H_5(1)|/H_0 * mean_gap = 1.037, 1.015, 1.014, 1.019, 1.016, 1.010, 1.014 at machines 13..37" (L88-89). Status: "recorded, unexplained".
15. Round-21 addendum - "machine 41: arg H_5(1) = +125.70 deg (335,220,558 gaps); machine 43: arg H_5(1) = +125.76 deg (319,628,891 gaps)" (L159-160); amplitude "0.16998 vs 1.015/mean_gap = 0.17012 (m41); 0.16199 vs 0.16221 (m43)" (L166-167); prefix validation at machine 31 "+125.77 deg and 0.18813 both ways" (L168-171). Status: measured on 2e9-slot prefixes.

## Regularities whose mechanism is open

1. "Amplitude observation (recorded, unexplained): ... the mod-5 ripple amplitude is 1/mean_gap to +-1% with no trend." (L88-90); "The 1/mean_gap amplitude near-law (constant 1.015 +- 1%): unexplained." (L138); "holds at both new machines to 0.1%" (L165).
2. "WHY the gear-5 bracket is real to +-0.4 deg across machines 19-37 while gear 7's drifts - reproduced by the closed-form model, not conceptually derived." (L134-136).
3. arg B_5(2) "monotone toward 0 at every step" (L43) - 8 values; reason: open beyond "predicted by the frame" (L40-41).
4. "W_2's arm climbs toward the pole phase as machines grow: 66.5 -> 87.7 -> 113.2 deg" (L70-71); the depth spiral "is irregular" (L70).
5. "The model's own error has a trend at gear 7" (L82-83).

## Construction arguments

1. "126 degrees is the phase of the POLE of the one-sided integer lattice at frequency 1/5, and the measured constancy is the statement that the DIFFERENCED histogram carries no mod-5 phase at all." (L16-19).
2. "every ordered pair of openings is the endpoint pair of exactly one window (the round-20 depth-sum identity) and the openings are EXACTLY uniform over A_5 = {0,2,3} mod 5 ... So the depth family's phases must close a polygon in C; W_1's arm at 126 deg is the first edge" (L64-69).
3. "the phase is CRT arithmetic, not noise" (L76), from the predictor's fit.

## Open leads

1. "WHY the gear-5 bracket is real ... Open micro-question with an exact finite form per machine." (L134-136).
2. "The 1/mean_gap amplitude near-law (constant 1.015 +- 1%): unexplained." (L138).
3. "the prime-gap histogram mod small p is an immediate test target" (L130).
5. The bracket's "zero-crossing near machine 29-31 is a measured event" (L125-126) - nothing further.
6. The freq-2 line "converging to -18 deg" (L100-101) - not revisited in the addendum.
7. The model's values beyond the data ("124.6 at y = 97, 117.6 at y = 499", L80) - untested past machine 43.
8. "Not yet checked (agent without web access)" (L144).
