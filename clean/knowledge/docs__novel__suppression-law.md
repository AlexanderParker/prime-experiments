# docs/novel/suppression-law.md

## Objects

- a1. Slot frame: "slot k stands for the pair (6k-1, 6k+1), the 'machine' M(y) is the set of gears (primes) 5..y, gear q blocks the slots k = +-(6^{-1} mod q) (mod q), and the surviving slots ('openings') form a periodic pattern whose gaps are the object of study" (L11-14; L31-33).
- a2. F_j(M) = "max over the period of the sum of j consecutive gaps (the gap spectrum); F = F_1" (L34-35).
- a3. QUALIFYING-SIZE gap: ">= 2u'", u' = round(q'/6), "the interior-gap floor: an interior gap of a merged run must be >= 2u', a proved theorem of the project" (L36-38).
- a4. j-window, its INTERIOR ("the j-2 middle gaps"), and "the window QUALIFIES iff every interior gap is qualifying-size" (L39-40).
- a5. p_1 = "density of qualifying-size gaps in the period"; p_j = "fraction of j-windows that qualify"; L = ln(1/p_1); lambda = "the exponential scale of the window-sum tail (fitted; 2.73 at machine 29 ...)" (L41-44).
- a6. qualmax_j = "max window sum over QUALIFYING j-windows (equivalently Q_j, the qualifying spectrum at threshold a = 2u')" (L45-46).
- a7. R(g) = "P(both gaps at separation g qualifying)/p_1^2" (L56).
- a8. suppression(j) = F_j - qualmax_j (L67).
- a9. The extremal shape: "two near-maximal flanks with the machine's smallest gaps interior" (L75-76).
- a10. Suppression-corrected flatness: "F_j(M) - F(M) <= q' + lambda*(j-2)*L for every j >= 2" (L82-83).
- a11. ADJACENT-GAP EXCLUSION LAW (lateral r20) (L130-133).
- a12. Qualifying-gap partial map A_V and its nilpotency index (L277-279).
- a13. The exact one-step transfer matrix on gap values (L280-282).
- a14. The exact criterion "max(F_2, max_j qualmax_j) <= F + q'" (L296).
- a15. "par trading": "gain per added link = spectrum increment ..., loss per link = lambda*L" (L157-159).

## Laws, each with its status

- b1. Statement A (exact censuses): against p_1^(j-2), deficits "x26 at machine 23, j = 4; x6.7 at machine 29, j = 4; x1400 at machine 29, j = 5" (L48-53). Censuses SCRIPT-VERIFIED exact full-period (L124-125).
- b2. Lag-resolved R(g): "at machines 11-17 the lag-1 value is EXACTLY ZERO ..., 0.039-0.638 at machines 19-29; a rebound above independence at lag 2 (up to 1.897); independence restored by lag 4-5" (L56-60).
- b3. "at machine 29, p_5/p_1^3 = 7.1e-4 against the pairwise prediction 2.2e-2 - a further x30" (L60-62).
- b4. Statement B (suppression law): suppression(j) = F_j - qualmax_j ~ lambda*(j-2)*ln(1/p_1); "Observed suppressions 7, 15, 30 against predicted 9.0, 21.7, 42.5 at the three constrained machine-depth cases" (L64-71). Status "MEASURED (open)" (L3); "lambda is FITTED";
- b5. Statement C (exact exhibition): "Of the 132 windows attaining F_j at machines 19/23/29 (full-period census), ZERO are literal and ZERO are qualifying"; "machine 29, F_5 = 85 at k = 772,741,833: flanks (30,18), interior (4,3,30); machine 23, F_3 = 50: flanks (23,23), interior (4)" (L73-78).
- b7. Proved fragments: adjacent-gap exclusion law - "three consecutive openings with gaps (g1, g2) are impossible whenever (g1 mod 5, g2 mod 5) is in a listed 6 of 25 classes; complete for 3-point shapes by the completeness lemma"; "The interior-gap floor >= 2u' ... is also a proved theorem." (L130-135).
- b8. lambda 2.73 against "the independently fitted flank order-statistic coefficient 2.77" (L126-127).
- b9. "gain per added link = spectrum increment (5-15), loss per link = lambda*L (4.2, 5.5, 9.0)" (L157-158).
- b10. R32: "independence would clear every constrained case by x170-x201,381" (L161-162).
- b11. Round 20, machine 31 (q' = 37), exact full period: "p_1V = 0.018445; runs of 2/3/4 consecutive qualifying gaps = 502,708 / 508 / 0 against independence 2,118,360 / 39,073 / 721 - deficits x4.2, x77, and an exact zero" (L273-275).
- b12. DEPTH CAPS "(exact, all machines): the longest run of consecutive residue-qualifying gaps is 1 at machines 11-17, 2 at 19-23, 3 at 29, 3 at 31 - equivalently the qualifying-gap partial map A_V is NILPOTENT of index 2/2/2/3/3/4/4 (verified as operator identities ...), and k_max <= index(A_V) at every step" (L275-279).
- b13. Not Markov: transfer matrix "OVER-predicts deep runs by growing factors - x49 at machine 29 depth 3 (predicted 391, exact 8), x4.4 at machine 31 depth 3 (predicted 2,242, exact 508); at size floors the over-prediction grows x4.4 -> x12.6 -> x40 with depth at machine 29"; "P(next qualifying | 1 previous) = 5.5e-3, P(| 2 previous) = 1.8e-4" (L280-286).
- b14. Lag-2 rebound: Markov chain "predicts a rebound (1.27-1.41) but understates the measured one (1.53 at 29, 1.90 at 23); and at machine 31 the measured rebound is GONE (R(2) = 0.71 < 1 vs predicted 1.36)"; "|lambda_2| = 0.55-0.66 across machines 11-31" (L289-294).
- b15. Exact criterion "holds at all seven steps 11->13 .. 31->37 with margins 0.52-0.69 q' at literal steps and 0.19 q' at the padded step 31->37, and the criterion value EQUALS F(M+q') at six of the seven steps (slack 2 at 23->29)" (L295-300).

## Regularities whose mechanism is open

- c1. The deficits themselves (x26, x6.7, x1400; x4.2, x77 at machine 31): "MEASURED, OPEN" (L48-53, L122, L273-275).
- c2. Lag-1 exactly zero at machines 11-17 (L57-58); the proved exclusion law "proves a piece of the lag-1 deficit but not its magnitude" (L133-134).
- c3. Lag-2 rebound above independence, "up to 1.897" (L59), then "GONE" at machine 31 (R(2) = 0.71), "a regime change coinciding with padding onset" (L291-293).
- c4. Statement C: 132 of 132 record windows have the same shape (L73-76).
- c5. Corrected flatness holds 15 of 15 (L83-85), with a fitted lambda.
- c6. "each added link is ~30x more suppressed than the last" (L286-287); "the memory is longer" (L288).
- c7. Depth caps 1, 1, 1, 2, 2, 3, 3 and nilpotency index 2/2/2/3/3/4/4 (L275-279): verified, mechanism: open for the values.
- c8. The exact criterion's value "EQUALS F(M+q') at six of the seven steps (slack 2 at 23->29)" (L299-300).
- c9. "The full chain's spectral gap is stable: |lambda_2| = 0.55-0.66 across machines 11-31." (L293-294).
- c10. Gain per link (5-15) and loss per link (4.2, 5.5, 9.0) "approximately equal, which is why merged records are nearly depth-independent" (L157-159).
- c11. Statement B is "conservative (over-predicting) at depth": 7, 15, 30 against 9.0, 21.7, 42.5 (L69-71).
- c12. Agreement of the two fitted constants 2.73 and 2.77 (L43-44, L126-127).

## Construction arguments

- g1. "The interior-gap floor >= 2u' forbids exactly that shape, so the record windows are structurally the wrong shape to qualify - the same fact Statement A measures as a rate deficit." (L78-80).
- g2. "at machines 11-17 the lag-1 value is EXACTLY ZERO (two qualifying-size gaps cannot be adjacent there at all)" (L57-58).
- g3. "gain per added link = spectrum increment (5-15), loss per link = lambda*L (4.2, 5.5, 9.0) - approximately equal, which is why merged records are nearly depth-independent" (L157-159). Rests on the fitted lambda.
- g4. "the qualifying-gap partial map A_V is NILPOTENT of index 2/2/2/3/3/4/4 ..., and k_max <= index(A_V) at every step" (L277-279).
- g5. "NO fixed-order Markov chain (hence no finite transfer matrix on gap values) reproduces the law; the memory is longer." (L287-288). Stops there.
- g6. "(D) needs almost nothing: independence would clear every constrained case by x170-x201,381; the needed fact is only 'no >~x170 positive correlation', far weaker than the measured law" (L161-163).

## Open leads

- f1. "the suppression law is the current working form of (D), and the anti-correlation law is what would make it rigorous" (L176-178). The round-20 addendum points to renewal-ladder.md for "The rate side" (L302-304).
- f2. The magnitude of the lag-1 deficit is open (L133-134).
- f3. The machine-31 loss of the lag-2 rebound: "a regime change coinciding with padding onset" (L292-293); nothing further.
- f4. "the memory is longer" (L288): what the memory is, is not stated.
- f6. "Outside the project, if proved: ... an extremal-shape theorem for record windows" (L165-168).
- f7. lambda is fitted (L43, L126); "Statement B's constants remain the asymptotic reading" (L300).
