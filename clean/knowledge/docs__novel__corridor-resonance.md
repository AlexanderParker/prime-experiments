# docs/novel/corridor-resonance.md

## Objects

1. Big-gap indicator `b_i = [d_i >= a]` for a floor `a` (L8, L20).
2. Lag-j correlation `E[b_0 b_j]/E[b]^2`, "taken in gap-count (lag) units" (L8-10, L20-21).
3. The corridor resonance: large gaps "RECUR at fixed slot distances: multiples of 35 = 5 x 7, the product of the two smallest gears" (L6-8); "corridor phase coherence" (L14-15).
4. Period: "35 divided by the machine's mean gap" in lag units (L9-10, L26).
5. Slot-separation autocorrelation "of big-gap left endpoints, ratio to flat density" (L29-30).
6. Endpoint pinning mod 35: `share_big/share_all` per residue class (L36).
7. INVARIANT CORE `{10, 12, 18}` (L43).
8. The nested chains of the round-21 addendum: state = last gap VALUE; PHASE mod 35; (PHASE mod 35, value); (PHASE mod 385, value) (L83-88).

## Laws, each with its status

All "MEASURED (full-period exact counts at machines 19-31 ...). Not derived." (L69-71).
1. Machine 29, floor 10, lag correlations j = 1..15: "0.801 0.684 0.510 0.800 1.112 1.257 1.204 0.995 0.781 0.717 0.848 1.082 1.254 1.250 1.094 - trough 3, peak 6, trough 10, peak 13-14; second cycle amplitude ~ first ... barely damped" (L20-25).
2. "period = 35 / mean_gap in lag units: predicted 8.2 (m19), 7.5 (m23), 7.0 (m29), 6.5 (m31); measured peak positions 8, 7-8, 6-7 [m31 pending same round]" (L26-28).
3. Slot-separation autocorrelation at sep 35 / 70 / 105: m23 (a=8) 3.22 / 3.45 / 2.63; m29 (a=10) 3.64 / 4.37 / 2.94; m31 (a=12) 3.41 / 4.20 / 2.97; "(neighbouring separations 0.17-1.3; sep 70 > sep 35 at every machine)" (L31-35).
4. Endpoint pinning table, m17 to m31 (L37-42); "INVARIANT CORE {10, 12, 18} enriched >= 1.2x at all five machines; companions drift (17 at 17-23, 7 at 23-29, 5 at 31); poorest classes {28, 30, 32, 33} at 0.12-0.46 everywhere" (L43-45).
5. "the indicator process is NOT k-step Markov for k <= 4 (total-variation of the exact conditional-independence factorisation of the 65,536 16-gram counts: 0.151, 0.134, 0.092, 0.080 at k = 1..4, machine 29 floor 10)" (L47-50).
6. "the value-level one-step chain predicts NO deficit at lags 2-5 (0.99-1.04) where the census shows 0.51-0.68" (L50-51).
7. Round-21 addendum, deep-run over-prediction by chain state: last gap value "x48.8 (machine 29, depth 3: 390.6 vs exact 8)" (L83-84); PHASE mod 35 "x3.6" with "amplitude damped ~x2-4" (L85-87); (PHASE mod 35, value) "x1.9"; (PHASE mod 385, value) "x0.86 - within 15% of exact", lag wave "near-exact at lags 2-8 (m29 V-lags 2..7: exact 1.53/0.81/1.05/1.03/1.13/1.28 vs 1.56/0.83/0.86/0.99/1.16/1.26)" (L88-91).
8. "Of the x1400 depth-3 independence deficit, small-gear phase + one gap of value memory carries all but a residual x0.86-x1.9." (L91-92).

## Regularities whose mechanism is open

1. "The exact ties at small machines and their breaking pattern are unexplained." (L45-46): m17 "10,12,17,18 all at 2.42 (exact four-way tie to 2 dp)", m19 "all at 2.13 (exact tie)", m23 "tie-pairs (10,18) and (12,17)" (L37-40).
2. "INVARIANT CORE {10, 12, 18} enriched >= 1.2x at all five machines" (L43): mechanism: open for which classes.
3. "poorest classes {28, 30, 32, 33} at 0.12-0.46 everywhere" (L44-45): mechanism: open.
4. "sep 70 > sep 35 at every machine" (L35): mechanism: open.
5. The wave is "barely damped" over at least three cycles (L24-25, L63-64): "Not derived" (L71).
6. "the SIZE-floor indicator at depths 5-6 keeps memory beyond even (mod 385, value) (x2.2 at m29 depth 5); and every phase chain still over-predicts lag-1 adjacency (the value-level exclusion is not phase)" (L93-95).

## Construction arguments

1. "Constructor's transfer-matrix formulation of p_j cannot use last-gap state; the state must carry corridor phase (mod 35 at least)" (L101-103), resting on the measurement "The memory the process carries is (at least) the corridor phase, not the last gap" (L51-52).
2. The derivation route: "the machine's spectrum is largest at gear-5/7 frequencies ... so density fluctuations at wavelength 35 dominate" (L72-74).

## Open leads

1. "[m31 pending same round]" (L27-28) for the measured peak position.
2. "The exact ties at small machines and their breaking pattern are unexplained." (L45-46).
3. Derivation: "The natural derivation route (Lateral's exposed-set Fourier factorisation: the machine's spectrum is largest at gear-5/7 frequencies - the golden-gap entry - so density fluctuations at wavelength 35 dominate) is stated as a conjecture only." (L71-75).
4. "Machine 31 not measured (first attempt swept by the memory-pressure process killer at 31%; not relaunched - next-round job)." (L95-97).
5. "the suppression law's lambda may be partly corridor-derivable" (L104-105).
6. The honest residual at depths 5-6 and at lag-1 adjacency (L93-95); nothing in the document picks it up.
7. "Not yet checked (agent without web access). Terms for the manager: ..." (L119-122).
