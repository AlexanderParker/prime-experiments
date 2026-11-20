# docs/novel/renewal-ladder.md

## Objects

- a1. Machine M = "gears (primes) 5 <= q <= y, period P = prod q, slot k exposed iff k != +-6^{-1} (mod q) for all gears" (L27-28).
- a2. Qualifying value set V(q') = "{v in [1, F(M)] : v mod q' in {0, 2c, -2c}} (the necessary residue condition for a merge-chain interior gap)", c = 6^{-1} mod q' (L28-30).
- a3. X = "{0, v_1, v_1+v_2, ..., v_1+..+v_m} (the m+1 opening offsets)" for a gap tuple (v_1..v_m) in V^m (L30-31).
- a4. Y = any chosen subset of the interior offsets to re-block; W'(X, Y) = {k mod P : X exposed, Y blocked} (L33-36, L41).
- a5. c_q(O) = "#{r mod q : r + o avoids both teeth of q for all o in O}" ("Lateral's multi-lag c_q") (L38-39).
- a6. run_m(M) and p_j = run_{j-2}/ngaps (L41, L50).
- a7. The ladder: nested Y, "a monotone ladder from the exposure bound (no points) down to the exact count (all points), with cost 2^(number of points)"; s = points per gap; "s = 0 (Y empty) is R32's exposure bound"; "Positions are chosen in balanced-bisection order so the rungs are nested" (L21-23, L45-46).
- a8. ZERO CERTIFICATE: "A total below 1 ...: no qualifying run of that depth exists anywhere in the period" (L46-47).
- a9. The "renewal" condition: the dropped "requirement that nothing between them is exposed" (L15-18).
- a10. The requirement: "(D) via the suppression law", which "still contains the fitted constant lambda" (L5-6).

## Laws, each with its status

- b1. #{k mod P : X exposed, Y blocked} = sum over T subseteq Y of (-1)^|T| prod_q c_q(X u T) (L35-36). PROVED (L97-99).
- b2. run_m(M) <= sum over tuples in V^m of #W'(X(tuple), Y) "for every choice of Y, monotone improving as Y grows (nested Y), equal to the exact count when Y = all interior offsets, and computable WITHOUT constructing the period" (L41-44). Status "PROVED (validity of every bound in the ladder - elementary inclusion-exclusion plus CRT)" (L3-4); proof L95-101.
- b3. Asserted: "Every #W' >= 0"; "every rung >= the exact census count at machines 19, 23, 29, 31" (L101-103).
- b4. Machine 23, j=6 (q'=29): "exposure s=0 gives p_6 <= 4.3e-3 (short x29 of the requirement 1.5e-4); s=3 gives 4.5e-6, s=5 gives 5.0e-7 - CLEARS x300. Exact: 0. One tuple survives the ladder: (10,29,10,10)." (L52-54).
- b5. Machine 29, j=5 (q'=31): "s=0 3.6e-2 (short x2.0 of requirement 1.8e-2); s=3 2.1e-3, s=5 2.0e-4 - CLEARS x91. Exact: 8 runs (all permutations of {10,10,21} - the machine's entire k=4 fuel)." (L55-57).
- b6. Machine 29, j=6: "s=5 1.4e-6 vs requirement 2.8e-3 - CLEARS x2000. Exact: 0." (L58). Machine 19, j=5, j=6: "clears (requirement was never binding). Exact: 0, 0." (L59).
- b7. Machine 31 (q'=37): "p_5 <= 1.4e-2 (exact 8.2e-8: 508 runs), p_6 <= 2.8e-3 (exact 0) - valid but loose." (L60-61).
- b8. Machine 37 (q'=41, period 1.24e12, "NO SCAN EXISTS"): "p_5 <= 3.4e-2, p_6 <= 9.8e-3" (L62-63).
- b9. Tightness above exact: "x40 at machine 29 m=2, x5,249 at m=3, x176,649 at machine 31 m=3"; "the smallest surviving total is 4 (machine 23, m=4, s=5, true count 0)" (L65-70).
- b10. Round-19 measurement cited: consecutive qualifying gaps "drastically rarer than independence predicts (x26-x1400 ...)"; X20: the exposure bound "fell short of the requirement by x2-x29 ... the missing factor is exactly the dropped 'renewal' condition" (L11-18).
- b11. "Three rungs (s = 3 points per gap) already clear the route's requirement at every constrained case, including both cases the exposure bound lost." (L23-25). Measured.
- b12. Cited: "the round-20 exact criterion (constructor R39: max(F2, qualmax_j) <= F + q')" (L116).

## Regularities whose mechanism is open

- c1. "the measured fact that three rungs suffice for the route's requirement" (L91; L23-25): mechanism: open for three.
- c2. Exact survivors are tiny, specific sets: one tuple "(10,29,10,10)" survives the ladder at machine 23 (L54); the 8 exact runs at machine 29 j=5 are "all permutations of {10,10,21} - the machine's entire k=4 fuel" (L56-57). mechanism: open.
- c3. Exact joint counts are 0 at machine 23 j=6, machine 29 j=6, machine 19 j=5 and j=6, machine 31 p_6 (L53-61), while "The ladder proves rate bounds, not absences" (L70).

## Construction arguments

- g1. "keep only the requirement that the run's endpoints be exposed, drop the requirement that nothing between them is exposed - factorises perfectly over the gears by CRT, but fell short of the requirement by x2-x29 (X20: the missing factor is exactly the dropped 'renewal' condition)" (L15-18).
- g2. "a run realising the tuple has all X exposed and ALL interiors blocked, hence all of Y blocked for any Y a subset of the interiors - so the run event is contained in W'(X, Y)" (L95-97). Complete.
- g3. "'exposed at every point of a set O' is a CONJUNCTION over gears, hence CRT-factorises as prod_q c_q(O)" (L98-99). Complete.
- g4. "tightness above the exact count degrades with machine size ... because a FIXED number of blocked points per gap covers a shrinking fraction of growing gaps; and the 2^|Y| inclusion-exclusion cost bars Y = all interiors" (L65-68).

## Open leads

- f1. "Not yet checked (agent without web access this round). Suggested searches: ..." (L139-142).
- f2. "Zero-certification at depth (proving qualmax_j = 0 / Q_j = 0 without a scan) is the named next construct: it needs an exact counter that beats 2^|Y| - the natural candidates are a per-gear transfer DP or Mechanic's COV(M) CRT machinery." (L133-135).
- f4. Machine 31 bounds are "valid but loose" (L61) and the machine 37 bounds (L62-63) are given with no requirement value beside them.
