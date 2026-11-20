# docs/novel/potential-arity-ladder.md

## Objects

1. Potential and condition (*) - "For `h : Z_P → R` write (*) h(k) - h(k-1) ≥ 1 for every BLOCKED slot k" (L24-26); "osc(h) := max h - min h" (L31).
2. The LP over potentials - "`F` is exactly the optimum of a linear program over potentials" (L35-36).
3. Level-r class - "h(k) = Σ_{|U| = r} x_U( k mod ∏U ),  U ⊆ gears" (L44); "Level 1 is a per-gear potential; level `m` (all gears) is the full class" (L47-48).
5. D, f_q, S_q, Σ, π_o - "`D(k) = h(k)-h(k-1) = Σ_q f_q(k mod q)` ... `S_q = Σ_{t ∈ teeth(q)} f_q(t)` and `Σ = Σ_q S_q/(q-2)`"; "`π_o = ∏(1-2/q)`" (L64-70).
6. ANOVA components - "`a_U` the mean of the ANOVA component `D_U` over the all-exposed set and `A = Σ_U a_U = E[D | open]`" (L107-109).
7. r*(y) - "the minimal feasible arity" (L134).
9. Multiplicative form - "`w = exp(h/t)` is a Schur test on `A = BS + (BS)^T`; the tropical limit `t → 0` is Constructor's max-plus potential inequality" (L36-38).

## Laws, each with its status

1. The certificate - "F(M) ≤ 1 + osc(h) ... for EVERY `h` satisfying (*). It is TIGHT: `h(k) =` (distance back to the previous opening) satisfies (*) with `osc = F - 1` exactly (asserted at machines 11/13/17/19)" (L31-35). Status: PROVED (L191).
2. Nesting - "Level `r` contains level `r-1`"; "level `m` (all gears) is the full class and returns `F` exactly" (L46-48).
3. T1 (BOUNDED-STATE NO-GO) - "If `h` depends only on `k mod m` for a PROPER divisor `m` of `P`, (*) is infeasible outright" (L50-55). Status: PROVED (L191); hypothesis "every residue class mod `m` contains a blocked slot" "asserted for `m = 35, 385` at machines 11-19" (L52-53, L194-195).
4. Status: PROVED, "exact rational arithmetic" (L191-192); "`σ(11) = 167/385 = 0.43377` but `σ(13) = 2556/5005 = 0.51069`" (L78).
5. The measured ladder (bound = 1 + osc*, bound/F): y = 11, F = 7: arity 1 23.902 (3.41x), arity 2 7.753 (1.11x), arity 3 7.000 (1.00x); y = 13, F = 11: INFEASIBLE, 17.980 (1.63x), 11.000 (1.00x); y = 17, F = 18: INFEASIBLE, 37.102 (2.06x), -; y = 19, F = 25: INFEASIBLE, "FEASIBLE, <=195.5", - (L86-90). Status: SCRIPT-VERIFIED LP; "every FEASIBLE verdict re-checked by rebuilding `h` and testing (*) at every blocked slot" (L81-84).
6. m19 arity 2 - "a certificate found on a 4,836-row subsample and then verified against all 1,237,940 blocked slots of the full period, `min step = 1.0000`" (L93-95). Status: "a PROVED feasibility"; "195.5 is a valid certificate, not the optimum" (L98).
7. Level-r averaging - "Σ_{U ∋ q} a_U ≤ (2A - 2)/q for every gear q, hence Σ_U |U| a_U ≤ (2A - 2) σ" (L111-112). Status: derived ("The same averaging carried out for a level-r class gives").
8. Threshold - "LEVEL r IS INFEASIBLE ONCE σ(y) ≥ r/2, which fits every measured cell above" (L120-122); "`r*(y) ≈ 2σ(y) ≈ 2 log log y`" (L129). Status: "OPEN: the `σ ≥ r/2` threshold for `r ≥ 2` (derivation above, sign condition named)" (L202-203).
10. Status: "measured, 4 points, suggestive open" (L145-146).
11. Cross-frame agreement - "the required degree grows like `2·S1(y)` ... Two unrelated certificate frames therefore produce the SAME arity law, `r* ∝ Σ_{q ≤ y} 1/q`" (L163-167). Status: comparison of two measured laws.

## Regularities whose mechanism is open

1. The threshold "σ(y) ≥ r/2 ... fits every measured cell above" (L120-122) while its derivation has a stated gap (L117).
2. "the certificate degrades as the room closes and (on this evidence) blows up as `R → 0`" (L156-157) - "measured, 4 points, suggestive open" (L145-146).
3. "the arity-2 bound is 1.11x, 1.63x, 2.06x the truth at machines 11, 13, 17" (L101-102) - "MEASURED: the quality decay" (L203).
4. "Two unrelated certificate frames therefore produce the SAME arity law" (L166-167) - the common source is named ("THE DIVERGENCE OF THE RECIPROCAL PRIME SUM", L169); the agreement itself is not derived.

## Construction arguments

1. "Along a run of `L` consecutive blocked slots `h` increases by at least `L`, and a gap of `g` slots is a run of `g-1` blocked slots, so F(M) ≤ 1 + osc(h)" (L28-31). Complete and tight; "The frame loses nothing." (L38).
2. "The optimal `h` above is "distance to the previous opening" - a function of ALL gears jointly, and precisely the window indicator whose Schmidt rank round 22 measured growing." (L40-42). Leads to the level-r restriction.
4. T2: "by CRT the residues are independent and uniform, and openings are the all-exposed slots, so the mean of `D` over OPEN slots is exactly `-Σ`" (L66-68); "the slots with `k ≡ t (mod q)` and every other gear exposed are blocked and nonempty (CRT); averaging (*) over them gives `f_q(t) - Σ + S_q/(q-2) ≥ 1`" (L71-73); "`Σ(1 - 2σ) ≥ 2σ`. If `σ ≥ 1/2` the left side is `≤ 0 < 2σ`. Contradiction." (L75-76). Complete.
5. Level r: "For `r = 1` the left side is exactly `A` and the contradiction closes (that is T2). For `r ≥ 2` closing it needs a lower bound on `Σ_U |U| a_U` in terms of `A`; `Σ_U |U| a_U ≥ r A` holds whenever the `a_U` are all `≤ 0`, and then `σ ≥ r/2` is contradictory." (L114-117).
6. "a fixed arity stays FEASIBLE for a very long time while its BOUND becomes worthless, which is why feasibility alone is the wrong statistic to watch" (L142-143). Rests on the measured ladder (4 points, L145-146).
---

## The owner's words

none attributed to the human. (Unattributed: "the round's spine question ("does the arity stabilise?")" L19-20. "P2 - the minimal feasible arity r*(y) GROWS: r*(11) = 1, r*(13) = 2, and r*(19) >= 3."" L132-135.)

## Open leads

2. "find the smallest class (not necessarily an arity class) that certifies `F` at a given machine" (L236-237).
3. "transport the certificate across a merge step - `h_new` from `h_old` plus a gear-`q'` part would be the merge law in certificate form, which is not attempted here." (L237-239).
4. m19 arity 2: "the OPTIMAL bound there was not computed" (L95-98).
5. Arity-3 cells at y = 17 and y = 19 are "-" (L89-90).
6. Predicted death machines y = 109, 2741, 483281 (L125-127) - not tested.
8. "kernel-checkable at a fixed machine (a finite integer inequality)" (L220-221) - no kernel check reported.
9. T1's hypothesis is asserted for "m = 35, 385" (L53, L194-195); the text applies T1 to "mod 35/385/5005" (L57, L217).
10. "Not yet checked (agent without web access)" (L243).
