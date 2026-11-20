# docs/novel/corridor-eigenvalue-closed-form.md

## Objects

1. CORRIDOR PHASE and its chain: "the machine's extreme gaps are carried by a chain whose state is the CORRIDOR PHASE (the slot index mod 35, or mod 385)" (L11-13).
2. `m`: "a product of small gears (m = 35 = 5*7 or m = 385 = 5*7*11)"; `A_q = Z_q minus gear q's two teeth` (L21-22).
3. `E` = "the exposed phase set mod m (E = prod_{q | m} A_q under CRT)"; `e = |E| = prod_{q | m} (q - 2)` (15 for m = 35, 135 for 385); `rho = prod_{q | M, q not | m} (1 - 2/q)` (L24-26).
4. Per-slot opening hazard `h(r) = rho * [r in E]`: "constant on E, zero off it" (L30-31).
5. Phase-of-the-next-opening chain `M = (I - B)^{-1} O` with `B = S D_{1-h}`, `O = S D_h`, `(S D)[r,s] = [s = r+1] d_s` (L33-35).
6. Moebius map `mu(w) = rho w / (1 - (1-rho) w)`, `w_j = e(j/e)`, `lambda_j = mu(w_j)` (L46-47).
7. The spectral circle `|z - c| = R`, `c = (1 - rho)/(2 - rho)`, `R = 1/(2 - rho)`, `c + R = 1` (L55).
8. Resonance period: `360 / arg lambda_2` lags (L62).
9. EXPOSED-STEP LAW `q(n)`: "the distribution of the number of exposed phases mod m that one gap crosses (equivalently, how many steps the walk on E advances)" (L77-79).
10. `d(r)`: "the slot distance from an exposed phase r to the next exposed phase" (L105-106).
11. The residual / deficit: measured `|lambda_2|` minus the closed form (L71-73); "The residual IS the anti-correlation, measured as a single number per machine" (L186-187).

## Laws, each with its status

1. EXACT INPUT "(CRT, no measurement)": "every opening has phase in E, and the openings are exactly equidistributed over E - each r in E carries prod_{q not | m} (q-2) of them. So the per-slot opening hazard is EXACTLY h(r) = rho * [r in E]" (L28-31).
2. THEOREM: `lambda^m = lambda^{m-e} [ (1-rho) lambda + rho ]^e`; `lambda = 0` with multiplicity `m - e`, otherwise `lambda_j = mu(w_j)` (L37-47). Status: "PROVED (exact spectrum of the model, one-line determinant)" (L3); "PROVED for the model" (L166).
3. Corollaries "all exact": `lambda_1 = 1`; "THE WHOLE SPECTRUM LIES ON ONE CIRCLE"; `|lambda_2| = rho / |1 - (1-rho) e(1/e)|`, `arg lambda_2 = 360/e + |arg(1 - (1-rho) e(1/e))|` degrees (L49-62). For the model.
4. "THE RESONANCE IS NOT MOD 35 - IT IS MOD 15. The root of unity is an e-th root, e = |A_5||A_7| = 3*5 = 15, not a 35th root" (L64-65). For the model.
5. Model versus machine, table L149-158 (machines 11, 13, 17, 19, 23 at mod 35; 13-23 at mod 385): `d|l2|` +0.0076, +0.0146, +0.0192, +0.0225, +0.0245 (mod 35), +0.0001 to +0.0003 (mod 385). Status: "SCRIPT-VERIFIED as an approximation to the machine, with the residual measured and reported rather than hidden" (L166-167).
6. Circle statement: "the residual | |z - c| - R | over ALL e eigenvalues is at most 0.15 R at mod 35 and 0.10 R at mod 385" (L162-164). Measured.
7. Round-23 identity `lambda_2 = q-hat(1/e) = sum_n q(n) e(n/e)` "TO 1e-5": "|lambda_2| residual 0.000000, 0.000011, 0.000032, 0.000065 and argument residual 0.000, 0.005, 0.009, 0.012 degrees at machines 11/13/17/19 (mod 35), and 0 to 6 decimals at mod 385" (L81-85). Status: "SCRIPT-VERIFIED to 1e-5 (it is exact for a phase-independent step law, which the machine's is not quite)" (L120-122).
8. "A phase-blind chain in the EXPOSED-STEP coordinate is an exact circulant on Z_e, so its eigenvalues are exactly q-hat(j/e)" (L86-87).
9. "Under the independence hypothesis the step law is GEOMETRIC(rho), and sum_n rho(1-rho)^{n-1} w^n = rho w/(1-(1-rho)w) = mu(w). So the round-22 closed form is exactly q-hat with q geometric" (L90-92).
10. Step-law mean: "Its mean is EXACTLY 1/rho at every machine (a CRT identity ...)" (L103-104); "the mean identity is exact" (L124).
11. `q(1) = avg over r in E of prod_{q not | m} c_q(d(r))/(q-2)`, "verified against the exact law to 2.2e-16 at machines 11/13/17/19 (0.777777777778 = 7/9, 0.636363636364, 0.551515151515, 0.486631016043)" (L108-111). Status: "PROVED (CRT) and verified to machine precision" (L122-123).
12. Measured `q(n)/geometric(n)`: "n=1 SUPPRESSED (0.951, 0.919, 0.903, 0.890 at m11/13/17/19 ...) and n=2 ENHANCED (1.494, 1.378, 1.299, 1.247), then a decaying tail" (L112-115). Measured.
13. Two refined models "PRE-REGISTERED in round 23 (a 2-point conditional hazard, and the both-endpoint 3-point interior of the round-20 renewal law) both moved |lambda_2| in the WRONG DIRECTION and made the deficit 50-120% worse" (L96-99). Measured.
14. Resonance period "shortens monotonically with the machine (12.3 -> 7.8 lags measured, 6.8 predicted at y = 41)" (L183-184).

## Regularities whose mechanism is open

1. The residual of the round-22 formula is positive at every machine and grows with a decelerating increment: "+0.0076, +0.0146, +0.0192, +0.0225, +0.0245; increments 70, 46, 33, 20 e-4" (L176-180). Round 23 names its source ("ENTIRELY THE NON-GEOMETRICITY OF THE STEP LAW", L94) but gives no formula for the size or the deceleration.
2. Step-law shape: n=1 suppressed (0.951, 0.919, 0.903, 0.890) and n=2 enhanced (1.494, 1.378, 1.299, 1.247) at m11/13/17/19 (L112-115). Only `q(1)` and the mean are closed-form; the n=2 enhancement and the tail are measured, with the parenthetical "two-point repulsion at the corridor's own step" (L113-114) and no derivation.
3. The 1e-5 residual of `lambda_2 = q-hat(1/e)` grows 0.000000, 0.000011, 0.000032, 0.000065 over machines 11/13/17/19 (L83-84); named "the entire phase-dependence of the step law" (L87-88), not derived.
4. Circle residual "at most 0.15 R at mod 35 and 0.10 R at mod 385" (L162-164): reported, mechanism: open.

## Construction arguments

1. "every opening has phase in E, and the openings are exactly equidistributed over E ... So the per-slot opening hazard is EXACTLY h(r) = rho * [r in E]" (L28-31). Exact (CRT). The exact argument
2. "the walk never visits a blocked phase, so the resonance counts EXPOSED phases only. That is why the measured period sits near 8 rather than near 35/2." (L65-67). Completed.
3. "A phase-blind chain in the EXPOSED-STEP coordinate is an exact circulant on Z_e, so its eigenvalues are exactly q-hat(j/e); the 1e-5 residual is the entire phase-dependence of the step law." (L86-88).
5. "Its mean is EXACTLY 1/rho at every machine (a CRT identity - the geometric model has the right mean, so the deficit is pure shape)." (L103-105).

## The owner's words

none (the entry was made "on Constructor's R42 request", L6; no words of the human are quoted).

## Open leads

1. "Not yet checked (agent without web access). Terms for the manager: ..." (L205-213).
3. Closed-form predictions at y = 29, 31, 37, 41 (L173-175), "at machines nobody can scan"; untested in the document.
4. "whether it converges (saturating near +0.027) or keeps growing decides whether the corridor chain is asymptotically renewal" (L198-200).
5. "This is a much cheaper handle on the (D) suppression than a joint census: one eigenvalue against one formula." (L187-188). Not taken further here.
6. "THE STEP LAW, PARTLY IN CLOSED FORM" (L103): mean and `q(1)` only; `q(n)` for n >= 2 has no closed form in the document (L112-116).
