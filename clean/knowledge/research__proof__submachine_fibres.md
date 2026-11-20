# research/proof/submachine_fibres.md

## Objects

- a1. Column, gear, machine, window (L22-26): "Column `k` is the pair `(6k-1, 6k+1)`. Gear `g >= 5` strikes
  `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`. The machine `M = {5..q}`; the window is the columns
  `k_lo = floor((q+1)/6) + 1 .. k_hi = (q'^2-1)/6`, `L = W(q) = k_hi - k_lo + 1`".
- a2. The engine (L28-38): "BBMST Invent. math. 228 (2022) Theorem 3.1 in the form r51 reduced it to and r52
  proved partition-agnostic: process the gears in some order carrying a probability measure `P_i` on the
  interval; at stage `i` choose ANY partition of the interval into parts ... if `eta = sum_i min{M_i^(1),
  M_i^(2)/(4 d(1-d))} < 1` ... then the gears do not cover the interval."
- a3. Sub-machine (L40-42): "Fix a cut `a` and let `S = {5..a}` be the SUB-MACHINE, `Q_s = prod_{g in S} g`
  its period (a gear-primorial: `1, 5, 35, 385, 5005, 85085, 1616615, ...`), with `Q_s <= L`."
- a4. The sub-machine fibre partition (L42-46): "for a gear `g_i in S` (a small gear): the parts are the
  classes mod `Q_{<i} = g_1...g_{i-1}` (the refining partition ...); for a gear `g_i > a` (a big gear): the
  parts are FROZEN at the classes mod `Q_s`."
- a5. Fibre (L48-49): "A part of the frozen partition is a fibre: an arithmetic progression of step `Q_s`
  inside the window, with `m = L / Q_s` columns (`+- 1`)."
- a6. The budget (L186-187): "`M_g^(1) = E_P[alpha_g]`, `M_g^(2) = E_P[alpha_g^2]`, `term_g = min{M^(1),
  M^(2)}`, `eta_SF = sum_g term_g < 1 ==> the gears do not cover I`".
- a7. (L183-184) "`U_{<g}` for the columns of `I` no gear below `g` strikes, `s_f` for `|U_{<g} ∩ f|` in a
  fibre `f`, and `S_g` for `g`'s strike set."
- a8. `rho_g(f)` (L218): "`alpha_g(f) = (2/g) rho_g(f)`, `rho_g(f) = 1` iff `U_{<g} ∩ f` is equidistributed
  mod `g`."
- a9. Cross-fibre term (L116-119, L227): "`V_g = Var_f(alpha_g)` under the equal fibre weights, i.e. the L2
  discrepancy of gear `g`'s strikes across the residue classes of `Q_s`: with `D_f(g) = (fresh strikes in
  f) - 2 s_f/g`".
- a10. SF-CAP (L105, L335-338): "`alpha_g(f) <= min(1, 2 ceil(m/g) / (m - sum_{a < h < g} 2 ceil(m/h)))`"; "accepted only while that bound itself stays `<= 1/2`".
- a11. The two cuts (L240-247): "the brief's default (`Q_s` = the largest gear-primorial below `W`)"; "the
  exactness cut (`Q_s` the largest gear-primorial with `Q_s q <= W`, so EVERY gear has whole classes in
  every fibre)".
- a12. N1 (L82-83): "The constraint N1 of the unstick file says a covering argument must keep exact first
  moments."
- a13. The three budgets of R3 (L306-308): "`eta_real` is the machine's own budget; `eta_maxphase` replaces
  EACH gear's tooth pair by the worst of its `(g-1)/2` pairs on the same survivors (a single-phase
  adversary, one gear at a time); `eta_apriori` is the only bound available with no equidistribution input,
  `((2/g)/Pi_{<g})^2`."
- a14. `C*` (L383-384): "`eta <= sum_g (2/g + C/s_min(g))^2`; `C*` is the largest `C` keeping that below 1."
- a15. `L*_SF(q)` (L349-350): "the shortest interval SF-CAP can rule out, minimised over the cut".
- a16. MILP witnesses and the ladder (L128-129, L429-430): "an interval of `A(K) - 1` columns actually
  covered by `K` gears"; `A(K)`, `W_{K+1}` (table L448).
- a17. Room (L628): "`room = 1 - sum_{5<=g<=q} 4/g^2 = 0.6360` at `q = 997`".
- a18. The cross-fibre input (L606-608): "`mean_f (D_f(g)/s_f)^2 <= (C/s_min)^2` with `D_f(g) = |U_{<g} ∩
  S_g ∩ f| - 2 |U_{<g} ∩ f| / g`, uniformly over the gears, with `C <= C*(q)`".

## Laws, each with its status

- b1. E1 (L192-201, L639): "The measure is uniform on each part's survivors, and every live part keeps its
  `P_0` mass. Proved by induction with `delta = 1/2`, provided every earlier `alpha <= 1/2`." Status: proved
  by induction.
- b2. E2 (L203-210, L640): "`alpha_{g_i} = 2/g_i + theta`, `|theta| <= 2/m_i`, exactly, no hypothesis,
  whenever `Q_{<i} g_i <= L`." Status: PROVED.
- b3. E3 (L212-222): "the FIRST big gear also has `alpha = 2/g + O(2/m)` exactly, with `m = L/Q_s`. PROVED."; "`rho_g(f) = 1` is a THEOREM exactly when ... `Q_{<g} g <= L`". Status: proved for the first big gear;
  hypothesis from the second.
- b4. E4 (L224-232): "`M_g^(2) = (mean_f alpha_g(f))^2 + Var_f(alpha_g)`"; "Over a full period of `Q_s`
  times the gears below `g` times `g`, every `D_f = 0` by CRT (verified exactly, R5), so `eta_SF = sum
  4/g^2 < 0.36455` there." Status: stated with CRT; verified at three gears (b16).
- b5. R1 exactness cut (L257-262): "from q = 23 Q_s = 5; from q = 199 Q_s = 35; from q = 2297 Q_s = 385;
  from q = 29989 Q_s = 5005". Status: computed (predicted 210, 2310, 30030, L149).
- b6. R1 default cut (L264-269): fibre length "1.58, 4.37, 1.48, 8.41, 1.99, 7.85, 2.58" at
  `q = 59 .. 4999`; "The default cut violates N1 at every machine." Status: computed.
- b7. R2 (L296, L641): "The budget is monotone increasing in `Q_s` at every machine, with no exception in 27
  cells." Status: exact, 0 exceptions, `q = 59, 97, 199, 499, 997, 1999`.
- b8. R2 cross-validation (L297-299, L642): `Q_s = 1` "against r52's `0.35816, 0.35855, 0.36523, 0.36586,
  0.36545`, and the refining column against r51's `1.074, 1.224, 1.469, 1.707, 1.905`". Status: exact,
  cross-validated (10).
- b9. R3 (L310-321, L644): "`sum V_g = 0.0041 -> 0.0002` against room `0.636`"; "`sum_g Var_f(alpha_g) <=
  0.0078` at the exactness cut", worst `0.00778` at `q = 199`. Status: measured, 6 machines.
- b10. R3 (L322-324, L645): "`eta_maxphase` falls `0.411, 0.392, 0.392, 0.374, 0.369, 0.367` towards `sum
  4/g^2 = 0.364`." Status: exact, "6 machines, 502 gear sweeps", every gear re-phased one at a time.
- b11. R3 (L327-328): "`eta_apriori / eta_maxphase = 4.65, 5.62, 6.84, 8.10, 8.65, 8.98` ... and it is
  GROWING." Status: computed.
- b12. R3 (L330-331): "The real teeth's rank among all `(g-1)/2` pairs averages `0.48 .. 0.60`". Status:
  measured.
- b13. R4 (L340-347, L646): SF-CAP at `L = W(q)`: eta `1.00 .. 1.72` at 14 primes `q = 17 .. 1999`, "The
  closest any window comes is `q = 37` at `1.0033`"; "the sub-machine fibre engine proves nothing
  unconditional about any window." Status: exact.
- b14. R4 thresholds (L353-370, L647): `L*_SF(q) = 1.30e2 .. 1e39` at `q = 17 .. 1999`; `t = 0` "none"; `t = all` `8.51e4 .. 1e841`; "better by 3 to 801 orders of magnitude"; "The cut sits at
  `ln a / ln q = 0.517 .. 0.660`, mean `0.583`"; "`L*_SF(q) = exp((1+o(1)) theta(q^{0.60}))`". Status:
  exact computation (the asymptotic form is stated).
- b15. Cut condition (L110-111, L366-367, L523-524): "the cut must make `sum_{a<g<=q} 2/g < 1`, and
  `2(lnln q - lnln a) < 1` gives exactly" `ln a / ln q > e^{-1/2} = 0.6065`. Status: derived.
- b16. R5 full-period control (L374-381, L643): "max|D_f| = 0.000e+00" on the periods of `{5..11}`,
  `{5..13}`, `{5..17}` with `Q_s = 35`. Status: exact, 3 gears.
- b17. R5 pricing (L386-403): `C* = 6.11, 11.35, 4.79, 15.28, 38.11, 94.80` at `q = 59 .. 1999`; "`C*` grows
  like `q^{1.30}` between `q = 199` and `q = 1999`; the measured discrepancy grows like `q^{0.66}` ... the
  machine's headroom widens with `q`, from 1.38 to 5.98." Status: measured.
- b18. R5 against 7b (L405-412): 7b's "`|D_fresh| <= 6.4` ... and `max |D_raw| = 26.3` over all 663 levels"; "`eta` at `C = 30` is `0.78` at `q = 997` and `0.45` at `q = 1999`". Status: cited (7b) and computed.
- b19. R5 where the variance sits (L419-425): "`V_g` is `0.000000` through `g = 19`, rises to `~5e-6` in the
  middle band, falls back at the top; ... the real pair's rank is at the top (1.000) for the middle band
  `g = 137 .. 419` and at the bottom (0.002) for the top gears". Status: measured, `q = 997`, `Q_s = 35`.
- b20. R6 (L432-444, L648): exact `eta_SF >= 1` on "Nine witnesses, every cut, no failure; the minimum is
  1.21" (`K = 4..12`). Status: exact.
- b21. R7 (L448-465, L649): "`L*_SF >= A(K) - 1` everywhere" (`K = 1..12`), "the unconditional envelope
  proves the open lemma only at `K = 1`". Status: exact.
- b23. SF-CAP as a statement (L591-596): "If every `alpha_i <= 1/2` and `sum_i alpha_i^2 < 1`, the gears do
  not cover `I`." Status: "What the sub-machine fibre engine proves unconditionally"; "a theorem, not a
  measurement" is said of item 2 (L556-557), "the first fully unconditional localised distortion bound on
  the tree" of SF-CAP (L558).
- b24. The provable head (L619-622): "`Q_{<g} g <= W` holds for `g <= 11, 11, 13, 13, 17, 17` at
  `q = 59 .. 1999`, and for those gears `rho_g(f) = 1` is a theorem by CRT ... worth `0.275 .. 0.312`". Status: proved (CRT) for the head.
- b25. The residual (L628-630): "the real machine spends `0.0007` of it, a worst-phase adversary `0.005`,
  and the only input-free bound `2.82` - a factor `4.4` over." Status: computed, `q = 997`.

## Regularities whose mechanism is open

- c1. (L320-321, L537) The real machine's cross-fibre term `sum V_g = 0.0041 -> 0.0002`, "a two-thousandth
  of the room", at all six machines; the document names this as the open input (L603-608).
- c2. (L401-403) "the measured discrepancy grows like `q^{0.66}`, the square-root rate" - mechanism: open
  given.
- c3. (L422-425) "the real pair's rank is at the top (1.000) for the middle band `g = 137 .. 419` and at the
  bottom (0.002) for the top gears - 7b's band law in the fibre coordinate." Named, mechanism: open
  here.
- c4. (L330-331) Mean rank of the real teeth "`0.48 .. 0.60` - undistinguished, as 7b found on the section".
- c5. (L310-316, L420-421) `max|D_f|` located at `g = 13, 17, 43, 59, 59, 47` for `q = 59 .. 1999`; "peaks
  at `11.2` at `g = 59`" at `q = 997`. mechanism: open for the location.
- c6. (L322-326, L564-567) `eta_maxphase` falls toward `sum 4/g^2` as `q` grows. One sentence of reason is
  given ("the gear has ONE phase and the `Q_s` fibres see `Q_s` different induced phases, so no phase can
  be bad in all of them"); it is open.
- c7. (L342-346) SF-CAP eta at the window, `1.08, 1.19, 1.70, 1.34, 1.63, 1.00, 1.05, 1.72, 1.20, 1.08,
  1.21, 1.33, 1.20, 1.17` at `q = 17 .. 1999`: not monotone, closest at `q = 37` (1.0033); no account of
  the pattern.
- c8. (L473-482) The engine's `M^(1)` exceeds the uniform value by `1.80` to `3.63` at the worst gear on
  every one of nine covered witnesses.

## Construction arguments

- g1. The head (L56-60, L203-210): "every part is a full class mod `Q_{<i}`, hence entirely surviving or
  entirely dead, and by CRT `alpha_i = 2/g_i` on every live part, exactly, provided ... `Q_{<i} g_i <= L`."
- g2. The freeze (L61-66, L212-222): "a live fibre is a class mod `Q_s` that no small gear strikes, so all
  `m` of its columns survive the sub-machine. The first big gear therefore strikes exactly `2/g` of a live
  fibre".
- g3. Equal weights (L198-201): "the live fibres carry EQUAL weight `1/N_live`, not weight proportional to
  their survivor counts ... an over-struck fibre is renormalised, not averaged away."
- g4. The object (L229-232): "Over a full period ... every `D_f = 0` by CRT ... On the window the entire
  content of the branch is `sum_g Var_f(alpha_g)`, and it is an interval discrepancy".
- g5. SF-CAP (L101-105): "In a live fibre the survivor count starts at `m` ... and each big gear removes at
  most `2 ceil(m/g)` columns, so [SF-CAP] is UNCONDITIONAL."
- g6. What the freeze buys (L493-504): "Freezing the partition at `Q_s` keeps the fibres long for ever, and
  the head still kills WHOLE fibres ... But the second big gear meets a measure that is uniform on the
  fibre's SURVIVORS, not on the fibre, and the CRT has nothing to say about that."
- g7. The three regimes (L506-514): "Evaluability and budget are the same axis, pulling opposite ways."
- g8. Where the sub-machine wins (L516-525): "In a block, gears 5 and 7 have already removed
  `2/5 + 2/7 = 0.686` of the columns before the first big gear acts, and a theorem cannot say which ... In a
  live fibre the head has removed NOTHING - the fibres it kills are other fibres - so the denominator starts
  at `1` ... The sub-machine converts the head's kills from a loss of density into a loss of fibres".
- g9. Why super-polynomial (L527-533): "The condition `sum_{a<g<=q} 2/g < 1` forces the sub-machine to
  contain every gear up to `q^{0.6065}`, so `Q_s = exp(theta(q^{0.6065}))`, and the interval must hold
  enough fibres for the ceilings to be free: `L >= Q_s q` times a constant. The capacity sum `2 log log q`
  diverges, so no fixed sub-machine ever suffices". Stopped there.
- g10. One phase (L325-326, L566): "the gear has ONE phase and the `Q_s` fibres see `Q_s` different induced
  phases, so no phase can be bad in all of them." Stopped there (measured in R3, open).
- g12. Against 7b (L413-417): "A signed aggregate bound implies nothing about an L2 spread - cancellation
  across fibres is exactly what the square removes." Stopped there.
- g13. Periodic or not (L619-626): "From the sixth gear the period `Q_{<g}` exceeds the window and `U_{<g}`
  is no longer periodic on the scale of the interval, so 7b's interval-discrepancy argument ... does not
  extend there."
- g14. The ladder (L463-465): "`W_{K+1} ~ 300` columns leave `m = L/Q_s` in the tens, and the ceiling `2/m`
  swamps `2/g` for every gear above 13." Stopped there.
- g15. Exactness (L236-243): "Per fibre the first moment is exact up to the ceiling `2/m` iff the fibre holds
  whole classes mod `g`, which needs `Q_s g <= L`"; at the default cut "the first moment is exact for no big
  gear at all, and the engine there is a relabelled collapse." Stopped there.
- g16. P4 reversed (L156-159): "the fibres get longer faster than the gears multiply, so the needed bound
  GROWS like `q^{1.3}` while the measured discrepancy grows like `q^{0.66}`". Stopped there.
---

## The owner's words

none attributed to the owner. The one quoted idea (L5-7) is attributed to documents, not to a person:
"opened by the unstick file's reading-as-a-whole item 3 and by R2.c Idea 1 of
`research/proof/dead_branches_reopened_2.md`: *'Collapse happens when the product of gears used exceeds
the interval. Use fibres modulo the product of the small gears only (which fits the window) and treat the
remaining gears as a perturbation inside each fibre.'*"

## Open leads

- f1. (L603-608) "What it needs" - the cross-fibre input, `mean_f (D_f(g)/s_f)^2 <= (C/s_min)^2` uniformly
  over the gears. Open; nothing later in the document attempts it.
- f2. (L625-626) "level-of-distribution for everything above it (open)."
- f3. (L628-631) "Nothing between the two is decided by any counting argument on the tree."
- f4. (L410-412, L572-575) "The branch does not need a saving in the discrepancy - a fixed constant would
  do, for all large `q`"; "the difficulty is entirely at small `q` and entirely in the NORM: signed
  aggregate (7b, proved) against mean square per residue class (needed)."
- f5. (L324-326) "The reason is structural (section 4): the gear has ONE phase and the `Q_s` fibres see `Q_s`
  different induced phases, so no phase can be bad in all of them." Section 4 (L491-540) gives measured
  values for the single-phase adversary (L537-538) and no further argument for this sentence.
- f6. (L306-308) The adversary of R3 is "a single-phase adversary, one gear at a time"; no joint re-phasing
  of several gears is reported.
- f7. (L643) The full-period control is run at three gears (`g = 11, 13, 17`, `Q_s = 35`).
- f8. (L422-425) "7b's band law in the fibre coordinate" - recorded, not taken further.
- f9. (L128-130, L153, L432-441) P5 says "passed at all 12"; the exact-`eta_SF` gate table has nine
  witnesses, `K = 4..12`.
- f10. Values as written that differ: cut exponent mean "0.583" (L366) and "0.59" (L151); the input-free
  bound "`2.82` - a factor `4.4` over" (L630), "5 to 9 times over" (L538), `eta_apriori = 3.1886` at
  `q = 997` (L315).
- f11. (L246-247) The exactness cut "reaches four gears only at `q ~ 3e4`"; the engine tables stop at
  `q = 1999`.
