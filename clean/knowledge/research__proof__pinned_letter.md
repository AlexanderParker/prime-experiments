# research/proof/pinned_letter.md

## Objects

- a1. Machines and rung (L27): "Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; a **rung** is `(M, q')` with `q'` the incoming gear."
- a2. `u_g`, teeth, `d_g` (L28): "`u_g = 6^{-1} mod g`, teeth `T_g = {u_g, -u_g} mod g`, `d_g = 2 u_g`".
- a3. Letters (L28-29): "`a_L = min(2u_{q'}, q' - 2u_{q'}) mod q'`, `b_L = q' - a_L`, `3 a_L = q' -+ 1` (file 05 T1)".
- a4. `F(M)` (L30): "the largest gap over a full period".
- a5. `F_2(M)` (L30): "the largest sum of two adjacent gaps".
- a6. `D[a][v]` (L31): "the adjacent-pair dictionary".
- a7. `r(v)` (L31-32): "`r(v) = max { a : (a,v) or (v,a) in Dict_2 }` the row maximum (the largest SINGLE neighbour of a `v`-gap)".
- a8. `G(v)` (L34): "`G(v) := v + r(v)` the longest 2-run one of whose gaps has size v".
- a9. `E(v)` (L35): "`E(v) := G(v) - F(M)` the EXCESS of that 2-run over the record"; the pinned letter reads `0 <= E(a_L) <= 3` (L37).
- a11. `Leg(v)` (L43): "`{ p prime >= 5 : p | 3v - 1 or p | 3v + 1 }`".
- a12. `Coup(v)` (L44): "`Pad(v) u Leg(v)`".
- a13. Three uncoupling predicates (L50-52): "`U_leg(M) : Leg(v) n M = {}` (the brief's literal predicate)", "`U_full(M) : Coup(v) n M = {}` (the chain law's actual predicate)", "`U_pad(M) : Pad(v) n M = {}` (the complement half)".
- a14. The 2-run (L66-67): "Let the 2-run be `x_0 < x_1 < x_2`, `a = x_1 - x_0`, `v = x_2 - x_1`, `S = a + v`"; `x_1` is "the middle opening" (L59).
- a15. Configuration (L185-186): "A *configuration* assigns each gear `g` a shift `s_g in Z_g`, its teeth being `{u_g + s_g, -u_g + s_g}`."
- a16. `Glue1(run)` and `loss` (L112-114): "the largest gap obtainable at the run's window by re-phasing exactly ONE gear, requiring the middle opening blocked; `loss = S - Glue1`".
- a17. Two-gear glue (L172): named in the setup table ("the one-gear glue `Glue1` and the two-gear glue, at every attaining 2-run"); no further definition.
- a18. Obstructed gear (L302-303): "**obstructed** at the run if `h | a`, or `h | v`, or (`a = +d_h` or `v = -d_h`) and (`a = -d_h` or `v = +d_h`) mod `h`".
- a19. Busy gear (L304): "**busy** in the run if some column strictly between `x_0` and `x_2` is struck by `h` alone."
- a20. Free / spare gear (L78, L267, L306): a gear "neither obstructed nor busy"; "`h` must be **spare** on the flanks" (L78).
- a21. Re-phasing depth (L356-359): "`depth` = the minimum number of gears whose phase must be moved, starting from an occurrence of the attaining pair, to produce a gap of length `>= S - 3` covering the middle opening (targets allowed to slide up to 3 columns beyond either end; cap 4 gears). This is an exact weighted set cover, solved by branch and bound."
- a22. The tooth-counterfactual family (L123-124, L274-275): "20 counterfactual tooth-shifted members (rng seed 20260906, the same members as r57/r58)"; "teeth at `+-v_g`, `v_g` uniform in `1..(g-1)/2` ... with the member's own letters `a_L = 2 v_{q'}`".
- a23. `N(v)` (L176, L459-460): "`N(v)` (largest neighbour SUM)"; "the `J = 2` fusion of the merge law, cited".
- a24. 2-run form and 3-run form of the record (L133-136, L447): "2-run form `max_l (l + r(l))`", "3-run form `max_l (l + N(l))`", "`l` ranges over `{a_L, b_L, q'}`" (L459).
- a25. Pinned top / gate band (L127-129, L401-404): "With `r(a_L) <= F + 3 - a_L` the gate closes at `F + 3 - a_L`"; band = "`[deep-chain cap, F + 3 - a_L]`"; deep-chain cap = "`floor((F + q')/J_max)` at the measured `J_max`, cited" (L415-416).
- a26. `a_hasM` (L401): appears as "the parent's identity `a_hasM = r(a_L)` (7 of 8 rungs)"; not defined in this document.
- a27. Twin rung (L130): "At 11->13, 17->19, 29->31 the closer `q' - 2` is a gear of `M`".
- a28. Attaining 2-run / attaining pair (L115, L172, L262): the 2-run attaining `r(v)` for a size `v`; "all occurrences of each attaining pair (4 to 24 per period)" (L172).

## Laws, each with its status

- b1. THE PINNED LETTER (L6-8, L545, L584): "`F(M) <= a_L + r(a_L) <= F(M) + 3`". Status: "measured; 8 of 8 rungs, one of them out of sample" (L6); "8 of 8 real rungs; 43 of 63 family members | measured; **not** teeth-free" (L584); "CANDIDATE, unchanged in status" (L545).
- b2. Chain law (L39-40), cited "file 05 (C)": "a gear `p` can strike two columns at distance `v` iff `v = 0, +d_p, -d_p (mod p)`, i.e. iff `p | v` or `p | 3v - 1` or `p | 3v + 1`".
- b3. Letter identity (L29), cited "file 05 T1": "`3 a_L = q' -+ 1`".
- b4. CRT realisation (L186-190, L588): "by CRT **every configuration occurs at some column of the period**; hence any blocked run exhibited by any configuration, with open ends, is a genuine gap of `M` and is at most `F(M)`". Status: "`Glue1 <= F(M)` (soundness of the CRT realisation) | every run computed, 0 failures | proved (CRT) + asserted in code" (L588).
- b5. THE SPARE-GEAR LEMMA (L299-317, L580): "If some gear is neither obstructed nor busy, then `F(M) >= S`, i.e. `E(v) <= 0` at that run." Status: "**proved here** + verified"; "0 counterexamples in 13,616 ordinary runs over 5 machines, and 133 of 133 runs of span `> F` have no free gear" (L580). No kernel name given.
- b6. Contrapositive (L324-326, L488): "`E(v) > 0` ... is *equivalent to no free gear at any occurrence*". Stated as following from b5.
- b7. Sole-striker property of attaining 2-runs (L262-267, L581): "every gear of `M` is a sole striker of some column strictly inside the run." Status: "90 of 90 sizes, 5 machines, up to 16 occurrences each | measured, exceptionless" (L581).
- b8. No free gear at any attaining 2-run (L582): "90 of 90 | measured, exceptionless".
- b9. Closing gear of a successful one-gear glue divides neither `a` nor `v` (L154, L349-350, L583): "90 of 90 | forced by the lemma + verified".
- b10. Instrument ladders (L179-181): "`F = 2, 5, 7, 11, 18, 25, 34, 43, 58` and `F_2 = 4, 7, 11, 16, 25, 31, 39, 55, 68` at `M_0..M_8`"; "`E(a_L) = +2, -, 0, +2, 0, +3, +1, +2, 0` at the nine rungs". Status: exact, full periods ("Everything exact: full periods, integer arithmetic", L166); A1 CONFIRMED (L183).
- b11. Parent-of-parent's glue lemma (L80-83, L381-383, L567-568), cited `neighbour_profile.md` 2.5 (i): "a two-colouring re-phasing leaves the middle column OPEN for every colouring, so it can only ever produce an adjacent PAIR (`F_2`), never a single run (`F`)". Status: "proves" (cited).
- b12. `N(v) <= F_2` (L140, L508), cited as 2g.i (`neighbour_profile.md` 2.5).
- b13. Attainment identity (L133-134), cited file 08: "`F(M + q') = max_J Q*_J`"; "cited, not re-derived".
- b14. Twin-rung instance (L585): "`E(a_L) <= 3` at every twin rung (`q' - 2` a gear of `M`) | 4 of 4 | measured".
- b15. 2-run form below the record (L586): "the 2-run form `max_l (l + r(l))` is strictly below `F(M + q')` | 8 of 8 rungs with realised letters | measured".
- b16. Depth census (L587): "every size with `E(v) <= 3` is glued by a re-phasing of depth `<= 4`, and every size with `E(v) > 3` by none | 64 of 67 and 23 of 23, 5 machines | measured (3 exceptions: `v = 3` at `{5..19}`, `v = 3, 28` at `{5..23}`)".
- b17. Gate band at 29->31 (L158, L416-419): "`[15, 36]`, 22 sizes | CONFIRMED exactly".
- b18. Parent's identity (L401): "`a_hasM = r(a_L)` (7 of 8 rungs)", cited from the parent.
- b19. Closer law (L12), cited from the parent: "`Leg(a_L) = {q', q' -+ 2}`".
- b20. Neighbour sums at `M = {5..31}` (L465, L505-506): "`N(12) = 56`, `N(25) = 45`, `N(37) = 48`", "computed here for the first time on the full 33,426,748,355-column period".
- b21. `c_5(a_L)` (L549-550): "`c_5(a_L)` is decided by `q' mod 5` and `q' mod 3` (parent, 9 of 9)". Cited from the parent; measured 9 of 9.
- b22. Parity of letters (L551): "the letters of the real machine are always even". No status given.

## Regularities whose mechanism is open

- c1. The constant 3 in the pinned letter: `0 <= E(a_L) <= 3` at 8 of 8 real rungs (L208-210). "What is *not* explained is why the price is never more than 3." (L389)
- c2. Every gear a sole striker inside the attaining 2-run of every size, 90 of 90 (L262-270). Described as "the L4 property of the record ... extended from the record gap to the extremal 2-run of every size"; mechanism: open.
- c3. Gear 5 at its real tooth (L289-290): "with gear 5 at its real tooth (`v_5 = 1`) the upper half holds at 35 of 39 members (90%), and with `v_5 = 2` at 16 of 24 (67%)". Called "The one visible arithmetic handle"; mechanism: open.
- c4. Pad direction (L255-256): "The direction is right at 7 of 7 machines -- a size no gear of `M` divides is safer -- but the factor runs 1.4, 2.0, 2.5, 4.4 and twice infinite". (The scorecard line L152 says "The direction is right at 5 of 5".) A partial reason is given at L257-258: "dividing `v` disqualifies one gear from closing the middle opening, and the machine has six or seven others."
- c5. Glue depth and pinned bound agree at 87 of 90 sizes (L371-375); the three exceptions "(`v = 3` at `{5..19}`, `v = 3` and `v = 28` at `{5..23}`)" are listed with reason: open.
- c6. Twin rungs (L435-436): "The law holds at 4 of 4 twin rungs, and the excess there (`+2, 0, 0, +2`) is if anything smaller than at the non-twin rungs (`+2, +3, +1, 0`)."
- c7. 3-run form reaches the record at 5 of 8 rungs (L463); under at 11->13, 19->23, 31->37; mechanism: open for which rungs.
- c8. `U_full` predicate: "2 exceptions in 15 uncoupled instances" (L228).
- c9. Free-gear span (L320-321): "the largest span carrying a free gear is exactly `F` at `{5..11}`, `{5..13}` and `{5..17}` (7, 11, 18) and below `F` at the other two."
- c10. One-gear glue totals (L347-348): "Over all 90 attaining runs it reaches `S - 3` at 28 and reaches `F` exactly at 30."
- c11. Family rates (L282): "43 of 63" obey both halves, "51 of 63 (81%)" the upper half, "55 of 63 (87%)" the lower half; the real machine 3 of 3.
- c12. `a_hasM = r(a_L)` at 7 of 8 rungs (L401), cited from the parent with mechanism: open here.

## Construction arguments

- g1. Theory T, the single-gear glue (L56-64): "Re-phase exactly one gear `h` onto `x_1`. By CRT the resulting configuration occurs somewhere in the period, so `F(M) >= v + a - (whatever the re-phasing costs at the ends)`."
- g2. Three conditions of the construction (L72-78): `h` strikes `x_1`; `h` misses `x_0` and `x_2` ("the `= 0` case (`h | a`, `h | v`) kills BOTH tooth choices at once, the `+-d_h` cases kill one"); "`h`'s own strikes inside the two flanks move with `s`; any interior column that `h` alone blocked re-opens, which shortens the run. So `h` must be **spare** on the flanks."
- g3. Pad disqualification (L61-63): "a gear that divides `v` or `a` (a PAD gear) strikes the two ends of that flank together and is therefore disqualified, so the sizes that break the law should be the ones whose pad is inside the machine."
- g4. The brief's mechanism (L13-16): an uncoupled gap "is struck at its two ends by disjoint gear sets, so the gap and a neighbour can be re-phased into one blocked run ... with no shared gear to obstruct".
- g5. CRT realisation (L186-190): "The moduli are coprime, so by CRT **every configuration occurs at some column of the period**; hence any blocked run ... is a genuine gap of `M` and is at most `F(M)`. That is the only device this branch uses to produce lower bounds on `F`". Not stopped; status proved (L588).
- g6. Spare-gear lemma proof (L308-317): "Every other gear keeps its phase, so it still misses `x_0` and `x_2` ... and still blocks every column it blocked. ... And `x_1` is now blocked by `h`. So `(x_0, x_2)` is a gap of the new configuration, and by CRT that configuration occurs in the period, hence `F(M) >= S`."
- g7. Parent-of-parent's two-colouring (L80-83): "a two-colouring re-phasing leaves the middle column OPEN for every colouring, so it can only ever produce an adjacent PAIR (`F_2`), never a single run (`F`)." Stated as proved (cited).
- g8. Busy-gear obstruction (L385-389): "**the gear that closes the middle is the gear that was holding a column of the flank**. ... the middle column of a 2-run is not left open by the colouring, it is *bought*, and the price is exactly the excess `E`."
- g9. Depth growth (L376-379): "A depth-`k` glue costs `k` sole-striker repairs, and the number of gears that must be repaired grows with the machine because (2.4) every gear is busy.
- g10. Tooth invariance (L391-395): "The whole construction -- CRT, teeth as translates, sole strikers, obstruction mod `h` -- is invariant under changing the teeth. It therefore proves, at most, statements true of every family member; and 12 of 63 members have `E(a_L) > 3`. So the constant 3 is **not** available from this construction, at any depth. Any proof of the pinned letter must use the real teeth, i.e. `u_g = 6^{-1} mod g`, `3 a_L = q' -+ 1`." Also L284-289: "A glue lemma is a statement about periodic 2-tooth sets and must therefore hold for every tooth assignment; the pinned letter does not."
- g12. Twin rungs (L436-443): "**What replaces the disjointness is that the coupled gear is not the gear the construction uses** ... what disqualifies a gear from closing the middle is `h | a`, `h | v` or the `+-d_h` pattern -- a condition on `h` against the two gaps, not on `Leg(a_L)`, which is a condition on gears *outside* `M`."
- g14. A5b forced (L349-350): "the closing gear divides neither `a` nor `v` at 0 of 90 runs ... and it is forced -- a pad gear is obstructed by the lemma's own condition".

## The owner's words

No words in this document are attributed to the owner / the human. The document quotes "the brief" (author not stated):

## Open leads

- f1. The next child branch (L548-552): "The next child branch is therefore not another covering construction but the arithmetic one: `c_5(a_L)` is decided by `q' mod 5` and `q' mod 3` (parent, 9 of 9), gear 5 at its real tooth lifts the family rate from 67% to 90%, and the letters of the real machine are always even -- the place to look is what `3 a_L = q' -+ 1` does to the covering capacity, not what two-tooth periodicity does to it." Not picked up in this document.
- f2. (L389) "What is *not* explained is why the price is never more than 3."
- f3. (L546-548) "What would have to break it: a machine and an incoming gear with an `a_L`-gap adjacent to a gap of size more than `F + 3 - a_L`. Why the system may not be able to do that: **still not shown, and now known not to be shown by any tooth-invariant argument.**"
- f4. Rung 37->41 (L470-471): "the same computation needs the period of `{5..37}` (1.24e12 columns) and is out of reach in this lane, so the brief's "91?" is not tested here."
- f5. Untested prediction at rung 41 (L471-475): "`a_L(41) = 14` ... so `r(14) <= F({5..37}) + 3 - 14 = 77` and the 2-run term is at most 91 -- a bound on a term, not on the record, and the table above says the record will exceed it".
- f6. (L515) "Outside the project: not checked (no web access)."
- f7. The three sizes not glued within depth 4 (L372): "`v = 3` at `{5..19}`, `v = 3` and `v = 28` at `{5..23}`"; nothing later.
- f8. The band left for the chain statement (L418-420): "above 36 only the pair statement remains (slack 19), and the band `[15, 36]` with 22 realised sizes is what the chain statement must cover. The band grows with the rung -- 3, 7, 5, 22 sizes -- so the pinned letter buys the top of the spectrum and nothing about the band."
- f9. Glue depth not computed at rungs 7, 31, 37 (L426, L432, L433: "-"); A8 confirmed "at the 2 testable twin rungs" only (L159).
- f10. "The one visible arithmetic handle" (L289-290), gear 5 at its real tooth; referred to again at L550 as part of f1, not worked.
- f11. The two-gear glue is listed in the setup (L172) and no two-gear result is reported separately.
