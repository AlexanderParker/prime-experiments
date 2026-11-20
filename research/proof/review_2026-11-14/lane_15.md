# Lane 15 reader report (document review 2026-11-14)

<!-- HEADER-STATUS -->
Status: COMPLETE.

Files and line ranges read (the whole of the lane list `research/proof/review_2026-11-14/lists/lane_15.txt`):

| # | File | Lines read | Report section |
|---|---|---|---|
| 1 | research/proof/pinned_letter.md | 1-588 (whole file) | 1 |
| 2 | research/proof/position_frontier.md | 1-511 (whole file) | 2 |
| 3 | research/proof/proof_skeleton.md | 1-354 (whole file) | 3 |
| 4 | research/proof/proof_skeleton_2026-09-11.md | 1-413 (whole file) | 4 |
| 5 | research/proof/proof_skeleton_history.md | 1-268 (whole file) | 5 |
| 6 | research/proof/range_generality_ledger.md | 1-981 only (the file has 1440 lines; 982-1440 belong to another lane and were not read) | 6, in stretches 6A (1-558), 6B (559-849), 6C (850-981) |

Every line in the lane list was read: yes. Nothing in the list was left unread.

How the file was produced. Sections 1 to 5 were written by an earlier reader of this lane who was cut off by
an outage; their section headings state whole-file coverage and they are kept as written. Section 6 was
written by a second reader, who read lines 1-981 of the ledger in full, in order. Nothing outside the lane
list was read (in particular not lines 982-1440 of the ledger, where its sections 2C, 3, 4 and 5 lie; the
report gives references to those sections as references only).

Item counts (items are the numbered bullets under each letter):

| Doc | a | b | c | d owner | d other | e | f | g |
|---|---|---|---|---|---|---|---|---|
| 1 pinned_letter | 28 | 22 | 12 | 0 | 4 `[brief]` | 18 | 11 | 15 |
| 2 position_frontier | 26 | 24 | 10 | 0 | 3 `[brief]` | 13 | 9 | 15 |
| 3 proof_skeleton | 33 | 37 | 12 | 0 | 0 | 13 | 12 | 20 |
| 4 proof_skeleton_2026-09-11 | 40 | 41 | 14 | 4 | 0 | 21 | 15 | 29 |
| 5 proof_skeleton_history | 26 | 25 | 11 | 0 | 0 | 13 | 12 | 13 |
| 6 range_generality_ledger 1-981 | 105 | 148 | 18 | 1 | 1 `[working rules]` | 35 | 36 | 47 |
| Total | 258 | 297 | 77 | 5 | 8 | 113 | 95 | 139 |
<!-- /HEADER-STATUS -->

Conventions used in this report.
- `Lnnn` is the 1-indexed line number in the source document named in the section heading.
- Items are numbered per letter inside each document (a1, a2, ... b1, ...), so they can be counted.
- Under d, an item is counted only when the document itself attributes the words to the owner / the
  human / the user. Words the document attributes to "the brief" (author not stated in the document)
  are listed under d as "brief" items, marked `[brief]`, and are counted separately.
- Under f, "nothing later picks up" is judged inside the same document only, unless a later document
  of this lane is named. For document 6 it is judged inside lines 1-981 only.
- In document 6 one item under d quotes "the working rules" (author not stated in the document); it is
  marked `[working rules, author not stated]` and counted separately, like the `[brief]` items.
- In document 6 the items are numbered continuously across its three stretches.

---

## 1. research/proof/pinned_letter.md (lines 1-588, whole file)

Title (L1): "Node 4.i.a.i.a.1 - THE PINNED LETTER: why `a_L + r(a_L)` sits at the record". Parent: node
4.i.a.i.a, the short-letter row (L3). Scripts `research/anchor235/r62/` (L18).

### a. OBJECTS

- a1. Machines and rung (L27): "Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; a **rung** is `(M, q')` with `q'` the incoming gear."
- a2. `u_g`, teeth, `d_g` (L28): "`u_g = 6^{-1} mod g`, teeth `T_g = {u_g, -u_g} mod g`, `d_g = 2 u_g`".
- a3. Letters (L28-29): "`a_L = min(2u_{q'}, q' - 2u_{q'}) mod q'`, `b_L = q' - a_L`, `3 a_L = q' -+ 1` (file 05 T1)".
- a4. `F(M)` (L30): "the largest gap over a full period".
- a5. `F_2(M)` (L30): "the largest sum of two adjacent gaps".
- a6. `D[a][v]` (L31): "the adjacent-pair dictionary".
- a7. `r(v)` (L31-32): "`r(v) = max { a : (a,v) or (v,a) in Dict_2 }` the row maximum (the largest SINGLE neighbour of a `v`-gap)".
- a8. `G(v)` (L34): "`G(v) := v + r(v)` the longest 2-run one of whose gaps has size v".
- a9. `E(v)` (L35): "`E(v) := G(v) - F(M)` the EXCESS of that 2-run over the record"; the pinned letter reads `0 <= E(a_L) <= 3` (L37).
- a10. `Pad(v)` (L42): "`{ p prime >= 5 : p | v }`".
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

### b. EXACT LAWS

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

### c. UNEXPLAINED REGULARITIES

- c1. The constant 3 in the pinned letter: `0 <= E(a_L) <= 3` at 8 of 8 real rungs (L208-210). "What is *not* explained is why the price is never more than 3." (L389)
- c2. Every gear a sole striker inside the attaining 2-run of every size, 90 of 90 (L262-270). Described as "the L4 property of the record ... extended from the record gap to the extremal 2-run of every size"; no mechanism given.
- c3. Gear 5 at its real tooth (L289-290): "with gear 5 at its real tooth (`v_5 = 1`) the upper half holds at 35 of 39 members (90%), and with `v_5 = 2` at 16 of 24 (67%)". Called "The one visible arithmetic handle"; no mechanism.
- c4. Pad direction (L255-256): "The direction is right at 7 of 7 machines -- a size no gear of `M` divides is safer -- but the factor runs 1.4, 2.0, 2.5, 4.4 and twice infinite". (The scorecard line L152 says "The direction is right at 5 of 5".) A partial reason is given at L257-258: "dividing `v` disqualifies one gear from closing the middle opening, and the machine has six or seven others."
- c5. Glue depth and pinned bound agree at 87 of 90 sizes (L371-375); the three exceptions "(`v = 3` at `{5..19}`, `v = 3` and `v = 28` at `{5..23}`)" are listed with no reason.
- c6. Twin rungs (L435-436): "The law holds at 4 of 4 twin rungs, and the excess there (`+2, 0, 0, +2`) is if anything smaller than at the non-twin rungs (`+2, +3, +1, 0`)."
- c7. 3-run form reaches the record at 5 of 8 rungs (L463); under at 11->13, 19->23, 31->37; no mechanism for which rungs.
- c8. `U_full` predicate: "2 exceptions in 15 uncoupled instances" (L228).
- c9. Free-gear span (L320-321): "the largest span carrying a free gear is exactly `F` at `{5..11}`, `{5..13}` and `{5..17}` (7, 11, 18) and below `F` at the other two."
- c10. One-gear glue totals (L347-348): "Over all 90 attaining runs it reaches `S - 3` at 28 and reaches `F` exactly at 30."
- c11. Family rates (L282): "43 of 63" obey both halves, "51 of 63 (81%)" the upper half, "55 of 63 (87%)" the lower half; the real machine 3 of 3.
- c12. `a_hasM = r(a_L)` at 7 of 8 rungs (L401), cited from the parent with no mechanism here.

### d. OWNER'S WORDS

No words in this document are attributed to the owner / the human. The document quotes "the brief" (author not stated):

- d-brief1 `[brief]` (L13-16): "The brief's candidate mechanism: an **uncoupled** gap is struck at its two ends by disjoint gear sets, so the gap and a neighbour can be re-phased into one blocked run (the glue idea) with no shared gear to obstruct, and the pair's span is then capped by `F` rather than by `F_2`." Followed through: yes, as items 1-2. Outcome: "Pre-registered "yes"; the answer is **NO**, and it fails at the smallest non-trivial machine." (L214); refuting instance `v = 20` at `{5..29}` (L222-227).
- d-brief2 `[brief]` (L46-47): the brief's phrase "("no gear of the machine can strike both ends of a `v`-gap, i.e. `Leg(v)` has no member `<= y`")". Followed through as predicate `U_leg`; outcome: "refuted 14 times" (L222).
- d-brief3 `[brief]` (L470-471): "the brief's "91?"" for rung 37->41. Not tested: "out of reach in this lane".
- d-brief4 `[brief]` (L525-543): the brief's items 1 to 5 are named by number only ("Item 1 (generalise before proving)", "Item 2 (the mechanism)", "Item 3 (the constant)", "Item 4 (consequences)", "item 5" at L576). Outcomes as written: item 1 "refuted" (L525), item 2 "half proved" (L530), item 3 "real-teeth" (L535), item 4 "delivered" (L538), item 5 is the table of section 8 (L576-588).

### e. CLOSINGS

- e1. "Uncoupled sizes are pinned to `F`" under `U_leg` (L556-557). Class (i). Instance quoted: "Refuted at `v = 20`, `M = {5..29}`: `Leg(20) = {59, 61}`, disjoint from `M`, `G(20) = 55 = F_2 = F + 12`."
- e2. The same under `U_full` (L558-559). Class (i): "Refuted at `v = 6`, `M = {5..11}`: `Coup(6) = {17, 19}`, disjoint from `M`, `G(6) = 11 = F + 4`."
- e3. The same under `U_pad` (L560). Class (i): "Refuted 20 times; worst `v = 37` at `{5..31}`, `E = +9`."
- e4. The one-gear glue as a proof of `E(a_L) <= 3` (L561-562; A5a at L153, L346). Class (i): "Refuted at `M = {5..19}` (best `loss = 5`) and `{5..23}` (best `loss = 7`), over every occurrence of the attaining pair."
- e5. A bounded-depth glue (L563; L376-379). Class (i): "Refuted by the depth ladder at the letter: `1, 1, 1, 2, 4`." Accompanying sentence (L378-379): "There is no constant-depth lemma in sight, and a depth that grows with `|M|` is not a proof of a statement about all `M`."
- e6. Any tooth-invariant proof of the constant 3 (L564-566; L391-395; L284-289). Class (i), the instance being a counterfactual family member, not the real machine: "Refuted by the family: 12 of 63 members have `E(a_L) > 3`, up to `+7` (member m3 at rung 13->17, teeth `[1,1,3,6,5]`, `a_L = 7`, `r = 15`, `F = 15`)."
- e7. The glue lemma's own two-colouring (L567-569). Class (ii), cited to `neighbour_profile.md` 2.5 (i): "Its middle column is provably open, so it produces `F_2` and never `F`".
- e8. `F(M + q') = a_L + r(a_L)` (L570-571). Class (i): "Refuted at 8 of 8 rungs where the letters are realised, short by 1, 4, 2, 5, 6, 6, 10, 21."
- e9. `F(M + q') = max_l (l + N(l))` (L572-574). Class (i): "Refuted at 11->13 (8 against 11), 19->23 (33 against 34) and, out of sample, 31->37 (85 against 88)."
- e10. Prediction `12 + N(12) = 88` (L468). Class (i): "REFUTED: `12 + 56 = 68`."
- e11. Route verdict (L521-522): "the route by glue is DEAD". Basis given in the document: e4, e5, e6.
- e12. A4 (pad-rate factor 2) (L152, L256). Class (i): "REFUTED at 2 machines (m17: 0.50 vs 0.71; m31: 0.35 vs 0.60)".
- e13. A5c (glue tight at 80%) (L155). Class (i): "tight at 5/7, 7/10, 7/17, 8/23, 3/33 = 30 of 90 (33%)".
- e14. A5d (pad-uncoupled twice as often) (L156). Class (i): "0.71 against 0.42, a factor 1.7 not 2".
- e15. A6 (family 17+ of 20) (L157, L284). Class (i): "14, 12, 14 of 20; 43 of 63 members over the three rungs, range `-6 .. +7`".
- e16. A2 count clause (L150). Class (i): "the COUNT clause refuted (1, 3, 1, 3, 4 from m17 up, not "2 or more everywhere")".
- e17. Pre-registered stop rule (L139-143): "Anything that reduces to the merge/chain law and the letters (file 05), the attainment identity (08), ... or the LP windowed dictionary vehicle is stopped in one line and cited." A rule that closes by citation to named in-repo items; nearest class (iii) (closed by a name), with the names being in-repo ones. No instance of its use is recorded in the document.
- e18. "The pinned letter is NOT the instance at `v = a_L` of a law about uncoupled sizes" (L241-244). Class (i): "`a_L` is `U_full`-uncoupled at exactly 1 of the 8 realised rungs" (L234-235) and "the best of the three (`U_full`) covers 13 of the 186 realised sizes of the seven machines (7%) and is wrong at 2 of those 13" (L243-244).

### f. LOOSE ENDS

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

### g. CONSTRUCTION ARGUMENTS

- g1. Theory T, the single-gear glue (L56-64): "Re-phase exactly one gear `h` onto `x_1`. By CRT the resulting configuration occurs somewhere in the period, so `F(M) >= v + a - (whatever the re-phasing costs at the ends)`." Stopped at L343-347: "`{5..19}` ... best `Glue1` 23 < `F = 25` ... `E(a_L) <= 5` -- too weak", "`{5..23}` ... 28 < `F = 34` ... too weak"; "The one-gear glue proves the pinned bound at the three small machines and stops working exactly where the machine gets big enough for the statement to have content."
- g2. Three conditions of the construction (L72-78): `h` strikes `x_1`; `h` misses `x_0` and `x_2` ("the `= 0` case (`h | a`, `h | v`) kills BOTH tooth choices at once, the `+-d_h` cases kill one"); "`h`'s own strikes inside the two flanks move with `s`; any interior column that `h` alone blocked re-opens, which shortens the run. So `h` must be **spare** on the flanks." Stopped at L267-270: "0 sizes having a "free" gear ... there is no idle gear to spend on the middle opening."
- g3. Pad disqualification (L61-63): "a gear that divides `v` or `a` (a PAD gear) strikes the two ends of that flank together and is therefore disqualified, so the sizes that break the law should be the ones whose pad is inside the machine." Stopped at L256-258: "A pad gear is a *tendency*, not a gate. ... dividing `v` disqualifies one gear from closing the middle opening, and the machine has six or seven others."
- g4. The brief's mechanism (L13-16): an uncoupled gap "is struck at its two ends by disjoint gear sets, so the gap and a neighbour can be re-phased into one blocked run ... with no shared gear to obstruct". Stopped at L226-227: "**The uncoupled sizes are not pinned; the pad is doing the work the brief attributed to the leg** (5 divides 20, and `5 in M`)."
- g5. CRT realisation (L186-190): "The moduli are coprime, so by CRT **every configuration occurs at some column of the period**; hence any blocked run ... is a genuine gap of `M` and is at most `F(M)`. That is the only device this branch uses to produce lower bounds on `F`". Not stopped; status proved (L588).
- g6. Spare-gear lemma proof (L308-317): "Every other gear keeps its phase, so it still misses `x_0` and `x_2` ... and still blocks every column it blocked. ... And `x_1` is now blocked by `h`. So `(x_0, x_2)` is a gap of the new configuration, and by CRT that configuration occurs in the period, hence `F(M) >= S`." Stopped at L333-334: "The lemma gives `E <= 0` when a gear is free, and 2.4 says no gear is ever free at an attaining run."
- g7. Parent-of-parent's two-colouring (L80-83): "a two-colouring re-phasing leaves the middle column OPEN for every colouring, so it can only ever produce an adjacent PAIR (`F_2`), never a single run (`F`)." Stated as proved (cited).
- g8. Busy-gear obstruction (L385-389): "**the gear that closes the middle is the gear that was holding a column of the flank**. ... the middle column of a 2-run is not left open by the colouring, it is *bought*, and the price is exactly the excess `E`." Stopped at L389: "What is *not* explained is why the price is never more than 3."
- g9. Depth growth (L376-379): "A depth-`k` glue costs `k` sole-striker repairs, and the number of gears that must be repaired grows with the machine because (2.4) every gear is busy. There is no constant-depth lemma in sight, and a depth that grows with `|M|` is not a proof of a statement about all `M`." This is the line where the deepened construction stops.
- g10. Tooth invariance (L391-395): "The whole construction -- CRT, teeth as translates, sole strikers, obstruction mod `h` -- is invariant under changing the teeth. It therefore proves, at most, statements true of every family member; and 12 of 63 members have `E(a_L) > 3`. So the constant 3 is **not** available from this construction, at any depth. Any proof of the pinned letter must use the real teeth, i.e. `u_g = 6^{-1} mod g`, `3 a_L = q' -+ 1`." Also L284-289: "A glue lemma is a statement about periodic 2-tooth sets and must therefore hold for every tooth assignment; the pinned letter does not."
- g11. Necessity for `E > 3` (L372-373): "every size with `E > 3` fails, necessarily -- a glue of length `S - 3 > F` cannot exist."
- g12. Twin rungs (L436-443): "**What replaces the disjointness is that the coupled gear is not the gear the construction uses** ... what disqualifies a gear from closing the middle is `h | a`, `h | v` or the `+-d_h` pattern -- a condition on `h` against the two gaps, not on `Leg(a_L)`, which is a condition on gears *outside* `M`."
- g13. Why `U_full` is nearly vacuous (L228-230): "from `M = {5..17}` on, the only uncoupled sizes are `1`, `24` and `36`, because a size below `F` almost always has a prime factor `<= y` or a member of column `v/2` with one."
- g14. A5b forced (L349-350): "the closing gear divides neither `a` nor `v` at 0 of 90 runs ... and it is forced -- a pad gear is obstructed by the lemma's own condition".
- g15. Closer law reading (L12-13): "the closer law (`Leg(a_L) = {q', q' -+ 2}`) which says an `a_L`-gap is the one size the machine `M` cannot close at both ends." Cited from the parent; used to spawn the branch; the generalisation from it stopped at e1-e3.

---

## 2. research/proof/position_frontier.md (lines 1-511, whole file)

Title (L1): "Branch: THE POSITION-LENGTH FRONTIER". "Prover, round 65 (2026-09-06). Parent: node **7d**
(research/proof/anchor_runs_zero.md)" (L3). Scripts `research/anchor235/r65/` (L11). "Nothing is
committed." (L15). A kernel correction dated 2026-09-07 is appended at L503-511.

### a. OBJECTS

- a1. Column (L19-20): "Column `k` is the pair `(6k-1, 6k+1)`".
- a2. Strike (L20): "gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`".
- a3. Machine and period (L20-21): "the machine is `M = {5..q}`, its period `P = prod g`".
- a4. Opening (L21): "an **opening** is a column no gear strikes".
- a5. `F(M)` and blocked run (L22-23): "`F(M)` is the longest gap between consecutive openings (max-gap convention, wrap included), so the longest **blocked run** has `F(M) - 1` columns".
- a6. Window at rung `q` (L23-24): "the columns `(q/6, W]`, `W = (q'^2-1)/6`, `q'` the next prime".
- a7. Prefix (L27-28): the column range "`[1, W]`".
- a8. `R_min^>=(L)` (L30): "the least `x` in `R` such that columns `x, x+1, ..., x+L-1` are all blocked."
- a9. `R_min^=(L)` (L31-32): "the least `x` in `R` such that `x .. x+L-1` are blocked and `x-1`, `x+L` are open (a **maximal** run of length exactly `L` starting at `x`)."
- a10. `R_max` (L36): "the corresponding largest start".
- a11. Effective machine (L38): "`E(N) = {5..y}` with `y` the largest prime `<= sqrt(N)`."
- a12. `d_0` (L63-64): "`d_0` the first opening past column 0 (`d_0 = 2, 3, 3, 5, 5, 5` at m7..m23)".
- a13. Initial run (L207): "The run starting at column 1 has length `d_0 - 1`".
- a14. Pareto points / staircase (L165-166): "The Pareto points (a run longer than every run starting earlier) determine `R_min^>=` completely."
- a15. `bound(L)` and `y_L` (L287-288): "`bound(L) := ceil((y_L^2 - 1)/6) - L + 1`, where `y_L` is the least prime with `F({5..y_L}) >= L + 1`."
- a16. Big gears (L48, L82): gears "above `sqrt(6(x+L)+1)`".
- a17. Exception set of the layer law (L249-251): "A column has no effective striker iff **both** members are prime, and it is blocked iff a member is a gear; so the exception set is the set of twin columns whose smaller member is `<= q`." Called "the twin gear pairs".
- a18. `S_excl` (L331, L339): "columns with no effective striker"; "by definition the number of openings `E` leaves inside the run".
- a19. Pieces, junctions, fusion (L268-273): the run `[1, 169]` at `q = 997` "is **28 pieces** of the effective machine `{5..31}` ... fused at 27 junctions, and the fusing gears are `[41,43], [59,61], ...` -- twin gear pairs, one per junction, in order."
- a20. Frontier constant `c` (L359): "`c = min_{L > init} R_min^>=(L)/L` on the full period".
- a21. `L_0` (L74, L204, L391): the least length from which the frontier law holds; "`L_0 = d_0` exactly" (L204).
- a22. `F_W` / `F_pre` / `F_win` (L76, L202, L212): the longest run of the prefix `[1, W]` / of the window; used without a separate definition line.
- a23. The counterfactual family (L356-357): "20 members per machine, teeth `+-d_g` with `d_g` uniform on `[1, (g-1)/2]`, seed 20260906; the real member `d_g = (g -+ 1)/6` computed in the same run as a control."
- a24. The mirror (L61): "`k -> -k (mod P)`".
- a25. Window statement in location form (L326, L387): "`d_0 <= W`, i.e. *the run starting at column 1 stops before `W`*"; "`R_min^>=(W) > 1`".
- a26. Spectrum-plus-depth bound `L + 1 <= F_{S+1}(E)` / `F_J` (L91, L339-341): used, not defined in this document.

### b. EXACT LAWS

- b1. (R) The prefix is the twin pairs (L126-131): "the openings of `{5..q}` in `[1, W]` are exactly the twin-prime columns with `6k-1 > q`, plus the column `W` when `q'^2 - 2` is prime." Status: "proved here in a line" (L124); gate "exactly at `q = 23, 59, 97, 211` (4 of 4)".
- b2. (E) The effective-machine theorem (L133-138): "*For every column `k` with `6k - 1 > q`, `k` is blocked under `{5..q}` if and only if it is blocked under `{5..floor(sqrt(6k+1))}`.*" Status in the body: proved (L135-138, L413). Kernel correction (L503-508): "theorem (E) as phrased here ... is FALSE outside the prefix: the kernel holds the refuting instance q = 5, k = 8 (members 47 and 49 = 7^2; blocked under {5..7}, open under {5}; sqrt(49) = 7 > q). The true statement needs the column inside the next prime's square, 6k + 1 < q'^2, which is exactly where this document used it (`OneStepE.blocked_iff_sqrt`), or the weaker `blocked_iff_of_sqrt_le` with sqrt(6k + 1) <= r <= q." Kernel file `proofs/OneStepE.lean`.
- b3. One-step exception set (L509-510), kernel `OneStepE.new_iff`: "At one step the exact exception set is the home column d_0(M) iff (q', q' + 2) is a twin pair, and the square column W iff q'^2 - 2 is prime".
- b4. Inherited runs (L510-511), kernel `maxRun_succ`: "every maximal run strictly inside [1, W] is inherited".
- b5. Mirror on the frontier (L193-194, L407-408): "`R_max^=(L) = P - R_min^=(L) - L + 1`", "**0 mismatches in 88 realised lengths**, m7..m23". Measured. (The pre-registered form at L61 is written without the `+ 1`.)
- b6. Frontier law on full periods (L161-163, L409-410): "`R_min^>=(L) = 1` for `L < d_0` and `R_min^>=(L) >= 3.25 L` for `L >= d_0`: **0 exceptions in 113 (machine, L) cells**, m7..m29 full periods; minimum 3.25 at `(x, L) = (13, 4)`." Measured.
- b7. Frontier law in the prefix (L201-205, L411-412): "The same law in the prefix `[1, W]` with constant 3: **0 exceptions in 8,375 (rung, L) cells** over the 211 rungs of `q = 23..19,997` where `[d_0, F_pre]` is non-empty; minimum 4.625." Measured.
- b8. Exception set = twin gear pairs (L249-266, L413-415): "the exception set below `(q+1)/6` is exactly the twin gear pairs -- **7 of 7 exact count matches** at `q = 23..997`, every exception column below `(q+1)/6`." Measured; stated form (L264-266): "a gear's exclusive strikes open at `g^2` **except at its own column**, `(g -+ 1)/6`, and that column is exclusive precisely when `g` and `g +- 2` are both prime."
- b9. One brick above column 1 (L239-247, L416-417): "**0 columns with no effective striker** at 23 frontier-attaining stretches with `x > 1`, and the effective machine leaves each of them in exactly **one piece**." Measured.
- b10. Initial run longest (L221-225, L418-419): "The longest blocked run of `[1, W]` is the initial run at **2,038 of 2,038 rungs** from `q = 1427` to `q = 19,997`." Measured. "The last rung whose longest prefix run is not the initial one is **q = 1423**" (L221).
- b11. Initial run length (L207-209, L420): "`(d_0 - 1)/(q/6)` in `[0.973, 1.352]`, median 1.005, over **2,254 rungs**." Measured.
- b12. Bound dichotomy (L314-316, L421-422): "The bound `R_min(L) >= bound(L)` holds at every `L >= d_0` and fails at every `L < d_0`: **0 mixed cases in 136 cells**, m7..m29."
- b13. Frontier theorem (L283-296): "By (E) the whole stretch is blocked by `E = {5..y}`, so `L + 1 <= F(E)`, hence **R_min(L) >= bound(L)**"; "if `F(y) <= y^2/(6(c+1))` for every prime `y < q`, then `x >= c L + c + 1 + 5/6` for every blocked stretch of `{5..q}` starting above column `(q+1)/6`." Status: follows from (E) plus the ladder; "For any machine `{5..q}` whatsoever and any stretch whose top member is below `59^2 = 3481`, the frontier `x >= 1.25 L` is therefore **unconditional**." (L295-296)
- b14. Proved constants (L308-309): "the certified ladder proves the frontier with **c = 1.25** for all `L`, and **c = 1.54** once `L >= 6`."
- b15. Column 0 (L24-25): "Column 0 is open for every machine (`6*0+-1 = +-1` is divisible by no gear), so every run starts at column `>= 1`."
- b16. `F` ladder gate (L147): "(5, 7, 11, 18, 25, 34, 43)" reproduced exactly.
- b17. Persistent staircase (L179-183): "Columns 13, 53, 59, 111 carry the whole low frontier of every machine from m11 on ... (`R_min^>=(24) = 111` at m19, m23 **and** m29)." Measured (table L169-177).
- b18. Tight instance (L183-185): "the run at column 13 (columns 13..16, members 77..97), which is blocked by `{5, 7}` alone: `L = 4 = F({5,7}) - 1`, so the effective-machine bound is **exactly tight** there."
- b19. Fusion at column 1 (L268-273): `q = 997`: 28 pieces, 27 junctions, each a twin gear pair; `q = 211`: "11 pieces, 10 junctions, all twin gear pairs"; `q = 23`: "2 pieces fused by `[11,13]`". Measured at 3 rungs.
- b20. Position of the window's longest stretch (L227-230): "`x/W` has median **0.755**, is above 0.5 at 86.3 % and above 0.75 at 51.1 % of rungs." Measured, 2,254 rungs.
- b21. Family (L359-383): real `c` "2.8 to 5.1 times the family median and sits at the 85th-90th percentile of its own family at all three machines"; "0 of 60 counterfactual members has the initial run as its longest prefix run". Measured, 20 members at m13, m17, m19 and rungs 211, 401, 997.
- b22. Non-monotone `R_min^=` (L194-195): "0, 2, 3, 5, 9, 10 inversions at m7..m23".
- b23. Record ratio values (L298-299): "`F(y)/(y^2/6) = 0.480, 0.612, 0.348, 0.391, 0.374, 0.416, 0.386, 0.307, 0.362` at `y = 5..31`."
- b24. Layer / shadow law (L39-40, L446), cited `docs/proofs/15`, `15e`: "exclusive strikes of a gear `g` open at `g^2`"; "The shadow law (docs/proofs/15e) is the `m >= q^2` half; the `m = q` half is what the initial run is made of."

### c. UNEXPLAINED REGULARITIES

- c1. The measured constant against the proved one (L161-163, L308-313): 3.25 on periods (113 cells, 0 exceptions) and 4.625 minimum in the prefix (8,375 cells, 0 exceptions with constant 3), against a proved 1.25. "The brief's guess `c ~ 3` is right about the truth (measured 3.25) and wrong about what the record law buys (1.25)." No mechanism for the measured value beyond the tight instance at column 13.
- c2. The persistent staircase (L179-181): "Columns 13, 53, 59, 111 carry the whole low frontier of every machine from m11 on; adding a gear lengthens the run already sitting there rather than creating an earlier one". No mechanism given.
- c3. Bimodality (L162-163): "There is nothing in between -- the ratio jumps from `1/(d_0-1)` to at least 3.25 in one step."
- c4. Slack values (L313): "measured / bound at the minimising `L`: 2.60, 2.60, 2.60, 3.60, 3.00, 3.00, 3.00 at m7..m29."
- c5. `(d_0-1)/(q/6)` in `[0.973, 1.352]`, median 1.005, 2,254 rungs (L207-209). The document describes what the run is made of (fusion by twin gear pairs, L268-273; "every gear is a member of the very column set it sieves", L382-383); no derivation of the range.
- c6. Position of the window's longest stretch (L227-229): median `x/W = 0.755`, above 0.5 at 86.3 % of rungs. No mechanism given.
- c7. The crossing (L209-225): "The window's longest stretch grows like `(log q)^2`. They cross, and the crossing is permanent" -- 2,038 of 2,038 rungs from `q = 1427`. The `(log q)^2` growth is stated, not derived.
- c8. Real `c` at the 85th-90th percentile of its own family at all three machines (L367-369). No mechanism.
- c9. Growth above the knee (L187-190): "growth ratios 4.2, 1.1, 2.1, 1.0, 3.7, 1.7, 2.2, 2.3".
- c10. The same stretch is the tight instance across machines and rungs (L181-183): the run at column 111, "the twin gap `661 -> 809`", "is the tight instance of the frontier at m19, m23, m29 and (section 2) at every rung `q = 23..131`."

### d. OWNER'S WORDS

No words in this document are attributed to the owner / the human. Words attributed to "the brief":

- d-brief1 `[brief]` (L78-80): "Pre-registered YES as briefed: the longest stretch of the window sits in the upper half". Followed through; outcome "HELD: median `x/W = 0.755`, above 0.5 at 86.3 %" (L433).
- d-brief2 `[brief]` (L310-311): "The brief's guess `c ~ 3`". Outcome: "right about the truth (measured 3.25) and wrong about what the record law buys (1.25)."
- d-brief3 `[brief]` (L491): "The brief's diagnosis "probably the big-gear fusions near the top of the window"". Outcome: "REFUTED: 0 columns with no effective striker and 1 piece of the effective machine at all 23 frontier stretches above column 1" (L491-494; also L349-350, L474-475).

### e. CLOSINGS

- e1. "`R_min(L) >= cL` as a route to the window statement" (L488-490). The document's words: "DEAD by construction, with the refuting instance being the definition: the law's exception set is `L < d_0` and the window statement is `d_0 <= W`. Any `c` works and none helps." Class (iii): closed as the window statement itself ("`L_0 <= W`" is `d_0 <= W`: the window statement itself", L392); no numerical refuting instance; the measured basis is "The exception set is exactly `{L : L < d_0}` (0 exceptions, m7..m29 and 2,254 rungs)" (L388-389).
- e2. The brief's diagnosis, big-gear fusions near the top of the window (L491-494). Class (i): "0 columns with no effective striker and 1 piece of the effective machine at all 23 frontier stretches above column 1, including `q = 997`'s 241-column window record, where the 11 big gears make 7 shared strikes."
- e3. P3, `min_{L >= 6} R_min/L < 3` attained at `L = 6` or 7 (L495-496, L430). Class (i): "the minimum over the law's domain is 3.25 and it is attained at `L = 4`, 9 or 24."
- e4. Deep-period use of the effective machine (L497-499). Class (i): "Vacuous: at m29's record the effective machine is `{5..34,703}`, 1,197 times the machine."
- e5. The fusion structure at column 1 as a mechanism (L500-501; L341-344). Class (iii): "It is an identity: the run ends at the first effective-machine opening that is not a twin gear pair, which is `d_0` by definition."; "There is no mechanism there to exploit -- the statement is its own restatement." (L343-344). No refuting instance.
- e6. The spectrum-plus-depth bound at `x = 1` (L339-341). Class (iii): "**is true by the definition of `F_J`** and carries no information: at `x = 1` it degenerates to an identity."
- e7. The bound at the top of the window (L320-321). Class (iii): "At the top of the window the bound reads `L + 1 <= F(M)`, the root itself, which is 5d.ii's stop line in location coordinates."
- e8. `c = 3` from the record law (L309-310). Class (i): "`c = 3` would need `F(y) <= y^2/24` at every `y`, which the ladder refutes at `y = 5, 7, 11` (`F/(y^2/24) = 1.92, 2.45, 1.39`)."
- e9. P5 second half, "the initial run is never the longest run of the prefix" (L432). Class (i): "the initial run is the longest at 2,038 of 2,038 rungs from `q = 1427`".
- e10. P8 "weak by `> 10x`" (L435). Class (i): "the factor is only 2.6-3.6, and the bound's own constant is 1.25 against a truth of 3.25."
- e11. Theorem (E) as phrased (L503-507). Class (i), instance held in the kernel: "q = 5, k = 8 (members 47 and 49 = 7^2; blocked under {5..7}, open under {5}; sqrt(49) = 7 > q)".
- e12. Branch verdict (L469): "**FACT, exact, not a route** -- with one proved theorem and one sharp negative." Basis: e1, e5, e6.
- e13. A non-circular bound on the run at `x = 1` (L399-403): "Section 4 shows that as posed this is `d_0` restated. Any non-circular version must forbid a *configuration* of twin gear pairs, not count them -- which is R2.a.i.a.1.a's cover-number obstruction on the other side of the same wall." Class (iii): closed by reference to a named in-repo obstruction and "`d_0` restated"; the word "count" appears ("not count them").

### f. LOOSE ENDS

- f1. (L399-403) "What a proof would need instead: a bound on the length of the run at `x = 1` in terms of the gear set, i.e. on how far `pi_2(q)` twin gear pairs can chain the effective machine's pieces. ... Any non-circular version must forbid a *configuration* of twin gear pairs, not count them". Not picked up in this document.
- f2. The gap between `c = 1.25` proved and 3.25 measured (L308-313, L471-472, L481-482: "every stretch there obeys `x >= 1.25 L` provably and `x >= 3.25 L` measurably"). Not closed.
- f3. Reach of the unconditional form (L293-296): "which the ladder certifies to `y = 59` and the closure instrument to 41"; unconditional only for stretches "whose top member is below `59^2 = 3481`".
- f4. (L15) "Nothing is committed."; results gitignored (L11-13).
- f5. The persistent staircase columns 13, 53, 59, 111 (L179-181): observed, nothing later.
- f6. Mechanism check ranges (L240-241, L254-262): stretches factorised at 23 stretches and the exception-set table at 7 rungs `q = 23..997` only; the fusion anatomy at `q = 23, 211, 997` only (L268-273).
- f7. Family ranges (L361-377): m13, m17, m19 and rungs 211, 401, 997 only.
- f8. (L482-484) "concentrates the root on a single run, the one at column 1, whose length is `d_0`. That is node 1e.i's quantity" -- handed to node 1e.i; not worked here.
- f9. Position of the window's longest stretch (median 0.755, L227-229): HELD, no follow-up.

### g. CONSTRUCTION ARGUMENTS

- g1. The spawning observation (L6-9): "if the effective machine at column k is only {5..sqrt(6k+1)}, then a blocked stretch of length L cannot begin before the effective machine is big enough to have a record of length L, and the record law F(y) ~ y^2/24 turns that into a linear frontier x >= 3L." Stopped at L325-328: "**Does the induction close the window statement? No, and the failing step is exact.** ... The frontier's hypothesis is `6x - 1 > q`, which excludes column 1 and only column 1's run. So the frontier's exception set **is** the object the window statement is about."
- g2. The pre-registered theory (L47-55): "A blocked stretch of length `L` beginning at column `x` is a blocked stretch of the effective machine `E(6(x+L)+1)` plus the strikes of gears above `sqrt(6(x+L)+1)`, and those strikes are never exclusive (layer law). So `L + 1 <= F(E)` ... If a frontier `R_min(L) >= c L` with `c > 0` held for **every** `L` and **every** machine, a stretch of length `W` could not begin at column 0 and the window statement would follow in location form." Stopped at L391-393: "Measured `L_0 = d_0`. "`L_0 <= W`" is `d_0 <= W`: the window statement itself. **The constant `c` is irrelevant to the root; the content is entirely `L_0`, and `L_0 = d_0`.**"
- g3. Column 0 (L24-25): "Column 0 is open for every machine (`6*0+-1 = +-1` is divisible by no gear), so every run starts at column `>= 1`."
- g4. The pre-registered doubt (L83-86): "at `x = 1` this must FAIL, because gear `g`'s own column `(g -+ 1)/6` carries the member `g` itself, a prime that no smaller gear divides; so the layer law's "first exclusive strike at `g^2`" has an exception set, and it is exactly the columns of twin gear pairs, all of them below `(q+1)/6`." Outcome: "HELD exactly as pre-registered, including the stated doubt" (L434).
- g5. (R) (L126-130): "a composite below `q'^2` has least prime factor `<= q` unless it is `q'^2` itself. So the openings of `{5..q}` in `[1, W]` are exactly the twin-prime columns with `6k-1 > q`, plus the column `W` when `q'^2 - 2` is prime."
- g6. Proof of (E) (L135-138): "let `n = 6k+-1` have a prime factor `p` in `[5, q]`. If `p <= sqrt(n)` we are done. Otherwise `m = n/p < sqrt(n)`; `m > 1` because `n > q >= p`; `m` is coprime to 6, so its least prime factor `r` satisfies `5 <= r <= m < sqrt(n) < q'`, hence `r <= q`". Stopped by the kernel correction at L503-507: false outside the prefix, instance `q = 5, k = 8`; true with `6k + 1 < q'^2`.
- g7. The mirror (L61-62): "The mirror `k -> -k (mod P)` maps the maximal-run list to itself, so `R_max^=(L) = P - R_min^=(L) - L` exactly".
- g8. The induction on the machine (L283-296): "This is an **induction on the machine**, not a circularity: it uses `F` only at machines strictly below `sqrt(6(x+L))`". Stopped at L346-352: "What does not close is the transfer to the root, and the reason is not the big-gear fusions at the top of the window (the brief's guess): those are **zero** at every frontier stretch (section 3a). It is the bottom: the machine's own gears, striking their own columns, block `[1, d_0-1]` with a structure the effective machine cannot see."
- g9. Where the bound has content (L318-323): "`y = q` when `6x = q^2`, so the effective machine is a proper sub-machine only for `x < (q^2-1)/6`: the whole prefix except the new section `(q^2, q'^2]`. At the top of the window the bound reads `L + 1 <= F(M)`, the root itself".
- g10. Degeneracy at `x = 1` (L339-344): "`S_excl` is by definition the number of openings `E` leaves inside the run, so the spectrum-plus-depth bound `L + 1 <= F_{S+1}(E)` with `S = S_excl` **is true by the definition of `F_J`** and carries no information ... the run at column 1 ends at the first `E`-opening that is not a twin gear pair, and *that column is `d_0` by definition*. There is no mechanism there to exploit -- the statement is its own restatement." This is the exact stop line of the induction at column 1.
- g11. The real-teeth identity (L380-383): "A random re-toothing has no notion of "gear `g` divides the member `g`", and it does not block column 1. The real machine's initial run is not a phase accident; it is the arithmetic identity that every gear is a member of the very column set it sieves."
- g12. Own-column exception (L264-266): "a gear's exclusive strikes open at `g^2` **except at its own column**, `(g -+ 1)/6`, and that column is exclusive precisely when `g` and `g +- 2` are both prime. Every such column lies below `(q+1)/6`."
- g13. Two regimes (L275-277): "above column `(q+1)/6` a frontier stretch is one effective-machine brick; at column 1 it is a chain of effective-machine bricks mortared by the machine's own twin gears."
- g14. The verdict's construction sentence (L474-478): "the whole obstruction sits at column 1, where the machine's own gears strike their own columns and the frontier's hypothesis fails by construction. In that region the spectrum-plus-depth bound degenerates to an identity, and the statement "the initial run stops before `W`" is `d_0 <= W`, the window statement itself."
- g15. Kernel one-step statement (L509-511): "At one step the exact exception set is the home column d_0(M) iff (q', q' + 2) is a twin pair, and the square column W iff q'^2 - 2 is prime (`OneStepE.new_iff`), and every maximal run strictly inside [1, W] is inherited (`maxRun_succ`)."

---

## 3. research/proof/proof_skeleton.md (lines 1-354, whole file)

Title (L1): "Twin primes by construction: the one document (rewritten 2026-09-13)". Part IV b is dated
2026-09-17 (L146). The earlier document "is kept as research/proof/proof_skeleton_2026-09-11.md" (L7-8).

### a. OBJECTS

- a1. Status words (L3-7): "PROVED (built here or in the kernel, proofs/, Lean 4, zero sorries, axioms propext / Classical.choice / Quot.sound only), EXACT (checked with zero exceptions on a stated range and provable by the same argument, not yet in the kernel), MEASURED (zero exceptions on a stated range, no proof), OPEN (the one statement left)."
- a2. The line and a gear (L15): "The line is 1, 2, 3, ... A gear of size g strikes g, 2g, 3g, ... and nothing else."
- a3. Column (L15-16): "Gears 2 and 3 leave, in every strip of six, only 6j - 1 and 6j + 1: pair them as the column j."
- a4. Teeth (L16-18): "A gear g >= 5 strikes column j iff g divides 6j - 1 or 6j + 1, two residues of j per gear (the teeth, j = -+6^-1 mod g)."
- a5. Twin prime pair (L18): "a column with both members prime".
- a6. Machine and window (L28): "Machine q (q prime): the gears 5 .. q. Its window: the numbers in (q, q^2]."
- a7. The window statement (L36-37): "for every prime q the machine 5 .. q leaves a column of (q, q^2] unstruck."
- a8. Composite of order j (L43): "j prime factors with multiplicity".
- a9. The smooth field (L44-45): "orders 4 and up are the smooth field (rows 5 and 7 nearly alone)".
- a10. The fields (L47-48): "the strikes split by which gears take part".
- a11. Mirror axes (L55-57): "For a set S of gears containing 2 and 3, with product M, the pattern of the gears of S repeats every M and is symmetric about 0, hence about every multiple of M: these multiples are the mirror axes of S."
- a12. Flip (L57): "A flip about the axis a sends the column (n, n+2) to (2a - n - 2, 2a - n)."
- a13. Walk and `A` (L64-65): "A walk of flips about a_1, a_2, ... ends at 2A - n - 2 after an odd number of flips and at n + 2A after an even number, A the alternating sum of the axes (last positive)."
- a14. Home (L72): "Home is the column (-1, 1), open to every gear."
- a15. Landing and the m-line (L72-75): "Every walk from home ends on (2A - 1, 2A + 1), A a multiple of 6 ... Writing 2A = 12m: the landing is column 2m of the line, the m-line; a gear h strikes it iff m = -+12^-1 (mod h), two classes of m per gear."
- a16. `R(q)` (L87-88): "the m-line record of machine q: the longest run of consecutive m, all struck by some gear up to q."
- a17. Window length on the m-line (L88): "(q^2 - q)/12".
- a18. The locator rule (L96-97): "axis A = k M with M = 6 (or 30); k the smallest value with 2kM in the window whose class mod every remaining gear avoids the two teeth. One flip from home."
- a19. The walk at the square (L106-111): "Let g be the first prime above sqrt q"; columns in "(g^2, g g'), g' the next prime"; "Taking i as the smallest offset the law allows".
- a20. Zone start `k_0` (L130-131): "the first k with 12k - 1 > q"; the landing zone.
- a21. Multiples rows (L132-133): "one per gear (two teeth per period h; row h leaves h - 2 of every h consecutive k)".
- a22. `L(q)` (L136-138): "the painted run at k_0"; "the distance from q to the first twin above q with midpoint a multiple of 12, in m-line columns".
- a23. The one-flip family (L160-165): "flip about the mirror {2, 3, ...g} with period k in either direction. The flip sends the home pair to (12 g k d - 1, 12 g k d + 1), column m = 2 g k d, k = 1..K, d = +1 or -1, and carries the phases of exactly the gears dividing the mirror."
- a24. `OneFlipOpen G g K P` (L167-168): "says one of those columns lies in the window (q, q^2] and is struck by no gear of G."
- a25. The settle walk (L205-206): "visit the gears q down to 7, at gear g flip about {2, 3, g}, choose the period that keeps every gear visited so far off its two teeth".
- a26. The cut (L218-219): "the steps where the visited gears all exceed twice their number".
- a27. `StepOpen G c s K P` (L231-232): "The general step form ... (any column c, any stride s)".
- a28. Band of a landing (L239-244): "The pair (t - 1, t + 1) lies inside the window (q, q^2] of EVERY machine q with sqrt(t) <= q < t - 1, a band from the landing's square root up to the landing itself."
- a29. Chain condition (L245-250): "each landing below the square of the one before"; "t(n+1) + 1 < (t n - 1)^2".
- a30. Primorial mirror (L253-255): "With the mirror {2, 3, ...B} the product is M = B#, the flip from home at period k lands on 2 M k +- 1".
- a31. The certificate chain (L278-282): "Taking each landing as large as the chain condition allows - the largest twin centre below the square of the one before".
- a32. The multiplicative chain (L314-316): "From a landing t (a twin centre), flip about the mirror whose product is t / 2 - the landing's own gear set ... the candidates are the centres t * j."
- a33. The greedy form (L339-342): "at each step multiply by the smallest gear the landing does not carry, times a small factor ... This is the primorial spiral in its working form."

### b. EXACT LAWS

- b1. Section 1 (L13-18). PROVED. "[kernel TopMachine.strikesR_iff]".
- b2. Section 2, the square-root rule (L20-24). PROVED: "A number below P^2 that no prime below P divides is prime." "[kernel OneStepE.blocked_iff_sqrt, CoreLeftover.twin_of_rough, SquareColumn.section_twin_of_unstruck]".
- b3. Section 3 (L26-31). PROVED: "Inside the window the machine is complete". "[kernel as in 2]".
- b4. Section 4 (L33-37). "PROVED reduction": "If every window (q, q^2], q prime, holds a twin prime pair, then twin prime pairs are infinite".
- b5. Section 5 (L39-49). EXACT: "No gear above q"; "Squares: one per gear, g^2 for g <= q, each the right member of its column (g^2 = 1 mod 6)"; "Composites of order j ... exist in the window iff 5^j <= q^2, so the order is at most floor(2 log_5 q) (exact at 18 machines to 401)"; fields "each field's rows and periodicity are exact (kernel Fields, FieldsB, FieldsC)".
- b6. Section 5 share (L45-46): "orders 2 and 3 hold 90 to 99 percent of the kills, and the order-2 kills are mostly a gear times a prime of the window itself." Under the EXACT heading; no range given for this clause.
- b7. Section 6, the axis rule (L53-60). PROVED: "a gear dividing 2a divides a member of the column iff it divides a member of its image". "[kernel MirrorWalk.flip_carries, openTo_flip_iff]".
- b8. Section 7, composition (L62-68). PROVED: "The end of the walk is open to every gear dividing 2A, whatever the intermediate landings were". "[kernel MirrorWalk.walk_eq, openTo_walk_iff]".
- b9. Section 8, the landing family (L70-76). PROVED. "[kernel MirrorWalk.walk_home_odd, walk_home_even, home_open, landing_open_of_dvd, struckBy_mline]".
- b10. Section 9, the landing lemma (L78-83). PROVED: "If 12m + 1 < P^2, the gear set holds every prime of [5, P), and every gear not dividing 12m misses 12m - 1 and 12m + 1, then (12m - 1, 12m + 1) is a twin prime pair." "[kernel MirrorWalk.landing_twin, not_dvd_landing_of_dvd_axis]".
- b11. Section 10 (L85-90). "PROVED implication": "If R(q) is below the window length (q^2 - q)/12, some m with 12m in the window is unstruck, and by 9 the walk lands on a twin." "[kernel MirrorWalk.walk_lands_of_record; the same shape as SquareColumn.section_twin_of_record]".
- b12. Section 11, the locator (L94-102). "MEASURED to 20000": "Every machine from 11 to 20000 lands on a twin prime pair (2258 of 2258 for each M)".
- b13. Section 12 lemma (L106-108). EXACT: "Every column in (g^2, g g'), g' the next prime, missed by the gears below g and by g is a twin ...; 8194 such columns to g = 1500, 0 exceptions."
- b14. Section 12 strike law (L109-110). EXACT: "with r = g mod h, gear h strikes the column i places after g^2 iff h divides r^2 + 6i - 2 or r^2 + 6i (45,150 checks, 0 violations)".
- b15. Section 12 existence (L111-112). MEASURED: "lands on a twin at every machine to 20000, offset at most 27 columns."
- b16. Section 13 (L117-126). OPEN: "For every prime q, the m-line record R(q) of the machine 5 .. q is below (q^2 - q)/12." "Measured exactly on the m-line to q = 3001: R(q) = 4, 13, 43, 80, 191, 278 at q = 11, 31, 101, 401, 1009, 3001 against window lengths 9, 77, 841, 13366, 84756, 750250".
- b17. Section 13 implication (L121-122): "the record form of the earlier document (F(q) < q^2/6 on all columns) implies it; the run form (no run of struck columns covers the window) is it."
- b18. Section 14 (L128-140). "EXACT where stated": "It is stopped only by a painted run anchored at k_0 spanning the whole zone; nothing else can stop it. On the landing zone the only fields that paint are the multiples rows ... The rows are independent modulo the product of the gears (exactly prod (h - 2) unpainted k per full period)". Cited `research/proof/walk_fields.md`.
- b19. Section 14 `L(q)` (L138-139). Measured: "machines 11 to 20000: mean 8.7, median 6, largest 55 (q = 13007, zone 14,097,420 long)."
- b20. Section 14 remark (L144): "every number in (q, 2q) is prime or has a factor below q".
- b21. Part IV b trade (L149-152): "candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M), so carried gears and candidates divide the same window (`mirror_times_candidates`, round 56)." Listed at L347 as EXACT ("the trade of Part IV b").
- b22. Part IV b measurement (L152-155): "at the last step of the settle walk the open candidates number 4.92 with the full proved prefix and 7.31 with no prefix at all when the stride is chosen from eight; ... the gears above the cut still strike 22.5 of 75.8 candidates at the handover." Measured (entry 63).
- b23. Section 15 implications (L170-174): "`oneflip_twin`", "`window_statement_of_oneflip`". "[proofs/OneFlipLocator.lean, rounds 60-62; 0 sorries ...]".
- b24. Section 15 teeth law (L176-183), "it is proved": "`mirror_gear_never_strikes`", "`oneflip_teeth`, from `strike_iff_scaled`", "`oneFlip_members`".
- b25. Section 15 measurements (L187-197), round 62: mirror choice at q = 20011 ("72 for {2, 3, 5}, 67 for {2, 3, 7}, 59 for {2, 3, 11}, 41 for the mirror at the first gear above sqrt(q), 0 for {2, 3}"); "margin: 22 to 72 open columns at every machine 11 to 20011, none without one"; "the first open period sits 0 to 34 past the window's start at every machine measured to 2000003 ... and 23 to 58 of the first 400 periods are open."
- b26. Section 16(a) (L210-213). PROVED: "`in_range_move`", "`window_move`", "`base_fits`", "`stays_in_range`". "[proofs/MirrorWalkInWindow.lean, round 56]".
- b27. Section 16(b) (L214-218). PROVED: "`strikes_iff_offA`", "`resA_card_le`", "`keeping_move_free`". "[proofs/MirrorWalkSettleFree.lean, round 57]".
- b28. Section 16(b) cut sizes (L218-221): "70.5% of the steps at q = 1000, 76.6% at 10^4, 84.3% at 10^6. The lemma is maximal: no stride count, visiting order, carrying, inheritance or residue choice moves the cut (round 57)."
- b29. Section 17 (L231-235): "`walk_twin_of_stepOpen` [proofs/MirrorWalkConditional.lean, round 58]".
- b30. Section 18 (L237-251). "PROVED reduction": "`chain_covers` and `window_statement_of_chain` [proofs/MirrorWalkChain.lean, round 63 ...]": "t(n+1) + 1 < (t n - 1)^2 for every n, each t n a twin pair on a column => every machine from t 0 - 1 onward has a twin pair inside its window."
- b31. Section 18 measurement (L257-268), round 63: "For every primorial mirror from B = 5 to B = 127 the first period whose landing is a twin is small" (table of k, L260-261); "The chain condition holds at all 28 consecutive pairs, so these 29 landings alone cover every machine from 8 to 4.8 x 10^49."
- b32. Section 19 (L276-293). PROVED, "with no hypotheses": "`window_statement_below` [proofs/MirrorWalkCertificate.lean, rounds 65 and 69 ...]": "every machine q with 11 <= q <= 275595263287044304869593048464768 has a twin prime pair inside (q, q^2]." Kernel pieces "`chain_covers_upto`", "`window_statement_upto`" (L308-310); Lucas certificates in `proofs/PrattTools.lean`, `proofs/PrattCertificates.lean` (L297-301).
- b33. Section 19 chain values (L282-286): "12, 108, 11352, 128845110, 2.76 x 10^32, 7.60 x 10^64, 5.77 x 10^129, 3.33 x 10^259 and the chain condition holds at every step"; "the number of landings needed to settle everything below X grows like log log X."
- b34. Section 20 (L312-321). "PROVED reduction": "`mult_chain_window` [proofs/MirrorWalkChain.lean, round 66]. A sequence of twin centres with t(n+1) = t n * j n, 2 <= j n and j n + 3 <= t n, starting at a multiple of 6 at least 12, gives the window statement for every machine from t 0 - 1 onward."
- b35. Section 20 kernel lemmas (L334-336): "`landing_gear_never_strikes`", "`mult_carried_monotone`".
- b36. Section 20 measurements (L327-331, L336-342): "over every twin centre from 12 to 20000 the smallest such j is 2 to 96, mean 15.2, and at most 30 in 89% of cases"; "of 400 landings near 10^6, those carrying gear 5 need a mean multiplier of 20.6 against 37.7 for those carrying none, and those carrying 5 and 7 need 15.1"; greedy form "runs from 12 to a 62-digit landing carrying 24 gears in 21 steps, with the extra factor never above 700".
- b37. Part V standing (L346-354): the lists PROVED / EXACT / MEASURED / OPEN, including "the carry wall of the wall map" under PROVED and "the blind-gear laws (locator.md)" under EXACT.

### c. UNEXPLAINED REGULARITIES

- c1. The locator lands at every machine (L97-99): "2258 of 2258 for each M", "the landing a fraction of a percent into the window". MEASURED, no proof.
- c2. The square form (L111-112): "lands on a twin at every machine to 20000, offset at most 27 columns."
- c3. The m-line record against the window (L123-126): "the record's share of the window falls from 0.40 to 0.0004."
- c4. `L(q)` (L138-139): "mean 8.7, median 6, largest 55 (q = 13007, zone 14,097,420 long)."
- c5. One-flip margin (L194): "22 to 72 open columns at every machine 11 to 20011, none without one."
- c6. Periods needed (L195-197): "the first open period sits 0 to 34 past the window's start at every machine measured to 2000003 ... and 23 to 58 of the first 400 periods are open."
- c7. Primorial chain periods (L257-268): the first twin period `k` is at most 130 for every primorial mirror `B = 5..127`; "the room is not tight: ... B = 113: 1 of 6.3 x 10^46."
- c8. Multiplicative chain (L327-331): "the smallest such j is 2 to 96, mean 15.2, and at most 30 in 89% of cases - 0.66% of the allowance at the worst"; "the mean multiplier runs 11.8 (t near 10^3), 17.2, 19.5, 27.9, 23.4, 92.2 (t near 10^8)".
- c9. Greedy chain (L339-342): "the extra factor never above 700".
- c10. Order shares (L45-46): "orders 2 and 3 hold 90 to 99 percent of the kills".
- c11. Mirror choice (L189-193): "{2, 3, 5} is the best at every machine tested." A reason is given: "A larger mirror carries more gear phases but spaces its candidates further apart, so they land past the twins".
- c12. Enriching (L336-339): mean multiplier 20.6 (carrying 5) against 37.7 (carrying none), 15.1 (carrying 5 and 7). A reason is given: "A gear dividing the landing can never strike its multiples".

### d. OWNER'S WORDS

None. No words in this document are attributed to the owner / the human.

### e. CLOSINGS

- e1. Tracking carried gears flip by flip (L66-68). Class (i): "tracking the carried gears flip by flip undercounts (42 k_2 - 30 k_1 = 66 carries 11 though neither axis does)."
- e2. Carrying more gears in the mirror `M` (L99-101). Class (ii), cited to the "carry wall of the wall map" (L346, PROVED): "Carrying more gears in M buys nothing: a mirror carries only the gears whose primorial stays below q^2/2 (seven gears by q = 3000 against hundreds in the machine)".
- e3. Walks of more than one step (L148-156). Class (ii), cited kernel lemma `mirror_times_candidates` (round 56) plus a measurement; the lemma's content is a count of candidates ("number at most (q^2 - q) / (2M)"), so class (iv) also applies: "the prefix costs more than it gives, because the gears above the cut still strike 22.5 of 75.8 candidates at the handover. So the construction is one flip."
- e4. The settle walk (L205-206): "is no longer the construction". Reason is e3.
- e5. Moving the cut of 16(b) (L220-221). Cited "(round 57)", no instance or proof in this document: "The lemma is maximal: no stride count, visiting order, carrying, inheritance or residue choice moves the cut". Nearest class (ii).
- e6. 16(b) and the small gears (L224-225). Class (iii): "What it cannot do is cover the small gears, and that is the whole of the open statement."
- e7. Removing `OneFlipOpen` (L229-231). Class (iii) with the trade (e3) as reason: "`OneFlipOpen` is the window statement restricted to one explicit arithmetic progression of modulus 12 g. Nothing in the sixty-four rounds removed it, and the trade above says why: room in the window buys either carried gears or candidates, never both."
- e8. The per-primorial statement (L270-272). Class (iii): "That is the same open content as before - it still asserts twins exist".
- e9. The form at the square, section 12 (L112-113). Class (v): "it is not used in the chain 6 to 10 and is kept as the second form."
- e10. The earlier document's forms (L7-9): "The earlier document (sections, cuts, the stack by squares, the three faces) is kept as research/proof/proof_skeleton_2026-09-11.md". No reason for the rewrite is given in this document. Class (v).
- e11. Other mirrors (L189-191). Class (i), measured at q = 20011: "67 for {2, 3, 7}, 59 for {2, 3, 11}, 41 for the mirror at the first gear above sqrt(q), 0 for {2, 3} (whose window start, k = q / 12, is already past K)."
- e12. Squares, higher fields, product fields on the landing zone (L132-135): "the squares, the higher fields and the product fields are relabellings of that paint, and no gear is blind on the m-line." Status "EXACT where stated", cited `research/proof/walk_fields.md`; no instance in this document. Nearest class (ii).
- e13. The seventh certificate link (L301-302): "would need the factorisation of a 130-digit p - 1, which is a hard factorisation". The kernel certificate stops at six links (L288). A reason is given (computation); none of classes (i)-(iv).

### f. LOOSE ENDS

- f1. Section 13 (L117-119), OPEN: "For every prime q, the m-line record R(q) of the machine 5 .. q is below (q^2 - q)/12."
- f2. Section 14 (L142-144): "for every prime q, the first twin above q with midpoint a multiple of 12 lies below q^2. What decides it is the paint just above q, laid by the small composites there (every number in (q, 2q) is prime or has a factor below q)." The "what decides it" sentence is not picked up later in this document.
- f3. Section 17 (L227-235), "OPEN, named": `OneFlipOpen` / `StepOpen`.
- f4. Section 18 (L270-274): "the statement each primorial has to meet is: a twin somewhere on the progression 2 B# k +- 1 with k up to about the square of the previous landing divided by 2 B#."
- f5. Section 20 (L323-325): "for every twin centre t, some j <= t - 3 has t * j a twin centre."
- f6. The seventh link (L301-304): "the multiplicative chain gives half of it free, since a landing built as t = previous times multiplier is factored by construction and certifies the upper member t + 1 at once." No follow-up in this document.
- f7. EXACT items "not yet in the kernel" (L5-7, L347): "5, the lemma and the strike law of 12, the blind-gear laws (locator.md), the field facts of 14, the trade of Part IV b."
- f8. Section 19 wording (L282-288): eight values are listed, the text says "Nine landings settle every machine from 11 to 10^259", and "The first six are in the kernel."
- f9. Section 12 (L113): "kept as the second form"; not used again in this document.
- f10. The greedy form (L339-342): "This is the primorial spiral in its working form." Measured run only; nothing later.
- f11. "the blind-gear laws (locator.md)" appear only in the standing list (L347); section 14 says "no gear is blind on the m-line" (L134-135).
- f12. Measured ranges left as ranges (L348): "11 to 20000; 12 to 20000; 13 to 3001; L(q) of 14 to 20000; 15 to 20011 (margin) and to 2000003 (periods needed); the settle walk of 16 to 2000."

### g. CONSTRUCTION ARGUMENTS

- g1. Section 3 (L28-31): "Inside the window the machine is complete: every composite there has a gear factor at most q (by 2), so no gear above q acts below q^2, and a column of the window that the machine does not strike is a twin. The machine is used at cycle 1 only; to go higher, add gears." PROVED; not stopped.
- g2. Section 4 (L35-37): "a largest pair T would leave the window of any prime above T empty. The whole proof is therefore the window statement". The chain stops at section 13 (L117-119, OPEN).
- g3. Section 5 (L41-42): "No gear above q (3). Nothing above q^2 enters. Squares: one per gear, g^2 for g <= q, each the right member of its column (g^2 = 1 mod 6)."
- g4. Section 6 (L55-60): "the pattern of the gears of S repeats every M and is symmetric about 0, hence about every multiple of M ... so the flip carries the openness of every gear dividing the axis product." PROVED.
- g5. Section 7 (L66-67): "The end of the walk is open to every gear dividing 2A, whatever the intermediate landings were". PROVED.
- g6. Section 9 (L81-82): "The gears dividing 12m need no check: the mirror carries them." PROVED.
- g7. Section 10 (L88-89): "If R(q) is below the window length (q^2 - q)/12, some m with 12m in the window is unstruck, and by 9 the walk lands on a twin." Stops at L117-119: "## 13. The one statement. OPEN".
- g8. Section 11 (L99-101): "Carrying more gears in M buys nothing: a mirror carries only the gears whose primorial stays below q^2/2 (seven gears by q = 3000 against hundreds in the machine); the choice of k does the work at every size."
- g9. Section 12 (L107-111): "(a composite there would need two factors of at least g)"; "so the gears just below g (small r) cannot strike near g^2." Stops at L112-113: "This is the window statement read at the first square above q; it is not used in the chain 6 to 10".
- g10. Section 14 (L130-137): "It is stopped only by a painted run anchored at k_0 spanning the whole zone; nothing else can stop it. On the landing zone the only fields that paint are the multiples rows, one per gear ... the walk lands iff L(q) is below the zone length." Stops at L142-144: "So the one open statement is, in its sharpest form: for every prime q, the first twin above q with midpoint a multiple of 12 lies below q^2."
- g11. Part IV b (L149-156): "Every walk of more than one step spends room in the window on the mirrors it carries, and the trade is exact: candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M), so carried gears and candidates divide the same window ... So the construction is one flip."
- g12. Section 15 teeth law (L178-183): "a gear dividing the mirror never strikes the family at all - it would have to divide 1"; "every other gear h strikes at exactly two periods, k = v and k = -v modulo h, where v inverts the stride 12 g ...: a symmetric pair about k = 0, which is home itself". PROVED.
- g13. Section 15 mirror choice (L192-193): "A larger mirror carries more gear phases but spaces its candidates further apart, so they land past the twins: the trade lemma read on the mirror instead of the walk."
- g14. Section 16(a) (L210-213): "an in-range move exists at every step whose mirror fits ..., a move into the window exists at the last step ..., the spiral base fits for every gear with 2g + 3 <= q ..., and the induction is immediate". PROVED.
- g15. Section 16(b) (L214-217): "a gear coprime to the stride strikes the candidates in two classes of the period ..., n gears strike at most 2n classes ..., so with every visited gear above 2n some period at most 2n gives a candidate open to all of them". Stops at L223-225: "What it cannot do is cover the small gears, and that is the whole of the open statement."
- g16. Section 17 (L229-231): "Nothing in the sixty-four rounds removed it, and the trade above says why: room in the window buys either carried gears or candidates, never both."
- g17. Section 18 (L239-246, L253-255): "So the construction does not need a flip per machine: it needs a sequence of landings whose bands overlap"; "no gear up to B can strike it (`mirror_gear_never_strikes`) - only the gears above B can." Stops at L270-274: "That is the same open content as before - it still asserts twins exist - but it is one statement per primorial instead of one per machine, each with an allowance that grows like the square, and the mirror switches off every gear up to B by construction."
- g18. Section 19 (L302-304): "a landing built as t = previous times multiplier is factored by construction and certifies the upper member t + 1 at once."
- g19. Section 20 (L314-317): "flip about the mirror whose product is t / 2 - the landing's own gear set, every one of them open at t and none able to strike ... A landing t * j with j + 3 <= t meets the chain condition automatically, because t j + 1 < (t - 1)^2 whenever j <= t - 3." Stops at L323-325: "So the whole open content reads, with no machines and no window in it: for every twin centre t, some j <= t - 3 has t * j a twin centre."
- g20. Section 20, self-improving (L334-336): "A gear dividing the landing can never strike its multiples (`landing_gear_never_strikes`), and along a multiplicative chain every gear of a landing divides every later one (`mult_carried_monotone`), so the carried set only grows."

---

## 4. research/proof/proof_skeleton_2026-09-11.md (lines 1-413, whole file)

Title (L1): "The proof by construction: the one document (2026-09-11)". Part V is dated 2026-09-13 (L337).

### a. OBJECTS

- a1. Labels (L4-6): "PROVED (the construction below, or a kernel theorem in proofs/, named), MEASURED (no exceptions over a stated range, no proof), THEORISED (not proved; if true it closes the conjecture)."
- a2. The line and a gear (L16-17): "Take the counting numbers 1, 2, 3, ... in a row: the line. A gear of size g is the rule "strike every g-th number": it strikes g, 2g, 3g, ... and nothing else."
- a3. Slot and column (L25-27): "Pair the survivors as slots (6j - 1, 6j + 1): two numbers at distance 2; call j the slot's column."
- a4. Teeth (L28-29): "A gear g >= 5 strikes column j exactly when g divides 6j - 1 or 6j + 1, i.e. when j = +-6^{-1} mod g: two residues per gear, the gear's teeth."
- a5. Cuts (L41-42): "Set c_1 = 3. Let p_k be the smallest prime at or above c_k, and set c_{k+1} = p_k^2. So the cuts are 3, 9, 121, 16129, 260,467,321, ..."
- a6. Section k (L42-43): "the numbers from c_k up to but not including c_{k+1}: a section runs from a number to about its square."
- a7. Machine k (L44-45): "the set of gears whose sizes are the primes in section k: machine 1 = {3, 5, 7}, machine 2 = {11, ..., 113}, machine 3 = {127, ..., 16127}."
- a8. Home strike and echo (L54-56): "c = 1, n is the gear's own size (a home strike); c > 1, c has a prime factor below p_{k+1}, a gear of machines 1 .. k that already strikes n (an echo)."
- a9. The hand-up (L61-66): "machine k+1 is BUILT from the survivors of machines 1 .. k".
- a10. The step, statement 8 (L77-79): "For every k: the gears of machines 1 .. k leave at least one slot in section k+1 unstruck. ... between every cut and its square there is a twin prime pair."
- a11. 8a, the section form (L97-98).
- a12. 8b, the run form (L100-102): "Let a be the column of the cut, 6a + 1 = p_k^2, and l = (p_{k+1}^2 - p_k^2)/6 the section's length in columns. Let L_a be the number of consecutive columns from a on that are each struck by some gear g <= q. Then 8 <=> L_a < l."
- a13. 8c, the record form, and `F(q)` (L104-106): "Let F(q) be the largest number of consecutive columns anywhere on the line each struck by some gear of {5..q} (the machine's record)."
- a14. 8d, the number form (L112-113): "Every interval of q^2 consecutive numbers contains a slot (n, n+2), n = 5 mod 6, with no prime factor <= q in either member."
- a15. 8e, the finer statement (L114-115): "A twin pair between every pair of consecutive prime squares [p^2, p'^2)."
- a16. Offset-strike law and blind classes (L125-128): "with p^2 = 6a + 1, a gear g strikes column a + i iff p^2 = -6i or 2 - 6i mod g ... a gear can strike offset i for some p only if -6i or 2 - 6i is a square mod g (the blind classes)."
- a17. Core and tail (L132-134): "the gears <= 6L + 1 (the core) decide the pattern; each gear above (the tail) strikes at most one column of the stretch".
- a18. Shifted gears, counter-machine V12 (L148-149): "shifted gears (progressions a + g, a + 2g, ...)".
- a19. Counter-machine V17 (L151-153): "the machine of all primes below p_{k+1} together with the twin primes of section k+1".
- a20. The two-tooth family (L155-160): "keep the gears of the machine and change only their teeth"; kernel `SquareColumn.FamilyBlocked`.
- a21. The monoid M (L161-164): "the monoid M generated by 5 and the primes = 1 mod 6 ... Its strikes are multiples, its gears are its own irreducibles (hand-up), its sections lie between irreducible squares".
- a22. The three axioms (L165-166): "dilation, the finite fold 2, 3, the hand-up".
- a23. The nesting (L170-172): "the struck set is the disjoint union over gears g of the dilates g . R_g, R_g the open survivors of the machine below g".
- a24. The thinned set (L181-182): "thin the primes by exactly the twin lowers."
- a25. Transparent monoid (L185-186): "Every two-class monoid is transparent: 8 holds on it iff its generators keep a twin lower in the section".
- a26. Phase vector (L240): "(x mod g)".
- a27. The parity twin (L244): "O^- = the open columns whose members have Liouville product -1."
- a28. The three faces (L228, L258, L263): "The length face: F(q) < q^2/6 (form 8c)", "The count face", "The position face (the finer statement 8e only)".
- a29. The fields, "the owner's decomposition" (L273-274): "Split the hits by the striker's kind: field 1 the primes, field j the products of exactly j primes >= 5, the square field the diagonal of field 2."
- a30. The fields construction programme (L295-297): "a statement list (A the prime field, B the square field, C field 2, D fields j >= 3, E the relations, F the union)".
- a31. The (1, 1) cell (L300-302): "the correction terms are the joint distribution of the field indices of a column's two members; the twin is its (1, 1) cell".
- a32. Tail pins (L318-320): "the strikes g x m of the section with m a small prime".
- a33. The window statement, "the owner's boxing" (L339-340): "If for every prime q the window (q, q^2] holds a twin".
- a34. Mirror axis and flip (L351-354): "A mirror axis is a multiple of the product M of a set S of gears containing 2 and 3 ... A flip about the axis k M sends the column (n, n+2) to (2kM - n - 2, 2kM - n) and carries the openness of every gear dividing 2kM."
- a35. Kill rule (L358-360): "a killed column carries its killer onto the gear pair containing it, on the matching side."
- a36. Landing family (L364-365): "From home (-1, 1), open to every gear, every walk ends on a column (2A - 1, 2A + 1), A a multiple of 6".
- a37. The locator (L372-374): "A = k M with M the product of a small gear set S (2, 3 or 2, 3, 5); k the smallest value with the landing in the window whose class avoids the two teeth of every remaining gear. One flip from home."
- a38. The direct construction (L380-383): "g the first prime above sqrt q, i the smallest offset such that no gear h below g strikes ..., landing (g^2 + 6i - 2, g^2 + 6i)".
- a39. Blind gears (L390-391): "gears with neither a residue never strike that offset (blind gears ...)".
- a40. The m-line and `R(q)` (L396-399): "landing family (12m - 1, 12m + 1), gear h painting m = -+12^-1 mod h"; "Let R(q) be the longest run of painted m below q^2 / 12 (the record on the m-line)."

### b. EXACT LAWS

- b1. Section 2 (L23-30): the fold and the teeth. "[PROVED by the check; kernel TopMachine.strikesR_iff]".
- b2. Section 3 (L34-37): "Take a number n and a prime P with n < P^2. If no prime below P strikes n, then n is prime." "[PROVED; kernel OneStepE.blocked_iff_sqrt, CoreLeftover.twin_of_rough for a slot]".
- b3. Section 4 (L45-47): "Every prime above 2 belongs to exactly one machine". "[construction; kernel MachineStack.stack_eq_primesLE, cut_mono_le]".
- b4. Section 5 (L56-59): "inside section k+1 the machines above k add nothing except their own sizes". "[PROVED; kernel OneStepE.new_iff, MachineStack.exhaust_home_or_echo, MachineStack.stack_open_iff_twin]".
- b5. Section 6 (L63-67): the hand-up. "[PROVED, an identity of the construction; verified with 0 mismatches at 16 sections to q = 23]".
- b6. Section 7 (L71-73): eight twin pairs in [9, 121). "[PROVED by inspection]".
- b7. Section 8 (L77-81): THEORISED. "[MEASURED: every section along the chain from 3 to c_5 = 260,467,321, and along every chain from every base to 23; PROVED at three links, see Part III.4]".
- b8. Section 9 (L85-88): "[PROVED given 8]".
- b9. 8a (L97-99): "[8 <=> 8a by 2 and 5]".
- b10. 8b (L100-103): "[PROVED; kernel SquareColumn.twin_in_section_iff_L_lt, L_lt_iff]".
- b11. 8c (L104-111): "the uniform statement F(q) < q^2/6 for every prime q gives 8 at every link. [PROVED; kernel SquareColumn.section_twin_of_unstruck, section_twin_of_record, section_twin_of_record_W ...]".
- b12. 8e (L114-116): "measured true for every prime to 10^7 (research/proof/frontier_floor_1e7.md)".
- b13. Offset-strike law (L125-129): "[PROVED; kernel SquareColumn.offset_strike, offset_strike_modEq, blind_class, strikesZ_iff_root; no hypothesis on p or g beyond p^2 = 6a + 1]".
- b14. Two-prime lemma (L130-131): "a number below t^3 with no prime factor <= t is a prime or a product of exactly two primes above t. [PROVED, kernel CoreLeftover.primeOrSemiprime_of_rough_lt_cube]".
- b15. Core / tail split (L132-135): "[PROVED, kernel TopMachineRecord.loaded_record_rule, CoreLeftover.leftover_eq_card_twins]".
- b16. Depth law (L136-137): "a core-open column below (6L + 1)^2 is a twin. [PROVED, kernel CoreLeftover.twin_of_rough]".
- b17. Record as exact cover (L138-139): "F(q) is the largest L such that L consecutive columns are covered by one phase per gear. [PROVED, law register W16]".
- b18. Parity law (L140-142): "for a machine whose every gear exceeds 2m + 1 (m gears): F = 2m - (m mod 2). [PROVED, kernel TopMachineCrt.parity_law]".
- b19. Mex form (L143-144): "[PROVED, kernel TopMachineWalk.mex_form; research/proof/next_gap_closed_form.md]".
- b20. V12 (L148-150): "776 of the 1,226 gears below 10^4 strike the first 60 cycles at q = 5". "[PROVED by construction, V12]".
- b21. V17 (L151-154): "[PROVED by construction, V17]".
- b22. Two-tooth family for 8e (L155-160): "at p = 17, 29 and every cut 37..53 some two-tooth machine strikes the whole interval between consecutive prime squares; at 7, 11, 13, 19, 23, 31 none does." "[PROVED by construction, first_realisation.md; ... kernel SquareColumn.FamilyBlocked, real_teeth, blockedZ_eq_family]".
- b23. Monoid counter-machine (L161-169): "8 fails on it: [25, 961) has 20 columns with both members in M and no twin irreducibles." "[PROVED by construction]".
- b24. Nesting identity (L170-172): "(origin_mechanic.md D3, proved exact) ... (0 mismatches over 198,798 members in 19 sections)".
- b25. Strike quotient fact (L176-177): "every strike in a real section is n = g_0 m with 5 <= g_0 <= sqrt(n) <= m and m a survivor (0 violations at seven cuts)".
- b26. Thinned set (L181-187): "its monoid kills every section (361 of 361 finer sections, all three construction sections). Every two-class monoid is transparent: 8 holds on it iff its generators keep a twin lower in the section (proved, 0 mismatches over 7,309 sections)." "[PROVED by construction]" (L192).
- b27. The counts (L199-205): "[MEASURED, research/proof/core_leftover.md, dead_branches_reopened_4.md, leftover_depth.md]"; "min K_L = 0 exactly when the core's own record reaches L (S12)".
- b28. Three proved links (L209-215): "At exactly three links, by 8c and the certified records": q = 7 (F 5, l 20), q = 23 (F 34, l 140), q = 47 (F 118, l 468).
- b29. Record ratios (L223-225): "(6F/q^2): 0.39, 0.37, 0.42, 0.39, 0.31, 0.36, 0.39, 0.33, 0.33, 0.32, 0.31 at q = 13 ... 53, and 0.28..0.31 at 59 (F(59) in [161, 178])."
- b30. LF1/LF2 (L240-243): "F(q) is the record of a fixed-separation two-tooth family; the real teeth add one thing, the separation 2k_g = 3^{-1} mod g, worth a factor 1.3-1.8 in length over free classes (A072753 against F - 1: 60/33 ... 236/144), never an exponent. [PROVED, LF1/LF2]".
- b31. LF3, the parity twin (L244-249): "(0 of 1,326 cells above 3 sd at q = 23..53) ... [PROVED, LF3, with the measurement]".
- b32. (L254-255): "Any uniform bound F(q) <= C q^2 with C < 1/6 already implies twin primes".
- b33. Position face facts (L265-268): "at 7 of 11 certified cuts, e.g. p = 41: 28 columns against F = 91"; "8e <=> the run through the square column is shorter than the interval".
- b34. Fields facts (L274-290): "every field is the primes dilated (F_j intersect 5S = 5 . F_{j-1}) ...; no field is periodic though the overlay is; field j hits a right member iff its class -1 factor count is even; ... the square field is empty in every finer section and equals the cuts of the construction." "[PROVED facts, kernel proofs/Fields.lean round 42: field_one_iff_prime_ge_five, prime_field_never_kills, square_right_only, square_column_unique, squares_cannot_cover_W, class_rule, class_rule_field, mirror_law, mirror_law_columns, mirror_dilate, field_dilate, field_succ_eq_union, overlay_iff_composite, twin_iff_not_hits_overlay, blocked_iff_hits_overlay; MEASURED symmetry; the obstruction by construction]".
- b35. Walls of the window (L343-347): "no gear above q strikes below q^2 (3); nothing above q^2 enters; the squares are one per gear ...; the composites have order at most floor(2 log_5 q) (... exact at 18 machines to 401)".
- b36. V.1 (L351-360): composition "(exact, 3000 random walks, 0 violations)"; kill rule "(0 violations, 3291 instances at 101)". "[EXACT; kernel proofs/MirrorWalk.lean: flip_carries (the axis rule), walk_eq (the composition law), openTo_walk_iff (what a walk carries), walk_home_odd / walk_home_even (the landing family); the kill rule measured, not yet formalised]".
- b37. V.2 (L364-368): "[EXACT; kernel MirrorWalk.landing_twin via SquareColumn.section_twin_of_unstruck; the carried gears MirrorWalk.not_dvd_landing_of_dvd_axis, landing_open_of_dvd]".
- b38. V.3 locator (L372-378): "Machines 11 to 20000: every machine lands on a twin (2258 of 2258, S = {2, 3} and {2, 3, 5})". "[MEASURED to 20000; the landing is a twin by V.2 whenever k exists]".
- b39. V.3 direct construction (L380-386): strike law "exact, 45,150 checks"; "(8194 columns to g = 1500, 0 exceptions); 2258 of 2258 machines to 20000, offset at most 27 columns". "[EXACT lemma; MEASURED existence]".
- b40. V.3 offset laws (L388-392): "the column at a fixed offset i after any square is open to 5 for every g iff i = 0, 2 mod 5, to 7 iff i = 3, 5 mod 7, to g for g > 6i; ... blind gears, a quarter of the gears at every offset, count (h-1)/4, (h-3)/4, (h-5)/4 by h mod 8, exact".
- b41. V.4 (L396-404): "Exact to q = 3001: R(q) = 4, 13, 43, 80, 191, 278 ..."; "[THEORISED: the record below the window for every q; the implication is in the kernel: MirrorWalk.walk_lands_of_record ...]".

### c. UNEXPLAINED REGULARITIES

- c1. Step 8 (L79-81): measured at "every section along the chain from 3 to c_5 = 260,467,321, and along every chain from every base to 23"; THEORISED.
- c2. 8e (L115-116): "measured true for every prime to 10^7".
- c3. Record ratio (L223-225): 6F/q^2 between 0.28 and 0.42 at q = 13..59, "Falling."
- c4. Two-tooth family (L156-157): "at p = 17, 29 and every cut 37..53 some two-tooth machine strikes the whole interval ...; at 7, 11, 13, 19, 23, 31 none does." No reason given for which cuts.
- c5. Leftover extreme value (L199-201): "(z about -4.5), the same for real phases, random phases and integer gear sets".
- c6. The band deviation (L203-204): "the one band deviation (base 3, 400-450 slots) has no counterpart on five other sections."
- c7. Real-teeth factor (L242-243): "a factor 1.3-1.8 in length over free classes".
- c8. Record runs far above the origin (L252-253): "x / L >= 384,679 at m23, 10^9 at m37".
- c9. Mirror symmetry growth (L281-283): "pairs per axis 2, 47, 110,944 along the chain from 3"; described as "the pairing of the primes about 6m with the twin as its innermost radius"; "MEASURED symmetry" (L290).
- c10. Locator (L374-375): "2258 of 2258", "the landing sits just above q".
- c11. Direct construction (L384-385): "offset at most 27 columns".
- c12. Kill rule (L358-360): "0 violations, 3291 instances at 101", "measured, not yet formalised".
- c13. m-line record against the window (L400-402): `R(q)` = 4 ... 278 against window lengths 9 ... 750250.
- c14. Position face (L265-267): "the first run of a given length has no floor (at p = 29 it lies below the square)".

### d. OWNER'S WORDS

- d1. The nesting (L170-175), reported, not quoted verbatim: "so the pattern at the origin is built of scaled copies of the lower patterns, as the owner said". Followed through: yes ("origin_mechanic.md D3, proved exact", "0 mismatches over 198,798 members in 19 sections"). What happened: "but the union is the same set however it is labelled, so the nesting forbids no cover that the real teeth do not already forbid. It is a fact of the construction, not a constraint." A further use is recorded at L176-180 ("Where it is a different tool: ...").
- d2. The fields (L271-274): "The fields (the owner's decomposition; research/proof/fields.md)": "Split the hits by the striker's kind: field 1 the primes, field j the products of exactly j primes >= 5, the square field the diagonal of field 2." Followed through: yes, proved facts in kernel `proofs/Fields.lean` round 42 (L286-290). What happened: "The split is the one a sieve cannot make: the fields are the Omega-strata of the overlay, the sieve sees only the overlay, the column sign of IV.1 is the parity of the field-index sum, and a partition of the struck set does not see its complement. ROOT." (L283-286)
- d3. The fields construction (L294-302): "The owner's instruction: break each striking part into its own field, prove each field's behaviour, then the relationships bit by bit." Followed through: yes, as "a statement list (A ... F), each statement PROVED with a kernel name, PROVABLE with its method, MEASURED, or OPEN." What happened: "Carried through, it lands the whole difficulty in one object: the union's coverage of a section is inclusion-exclusion over the fields, every single-field term is a count, every relation is an identity, and the correction terms are the joint distribution of the field indices of a column's two members; the twin is its (1, 1) cell, and step 8 is that the cell is never empty on a section (F5). The next steps are listed there in proof order."
- d4. The boxing (L339-342): "The owner's boxing of the proof (2026-09-13), adopted as the frame: the window statement alone suffices. If for every prime q the window (q, q^2] holds a twin, then twins are infinite ... No layers, cycles or lookahead are needed." Followed through: yes, "adopted as the frame"; Part V is built on it; V.5: "Proved or exact: the frame (window statement suffices)" (L408). The open statement after it is V.4 (L411-413).

### e. CLOSINGS

- e1. Counting alone (L148-150). Class (ii), by a built counter-machine, instance quoted: "shifted gears (progressions a + g, a + 2g, ...) can strike every slot of a section (776 of the 1,226 gears below 10^4 strike the first 60 cycles at q = 5). Any argument using only how many numbers each gear strikes applies to them. [PROVED by construction, V12]".
- e2. Multiples alone (L151-154). Class (ii): "the machine of all primes below p_{k+1} together with the twin primes of section k+1 strikes multiples, has the divisor property, obeys every law on record, and leaves no open slot. ... [PROVED by construction, V17]".
- e3. The gear set alone, for 8e (L155-160). Class (ii) with instances: "at p = 17, 29 and every cut 37..53 some two-tooth machine strikes the whole interval between consecutive prime squares".
- e4. Dilation, hand-up and the square-root rule without the finite fold (L161-169). Class (ii) with instance: "8 fails on it: [25, 961) has 20 columns with both members in M and no twin irreducibles."
- e5. The nesting as a constraint (L172-175), an owner's idea (d1). The closing sentence: "but the union is the same set however it is labelled, so the nesting forbids no cover that the real teeth do not already forbid. It is a fact of the construction, not a constraint." No refuting instance is quoted for the closing sentence; the cited item (origin_mechanic.md D3) is the identity itself. Nearest class (ii).
- e6. The gear set alone, in full (L181-192). Class (ii) with instance: "its monoid kills every section (361 of 361 finer sections, all three construction sections) ... So no property of the gear set is the missing axiom."
- e7. "III.3 The counts, all closed" (L197-205). Class (iv): "The core's leftover on a stretch of the section's record length is an extreme value of a count (z about -4.5), the same for real phases, random phases and integer gear sets".
- e8. A fourth proved link (L217): "No fourth link: link 2 of base 3 needs F({5..113}) < 2688 and no record is certified past 59." Reason given; none of classes (i)-(iv).
- e9. Larger q (L225-226): "Testing larger q cannot prove anything: the proof is a closed-form statement from proven mechanics". Closed by statement.
- e10. The length face (L230-256). Class (iii), outside names: "Iwaniec 1978", "the dimension-2 sieve's sifting limit is 4.2665", "Ziller-Morack Conjecture 6", "Erdos-Rankin / Ford-Green-Konyagin-Maynard-Tao type"; "The gap between exponent 2 and 4.27 is the parity barrier in covering form."; "the band between exponent 2 and 4.27 is open and sieve-unreachable." Together with class (ii): "Answered (research/proof/length_face.md, ROOT, the parity twin built)"; "at every cut a set with the same sieve inputs violates F < q^2/6 by at least the section's length: no argument from those inputs can prove the target. [PROVED, LF3, with the measurement]".
- e11. The count face (L258-261). Class (iv): "Every count on record (density, leftover, supply, the signed census) is matched by a machine with no open slot (III.2, III.3). A proof cannot be a count."
- e12. The position face / 8e (L263-269; L114). "(8e, the finer statement, SUFFICIENT, NOT NEEDED)"; "ROOT for 8e. Not needed for 8." Reason given: not needed; "the gear set alone cannot give it (III.2)".
- e13. The fields, the owner's decomposition (L283-286). Class (iii): "The split is the one a sieve cannot make: the fields are the Omega-strata of the overlay, the sieve sees only the overlay, the column sign of IV.1 is the parity of the field-index sum, and a partition of the struck set does not see its complement. ROOT." No refuting instance; tagged "[... the obstruction by construction]" (L290).
- e14. The fields construction programme (L297-302). Classes (iv) and (iii) in the document's wording: "every single-field term is a count, every relation is an identity ... step 8 is that the cell is never empty on a section (F5)." The line is not ended: "The next steps are listed there in proof order."
- e15. (L325) "The teeth, the classes and the gear set are exhausted." Basis: e3, e4, e6.
- e16. (L332-333) "Nothing on record turns that into a bound of exponent 2." Stop line of the offset-strike law as a route.
- e17. Parity law (L141-142). Class (ii): "The primes never satisfy the hypothesis (2, 3, 5, 7 are gears)."
- e18. Carrying more gears in the mirror (L375-377): "Carrying more gears in S buys nothing: the mirror can carry only the gears whose primorial stays below q^2 / 2 (seven gears by q = 3000 against hundreds in the machine)".
- e19. Stepwise tracking (L357-358). Class (i): "stepwise tracking undercounts: 42 k_2 - 30 k_1 = 66 carries 11 though neither axis does".
- e20. Layers, cycles, lookahead (L342): "No layers, cycles or lookahead are needed." Reason: the window statement alone suffices (owner's boxing, d4).
- e21. V.4 / V.5 (L402-403, L411-413). Class (iii): "This is 8 in run form (8b, 8c) on the m-line"; "which is 8b in the walk's coordinates. Nothing else about the walk is open."

### f. LOOSE ENDS

- f1. (L318-320) "The one construct named and not yet excluded: a non-count use of the tail pins, the strikes g x m of the section with m a small prime, which the origin forces (below g^3 every quotient is prime) and height does not." Not picked up in this document.
- f2. (L176-180) "Where it is a different tool: every strike in a real section is n = g_0 m with 5 <= g_0 <= sqrt(n) <= m and m a survivor (0 violations at seven cuts), which the tooth-family killers (4 to 156 phantom strikes per section) and V17 (quotient 1) violate; the smallest section the real teeth hold while free classes kill it is the finer section at p = 17, columns 49 to 59, where 13 and 17 are pinned to 13 x 23, 13 x 25, 17 x 19." Not picked up beyond f1.
- f3. (L309-313, L323-325) "what would close 8 is a mechanic of the origin: a reason, built from the construction, that the primes below p_{k+1} cannot strike every column between p_k^2 and p_{k+1}^2 ... and not a count"; "it must use that the line is complete, every survivor of the fold being a gear or a multiple of a smaller gear, at phase zero, in a way that is neither a free-phase cover nor a count."
- f4. (L327-333) "A closed-form statement of the form "the machine {5..q} with its real teeth cannot cover q^2/6 consecutive columns, because ..." ... Nothing on record turns that into a bound of exponent 2."
- f5. (L302) Fields construction: "The next steps are listed there in proof order." (in `research/proof/fields_construction.md`); "step 8 is that the cell is never empty on a section (F5)".
- f6. (L217) "no record is certified past 59"; (L224-225) "F(59) in [161, 178]".
- f7. (L360) "the kill rule measured, not yet formalised".
- f8. (L75-81) Step 8, THEORISED.
- f9. (L404, L411-413) V.4, THEORISED: "the record on the m-line stays below the window for every q".
- f10. (L160, L193-195) The sentence fragment "For 8 itself" ends L160 and is completed only at L193-195: "For 8 itself (sections of q^2/6 columns) the same question is the free-phase record h_2 against the square, Part IV.1."
- f11. (L203-204) "the one band deviation (base 3, 400-450 slots) has no counterpart on five other sections."
- f12. (L190-192) "The classes are invisible to the column cover, and the fold's own sign, n mod 3, is sieve-visible; the invisible part of Liouville is the count of class +1 factors." Stated; not followed in this document.
- f13. (L255-256) "The phase-zero instance of the missing lemma is "a twin prime pair in (q, q^2 + 1]" for every prime q."
- f14. (L269) Position face: "ROOT for 8e. Not needed for 8."
- f15. (L233-234) "Ziller-Morack Conjecture 6, h_2 < p_n^2 - p_n, open, measured true to p_n = 73".

### g. CONSTRUCTION ARGUMENTS

- g1. Section 1 (L18-19): "a prime p is struck by no gear of size below p, and by its own gear at p."
- g2. Section 2 (L23-26): "check one strip of six ...: gear 2 takes the even ones, gear 3 takes 6j and 6j+3, and 6j+1 and 6j+5 = 6(j+1) - 1 survive".
- g3. Section 3 (L34-36): "if n were composite, n = a x b with 1 < a <= b, then a x a <= n < P^2 so a < P, and the smallest prime factor of a is below P and strikes n. Contradiction."
- g4. Section 4 (L45-46): "Every prime above 2 belongs to exactly one machine, because the sections tile the line from 3 on."
- g5. Section 5 (L53-58): "Then c = n / p < p_{k+1}^2 / p_{k+1} = p_{k+1}. Two cases ... So inside section k+1 the machines above k add nothing except their own sizes, and a slot in section k+1 left unstruck by machines 1 .. k has both members prime".
- g6. Section 6 (L63-66): "So machine k+1 is BUILT from the survivors of machines 1 .. k".
- g7. Sections 7-9 (L71-88): base, step, conclusion. The chain stops at L75-77: "## 8. The step (THEORISED) For every k: the gears of machines 1 .. k leave at least one slot in section k+1 unstruck."
- g8. 8c (L106-108): "If F(q) < l then 8 holds at that link, since the section is a stretch of l columns and no stretch longer than F(q) is fully struck." Stops at L217: "No fourth link: ... no record is certified past 59."
- g9. Offset-strike law (L125-127): "So near a square every strike is a statement about p^2 mod g, and a gear can strike offset i for some p only if -6i or 2 - 6i is a square mod g". Stops at L329-333: "every strike is a divisibility of 6j +- 1, so a fully struck run of L columns is an interval of 6L numbers in which every number = +-1 mod 6 has a prime factor <= q. Nothing on record turns that into a bound of exponent 2."
- g10. Core / tail (L132-135): "each gear above (the tail) strikes at most one column of the stretch, and every tail strike on a core-open column is a product of two tail primes."
- g11. Parity law (L140-142). Stops at: "The primes never satisfy the hypothesis (2, 3, 5, 7 are gears)."
- g12. V17 (L153-154): "What excludes it is only 4: a machine's gears are the primes of its own section."
- g13. The three axioms (L165-169): "So the three axioms that make the real machine (dilation, the finite fold 2, 3, the hand-up) are each necessary; each of the three counter-machines breaks exactly one. The finite fold enters the construction only through 2, the strike-class law, which is the sieve's input, and the sieve's input is insufficient at the origin (the parity twin, IV.1)."
- g14. The nesting (L170-175): "the struck set is the disjoint union over gears g of the dilates g . R_g ..., so the pattern at the origin is built of scaled copies of the lower patterns, as the owner said". Stops at L173-175: "but the union is the same set however it is labelled, so the nesting forbids no cover that the real teeth do not already forbid. It is a fact of the construction, not a constraint."
- g15. The thinning (L187-190): "What the thinning breaks, in the integers, is the line: (101, 103) is open under it and 101 is not a gear. The axiom is 2's first half, that every survivor of the fold is on the line, a gear or a multiple of a smaller gear."
- g16. Phase vector (L240-243): "The strike pattern on a stretch depends only on the phase vector (x mod g) and every vector occurs, so F(q) is the record of a fixed-separation two-tooth family; the real teeth add one thing, the separation 2k_g = 3^{-1} mod g, ... never an exponent."
- g17. Parity twin (L244-249): "It is empty below (q'^2 - 1)/6 > q^2/6 (a rough number below q'^2 is prime, and two primes have product sign +1) ... So at every cut a set with the same sieve inputs violates F < q^2/6 by at least the section's length: no argument from those inputs can prove the target."
- g18. The origin (L250-253): "Where the real teeth DO break the sign symmetry: exactly one place, the origin, below q'^2, where the open columns are twins (Liouville +1 forced). Every section of the construction sits there ...; every record run sits far above it ..., where multiplicativity is invisible inside the stretch."
- g19. Fields (L274-286): "every field is the primes dilated (F_j intersect 5S = 5 . F_{j-1}), so no field has a location rule the primes lack". Stops at L285-286: "a partition of the struck set does not see its complement. ROOT."
- g20. Fields construction (L297-302): "the union's coverage of a section is inclusion-exclusion over the fields, every single-field term is a count, every relation is an identity, and the correction terms are the joint distribution of the field indices of a column's two members; the twin is its (1, 1) cell, and step 8 is that the cell is never empty on a section (F5)." This is the stop line of the programme as stated here.
- g21. IV.4 (L306-314): "the one place where the real teeth are not a free two-tooth choice is the origin: below q'^2 every open column is a twin, the sign symmetry is broken there and nowhere else, and that is exactly where every section sits. So what would close 8 is a mechanic of the origin ... The counter-machines of III.2 say the reason must also use that the gears are the survivors of the sections below (the hand-up, 6)." Stops at L325: "The teeth, the classes and the gear set are exhausted."
- g22. Tail pins (L318-320): "which the origin forces (below g^3 every quotient is prime) and height does not." Not continued.
- g23. The frame (L340-342): "a largest twin T would leave the window of any prime above T empty) and step 8 follows (the section from a cut c to P^2 lies inside the window of machine P, P >= c)."
- g24. Walls of the window (L343-347): "no gear above q strikes below q^2 (3); nothing above q^2 enters; the squares are one per gear, g^2 the top of gear g's layer".
- g25. V.1 (L351-358): "the pattern of the gears in S has period M and is symmetric about 0, hence about every multiple of M"; "the end is certified for exactly the gears dividing A, whatever the intermediate landings were".
- g26. V.2 (L365-368): "a column in the window (q, q^2] that no gear up to q strikes is a twin. So a landing in the window whose remaining gears (those not dividing A) all miss it is a twin."
- g27. V.3 (L375-377, L385-386): "the mirror can carry only the gears whose primorial stays below q^2 / 2"; "The gears below g are exactly the gears up to sqrt q: the sub-machine locates the twin of the machine."
- g28. V.3 offset laws (L388-391): "any other gear strikes it only from the square-root classes of -(6i - 2) and -6i mod h; gears with neither a residue never strike that offset".
- g29. V.4 (L396-404): "The walk terminates for q whenever R(q) is below the window length (q^2 - q) / 12." Stops at L404: "[THEORISED: the record below the window for every q ...]".

---

## 5. research/proof/proof_skeleton_history.md (lines 1-268, whole file)

Title (L1): "The proof by construction, as it stands (2026-09-07, rewritten as a construction)". Dated
updates: section 12 "Update of 2026-09-09" (L124), section 13 "Update of 2026-09-11" (L140), section 14
"(the first-realisation lane)" (L178), section 15 "(manager, 2026-09-11)" (L198), section 16
"Correction (manager, 2026-09-11, 17:40)" (L224).

### a. OBJECTS

- a1. Labels (L4-6): "PROVED (the construction below, or a kernel proof on record), MEASURED (no exceptions over a stated range, no proof), THEORISED (not proved; if true it closes the conjecture)."
- a2. The line and a gear (L10-11): "A gear of size g is the rule "strike every g-th number": it strikes g, 2g, 3g, ... and nothing else."
- a3. Slots (L19-20): "Pair the survivors as slots (6j - 1, 6j + 1): two numbers at distance 2."
- a4. Cuts, sections, machines (L31-34): "Set c_1 = 3. Let p_k be the smallest prime at or above c_k, and set c_{k+1} = p_k^2. ... Section k is the numbers from c_k up to but not including c_{k+1}. Machine k is the set of gears whose sizes are the primes in section k".
- a5. Home strike (L44): "n is the gear's own size. Call that a home strike: the gear striking itself."
- a6. Echo (L45-46): "Call that an echo: a strike on a number a lower machine already struck."
- a7. The hand-up (L53-56): "machine k+1 is BUILT from the survivors of machines 1 .. k".
- a8. The step 8 (L69-71): "For every k: the gears of machines 1 .. k leave at least one slot in section k+1 unstruck."
- a9. Shifted gears (L83-84): "each gear of machines 1 .. k were allowed to strike a shifted progression (a + g, a + 2g, ...) instead of its multiples."
- a10. The divisor property (L89-91): "if n is struck, every multiple of n is struck; if n is unstruck, every divisor of n is unstruck [PROVED, V14: this is the whole content of phase zero]".
- a11. The V17 machine (L91-93): "the machine whose gears are all primes below p_{k+1} together with the twin primes of section k+1 themselves."
- a12. What is missing (L101-102): "A property of the survivor set of a section that (a) is carried to the next section when the cut is squared, (b) is not a count, and (c) forces two survivors at distance 2."
- a13. 11a, the twin-gear collision (L107-109): "Two gears at distance 2 strike the same slot earlier than any other pair (at (g + 4)/3 in the folded coordinate; deficit growing by exactly 4 per common period; PROVED, ArcFloor)."
- a14. 11b, the invariant (L113-116): "The property that separates a generated survivor set from an arbitrary set of primes with the divisor property, on one section, is the invariant."
- a15. The parity-defined set (L116-117): "(numbers with an even number of prime factors)".
- a16. The core's leftover and `K_L` (L128-133): "over every stretch of the section's record length, the core's leftover"; "min K_L".
- a17. The exact finish (L134-135): "among the core's leftover slots on a stretch, at least one is a twin."
- a18. The record `F(p)` (L147-148): "the machine {5..p} has a certified longest fully struck run F(p) somewhere in its period."
- a19. A word's realisation (L174-176): "a word is realised exactly on a set of residue classes of the column modulo the gears it uses, and its first realisation is the least column in that set."
- a20. `L_a(p)`, `l_p`, `L_1(p)` (L180-181, L195): "the fully struck run THROUGH the square column p^2 / 6 is shorter than the section, L_a(p) < l_p"; "L_1(p), the run through the square column".
- a21. The tooth family (L189-190): "keep the gears of machine k and change only their teeth (the two residues each gear strikes)."
- a22. The offset strike at the square (L200-204): "A gear g strikes the column a + i, at offset i from the square, iff ... p^2 = -6i (mod g) or p^2 = 2 - 6i (mod g)."
- a23. Blind classes (L206-208): "g can strike offset i for SOME prime p only if -6i or 2 - 6i is a square mod g (the blind classes of R4.d.i.a)".
- a24. `K_p` (L215-217): "the set of residue vectors (p mod g)_{g <= p} that cover every offset; step 8 at the cut p says the prime p's own vector is not in K_p."
- a25. The finer statement (L231-232): "a twin between every pair of consecutive prime squares".
- a26. The three faces (L266-268): "length (the record below the square ...), count (the leftover; the parity object), and, for the finer statement only, position (the run through the square column; the teeth)."

### b. EXACT LAWS

- b1. Section 2 (L17-21): the fold. "[PROVED by the check]".
- b2. Section 3 (L25-27): the square-root rule. "[PROVED]".
- b3. Section 5 (L47-49): "[PROVED here; also kernel-checked as OneStepE.new_iff and MachineStack.exhaust_home_or_echo]".
- b4. Section 6 (L53-57): "[PROVED, an identity of the construction; verified with 0 mismatches at 16 sections to q = 23]".
- b5. Section 7 (L61-65): "[PROVED for machine 1 by inspection; MEASURED beyond]": "Every section computed along this chain (to c_5 = 260,467,321) and along every chain from every base to q = 23 holds at least one."
- b6. Section 8 (L67-71): THEORISED.
- b7. Section 9 (L75-78): "[PROVED given 8]".
- b8. V12 (L83-87): "776 of the 1,226 gears below 10^4 suffice for the first 60 cycles of a section at q = 5 [PROVED by construction, V12]".
- b9. V14 (L89-91): the divisor property. "[PROVED, V14: this is the whole content of phase zero]".
- b10. V17 (L91-94): "[PROVED by construction, V17]".
- b11. Counts that carry (L103-104): "every machine removes half the numbers and a quarter of the slots that reach it [PROVED as Mertens; measured to q = 23]".
- b12. ArcFloor (L107-109): "at (g + 4)/3 in the folded coordinate; deficit growing by exactly 4 per common period; PROVED, ArcFloor".
- b13. Signed census (L117-118): "the signed slot census is 0.1% of the slots against an 8% twin share, MEASURED".
- b14. 11a measured (L126-127): "twin-gear collisions waste 0.6 to 11% of a pair's strikes, mostly in (5, 7)".
- b15. Core leftover (L128-131): "the core's leftover behaves like an extreme value of a count (z about -4.5), the same for the real phases, random phases and integer gear sets; ... supply never binds." Measured.
- b16. S12 (L133): "min K_L = 0 exactly while the core's own longest fully-covered run reaches L (S12, exact)."
- b17. Section against record (L151-161): table at cuts 17, 29, 37, 41, 43, 47, 53 (section / record 0.67, 0.47, 0.59, 0.31, 0.58, 0.85, 0.77); "At 7 of the 11 cuts from 13 to 53 the machine CAN strike a run longer than the whole section".
- b18. Longest twin gap inside (L162-164): "28 slots on the window to 59^2 at p = 53, engine_laws_m37.md U5; the ratio section / longest gap inside stays above 4.6 to 10^7, frontier_floor_1e7.md".
- b19. Position form (L180-184): "8 holds at the cut p iff the fully struck run THROUGH the square column p^2 / 6 is shorter than the section, L_a(p) < l_p. ... (... 0 exceptions to 10^7; ratio L_a / l_p between 0.05 and 0.375 at p = 11..53). [PROVED equivalence; the inequality MEASURED]".
- b20. No floor (L185-187): "at p = 29 the machine's first run of the section's length lies below the square (columns 111..134; the square column is 140)".
- b21. Tooth family (L189-191, L217): "At p = 17, 29 and every cut from 37 to 53 some such machine strikes the whole section; at 7, 11, 13, 19, 23, 31 none does."; "The family fractions of section 14 (1% at 17, 0.3% at 29)".
- b22. Offset-strike law (L200-209): "it strikes offset i for THIS p iff p lies in one of at most four classes mod g, p = +-sqrt(-6i) or +-sqrt(2 - 6i)." Status: "Formalisation of this section is in progress (proofs/SquareColumn.lean ...)" (L220-222).
- b23. Exact form of step 8 at the square (L214-215): "the section is fully struck iff for every offset 0 <= i < l_p some gear g <= p has p^2 in {-6i, 2 - 6i} mod g."
- b24. Record table (L241-252): q = 13, 23, 31, 41, 47, 53, 59 with 6F/q^2 = 0.39, 0.39, 0.36, 0.33, 0.32, 0.31, 0.28..0.31; "This proves 8 at three links (base 3, 5, 7, link 1: q = 7, 23, 47), and at no other".
- b25. Two-tooth reach (L260-262): "the two-tooth families killed 60 to 112 columns with the gears up to 53; the section at q = 53 has 468."

### c. UNEXPLAINED REGULARITIES

- c1. (L63-65) Every section computed "(to c_5 = 260,467,321) and along every chain from every base to q = 23 holds at least one."
- c2. (L161-162) "At 7 of the 11 cuts from 13 to 53 the machine CAN strike a run longer than the whole section; it does so elsewhere in its period, never inside the section."
- c3. (L163-164) "the ratio section / longest gap inside stays above 4.6 to 10^7".
- c4. (L182-183) `L_a < l_p`: "0 exceptions to 10^7; ratio L_a / l_p between 0.05 and 0.375 at p = 11..53".
- c5. (L190-191) Which cuts a two-tooth machine can cover: "At p = 17, 29 and every cut from 37 to 53 ...; at 7, 11, 13, 19, 23, 31 none does."
- c6. (L218-220) "the question is whether a prime's vector can ever lie in K_p, and nothing on the record says why not beyond the count (0 exceptions to 10^7)."
- c7. (L241-251) 6F/q^2 "falling with q".
- c8. (L128-131) Leftover "z about -4.5", "the same for the real phases, random phases and integer gear sets".
- c9. (L130-131) "the twin-free stretch is not the minimum leftover but the one the tail finishes exactly".
- c10. (L131-132) "The recursion's only trace is the density deficit next to the origin, which lowers the leftover and never raises it."
- c11. (L117-118) "the signed slot census is 0.1% of the slots against an 8% twin share".

### d. OWNER'S WORDS

None attributed to the owner / the human. Sections 15 and 16 are attributed to "manager" (L198, L224).

### e. CLOSINGS

- e1. Counting alone (L83-88). Class (ii), built counter-machine: "776 of the 1,226 gears below 10^4 suffice for the first 60 cycles of a section at q = 5 [PROVED by construction, V12]. Any argument that uses only how many numbers each gear strikes applies to the shifted gears too, so it cannot give 8."
- e2. Multiples alone (L89-95). Class (ii): "It strikes multiples, it has the divisor property, it obeys every law on record, and it leaves no open slot in section k+1 [PROVED by construction, V17]."
- e3. 11a (L126-127). Class (iv) with measured numbers: "11a is measured and weak: twin-gear collisions waste 0.6 to 11% of a pair's strikes, mostly in (5, 7); a density correction, not a forcing."
- e4. 11b in the leftover (L128-134). Class (iv): "the core's leftover behaves like an extreme value of a count (z about -4.5) ... So 11b is not in the leftover's size."
- e5. The record as a route to 8, section 13 (L146-166). Class (i) on the consecutive-squares sections: "If the section were longer than the record, 8 would follow from the record alone. It is not" (table L151-159, e.g. cut 41: section 28, F 91, ratio 0.31). Reversed by section 16 (L224-237): "Sections 13, 14 and 15 measured sections between CONSECUTIVE prime squares ... That is not the construction of section 4."; "The record route is OPEN for 8."
- e6. Every count-based route (L167-168). Class (iv): "Every count-based route (the record, the core's leftover, the tail's supply, the order law that bounds the next record by the previous one) measures length, and length is the wrong quantity." Written in section 13, which section 16 says concerns the finer statement.
- e7. The order law past 41 (L169-170): "The bound on the record in flight (the order law past 41) is therefore engine structure, not a route to 8, and is closed as FACT when its document lands." Closed before its document landed, on the reasoning of e6; not revisited after section 16.
- e8. A floor on first positions (L185-188). Class (i): "at p = 29 the machine's first run of the section's length lies below the square (columns 111..134; the square column is 140) and 8 holds there only because that run ends before the square. So 8 cannot be proved by bounding first positions from below".
- e9. The gear set without the teeth (L189-193). Class (ii) with instances: "At p = 17, 29 and every cut from 37 to 53 some such machine strikes the whole section". Limited by section 16 (L260-262): "The teeth obstruction of section 14 does not apply at the section's true length".
- e10. Summary of section 14 (L194-196): "What was tried and closed: the record (section 13), the leftover count (12), the first position (this section)."
- e11. The record route for 8, section 16 (L253-259). Class (iii), outside names: "this is Ziller-Morack's Conjecture 6, h_2 < p_n^2 - p_n, open in print; the only proved bounds on a two-class record come from the dimension-2 sieve, exponent 4.27 (sifting limit beta_2 = 4.2665 against the 2 that the section has). That gap is the parity barrier in covering form: the record route to 8 is exactly as hard as the sieve's parity problem".
- e12. More proved links (L251-252): "at no other, because no record is certified past 59 (link 2 of base 3 needs F({5..113}) < 2688)". Reason given; none of classes (i)-(iv).
- e13. The three faces (L266-268): "length (the record below the square; sieve-blocked at exponent 4.27 against 2), count (the leftover; the parity object), and, for the finer statement only, position". Length: class (iii); count: class (iv)/(iii) ("the parity object").

### f. LOOSE ENDS

- f1. 11b (L113-119): "Not identified." Section 12 says only "11b is not in the leftover's size" (L134).
- f2. (L135-138) "The next pass looks at what the leftover slots are (their members are core-free: primes of the tail range, or products of two large primes) and at the exact finish as a property of the primes' pairing at distance 2, one level down." Not picked up in this document.
- f3. (L173-176) "The one new instrument that speaks about positions is the covering-problem decision of a word's realisation (order_law_37_41.md)". Not used later in this document.
- f4. (L218-220) "the question is whether a prime's vector can ever lie in K_p, and nothing on the record says why not beyond the count (0 exceptions to 10^7)." Not picked up; section 16 follows with the reclassification.
- f5. (L220-222) "Formalisation of this section is in progress (proofs/SquareColumn.lean ...)".
- f6. (L169-170) The order law past 41, "closed as FACT when its document lands"; not revisited after the correction of section 16.
- f7. (L262-264) "Whether any two-tooth choice of the gears 5..q can cover q^2 / 6 columns is the free-phase question above (h_2 against the square), measured false to p_n = 73 by the Ziller-Morack table and unproved."
- f8. (L237, L253) "The record route is OPEN for 8."; "What a proof of 8 by the record needs: F(q) < q^2 / 6 for every q".
- f9. (L96-97) "So 8 must use the recursion of 6: the gears of machine k+1 are the survivors of machines 1 .. k, not an arbitrary set of primes. Every argument so far treated the gears as given."
- f10. (L121-122) "The gap is one sentence about what the survivors of a section do to the section above it."
- f11. (L232-233) The finer statement: "its wall (position; the teeth) is real for it, and those sections stand as the map of THAT statement."
- f12. (L252) "no record is certified past 59".
- Picked up inside the document (not counted): 11a "Not measured." (L112) is measured at L126-127; "The remaining object is L_1(p) ... and what the teeth 6^-1 mod g do to it" (L195-196) is taken up in section 15; "What a proof of 8 must produce: a lower bound on the first column ..." (L172-173) is answered at L185-188.

### g. CONSTRUCTION ARGUMENTS

- g1. Sections 1-6 (L12-13, L17-20, L26-27, L35-36, L42-48, L53-56): the same construction as document 4 sections 1-6 (prime struck only by its own gear; the fold; the square-root rule; the sections tile the line; home strike and echo; "machine k+1 is BUILT from the survivors of machines 1 .. k"). Each PROVED.
- g2. Sections 7-9 (L61-78). The chain stops at L67-69: "## 8. The step (THEORISED) For every k: the gears of machines 1 .. k leave at least one slot in section k+1 unstruck."
- g3. Counting alone (L86-88): "Any argument that uses only how many numbers each gear strikes applies to the shifted gears too, so it cannot give 8. The real gears strike multiples; that is the only difference, and it must be used."
- g4. Multiples alone (L94-95): "What excludes that machine from the construction is only 4: a machine's gears are the primes of ITS OWN section, the survivors of the machines below."
- g5. The recursion (L96-97): "So 8 must use the recursion of 6 ... Every argument so far treated the gears as given."
- g6. 11a (L109-112): "So a machine whose gears include twin pairs strikes the start of the next section less than its gear count predicts. If that shortfall is large enough, at the start of the section, to leave one slot open before the machine's smallest gear has engaged (height c x g), then 8 holds and the twin pairs propagate themselves." Stops at L126-127: "11a is measured and weak ...; a density correction, not a forcing."
- g7. 11b (L113-119): "The survivor set of section k+1 is what the construction itself generates from the survivors below. The machine of 10's second bullet is not generated that way. ... so the invariant is finer than anything a signed count can see. Not identified." Stops at L134: "So 11b is not in the leftover's size."
- g8. Section 12 (L131-132): "The recursion's only trace is the density deficit next to the origin, which lowers the leftover and never raises it."
- g9. Section 13 (L148-149, L165-168): "If the section were longer than the record, 8 would follow from the record alone. It is not"; "So 8 is a statement about WHERE the machine's long runs sit, not how long they are". Overturned at L224-237 (section 16).
- g10. Section 14, first positions (L185-188): "So 8 cannot be proved by bounding first positions from below; it is about the one run through one column."
- g11. Section 14, the teeth (L191-193): "So 8 is not a property of "primes up to p as gears" - it is a property of the actual teeth, the columns k = +-6^-1 mod g, which is where the primes' own arithmetic enters. Any proof must use the teeth." Limited at L260-262.
- g12. Section 15 (L206-212): "So the offsets a gear can strike near a square are fixed by quadratic residues ... This is the whole content of "the real teeth": the tooth family of section 14 replaces these four classes by two arbitrary residues per gear, and then the square is nothing; with the real teeth every strike near the square is a statement about p^2 mod g." Stops at L218-220: "the question is whether a prime's vector can ever lie in K_p, and nothing on the record says why not beyond the count (0 exceptions to 10^7)."
- g13. Section 16 (L237-239): "the machine {5..q} cannot strike more than F(q) consecutive columns anywhere. So 8 at link k follows from F(q) < (p_{k+1}^2 - p_k^2)/6". Stops at L251-252 ("no record is certified past 59") and L253-259 ("exactly as hard as the sieve's parity problem").

---

## 6. research/proof/range_generality_ledger.md (lines 1-981 only, of 1440; written in stretches 6A, 6B, 6C)

Title (L1): "Range line: generality ledger". "Date: 2026-09-26, updated the same day for the second round.
This ledger covers the range line up to node R5.f.xxxv.c.xxxv." (L3). "No entry is new." (L15).
Items are numbered continuously across the stretches of this document (a1, a2, ... through 6A, 6B, 6C).

### Stretch 6A: lines 1-558 (header, At a glance, Terms, section 1 "General and in Lean", Kernel caveats)

#### a. OBJECTS

- a1. `q#` (L46): "the product of all primes up to q. For example, 7# = 210."
- a2. Gear (L47): "a prime ≥ 7. The primes 2, 3 and 5 lay out the copies and never divide a leg."
- a3. Machine q, machine size, `q'` (L48-49): "the gears 7..q. The *machine size* is q."; "the next prime after q".
- a4. `M`, `a`, `ρ` (L50-51): "**M** = q#/30, the product of the gears 7..q. M is odd for q ≥ 5."; "**a** = q#/2, and **ρ** = q#/2 + 1 = 15M + 1."
- a5. Copy j and legs (L54-55): "the pair (30j − 1, 30j + 1)"; "the lower leg 30j − 1 and the upper leg 30j + 1".
- a6. Strike (L56-58): "gear g strikes copy j when g divides a leg. For j ≥ 1 this is j ≡ ±a_g (mod g), where a_g = 30⁻¹ mod g. Equivalently, g divides 900j² − 1."
- a7. Teeth, `t_g`, `σ_g`, lane (L59-61): "the copies that g strikes. They form two classes mod g, t_g = 15⁻¹ mod g = 2a_g apart."; "**σ_g** is the least absolute residue of t_g."; "A **lane** is a class of copies mod G."
- a8. Acts (L62): "gear g acts on copy j when g² ≤ 30j + 1. For a struck leg g·c, this is the same as g ≤ c."
- a9. Home copy (L63): "a copy with a leg equal to g. This is the one kind of strike by g that cannot act."
- a10. Revealed / twin copy (L64): "(copy j ≥ 1): no acting gear strikes it. Equivalently, both legs are prime; such a copy is a *twin copy*."
- a11. `P(j)` (L65): "the least prime factor of 900j² − 1 = (30j − 1)(30j + 1)."
- a12. Survivor, `S_q`, `S_X`, survivor class (L66-69): "a copy struck by no gear 7..q"; "**S_X** is the set of copies with no prime of [7, X] dividing a leg."; "A class mod M made of survivors is a *survivor class*."
- a13. Upper gear (L70): "a gear above q."
- a14. Range (L71): "the copies j with q < 30j − 1 and 30j + 1 ≤ q#."
- a15. Window (L72): "the range copies with 30j + 1 < q'²."
- a16. Range(q), RANGE, RangeStatement q (L73-75): "some range copy is revealed"; "Range(q) holds at every prime q ≥ 7"; "(Lean): some twin pair (p, p + 2) has q < p and p + 2 ≤ q#. This also admits twin pairs that are not copies, such as (41, 43)."
- a17. Cut-offs `Q`, `Q*`, `U⁻`, `B`, `U_q` (L78-82): "the largest prime ≤ √ρ"; "the largest prime ≤ √(q#)"; "the primes in (q, Q]"; "the primes in (Q, Q\*]"; "the primes in (q, isqrt(q#)]. For q ≥ 7, U_q = U⁻ ∪ B."
- a18. Low half, high half (L83-84): "copies 1 to (M − 1)/2"; "copies (M + 1)/2 to M − 1".
- a19. `Loss_q` (L85): "the twin copies whose lower leg lies in (q, Q]."
- a20. Gain `G_q` (L86): "the copies of S_Q in the high half that are not in S_{Q\*}."
- a21. Mirror pair, its members and legs, the mirror (L89-91): "For odd d < M, the **low member** is s = (M − d)/2 and the **high member** is s' = (M + d)/2."; "L1 = 30s − 1, L2 = 30s + 1, H1 = 30s' − 1 and H2 = 30s' + 1"; "The **mirror** of copy x is M − x."
- a22. Survivor pair, deleted, doubly deleted (L92-93): "both members are survivors"; "struck and acted on by some upper gear"; "both members are deleted".
- a23. `AB_q` (L94): "the primes g > q that strike and act on both members of some survivor pair."
- a24. Sole striker (L95): "a gear that is the only acting upper striker of both members of a survivor pair."
- a25. `E_g`, `m_g` (L96): "for a U⁻ prime g with q#/2 − s = g·m (s = ±1, so g divides q# − 2s), m_g = m and E_g = m − g."
- a26. Band of g, `w_g` (L97): "the odd multiples d = gk with 15d ≤ ρ − g², equivalently 15k ≤ E_g. Write w_g = (ρ − g²)/15."
- a27. Twin node, `s⁺` (L100): "the lower member s of a twin pair (s, s + 2). **s⁺** is the next twin node above s."
- a28. Rung (L101): "a twin node r with s < r and r + 2 ≤ s#."
- a29. Good node (L102): "a node that has a rung, equivalently s⁺ + 2 ≤ s#."
- a30. Reach from 29 (L103): "the nodes reached from 29 by steps s → s⁺, where a step is allowed when s⁺ + 2 ≤ s#."
- a31. NS (L104): "every good node s has s⁺⁺ + 2 ≤ s#."
- a32. Serves (L105): "a revealed copy (p, p + 2) serves machine q when q < p and p + 2 ≤ q#."
- a33. `σ(y)` (L106): "the least prime whose primorial is ≥ y."
- a34. `chain(S)` (L107): "list S by lower leg, p_0 < p_1 < …. Then chain(S) holds when S is infinite, p_0 + 2 ≤ 210, and p_{k+1} + 2 ≤ p_k# for every k."
- a35. Case of a gear (L110): "case 1 when g² ≡ 1 (mod 30), and case 19 when g² ≡ 19."
- a36. Missed copy `c_g`, `A_g`, `B_g`, `J_g`, revealed gear (L111-116): "case 1: copy (g² + 29)/30, with legs g² + 28 and g² + 30; case 19: copy (g² + 11)/30, with legs g² + 10 and g² + 12."; "**A_g** and **B_g** are the two leg offsets."; "**J_g** is the index of c_g."; "A **revealed gear** is a gear whose missed copy is revealed."
- a37. Kill (L117): "gear h kills c_g when h divides a leg of c_g."
- a38. `R8(q, r)` (L118): "machine q's range holds a missed copy c_g that none of the r gears just below g kills."
- a39. Shelf(g) (L119): "the copies [j_g, j_{g'}), where j_g = ⌈(g² − 1)/30⌉ and g' is the next gear."
- a40. Region of g (L120): "[J_g, j_{g'})."
- a41. Row h, `E_h`, `e_h`, inert, `D_h` (L121-124): "a prime h ≥ 7, read as a striker of missed copies"; "the residues of g mod h at which h strikes c_g"; "the number of unit residues in E_h. A row with e_h = 0 is **inert**."; "the dormancy set of derived_machine 2.2."
- a42. Live row (L125): "7 ≤ h < g, e_h > 0, and g mod h is not in D_h."
- a43. `λ(g)` (L126): "the largest live row on g."
- a44. `d0(g)` (L127): "the least even d ≥ 2 with (d + 1)² ≥ 2g + 1 − B', where B' is the case constant of derived_machine 2.2."
- a45. `Cap(P)` (L128): "the gears g > P with λ(g) ≤ P."
- a46. Escape class, doomed, `Desc_C(P')` (L129-131): "a class of gears mod 30·∏_{7≤h≤X} h, all of one case, in which no row h ≤ X strikes c_g (for g > X)."; "A class is **doomed** when it holds no revealed gear."; "the set of escaping descendants of class C at level P'."
- a47. One-gear run (L134): "consecutive survivors x + r_0 < … < x + r_N (r_0 = 0), all struck by G, with G acting. The exact conditions are in 2B.3."
- a48. `h(q + {G})`, `h2(q)` (L135-136): "the length of the longest stretch of consecutive copies each struck by some gear of {7..q} ∪ {G}."; "the same length for the gears 7..q alone."
- a49. `Y_7(q)` (L137): "the longest stretch [1, Y] that can be covered by one freely chosen class for each prime in 7..q."
- a50. `j(n)`, `B_1(q)` (L138-139): "Jacobsthal's function"; "the longest one-gear run at machine q."
- a51. `f(K)`, `K(n)`, `T_G(N)`, `E_7(G, N)` (L140): "the gear-7 lane counts, defined in 2B.10."
- a52. Record symbols (L142): "symbols defined only in the record they cite, such as m_r, v(m), tail(r), Anc, S_1, Γ_q, exposure, lap, stretch and clearance class. They keep that record's meaning." Not defined in this document.
- a53. Status words (L145-148): "**GENERAL-PROVED**: the argument is valid for every q, and for every gear, copy and gap as the statement quantifies."; "**GENERAL-REPAIRED**: the statement as written is false, and a weaker general form is proved"; "**GENERAL-CLAIMED**: stated for every q, but the argument is incomplete."; "**INSTANCE**: holds at particular q only. It is a check, not a proof."
- a54. Proof-location flags (L150-152): "[Lean kernel]", "[Lean scratch]: a Lean file compiled this round in the scratch folder ..., not added to the kernel", "[paper]: the argument is written in a record or an adjudication."
- a55. `[imports X]` (L153): "the proof uses the outside theorem X."
- a56. `[counting]` and `[locating]` (L154): "general statements of a type the working rules exclude as results. Counting means budget or density bounds. Locating means bounding the height of a revealed copy, reducing to a window, or using a tower of smaller machines."
- a57. `[certificate]` (L155): "a finite computation that is one step of a general proof, not a sample."
- a58. The three parts of the height split (L214): "Loss_q", "S_Q ∩ low half", "S_{Q\*} ∩ high half".
- a59. Pair form of the gain (L254-257): "j = (hc − ε)/30 for some h ∈ B, ε = ±1 and prime c" with three listed conditions.
- a60. Core radius `R`, `g₋`, `g₊` (L325-327): "R = min((ρ − g₋²)/15, (g₊² − ρ − 1)/15)"; "g₋ is the largest prime ≤ √ρ, and g₊ is the least prime > √ρ."
- a61. Blame set `F_g` (L360): "F_g = {j : P(j) = g, j not a home copy of g}".
- a62. `H_q` (L363): "H_q = ⌊(isqrt(q#) + 1)/30⌋".
- a63. `G_X`, `P_X`, `E_X(k)`, `F_X(k)` (L382-384): "G_X = the primes in [7, X], and P_X = ∏G_X"; "E_X(k): no acting gear of G_X strikes copy k"; "F_X(k): no gear of G_X strikes copy k."
- a64. The derived copy map `J(x)` (L454): "Column x (with x² ≡ 1 or 19 mod 30) carries copy J(x) = (x² + c)/30, where c = 29 in case 1 and c = 11 in case 19."
- a65. Silent class (L483): "a class j ≡ r (mod N) in which no prime of [7, X] divides a leg of any copy j ≥ 1."
- a66. `resOK`, `excluded`, `allExcluded` (L504): "check every residue of d mod 30κ."
- a67. `K(b, c)`, `b_c`, `K_c`, class window (L506-520): the floor constant in "K(b, c)·h ≤ (g − h)² + b"; class window "(g − h)² + b_c < K_c·h".
- a68. `balRho g h` (L534): "the balanced residue of g mod h (g mod h, or g mod h − h when 2(g mod h) ≥ h). It is the scratch `rho`, renamed because RangeLine.rho is ρ = q#/2 + 1."
- a69. `Dormant g h B B'` (L535): "balRho² < h − B, or balRho is even and balRho² < 2h − B'. This is the dormancy test of derived_machine 2.2."

#### b. EXACT LAWS

All entries of section 1 carry the status "kernel theorem in Lean" (L21, L159). Section header (L161-165): "Every entry holds for all q from the stated lower bound. None has an upper bound on q or needs q to be prime."; "0 sorry, admit, axiom or native_decide in the 21 Range modules."; "Axioms used: only propext, Classical.choice and Quot.sound."

- b1. 1.1 (L171-175), kernel RangeHandoff: "If RangeStatement q holds at every prime q ≥ 7, then twin pairs exist above every N."; "One pair with p + 2 ≤ q₁# and q₂ < p serves every q in [q₁, q₂]." Lean: RangeStatement, range_implies_unbounded, twin_serves, serves_interval_of_le.
- b2. 1.2 (L177-184), kernel RangeReach: "Three statements are equivalent: RANGE ...; every twin node s ≥ 29 is good; the reach from 29 is unbounded."; "For every s: good ⇔ RangeStatement s ⇔ s has a rung."; "The reachable nodes form an initial segment of the nodes." Lean: range_iff_all_good, rangePrime_iff_all_good, good_iff_rangeStatement, good_iff_exists_rung, range_iff_reach_unbounded, reach_unbounded_iff, goodReach_iff, GoodReach.initial, all_good_of_rangePrime, rangeAll_of_all_good.
- b3. 1.3 (L186-194), kernel RangeReach: "A first bad node t has a good predecessor a whose only rung is t."; "Some node is bad ⇔ some node a ≥ 29 has a single rung t, and t is bad."; "Passing from a to a⁺ loses at most the rung a⁺."; "Rungs transport upward"; "NS ⇔ every node ≥ 29 has two distinct rungs."; "NS ⇒ RANGE ⇒ twins unbounded."; "149 is a rung of both 29 and 59, so a node's parent is not unique." Lean: first_bad, bad_iff_terminal, drop_at_most_one, rung_transport, overlap_agree, rungs_initial, rung_ge_next, ns_iff_two_rungs, ns_iff_no_single_rung, second_of_two_rungs, all_good_of_ns, range_of_ns, rangePrime_of_ns, twins_unbounded_of_ns, ns_of_nsAll, not_parent_unique.
- b4. 1.4 (L196-199), kernel RangeChain: a strictly increasing sequence of twin lower legs "with p_0 = 29 and p_{k+1} + 2 ≤ p_k#" "gives RangeStatement q at every q ≥ 7, prime or not, and hence twin pairs above every N." Lean: chain_implies_range_all, chain_implies_range, chain_implies_unbounded, primorial_le_of_le.
- b5. 1.5 (L201-210), kernel RangeWindowForm, RangeRegion: "For every copy j ≥ 1: both legs are prime ⇔ 30j + 1 < P(j)²."; "The negation of the copy form is total blame by the least prime factor."; "The copy form implies RangeStatement q. The converse fails". Lean: P, P_eq_minFac_legs, revealed_iff_minFac, blamed_iff_minFac, total_blame_iff, range_copy_iff, no_copy_blame, copy_range_implies_rangeStatement.
- b6. 1.6 height split (L212-240), kernel RangeGen1 ("new; was P1"), "for every natural q ≥ 7, prime or not": "A range copy j in [1, M − 1] is revealed ⇔ it lies in Loss_q, or in S_Q ∩ low half, or in S_{Q\*} ∩ high half. The three parts are disjoint." (L214); half rules (L215-217); "Range(q) ⇔ one of the three parts is non-empty." (L218). Lean (46 theorems), main: revealed_iff_split, split_disjoint, range_iff_split, not_range_iff_empty, not_range_iff, not_range_iff_residue, revealed_low_iff, revealed_high_iff.
- b7. 1.6 Not-Range anatomy (L219-222), kernel RangeGen1: "Not-Range(q) ⇔ Loss_q is empty and every low-half survivor x satisfies both of these: some U⁻ gear p strikes x, i.e. x ≡ ±a_p (mod p); some gear g of U⁻ ∪ B strikes the mirror M − x, i.e. x ≡ M ± a_g (mod g)."; "The acting cut-off is Q on the low half and Q\* on the high half."
- b8. 1.6 growth lemma (L223-231), kernel RangeGen1 (two_mul_sq_lt_primorial, le_cutLo_iff, le_cutHi_iff, uminus_or_band_iff, clear_cutLo_iff, clear_cutHi_iff, clear_mirror, strikes_mirror, ...): "Growth lemma (from Bertrand): every prime p with 7 ≤ p ≤ q has 2p² < q#, so p ≤ Q ≤ Q\*."; consequences "U⁻ ∪ B is exactly the set of primes in (q, Q\*]", "S_Q = S_q minus the copies struck by U⁻", "S_{Q\*} = S_q minus the copies struck by U⁻ ∪ B", "S_q is invariant under the mirror."; leg heights "a low-half upper leg is below ρ; high-half legs lie in [15M + 14, q#)."
- b9. 1.7 (i) (L245-247), kernel RangeGen2 ("new; was P2"), every q ≥ 7: "G_q is exactly the set of copies of S_Q in the high half that are struck by some gear h of B"; "The revealed range copies are Loss_q ∪ ((S_Q ∩ [1, M − 1]) \ G_q), and the union is disjoint." Lean: gain_iff_band_strike, gain_iff_residue, revealed_iff_gain, loss_not_clear_cutLo.
- b10. 1.7 (ii) composite legs (L249-252): "L = h·c with h = minFac L in B, c prime and h ≤ c < 2h; h acts, and c does not act when c > h; such a leg is composite ⇔ some gear of B divides it." Lean: high_leg_factor, high_leg_two_primes, high_leg_band_iff.
- b11. 1.7 (iii) pair form (L254-259): "The pairs of j are exactly (minFac L, ε, L/minFac L), one for each composite leg L = 30j + ε. So j has two pairs when both legs are composite, and one otherwise." Lean: gain_iff_pair, gainPair_iff_leg, pair_count, strike_iff_pair_class, mirror_strike_iff_pair_class.
- b12. 1.7 (iv) trichotomy (L261-264): "Every low-half survivor x satisfies exactly one of three cases" (a) no U⁻ gear strikes x ⇔ revealed and not in Loss_q; (b) U⁻ gears strike x but none acts ⇔ revealed and in Loss_q; (c) some U⁻ gear strikes and acts ⇔ not revealed. Lean: trichotomy_exactly_one, low_trichotomy, quiet_striker_is_leg, mirror_trichotomy.
- b13. 1.7 (v) shared class (L266-271): for a prime h > Q with h | q# − 2, odd d < M with h | d: "the lower leg of s is h·c\* with c\* < h and c\*² < ρ; h divides the lower leg of the high member; if s is a survivor, every prime factor of c\* is a U⁻ gear that acts on s." Lean: shared_class, shared_class_band.
- b14. 1.7 (vi) four classes (L273-275): "the classes 0, 2εh⁻¹, h⁻¹N and h⁻¹(N + 2ε) mod p are distinct ⇔ p ∤ N(N − 2)(N + 2)."; "For N = q# and p > q, this is p ∤ q# ± 2, the requested form." Lean: four_classes_distinct_zmod, four_classes_distinct_iff, three_class_rule, three_class_rule_band. RangeGen2 total: "Lean (71 theorems)" (L277).
- b15. 1.8 (L284-297), kernel RangeMirror, q ≥ 5 and odd d < M: leg sums "L1 + H1 = q# − 2; L2 + H2 = q# + 2"; shared strikers "a gear dividing a leg of each member divides q# − 2, q# or q# + 2; a prime g > q divides q# − 2 or q# + 2."; height split "a gear with q# + 2 < 2g² acts on at most one member"; "the four-leg product is (a² − (15d + 1)²)(a² − (15d − 1)²)." Lean: mirror_sum, legs_sum, legs_diff, shared_striker_cases, shared_striker, shared_striker_off, shared_striker_copy, shared_striker_copy_off, shared_striker_above, height_split, acts_on_at_most_one, half_primorial_eq, four_leg_product, four_leg_product_nat, odd_mirrorM, thirty_mul_mirrorM.
- b16. 1.9 (i) (L302-307), kernel RangeGen3 ("new; was P3"), every q ≥ 5 and odd d < M: "g strikes s ⇔ d ≡ M ∓ t_g (mod g); g strikes s' ⇔ d ≡ −M ± t_g (mod g)."; "A machine gear strikes a member ⇔ g divides 225d² − 1."; "Both members survive or neither does. They survive ⇔ gcd(225d² − 1, M) = 1." Lean: strikes_lo_iff_class, strikes_hi_iff_class, survives_lo_iff, survives_pair.
- b17. 1.9 (ii) acting windows (L309-312): "30s + 1 = ρ − 15d and 30s' + 1 = ρ + 15d."; "g acts on s ⇔ 15d ≤ ρ − g². g acts on s' ⇔ g² − ρ ≤ 15d."; "If an odd g acts on s and an odd h acts on s', then g² + h² < q# + 2 and gh < ρ." Lean: acting_windows, acts_lo_iff, acts_hi_iff, joint_acting_sq, joint_acting_mul.
- b18. 1.9 (iii) shared strikes (L314-321): "g divides L1 and H1 ⇔ g | q# − 2 and g | d; g divides L2 and H2 ⇔ g | q# + 2 and g | d."; "A prime g > q never divides both legs of a cross pair"; "It deletes both members ⇔ in addition 15d ≤ ρ − g²."; "Acting on s alone forces g² + 15 ≤ ρ, so g ∈ U⁻." Lean: same_minus_iff, same_plus_iff, no_cross_strike, strikes_both_iff, strikes_both_leg_type, deletes_both_iff, deletes_both_mem_uMinus.
- b19. 1.9 (iv) sandwich and core (L323-327): "The acting set of s ⊆ U⁻ ⊆ the acting set of s'."; "On the core d ≤ R, both acting sets equal U⁻." Lean: sandwich, core_eq_of_le_coreR.
- b20. 1.9 (v) leg classes (L329-333): "For a prime g ≥ 7, the four root classes of L1·L2·H1·H2 are distinct ⇔ g ∤ (q# − 2)q#(q# + 2)."; "When g | (q# − 2)(q# + 2), the product is 225d²(15d − 2)(15d + 2) mod g, with 0 a double root and three distinct classes." Lean: leg_classes, four_leg_roots, root_classes_nodup_iff, root_classes_nodup_iff_above, three_classes.
- b21. 1.9 (vi) empty band (L335-340): for odd g ≥ 3 with g | q# ∓ 2 and g² ≤ ρ, equivalent: "the band holds no multiple of g; ρ − g² < 15g; q#/2 ∓ 1 = g(g + e) for some odd e with 1 ≤ e ≤ 13."; "q#/2 ∓ 1 = g(g + e) ⇔ 2q# ∓ 4 + e² = (2g + e)²." Lean: band_empty_iff, band_empty_minus, band_empty_plus, band_square_minus, band_square_exists_minus.
- b22. 1.9 (vii) range through mirror pairs (L342-346): "A survivor j ≥ 1 is deleted ⇔ it is not a twin copy."; "Every j in [1, M − 1] is a member of exactly one mirror pair; no copy is its own mirror."; "The copy-form range statement ⇔ some survivor pair is not doubly deleted."; "One gear deleting both members needs g | q# ∓ 2, g | d and g² ≤ 30s + 1." Lean: deleted_iff_not_twin, range_iff_pair, deleted_lo_iff, single_gear_deletion, rangeCopyWindow_rangeStatement. RangeGen3 total: "Lean (78 theorems)" (L348).
- b23. 1.10 survivors and (i) blame sets (L359-360), kernel RangeGen4 ("new; was P4"), every q: "j ∈ S_q ⇔ gcd(900j² − 1, M) = 1 ⇔ q < P(j)."; "The non-revealed survivors of [1, M) are the disjoint union, over g ∈ U_q, of F_g ... Gear g acts on every member of F_g." Lean: surv_iff_coprime, surv_iff_lt_P, nonrevealed_iff_blameF, nonrevealed_eq_iUnion, blameF_pairwiseDisjoint, blameF_acts.
- b24. 1.10 (ii) (L361-363): "A survivor j in [1, M) is revealed ⇔ every U_q gear that strikes it is one of its legs."; "For H_q < j < M ...: revealed ⇔ no U_q gear strikes it." Lean: revealed_iff_strikers_home, revealed_iff_no_strike.
- b25. 1.10 (iii) joint redundancy (L364): "j is struck by a gear of D ⇔ j is struck by an acting gear of D or is a home copy of a gear of D." Lean: joint_redundancy, joint_redundancy_first, joint_redundancy_set.
- b26. 1.10 (iv) (L365): "h acts ⇔ h² ≤ L ⇔ h ≤ L/h. Each leg has at most one non-acting prime factor." Lean: acts_iff_sq_le_leg, acts_iff_le_cofactor, nonacting_factor_unique.
- b27. 1.10 (v) low strata (L366-369): "Survivors with 30j + 1 ≤ q² are twin copies."; "A non-twin survivor with 30j + 1 ≤ q'² has j = (q'² − 1)/30, a prime lower leg, and P(j) = q'."; "Such a survivor exists ⇔ q'² ≡ 1 (mod 30) and q'² − 2 is prime." Lean: revealed_of_sq_le, stratum_nonrevealed, stratum_exception, stratum_iff, stratum_iff_nextGear.
- b28. 1.10 (vi) (L370): "The next gear q' strikes a survivor j ≥ 1 of q only by acting, or at its home copy." Lean: strike_acts_or_home, nextGear_strike_acts_or_home. RangeGen4 total: "Lean (42 theorems)" (L371).
- b29. 1.11 periods (L387-389), kernel RangeGen5 ("new; was P5"), every q and every cut X: "30·P_X = X# for X ≥ 5."; "Every g ∈ G_X has 2g² < X# (Bertrand). So every gear of G_X acts on every copy k + P_X."; "F_X is P_X-periodic on k ≥ 1, and E_X(k + P_X) ⇔ F_X(k) for k ≥ 1." Lean: thirty_mul_gearProd, prime_two_sq_lt_primorial, freeClear_add_iff, actClear_add_gearProd_iff.
- b30. 1.11 (a)-(c) (L390-393): "(a) E_X(k + N) ⇔ E_X(k) for every multiple N of P_X, wherever all gears of G_X act at k."; "(b) E_X(k + N) ⇒ E_X(k), for every k."; "(c) For every k: E_X(k) and not E_X(k + P_X) ⇔ both legs of k are prime and 30k − 1 ≤ X."; "the acting and acting-free deletion patterns differ exactly at the twin copies with a leg ≤ X." Lean: actClear_shift_iff_of_acts, actClear_period_range, actClear_of_actClear_add_range, actClear_jump_iff_range, patterns_differ_iff_range.
- b31. 1.11 revealed laws (L394-397): "Below (X + 1)²: E_X(k) ⇔ both legs are prime; F_X(k) ⇔ both legs are prime and X < 30k − 1."; "At X = isqrt(q#) with 30j + 1 ≤ q#: F(j) ⇔ both legs are prime and both lie above √(q#)." Lean: actClear_iff_legsPrime, freeClear_iff, freeClear_iff_range.
- b32. 1.11 no period (L398-400): "copy j + (30j − 1)N has lower leg (30j − 1)(1 + 30N); "both legs prime" is not N-periodic for any N ≥ 1." Lean: lower_leg_shift, legsPrime_no_period.
- b33. 1.11 fixed cut (L401-403): "for every q, these are equivalent: some range copy is struck by no gear of [7, isqrt(q#)]; some copy with 30j + 1 ≤ q# has both legs prime and lower leg above isqrt(q#)." Lean: fixed_cut, fixed_cut_sq. RangeGen5 total: "Lean (47 theorems)" (L405).
- b34. 1.12 (L411-419), kernel RangeCopies: "g strikes copy j ⇔ 30j ≡ ±1 (mod g)."; leg rules (same-sign legs ⇔ g | D; lower/upper ⇔ g | 15D + 1; upper/lower ⇔ g | 15D − 1); "Some pair (j, j + D) with j ≥ 1 is struck by g ⇔ g | D or g | 15D ± 1, and a witness exists with j < g."; "Every prime g ≥ 7 divides a lower leg and an upper leg of some copy with 1 ≤ j < g." Lean: copy_product, copy_strike_iff, copy_strike_iff_legs, minus_leg_iff_mod, plus_leg_iff_mod, copy_strike_class, leg_minus_minus, leg_plus_plus, leg_minus_plus, leg_plus_minus, copy_leg_rule, copy_leg_rule_converse, copy_pair_iff, exists_leg_minus, exists_leg_plus.
- b35. 1.13 (L421-427), kernel RangeActPair: acting pair law (for prime g ≥ 7, j ≥ 1, 0 < D < g: "g strikes j and j + D, and g² ≤ 30j + 1" ⇔ "g | 225D² − 1, g | 2j + D, g | 900j² − 1 and g² ≤ 30j + 1"); "A prime g ≥ 7 striking copies 1 ≤ x < y divides (y − x)(225(y − x)² − 1)."; "Acting is monotone in the copy." Lean: Acts, acting_pair_law, distance_law, acts_mono.
- b36. 1.14 (L429-435), kernel RangeCentre: "g strikes both x and y ⇔ one of these holds: g | y − x and g | 900x² − 1; g | x + y and g | 225(y − x)² − 1."; "The same holds over any field with 30 ≠ 0 and 4 ≠ 0." Lean: StrikesCopy, strikesCopy_iff_sq, strikesCopy_iff_zmod, centre_law_field, centre_law.
- b37. 1.15 (L437-441), kernel RangeLocator: "For prime g ≥ 7 with g ∤ N and any r, some k < g gives j = r + kN ≥ 1 with g | 30j − 1. The residues r + kN (k < g) are distinct and cover Z/g."; "A class mod N that g never strikes forces g | N."; "A class struck by no prime in [7, X] has ∏_{7≤p≤X} p | N, and that product is ≤ N." Lean: class_meets_every_residue, class_residues_distinct, locator_closure_minus, locator_closure, locator_closure_contra, locator_modulus, locator_modulus_prod, locator_modulus_le.
- b38. 1.16 (L443-451), kernel RangeMissed, RangeMissedReveal, every prime g ≥ 7: "Exactly one of g² ≡ 1 and g² ≡ 19 (mod 30) holds."; "g divides neither leg."; "No larger gear acts on c_g, because every prime h > g has h² > g² + 30."; "A composite leg has a prime factor h with 7 ≤ h < g."; "Both legs are prime ⇔ no prime h with 7 ≤ h < g divides a leg." Lean: prime_ge7_mod, sq_mod30_cases, sq_mod30_exactly_one, missed_copy_legs, gear_misses_own_copy, larger_gear_sq, no_larger_gear_acts, legs_coprime_30, composite_leg_small_factor, missed_copy_revealed_iff.
- b39. 1.17 (L453-459), kernel RangeDerived: "For prime x, J(x) = J_x."; "J is strictly increasing."; "In case 1, J(x) = x exactly at x = 1 and x = 29. Case 19 has no fixed column."; "J(x) < x exactly at x = 11, 19 (case 1) and x = 7, 13, 17, 23 (case 19)." Lean: J1_exact, J19_exact, copy_map_on_gear, J1_fixed_identity, J1_fixed_iff, J19_no_fixed, "the strictMono lemmas, and the below-self lists".
- b40. 1.18 (L461-462), kernel RangeReach: "nextNode_unique, exists_nextNode, exists_prevNode."
- b41. 1.19 wall (L466-472), kernel RangeWall ("new in the second round; was 2A.1, C6"): "For every X ≥ 7 and every p at most every prime above X: p² < X#."; "For every X < 7 and every p > X: X# ≤ p²."; "So nextprime(X)² < X# ⇔ X ≥ 7."; "For prime X ≥ 11, 15X(X + 1) ≤ X#. For every X ≥ 1, the least prime above X is ≤ 2X (Bertrand)." Lean: wall_inequality_nat, wall_fails_below_seven, wall_iff, nextprime_sq_lt_primorial, wall_inequality, le_two_mul_of_least, fifteen_mul_le_primorial, four_sq_lt_primorial_of_prime.
- b42. 1.19 doubled wall (L473): "(2X)² < X# ⇔ X = 0, X = 7 or X ≥ 11, for every natural X." Lean: four_sq_lt_primorial_iff, four_sq_lt_primorial_of_ge_eleven, four_sq_lt_primorial_large, four_sq_lt_primorial_mid.
- b43. 1.19 acting from one period (L474): "For every q ≥ 7, every g at most every prime above q (so every gear g ≤ q') and every j ≥ q#/30 = M: g² ≤ 30j + 1." Lean: acts_from_period, thirty_mul_period.
- b44. 1.19 window and range top (L475-478): "30j + 1 < q'² gives 30j + 1 < q# and j < M (window_below_primorial)"; "such a j is in the range ⇔ q < 30j − 1 (window_mem_range_iff ...)"; "(1 ≤ j, 30j + 1 < q'², 30j − 1 ≤ q) ⇔ 1 ≤ j ≤ ⌊(q + 1)/30⌋ (below_range_iff), and such a j exists ⇔ q ≥ 29 (below_range_exists_iff)."
- b45. 1.19 lap bound (L479-482): "some k with 1 ≤ k ≤ q' has q' dividing the lower leg of copy r + kM, and q' acts on it (lap_bound)"; "some k with 1 ≤ k ≤ q' − 1 has q' dividing a leg of copy r + kM, and q' acts on it (lap_bound_sharp). This bound is attained (section 4, row 13)."; locator_closure_plus.
- b46. 1.19 silent classes (L483-487): "X# ≤ 30N (silent_class_period)."; "For X ≥ 7 and p at most every prime above X: p² < 30N (silent_class_beyond_wall)."; "The class has at most one member j ≥ 1 with 30j ≤ X# (silent_class_one_per_period), and at most one with 30j + 1 < p² (silent_class_one_in_band)."; "30·∏_{7≤p≤X} p = X# for X ≥ 5 (thirty_mul_prod_Icc)." RangeWall total: "32 theorems" (L489); constants at L488.
- b47. 1.20 shift and parity floors (L493-495), kernel RangeNearKill ("new in the second round; was 2A.2, C5"), "No machine size appears": "For h ≤ g: h | g² + a ⇔ h | (g − h)² + a (dvd_shift)."; "For odd g, odd h < g, even a > 0 and h | g² + a: 2h ≤ (g − h)² + a (kill_floor). With 4 | a: 4h ≤ (g − h)² + a (kill_floor4)."
- b48. 1.20 kill-free windows (L496-498): "For odd g, even a > 0, odd h with h' ≤ h < g, and (g − h')² + a + 2 < 2h': h divides neither g² + a nor g² + a + 2 (near_immune)."; case 1 window "(g − h')² + 30 < 2h' (near_immune_case1)"; case 19 window "(g − h')² + 10 < 2h' (near_immune_case19)".
- b49. 1.20 exact boundary (L499-503): boundary30_iff, boundary10_iff, sq29_class, sq9_class, boundary30_upper_only; "So the boundary kills are at g ≡ 19 (case 1) and g ≡ 17 (case 19), and the other square solutions give no kill."; "The kernel drops the scratch hypothesis 3 ≤ h, so these statements are stronger than the scratch ones."
- b50. 1.20 residue certificates (L504-513): "excluded_sound, and floor_of_allExcluded"; "Sixteen certificates cert_b_c, each allExcluded K b c = true, checked by `decide +kernel` (kernel reduction, not native_decide), and sixteen floors floor_b_c: K(b, c)·h ≤ (g − h)² + b." Table of K(b, c): leg 28: 4, 32, 28, 32; leg 30: 26, 6, 2, 22; leg 10: 22, 70, 2, 14; leg 12: 48, 12, 4, 4.
- b51. 1.20 class windows (L515-520): "For g ≡ c (mod 30), h < g and gcd(h, 30) = 1: h misses both legs of c_g whenever (g − h)² + b_c < K_c·h (window_c, one per class)." Table: g mod 30 = 1, 11, 19, 29, 7, 13, 17, 23; b_c = 28, 30, 30, 30, 10, 12, 10, 12; K_c = 4, 6, 2, 22, 22, 12, 2, 4.
- b52. 1.20 sharpness (L522): "Each class window has a prime kill h of a prime gear g exactly on its boundary (sharp_c): class 1: 23 of 31; 11: 29 of 41; 19: 17 of 19; 29: 13 of 29; 7: 11093 of 11587; 13: 3469 of 3673; 17: 13 of 17; 23: 67 of 83."
- b53. 1.20 neighbour rule (L523-526): window_mono; neighbour_1 to neighbour_23; "if (p_n − p_{n−r})² + b_c < K_c·p_{n−r}, none of p_{n−1}, …, p_{n−r} kills c_{p_n}." RangeNearKill total: "73 declarations (70 theorems and the 3 definitions)" (L527).
- b54. 1.21 (L531-544), kernel RangeTopBand ("new in the second round; was 2A.3, C4"): "For h < g and 2g < 3h: balRho g h = g − h (rho_top_band)."; "Dormant ⇔ (g − h + 1)² < 2g + 1 − B' (top_band_dormant_iff)"; "(ni and not Dormant) ⇔ (ni and 2g + 1 − B' ≤ (g − h + 1)²) (top_band_live_iff)"; "The d0 test is up-closed ... (pass_mono)"; "2x + 1 − B' ≤ (x − h + 1)² ⇔ 2h − B' ≤ (x − h)² ... (window_form)"; "B' − B = 0 in case 1 and −2 in case 19 (top_band_constants)". "6 theorems ... and 2 definitions".
- b55. Kernel caveats, agreement of notations (L549-557): "The reviewer checked that the separate declarations agree: Clear, Survives and Surv agree; Twin, TwinCopy and LegsPrime agree; ... rho = mirrorRho; Uminus = uMinusSet; Uminus ∨ Band = InU for q ≥ 7; RangeCopy = RangeCopyWindow for q ≥ 7."

#### c. UNEXPLAINED REGULARITIES

- c1. The sixteen floor constants `K(b, c)` (L506-513) and the eight class-window constants `K_c` (L517-520). They are kernel theorems by residue certificate ("checked by `decide +kernel`", L506); the document gives no rule for the values themselves (4, 32, 28, 32 / 26, 6, 2, 22 / 22, 70, 2, 14 / 48, 12, 4, 4).
- c2. The sharpness witnesses (L522): the boundary kill is small in six classes ("23 of 31", "29 of 41", "17 of 19", "13 of 29", "13 of 17", "67 of 83") and large in two ("7: 11093 of 11587; 13: 3469 of 3673"). Stated as proved instances; no remark on the difference.
- c3. (L457-458) "In case 1, J(x) = x exactly at x = 1 and x = 29. Case 19 has no fixed column."; "J(x) < x exactly at x = 11, 19 (case 1) and x = 7, 13, 17, 23 (case 19)." Kernel theorems; listed as exact lists.

#### d. OWNER'S WORDS

- d1. (L5) "**The owner's rule.** A result counts only if it holds for every machine size q, and for every gear g, copy j and gap d that the statement quantifies. A statement proved or checked only at particular q is instance data. Computation at particular q is used only to check a general statement or to refute one." Followed through: yes. The ledger is ordered by it (table L19-25: section 1 "Holds for every q and is a kernel theorem in Lean", section 2 "Holds for every q, proved on paper or in a scratch Lean file", section 3 "Stated for every q, not proved", section 4 "False as a general statement, with a counterexample", section 5 "Instance data: checks only, not proofs"); the status word INSTANCE (L148) is "a check, not a proof"; `small_cases` is placed in section 5 as an instance (L548). What happened, as counted at L21-25: 21 kernel entries, 1 scratch-Lean group and 19 paper groups, 7 claimed statements, 50 refuted, 13 instance groups.
- d-rules1 `[working rules, author not stated]` (L154): "**[counting]** and **[locating]**: general statements of a type the working rules exclude as results. Counting means budget or density bounds. Locating means bounding the height of a revealed copy, reducing to a window, or using a tower of smaller machines." Followed through: the flags are applied to entries (the At a glance table lists "1 list of counting or locating results" in section 2, L22; "the clause at every non-top gear is proved by a counting argument (2C)", L38).

#### e. CLOSINGS

- e1. Parent uniqueness of a node (L193). Class (i): "149 is a rung of both 29 and 59, so a node's parent is not unique." Kernel `not_parent_unique`.
- e2. Converse of copy form ⇒ RangeStatement (L208). Class (i): "The converse fails, because RangeStatement also admits pairs off the copies, such as (41, 43) and (59, 61)."
- e3. `total_blame_iff_primorial` (L210). Class (i): "is true, but vacuous for q ≥ 7, because copy 1 = (29, 31) lies inside its bound."
- e4. The reading "both legs ≤ Q" of Loss_q (L239-240). Closed by a described case, no numbers: "a twin copy with 30j − 1 = Q and Q + 2 a prime above √ρ would fall in none of the three parts." Nearest class (i).
- e5. The requested form of the four-classes statement for p ≤ q (L275): "The requested form is false for p ≤ q (see section 4)." Class (i) by reference; the instance is in section 4 of the document.
- e6. Periodicity of "both legs prime" (L398-400). Class (ii), kernel `legsPrime_no_period`: ""both legs prime" is not N-periodic for any N ≥ 1."
- e7. The wall below seven (L468-469). Class (ii), kernel `wall_fails_below_seven`, `wall_iff`: "For every X < 7 and every p > X: X# ≤ p²."
- e8. The other square solutions of the boundary (L502). Class (ii), kernel `sq29_class`, `sq9_class`: "the boundary kills are at g ≡ 19 (case 1) and g ≡ 17 (case 19), and the other square solutions give no kill."
- e9. The rule excluding counting and locating as results (L154). Class (iv) by rule: "general statements of a type the working rules exclude as results. Counting means budget or density bounds. Locating means bounding the height of a revealed copy, reducing to a window, or using a tower of smaller machines." No instance; the reason given is "the working rules".
- e10. Instance data (L5, L148, L548). Closed as not-a-result by the owner's rule: "INSTANCE: holds at particular q only. It is a check, not a proof."; "`small_cases` (RangeStatement at q = 7..23, with witness p = 29) is an instance, listed in section 5."
- e11. Summary lines of the two rounds that announce refutations whose instances are in section 4 (L35-38): "C7's small-case remark is refuted (row 44)"; "The acting clause "both act on the least split copy ⇔ c > d" is refuted in general (section 4, row 46)"; "the attribution of one cited import is refuted (row 47)"; "three statements are refuted (rows 48 to 50)". Class (i) by reference.
- e12. (L340) "The existential square form does not make g prime." A stated limit of 1.9 (vi); no instance given.

#### f. LOOSE ENDS

- f1. (L31, L39) "C7 to C12 were not examined in that round and stayed in section 3."; "C9 (3.6) and C10 (3.7) were not examined and stay in section 3."
- f2. (L37) X10: "strict increase at every consecutive gear pair stays open (3.10)."
- f3. (L38) C1E: "the top gear stays open (3.2)."
- f4. (L34) "2A.4 stays in scratch Lean."; scratch files live in a temp scratchpad folder, "not added to the kernel" (L151).
- f5. (L169) "The three modules are registered at the end of `proofs/lakefile.toml` and are not in defaultTargets."
- f6. (L175, L472) Unused hypotheses left in kernel statements: "serves_interval is the same as serves_interval_of_le with three unused hypotheses."; "nextprime_sq_lt_primorial keeps two unused hypotheses; it is a special case of wall_inequality_nat."
- f7. (L271) Shared class: "The case c\* = 1 is not excluded."
- f8. (L544) RangeTopBand scope: "It has no formal λ(g) and no theorem λ(g) = h\* (derived_machine B2, B5); that step combines top_band_live_iff and pass_mono on paper (2B.11)."
- f9. (L547) "RangeStatement admits twin pairs off the copies. So the reach equivalences in 1.2 and 1.3 are about twin nodes, not copies. The copy form implies RangeStatement in one direction only (1.5)."
- f10. (L142) Record symbols "defined only in the record they cite" (m_r, v(m), tail(r), Anc, S_1, Γ_q, exposure, lap, stretch, clearance class); not defined in this document.
- f11. (L529) "The paper-only parts of the former 2A.2 (the cofactor κ, the 2-adic classes, no h dividing both legs, the case-19 boundary leg) are now in 2B.12." Left on paper.

#### g. CONSTRUCTION ARGUMENTS

- g1. (L47) "The primes 2, 3 and 5 lay out the copies and never divide a leg."
- g2. (L63) "Home copy of g: a copy with a leg equal to g. This is the one kind of strike by g that cannot act." Kernel form at L370: "The next gear q' strikes a survivor j ≥ 1 of q only by acting, or at its home copy." Not stopped (kernel).
- g3. (L187-192) Anatomy of a failure: "A first bad node t has a good predecessor a whose only rung is t."; "Passing from a to a⁺ loses at most the rung a⁺."; "NS ⇒ RANGE ⇒ twins unbounded." The entry is a set of equivalences and implications for a failure; its last statement is L193: "149 is a rung of both 29 and 59, so a node's parent is not unique."
- g4. (L219-222) "Not-Range(q) ⇔ Loss_q is empty and every low-half survivor x satisfies both of these: some U⁻ gear p strikes x ...; some gear g of U⁻ ∪ B strikes the mirror M − x". This is where the height split stops in section 1: an equivalence for the failure, kernel `not_range_iff`, `not_range_iff_residue`.
- g5. (L223-228) "Growth lemma (from Bertrand): every prime p with 7 ≤ p ≤ q has 2p² < q#, so p ≤ Q ≤ Q\*." Consequences listed, including "S_q is invariant under the mirror." Not stopped (kernel).
- g6. (L249-252) Composite legs in the high half: "L = h·c with h = minFac L in B, c prime and h ≤ c < 2h; h acts, and c does not act when c > h". Not stopped (kernel).
- g7. (L291-294) "a gear dividing a leg of each member divides q# − 2, q# or q# + 2; a prime g > q divides q# − 2 or q# + 2."; "(30s + 1) + (30s' + 1) = q# + 2, so a gear with q# + 2 < 2g² acts on at most one member". Not stopped (kernel).
- g8. (L307) "Both members survive or neither does. They survive ⇔ gcd(225d² − 1, M) = 1."
- g9. (L318-321) "A prime g > q never divides both legs of a cross pair ... So a prime g > q strikes both members ⇔ g | (q# − 2)(q# + 2) and g | d, and the two struck legs are of one type. It deletes both members ⇔ in addition 15d ≤ ρ − g². Acting on s alone forces g² + 15 ≤ ρ, so g ∈ U⁻."
- g10. (L324-325) "The acting set of s ⊆ U⁻ ⊆ the acting set of s'. On the core d ≤ R, both acting sets equal U⁻."
- g11. (L343-346) "A survivor j ≥ 1 is deleted ⇔ it is not a twin copy. ... The copy-form range statement ⇔ some survivor pair is not doubly deleted. One gear deleting both members needs g | q# ∓ 2, g | d and g² ≤ 30s + 1." The argument stops at this equivalence in section 1.
- g12. (L360) "The non-revealed survivors of [1, M) are the disjoint union, over g ∈ U_q, of F_g ... Gear g acts on every member of F_g."
- g13. (L365) "Each leg has at most one non-acting prime factor."
- g14. (L367-369) "Survivors with 30j + 1 ≤ q² are twin copies. Suppose no prime lies in (q, q'). A non-twin survivor with 30j + 1 ≤ q'² has j = (q'² − 1)/30, a prime lower leg, and P(j) = q'."
- g15. (L388-393) "Every g ∈ G_X has 2g² < X# (Bertrand). So every gear of G_X acts on every copy k + P_X."; "At copies k ≥ 1, the acting and acting-free deletion patterns differ exactly at the twin copies with a leg ≤ X."
- g16. (L398-400) "copy j + (30j − 1)N has lower leg (30j − 1)(1 + 30N); "both legs prime" is not N-periodic for any N ≥ 1."
- g17. (L438-440) "The residues r + kN (k < g) are distinct and cover Z/g. A class mod N that g never strikes forces g | N. A class struck by no prime in [7, X] has ∏_{7≤p≤X} p | N, and that product is ≤ N."
- g18. (L447) "No larger gear acts on c_g, because every prime h > g has h² > g² + 30."; (L449-450) "A composite leg has a prime factor h with 7 ≤ h < g. Both legs are prime ⇔ no prime h with 7 ≤ h < g divides a leg."
- g19. (L474) "For every q ≥ 7, every g at most every prime above q (so every gear g ≤ q') and every j ≥ q#/30 = M: g² ≤ 30j + 1."
- g20. (L480-481) "some k with 1 ≤ k ≤ q' − 1 has q' dividing a leg of copy r + kM, and q' acts on it (lap_bound_sharp). This bound is attained (section 4, row 13)."
- g21. (L483-486) Silent classes: "X# ≤ 30N"; "p² < 30N"; "The class has at most one member j ≥ 1 with 30j ≤ X# ..., and at most one with 30j + 1 < p²".
- g22. (L494-498) "For h ≤ g: h | g² + a ⇔ h | (g − h)² + a"; "2h ≤ (g − h)² + a"; so "h divides neither g² + a nor g² + a + 2" inside the window "(g − h')² + a + 2 < 2h'". Stated limit at L502: boundary kills exist "at g ≡ 19 (case 1) and g ≡ 17 (case 19)".
- g23. (L526) "if (p_n − p_{n−r})² + b_c < K_c·p_{n−r}, none of p_{n−1}, …, p_{n−r} kills c_{p_n}." The rule is conditional on the window inequality; nothing in section 1 says when the inequality holds.

### Stretch 6B: lines 559-849 (section 2 opening, 2A, 2B.1 to 2B.13)

Section 2 heading (L561): "General, proved on paper or in scratch Lean, not yet in the kernel". 2A status (L563): "Checked in scratch Lean files (GENERAL-PROVED; not in the kernel)". 2B status (L575): "Proved on paper (GENERAL-PROVED or GENERAL-REPAIRED; not in the kernel)".

#### a. OBJECTS

- a70. Landing together (L568): "(d, e) and (d', e') land together (d a window offset, e = ±1 a leg)".
- a71. Translate and phase vector (L578): "the translate kM + [1, M − 1]"; "the phase vector (−kM mod g) over g ∈ U_q".
- a72. `C_q^free`, `C_q^act` (L579, L582): "the set of U_q phase vectors whose acting-free strikes cover every survivor of [1, M − 1]."; "the same set with acting strikes."
- a73. Run data (L604-606): "x + R, with 0 = r_0 < … < r_N"; "its pair of classes {u_p, u_p + t_p}, where u_p = −a_p − x".
- a74. `comb_g(L)` (L616): "comb_g(L) = 2⌊L/g⌋ + min(L mod g, 1) + [L mod g > σ_g] is the largest number of g-teeth in L consecutive copies (written c_g(L) in the record)".
- a75. `τ_g(N)` (L617): "τ_g(N) = ⌊(N − 1)/2⌋·g + [N even]·σ_g is the least span of N teeth".
- a76. `κ_g` (L621): "15σ_g = κ_g·g ± 1, with κ_g = 1, 2, 4, 7 for g ≡ ±1, ±7, ±11, ±13 (mod 30)".
- a77. Service interval, `T`, domination, `N` (L628-633): "A revealed copy (p, p + 2) serves exactly the primes q ∈ [σ(p + 2), p)."; "T is the set of all revealed copies"; "M dominates R ⇔ p_R ≤ p_M ≤ σ(p_R + 2)# − 2."; "N = ⋃_r tail(r)".
- a78. Head copies and position (L647, L650): "the case-1 head copies (upper leg g²)"; "a copy at position n ≥ 2 of gear g".
- a79. Hand-off and `X(g)` (L665-671): "the revealed gears 7 = g_0 < g_1 < … are infinite with g_{i+1}² + B ≤ (g_i² + A)# for all i"; "With P = (g² + A_g)#"; "X(g) = isqrt(P − 41)".
- a80. Children of an escape class (L686-689): "one zero child, holding at most the gear h; e_h struck children; h − 1 − e_h escaping children."
- a81. `R` of 2B.7 (L696): "no class is doomed ⇔ every escape class holds a prime g with g² + A and g² + B both prime ⇔ every class holds infinitely many such g."
- a82. Setup of 2B.9 (L735-738): "The gears 7..q split into fixed gears and free gears; R is the product of the free gears and m = M/R."; "K is a set of n offsets inside the window [0, W]."; "The fixed residues miss K (H1) and strike every other offset of [0, W] (H2). u is their CRT residue in [0, m)."; "The upper gears g_j > q are distinct, of any size. G = ∏g_j, and B is a class mod G."
- a83. Box, `Y_r`, B8 configuration, rigid box (L741-745, L753): "the copies s in [1, M − 1 − W] with s ≡ u (mod m), s ≡ B (mod G), and the survivors of s + [0, W] exactly s + K"; "t mod r ∉ Y_r for each free gear r"; "the B8 configuration (k + 1 free gears, k upper gears)"; "When R < G there is at most one aligned copy".
- a84. `N_max(H, G)` (L767-768): "N ≤ N_max ⇔ T_G(N) ≤ H − 1."
- a85. `h*` (L775): "the largest non-inert prime h\* ≤ g − d0".
- a86. Cofactor `κ` of a kill (L791): "write d² + b = κh (h divides the leg g² + b ⇔ h divides d² + b, kernel dvd_shift)".
- a87. First-lap kill (L798-802): "a first-lap kill has d even; d² ≡ −b (mod h); d² ≥ 2h − b; d ≥ √(2h − 30)."
- a88. Derivation operator (L815-821): "Der_int(O) = D", "the fixed points are the f_C, and D is the least fixed point", "tower P^k", "the limit L". Named; not defined in this document.
- a89. `U` of the barrier (L822): "U admits total blame b(j) = lpf(30j − 1)". Not defined further here.
- a90. Palindrome `d*` and antipodes (L832-833): "d\* = the least odd d with gcd(225d² − 1, M) = 1"; "antipodes: legs q#/2 + 14 and q#/2 + 16".
- a91. `R(g, h)` (L825): "the copy E2 record R(g, h) for all gear pairs". Named only.
- a92. Path B (L845-847): "Path B translation B1.2, exact transfer B1.7, preservation of forced pairs, and orbit sizes F7." Named only.

#### b. EXACT LAWS

- b56. 2A.4 Signed landing rule (L567-573). Status: GENERAL-PROVED, "[Lean scratch: `C2CoincideAx.lean`]", not in the kernel. "For every modulus r coprime to 30, (d, e) and (d', e') land together ... ⇔ one of: e' = e and d ≡ d' (mod r); e' = −e and 15(d − d') ≡ e (mod r)."; "At gap level: the gaps d and d' give a cross-leg coincidence for some choice of legs ⇔ 15(d − d') ≡ ±1 (mod r)." Lean: land_together_iff_zmod, gap_cross_iff.
- b57. 2B.1 (i) (L578-580). Paper, every q ≥ 7: "the translate kM + [1, M − 1] is fully deleted by the acting gears 7..isqrt(q#) ⇔ the phase vector (−kM mod g) over g ∈ U_q lies in C_q^free."; "k ↦ (−kM mod g)_g is a bijection mod ∏U_q."
- b58. 2B.1 (ii) (L581-583). Paper: "Range(q) ⇔ 0 ∉ C_q^act ⇔ [some s ∈ S_q with 30s − 1 ≤ g_max has both legs prime] or [0 ∉ C_q^free]."; "An empty C_q^free is sufficient for Range(q), not necessary."
- b59. 2B.1 (iii) lift law (L584-586). Paper: "g ∈ U_q strikes s + kM ⇔ k ≡ −s·M⁻¹ ± (q#)⁻¹ (mod g); g acts on it ⇔ k ≥ 1 or g² ≤ 30s + 1."
- b60. 2B.1 (iv) coincidence law (L587-589). Paper: "a clearance class meets a tooth ⇔ g | q# ∓ 1; two teeth meet ⇔ g | q# ∓ 2."
- b61. 2B.2 survivor structure (L591-601). Paper, every q ≥ 7: "|S_q| = ∏_{7≤g≤q}(g − 2) per period M."; "The range copies are exactly [⌊(q + 1)/30⌋ + 1, M − 1], and the omitted copies are never survivors."; "survivor class 0 has no copy in the range; each of the other ∏(g − 2) − 1 classes has exactly one copy in the range."; "The affine stabiliser of S_q is {j ↦ uj : u² ≡ 1 (mod M)}. It contains no translations."; "S_{q'} → S_q is onto and exactly (q' − 2)-to-1."; "Each g > q strikes exactly two of the g subclasses mod M·g of every class, one per leg, and acts on nothing below ⌈(g² − 1)/30⌉."; "Among the copies of S_q, the ones acted on by no gear above q are copy 0 and the twin copies with legs above q."; "Using the machine gears only: some range copy is struck by no gear ≤ q." In Lean already: RangeGen4.surv_iff_coprime, surv_iff_lt_P.
- b62. 2B.3 (i) run characterisation (L604-609). Paper, every q: five conditions ("G strikes every offset; every p in 7..q avoids R with its pair of classes ...; every non-member of [0, r_N] is covered by some p; G² ≤ 30x + 1; 1 ≤ x ≤ M − 1 − r_N").
- b63. 2B.3 (ii) lane rule (L610). Paper: "p strikes x + c + kG ⇔ k ≡ G⁻¹(u_p − c) or G⁻¹(u_p + t_p − c) (mod p). These are two distinct slots."
- b64. 2B.3 (iii) cap by one machine gear (L611-613). Paper: "a machine gear p alone caps a consecutive-teeth run at 2(p − 2), so gear 7 caps every such run at N ≤ 10; N = 10 forces G ≡ ±1 and T ≡ 0 (mod 7)."
- b65. 2B.3 (v) comb (L615-619). Paper: comb_g(L), τ_g(N); "three consecutive teeth span exactly g; one gear striking three copies within a span below 2g has two of them exactly g apart."
- b66. 2B.3 (vi) tooth law (L620-623). Paper: "15σ_g = κ_g·g ± 1 ...; consecutive teeth σ_g apart differ in cofactor by 2κ_g; on teeth, acting ⇔ cofactor ≥ g." In Lean already: acting_pair_law, distance_law, centre_law (L624).
- b67. 2B.4 service, chain, domination, crossing (L626-634). Paper; "set identities over the service intervals and hold for any sets as stated": "RANGE ⇔ chain(T)"; "chain is upward-closed."; "RANGE ⇔ chain(S_1 ∪ N)"; "for sets of primes ≥ 29, chain(S) ⇔ S meets (r, r# − 2] at every prime r ≥ 7."
- b68. 2B.4 anchors (L635-638). Paper: "Given RANGE, chain(S_1) ⇔ m_r > r at every live r."; "Failure at r ⇔ g_r² + A ≤ r, and then m_r⁺ + 2 > r#."; "RANGE ∧ ¬chain(S_1) ⇔ RANGE ∧ (S_1 is finite, or some consecutive (m, m⁺) has m < σ(m⁺ + 2) ≤ v(m))."
- b69. 2B.4 transport F4 and fixed-row criterion F6 (L639-640). Paper: "c_h ∈ S_1 ⇔ some revealed p > h has p ≡ h² + A_h (mod (h−)#). For h > r (h ≥ 11), this class meets (r, r# − 2] only in c_h."; "row f kills every unit class of (x² + a)(x² + a + 2) ⇔ (f = 5, a ≡ 4) or (f = 3, a ≡ 0 or 2). This never happens in base 30."
- b70. 2B.5 shelves and regions (L642-649). Paper, all gears: "The shelves tile j ≥ 2."; "The acting set on every copy of shelf(g) is exactly the primes in [7, g]."; "The regions tile j ≥ 2, except the case-1 head copies (upper leg g²), which are never revealed."; "Every revealed j ≥ 2 lies in the region of its top acting gear."; "chain(revealed region copies) ⇔ RANGE."
- b71. 2B.5 position, region and direction lemmas (L650-654). Paper: "a copy at position n ≥ 2 of gear g has legs strictly between g² + 30 and g'²."; "a copy in region g, and also c_{g'}, is revealed ⇔ no prime in 7..g divides a leg."; "neither c_g nor any missed copy with lower leg below p_R dominates R; c_{g'} dominates R ⇔ c_{g'} is revealed and g'² + B' ≤ σ(p_R + 2)#."
- b72. 2B.6 strikes on c_g (L658-661). Paper, all gears: "A row h < g strikes c_g ⇔ g² ≡ −A or −B (mod h), i.e. g mod h ∈ E_h."; "The four targets are distinct mod every h ≥ 7."; "|E_h| = 2 + (−A/h) + (−B/h), except for (7, case 1)."
- b73. 2B.6 range membership and hand-off (L663-672). Paper: "c_g lies in machine q's range ⇔ q − A_g < g² ≤ q# − B_g."; "Hand-off equivalence: every q ≥ 7 has a revealed missed copy in its range ⇔ the revealed gears 7 = g_0 < g_1 < … are infinite with g_{i+1}² + B ≤ (g_i² + A)# for all i. This target implies RANGE."; four equivalent forms of one hand-off (L666-670); "X(g) = isqrt(P − 41) is non-decreasing."; "Slack step: u_{i+2} < p_{i+1}·u_{i+1} ⇒ Δ_{i+1} > Δ_i."
- b74. 2B.6 escape classes (L674-677). Paper: "An integer n ≥ 2 is a revealed gear ⇔ n lies in a level-(n − 1) escape class."; "Cutoff criterion: every striker of c_g is live, so c_g is revealed ⇔ g mod 30·∏_{7≤h≤λ(g)} h is in a level-λ(g) escape class."; "The gears acting on c_m are exactly the primes 7..m. This holds for any integer m ≥ 0 except 6 and 10."
- b75. 2B.6 forward arrows (L679-681). Paper: "chain(S_1) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE."; "chain(S_1) ⇒ chain(S_stretch) ⇒ chain(regions)." In Lean already: 1.16 (L683).
- b76. 2B.7 escape tree and doom (L685-697). Paper, all levels: children split (L686-689); "Descendant sets are non-empty."; "A class is doomed ⇔ it holds no revealed gear ⇔ every prime g ≡ r_C (mod M_P) has a composite leg."; "Non-doom is inherited upward, and doom downward."; "x(x² + A)(x² + B) has no fixed prime divisor on any escape class, and both leg polynomials are irreducible."; "No finite row set certifies doom. [imports Dirichlet]"; "With the acting bound removed, every class is doomed and the tree is unchanged."; "Entering law: row λ(g) strikes c_g ⇔ g − λ is an even root of x² ≡ −A' (mod λ)."
- b77. 2B.8 common divisors (L700-704). Paper (gcd form), every q: "gcd(L1, H1) = gcd(d, q# − 2) and gcd(L2, H2) = gcd(d, q# + 2); gcd(L1, H2) and gcd(L2, H1) divide M."; "So AB_q ⊆ {the primes of (q# − 2)(q# + 2) in U⁻}, and every sole striker lies in AB_q."; "The divisor form is in Lean (RangeGen3.same_minus_iff, same_plus_iff, no_cross_strike, deletes_both_mem_uMinus). The gcd form is on paper."
- b78. 2B.8 cofactor form (L705-711). Paper: "g < m_g and E_g is odd; ρ − g² = gE_g + 2 (for q# − 2) or gE_g (for q# + 2); at d = gk (k odd), g acts on both members ⇔ 15k ≤ E_g; the struck legs are g(m_g ∓ 15k); the pair survives ⇔ gcd(m_g² − 225k², M) = 1; every d in the band satisfies d ≤ M − 4, so the band lies in the range."
- b79. 2B.8 residue law (L712-715). Paper: "For every odd prime p ≤ q, m_g is a root of x² − E_g·x + s (mod p). The roots are m_g and −g."; "E_g² − 4s is a square or 0 mod p."; "Mod 3: 3 ∤ E_g for q# − 2, and 3 | E_g for q# + 2."
- b80. 2B.8 no empty band for q ≥ 11 (L716-721). Paper plus kernel: "2q# ∓ 4 + e² is not a square for any odd e ≤ 13."; case split by least odd non-residue prime "q# − 2: 5, 3, 11, 7, 3, 5, 17; q# + 2: 3, 5, 3, 3, 11, 3, 3."; "q = 11 and q = 13 are settled directly: 4785 and 60225 are not squares."; "With RangeGen3.band_empty_minus/plus, every U⁻ prime of q# ∓ 2 has a non-empty band for q ≥ 11."
- b81. 2B.8 band width (L722-727). GENERAL-REPAIRED, "[certificate]": "Every factorisation q#/2 − s = g·m with g < m and odd E = m − g ≤ 10⁸ is one of exactly 43, all at q ≤ 41: 8 with g = 1, 22 with g even, and 12 with g an odd prime (listed in 5.4)."; "Hence E_g ≥ 51 for every q ≥ 11, and E_g > 10⁸ for every q ≥ 43."; "p_E ≤ 113 for every odd E ≤ 10⁸, and the primes q = 11..109 are checked completely."
- b82. 2B.8 survivor test from the gap (L728-730). Paper: "If no prime p in 7..q divides (15kE_g)² − (225k² + s)², the pair at d = gk is a survivor pair."; "At k = 1 the test number is (15E − 226)(15E + 226) for q# − 2, and (15E − 224)(15E + 224) for q# + 2."
- b83. 2B.9 box law (L741-744). Paper, every q ≥ 7: "These copies are exactly s = u + m(v0 + Gt), for 0 ≤ t < T, with t mod r ∉ Y_r for each free gear r, within the range bounds."; "|Y_r| ≤ 2n."; "H2 is needed: without it, the formula and the raw count differ in 387 of 400 check boxes."
- b84. 2B.9 single landing (L745-747). Paper: "T ≤ ⌈R/G⌉ ≤ r_min, so each (r, d, e) class excludes at most one t."; "For k ≥ 1, R < r_0·G."; "So B8's hypothesis R ≥ (2n(k + 1) + 3)G forces r_0 > 2n(k + 1) + 3, and r_0 ≥ 2n + 3 when k = 0."
- b85. 2B.9 edge law, translation, rigid boxes, partition (L748-754). Paper: "s = 0 ⇔ u = v = 0."; "The top cut removes ⌈(1 + W + u)/m⌉ − 1 values of v."; "A window [lo, hi] anywhere in the range reduces to [0, hi − lo] with shifted data."; "When R < G there is at most one aligned copy, s = u + m·v0."; "Branching on uncovered offsets partitions the covering tuples into boxes, and the capacity prune loses none."
- b86. 2B.10 R1 containment (L757). Paper, "for every q ≥ 7, every G and every N": "a one-gear run of G with offsets 0 = r_0 < … < r_N has r_N + 1 ≤ h(q + {G}), and h(q + {G}) is finite."
- b87. 2B.10 R2 gear-7 lane law (L758-760). Paper, every G coprime to 7: "among K = 7a + r consecutive same-lane teeth, at most f(K) = K − 2a − max(0, r − 5) escape gear 7; K(n) = n + 2⌊(n − 1)/5⌋ is the least K with f(K) ≥ n."
- b88. 2B.10 R3 span floor (L761). Paper, every G coprime to 105: "any N teeth of G that escape gear 7 span at least T_G(N) = (K(⌈N/2⌉) − 1)·G + [N even]·σ_G. For N ≤ 10 this is τ_G(N)."
- b89. 2B.10 R4 exact gear-7 floor (L762-764). Paper, every prime G ≥ 11: "the least span E_7(G, N) of N gear-7-escaping teeth is fixed for every N by G mod 7 and σ_G mod 7, through a table periodic in N (e_{i+10} = e_i + 7G); E_7 = T_G for every N exactly when (G mod 7, σ_G mod 7) is (1, 0) or (6, 0)."
- b90. 2B.10 R5 monotone ceiling (L765). Paper: "h(q + {G}) ≤ h2(G), with equality when G is the next prime after q."
- b91. 2B.10 R6 ladder (L766-769). GENERAL-REPAIRED, every q ≥ 7: "T_G(N) ≤ E_7(G, N) ≤ r_N ≤ h(q + {G}) − 1 ≤ h2(G) − 1."; "Also N ≤ (10(H − 1)/G + 30)/7."
- b92. 2B.10 R7 Jacobsthal link (L770). Paper, every q: "h2(q) ≥ Y_7(q) ≥ ⌊(j(q#) − 1)/30⌋."
- b93. 2B.11 top-band law (L773). Per-row law in kernel (1.21), the step to λ(g) on paper: "For every gear g and every row h with 2g/3 < h < g, in both cases: h is live on g ⇔ e_h > 0 and (g − h + 1)² ≥ 2g + 1 − B', i.e. g − h ≥ d0(g)."
- b94. 2B.11 λ characterisation (L774-776). Paper, every gear g ≥ 7 and every c in [2/3, 1): "λ(g) > cg ⇔ some non-inert row lies in (cg, g − d0(g)]."; "If the largest non-inert prime h\* ≤ g − d0 exceeds 2g/3, then λ(g) = h\*."; "A quarter of the unit classes are inert: 144 of 192 unit classes mod 840 are non-inert in case 1, and 24 of 32 mod 120 in case 19."
- b95. 2B.11 λ bound (L777-779): "**λ(g) > 2g/3 for every gear g ≥ 41.** [imports BMOR 2018, an explicit prime-count estimate in arithmetic progressions, for g ≥ 1.2·10¹⁰] [certificate: a chain of 112 certified non-inert primes covering g < 1.46·10¹⁰]"; "Each chain step is a general lemma covering every real g in [3p_i/2, 3p_{i+1}/2)."; "Gears 41, 43, 47 and 53 are done by hand."
- b96. 2B.11 exceptions (L780): "The gears with λ(g) ≤ 2g/3 are exactly 7, 11, 13, 23 and 37, with λ = 0, 0, 7, 13, 23."
- b97. 2B.11 window form W (L781-785). Paper, "for every level P' ≥ 23 and every escaping descendant class": "the class has at most one member x in (P', max(37, 3P'/2)]; that member is a prime gear of the class's case; x ∈ Cap(P') ⇔ no row h in (P', x) has e_h > 0 and (x − h)² ≥ 2h − B'. This rests on the λ bound above."
- b98. 2B.11 distance to the top row (L786-787). Paper: "g − λ(g) ≥ d0(g) for every gear g ≥ 19."; "the bound λ(g) > 2g/3 for g ≥ 41 is equivalent to this: every interval (2g/3, g − d0(g)] with g ≥ 41 holds a non-inert prime."
- b99. 2B.12 cofactor detail (L790-794). Paper: "κ is even and carries the whole {2, 3, 5}-part of d² + b; the 2-adic classes are exact: v2(d² + 12) = 4; v2(d² + 28) ≥ 5 when d ≡ 2 (mod 4); v2 = 1 for b = 10 and b = 30; no h divides both legs; the case-19 boundary kill (g ≡ 17 mod 30, κ = 2) is on the lower leg g² + 10."
- b100. 2B.12 killer ordering (L795-797). Paper, every gear g: "ordered by distance d = g − h, the killers of c_g have strictly increasing cofactor κ, over both legs together; so the least-κ killer is the nearest."
- b101. 2B.12 first lap (L798-804). Paper, every row h ≥ 7: "There is at most one even root per leg constant b, and at most 4 first-lap targets per h (an upper bound, not claimed sharp). The clause is vacuous for h = 7, 11 and 13."
- b102. 2B.12 reduction (L805-808). GENERAL-REPAIRED, every q and r: "Take a gear g with √q < g ≤ √(q# − 32) and at least r lower gears, and let h_r be its r-th lower gear. If g satisfies its window at h_r, then R8(q, r) holds."; "The window is sufficient, not necessary."
- b103. 2B.12 top-gear anchor and all-r equivalence (L809-812). Paper: "q# ≥ 3q(q + 1) > q² + 32 (Bertrand), so c_q lies in machine q's range."; "no lower gear kills c_g ⇔ both legs of c_g are prime; so R8(q, r) at every r is equivalent to a revealed missed copy in the range, which gives RangeStatement q."
- b104. 2B.13 derivation operator (L815-821). Listed as general, "lower bearing" (L814), by name: "Der_int(O) = D; idempotence; the fixed points are the f_C, and D is the least fixed point; tower P^k class counts 2^(2k+1); diagonal acting, persistence and the next-digit law; the limit L."
- b105. 2B.13 barrier (L822): "U admits total blame b(j) = lpf(30j − 1), so any blame-forbidding property must fail in U and cannot follow from T."
- b106. 2B.13 field_to_range G3 (L823-825): "four-runs and the repaired (13)"; "one gear takes at most 2 of any 5 consecutive copies, and distances 1, 2 and 3 force gear 7, gears 29/31, and gears 11/23 respectively."
- b107. 2B.13 field_to_range G4 and G5 (L826-830), by name: "the Γ_k formula, depth bounds, onset, and the (16')(a)–(d) laws; the (15) doubled-pair decomposition; the (14) lift law, which the record flags as a tower reading."; "transport and split."
- b108. 2B.13 field_to_range G6 (L831-833): "palindrome: d\* = the least odd d with gcd(225d² − 1, M) = 1; antipodes: legs q#/2 + 14 and q#/2 + 16, and 7 is the only machine striker, for all q (checked to q = 113)."
- b109. 2B.13 shelves and stretches (L834-839), by name: "shelf silence, deferral and silent runs; cofactor structure; the p1/p2 formulas; protected-stretch formulas (L = p1 only at g = 13; l ≥ 3 for g ≥ 31); comb D1–D5."
- b110. 2B.13 D7 and D8 (L840): "[imports CRT and Shiu]". No statement given.
- b111. 2B.13 kills (L841-844), by name: "the kill rule, the distance law and the sharing law E7/E8; inert-class characters and Pell recurrences; whole-run inert pairs."
- b112. 2B.13 gear pairs and Path B (L845-847), by name: "joint strikes of gear pairs (F1, F2); Path B translation B1.2, exact transfer B1.7, preservation of forced pairs, and orbit sizes F7."
- b113. 2B.13 first-strike separations (L848): "of twin, cousin and sexy pairs (F4, F5). The record only checks them; the audit derives them from the closed forms of a_g, for example p ≡ 11 gives F_q − F_p = (7 − 2p)/15."

#### c. UNEXPLAINED REGULARITIES

- c4. Band width (L723-727): exactly 43 factorisations with odd E ≤ 10⁸, "all at q ≤ 41: 8 with g = 1, 22 with g even, and 12 with g an odd prime"; "p_E ≤ 113 for every odd E ≤ 10⁸". The exclusion mechanism is given (least odd non-residue prime); the document adds "10⁸ is a fixed constant; this gives no growth of E_g in q."
- c5. (L776) "A quarter of the unit classes are inert: 144 of 192 unit classes mod 840 are non-inert in case 1, and 24 of 32 mod 120 in case 19." No mechanism given in this document.
- c6. (L780) "The gears with λ(g) ≤ 2g/3 are exactly 7, 11, 13, 23 and 37, with λ = 0, 0, 7, 13, 23." An exact exception list; the bound above it rests on an import and a certificate chain (L777).
- c7. (L744) "H2 is needed: without it, the formula and the raw count differ in 387 of 400 check boxes."
- c8. (L833) antipodes: "7 is the only machine striker, for all q (checked to q = 113)."
- c9. (L661) "|E_h| = 2 + (−A/h) + (−B/h), except for (7, case 1)." The exception is listed with no reason.
- c10. (L677) "The gears acting on c_m are exactly the primes 7..m. This holds for any integer m ≥ 0 except 6 and 10." The exceptions are listed with no reason.
- c11. (L838) "protected-stretch formulas (L = p1 only at g = 13; l ≥ 3 for g ≥ 31)". Listed by name with these two facts; no mechanism here.
- c12. (L718-719) The least non-residue primes of the empty-band case split: "q# − 2: 5, 3, 11, 7, 3, 5, 17; q# + 2: 3, 5, 3, 3, 11, 3, 3." Listed as the proof's case table.

#### d. OWNER'S WORDS

None in this stretch. No words in L559-849 are attributed to the owner / the human.

#### e. CLOSINGS

- e13. An empty `C_q^free` as the criterion (L583): "An empty C_q^free is sufficient for Range(q), not necessary." Stated; no instance.
- e14. Translations in the stabiliser of S_q (L596). Class (ii), paper: "The affine stabiliser of S_q is {j ↦ uj : u² ≡ 1 (mod M)}. It contains no translations."
- e15. A fixed row killing every unit class (L640). Class (ii), paper: "row f kills every unit class of (x² + a)(x² + a + 2) ⇔ (f = 5, a ≡ 4) or (f = 3, a ≡ 0 or 2). This never happens in base 30."
- e16. A finite certificate of doom (L694). Class (ii) with an outside import: "No finite row set certifies doom. [imports Dirichlet]"
- e17. Doom without the acting bound (L695): "With the acting bound removed, every class is doomed and the tree is unchanged." Paper.
- e18. The empty band (L716-721). Class (ii), paper case split plus kernel `band_empty_minus/plus`: "every U⁻ prime of q# ∓ 2 has a non-empty band for q ≥ 11."
- e19. The record's band-width count and its use as growth (L726-727): "The record's count of 40 is corrected to 43."; "10⁸ is a fixed constant; this gives no growth of E_g in q."
- e20. The box law without H2 (L744). Class (i): "without it, the formula and the raw count differ in 387 of 400 check boxes."
- e21. The ladder R6 and the reduction of 2B.12 as originally written (L766, L805). Marked "(repaired)"; by the status word GENERAL-REPAIRED (L146) "the statement as written is false, and a weaker general form is proved". The refuting instances are not in L559-849.
- e22. Blame-forbidding properties following from T (L822). Class (ii), paper: "U admits total blame b(j) = lpf(30j − 1), so any blame-forbidding property must fail in U and cannot follow from T."
- e23. The (14) lift law (L829). Closed by a flag: "which the record flags as a tower reading." (A "tower of smaller machines" is one of the "locating" types "the working rules exclude as results", L154.) Class (iii), the label being the repo's own.
- e24. 2B.13 as a whole (L814): "Further general items, lower bearing". Listed by name; no reason given for the lower bearing. Class (v).

#### f. LOOSE ENDS

- f12. Everything in 2A.4 and 2B.1 to 2B.13 is "not in the kernel" (L563, L575); the parts already in Lean are named at L601, L624, L683, L704.
- f13. (L583) "An empty C_q^free is sufficient for Range(q), not necessary."
- f14. (L665) Hand-off equivalence: "This target implies RANGE." The target (infinitely many revealed gears with every hand-off) is stated as an equivalence, not proved here.
- f15. (L696) "R: no class is doomed ⇔ every escape class holds a prime g with g² + A and g² + B both prime ⇔ every class holds infinitely many such g." Stated as an equivalence.
- f16. (L727) "10⁸ is a fixed constant; this gives no growth of E_g in q."
- f17. (L773) "the step to λ(g) is on paper."
- f18. (L777, L785) The λ bound rests on "[imports BMOR 2018 ...]" and "[certificate: a chain of 112 certified non-inert primes covering g < 1.46·10¹⁰]"; window form W "rests on the λ bound above."
- f19. (L804) "at most 4 first-lap targets per h (an upper bound, not claimed sharp)."
- f20. (L808) "The window is sufficient, not necessary."
- f21. (L814-848) 2B.13 items listed by name with no statement in this document (derivation operator, "four-runs and the repaired (13)", "the Γ_k formula, depth bounds, onset", "transport and split", "D7 and D8", "inert-class characters and Pell recurrences", Path B items).
- f22. (L833) "for all q (checked to q = 113)": a statement for all q whose stated support here is a check to 113.
- f23. (L848) "The record only checks them; the audit derives them from the closed forms of a_g".
- Picked up inside the document (not counted): (L671) "The exact step law and the spans that force a strict increase are in 2B.18." is taken up at L935-956 (stretch 6C); (L614) "Gear-7 lane law: see 2B.10, R2." is taken up at L758-760.

#### g. CONSTRUCTION ARGUMENTS

- g24. 2B.1 (L578-583): "the translate kM + [1, M − 1] is fully deleted by the acting gears 7..isqrt(q#) ⇔ the phase vector ... lies in C_q^free"; "k ↦ (−kM mod g)_g is a bijection mod ∏U_q"; "Range(q) ⇔ 0 ∉ C_q^act". Stops at L583: "An empty C_q^free is sufficient for Range(q), not necessary."
- g25. 2B.2 (L592-600): "The range copies are exactly [⌊(q + 1)/30⌋ + 1, M − 1], and the omitted copies are never survivors. So: survivor class 0 has no copy in the range; each of the other ∏(g − 2) − 1 classes has exactly one copy in the range."; "Each g > q strikes exactly two of the g subclasses mod M·g of every class, one per leg, and acts on nothing below ⌈(g² − 1)/30⌉."; "Using the machine gears only: some range copy is struck by no gear ≤ q." The last sentence is where the entry ends.
- g26. 2B.3 (iii) (L611-613): "a machine gear p alone caps a consecutive-teeth run at 2(p − 2), so gear 7 caps every such run at N ≤ 10; N = 10 forces G ≡ ±1 and T ≡ 0 (mod 7)."
- g27. 2B.3 (v) (L618-619): "three consecutive teeth span exactly g; one gear striking three copies within a span below 2g has two of them exactly g apart."
- g28. 2B.4 (L628-634, L639): "A revealed copy (p, p + 2) serves exactly the primes q ∈ [σ(p + 2), p). RANGE ⇔ chain(T)"; "chain(S) ⇔ S meets (r, r# − 2] at every prime r ≥ 7"; "For h > r (h ≥ 11), this class meets (r, r# − 2] only in c_h." Stops at the anchor equivalences L636-638 ("Given RANGE, chain(S_1) ⇔ m_r > r at every live r.").
- g29. 2B.5 (L645-654): "The acting set on every copy of shelf(g) is exactly the primes in [7, g]."; "Every revealed j ≥ 2 lies in the region of its top acting gear."; direction lemma "neither c_g nor any missed copy with lower leg below p_R dominates R".
- g30. 2B.6 (L676-677): "Cutoff criterion: every striker of c_g is live, so c_g is revealed ⇔ g mod 30·∏_{7≤h≤λ(g)} h is in a level-λ(g) escape class."
- g31. 2B.7 (L686-696): the children split; "Non-doom is inherited upward, and doom downward."; "No finite row set certifies doom. [imports Dirichlet]"; "With the acting bound removed, every class is doomed and the tree is unchanged." Stops at L696, the equivalence R.
- g32. 2B.8 (L703, L711, L721): "So AB_q ⊆ {the primes of (q# − 2)(q# + 2) in U⁻}, and every sole striker lies in AB_q."; "every d in the band satisfies d ≤ M − 4, so the band lies in the range."; "every U⁻ prime of q# ∓ 2 has a non-empty band for q ≥ 11." Stops at L727: "10⁸ is a fixed constant; this gives no growth of E_g in q."
- g33. 2B.9 (L745-747, L753): "T ≤ ⌈R/G⌉ ≤ r_min, so each (r, d, e) class excludes at most one t. ... So B8's hypothesis R ≥ (2n(k + 1) + 3)G forces r_0 > 2n(k + 1) + 3"; "When R < G there is at most one aligned copy".
- g34. 2B.10 (L757-770): "a one-gear run of G ... has r_N + 1 ≤ h(q + {G}), and h(q + {G}) is finite."; "T_G(N) ≤ E_7(G, N) ≤ r_N ≤ h(q + {G}) − 1 ≤ h2(G) − 1. So N ≤ N_max(H, G)". The ceiling is in terms of h and h2; the entry ends at L770 with a lower bound on h2, "h2(q) ≥ Y_7(q) ≥ ⌊(j(q#) − 1)/30⌋."
- g35. 2B.11 (L773-787): "h is live on g ⇔ e_h > 0 and (g − h + 1)² ≥ 2g + 1 − B'"; "If the largest non-inert prime h\* ≤ g − d0 exceeds 2g/3, then λ(g) = h\*." Stops at L777, where the bound "λ(g) > 2g/3 for every gear g ≥ 41" is carried by "[imports BMOR 2018 ...]" and a certificate chain; restated at L787 as "every interval (2g/3, g − d0(g)] with g ≥ 41 holds a non-inert prime."
- g36. 2B.12 (L795-797, L809-812): "the killers of c_g have strictly increasing cofactor κ ... so the least-κ killer is the nearest."; "q# ≥ 3q(q + 1) > q² + 32 (Bertrand), so c_q lies in machine q's range."; "no lower gear kills c_g ⇔ both legs of c_g are prime; so R8(q, r) at every r is equivalent to a revealed missed copy in the range". Stops at L808: "The window is sufficient, not necessary."
- g37. 2B.13 barrier (L822): "U admits total blame b(j) = lpf(30j − 1), so any blame-forbidding property must fail in U and cannot follow from T."
- g38. 2B.13 (L825): "one gear takes at most 2 of any 5 consecutive copies, and distances 1, 2 and 3 force gear 7, gears 29/31, and gears 11/23 respectively."

### Stretch 6C: lines 850-981 (2B.14 to 2B.19; line 981 is blank and is the last line of this lane's range)

Section 2C and sections 3, 4 and 5 of the document start after L981 and are outside this lane's range. References to them from L1-981 are reported as references only.

#### a. OBJECTS

- a93. `M(X)`, `G'` (L851): "M(X) = ∏ of the primes in [7, X], so M(q) = M for machine q, and G' = nextprime(G)."
- a94. Notation of 2B.15 (L868): "r = g mod 30, u = g⁻¹ mod 30 as its least positive residue in [1, 29], and Q = ⌊g/30⌋, so g − 1 = 30Q + (r − 1). The struck legs are those of copies j ≥ 1."; `c(r)` (L874): "2Q + [u < r] + [30 − u < r] = 2⌊g/30⌋ + c(r)".
- a95. Split copy, `ε`, `h_p`, `h_q`, `c`, `R`, `R̄` (L889): "A split copy j ≥ 1 has p dividing one leg and q the other. ε = +1 when p divides the upper leg, h_p and h_q are the cofactors, and c = h_p − h_q. R = 1/p + 1/q mod 30d, and R̄ is its least non-negative residue."
- a96. `N(x)`, `D(x)`, `T(d)` (L896-897): "N(x) = 2x + d and D(x) = x(x + d)"; "T(d) = 15d, divided by 2 when d ≡ 2 (mod 4) and by 3 when 3 ∤ d".
- a97. `p*` (L898): "the class of −q mod 15d."
- a98. Shared striker, `R_ab(2)`, `x0` (L920): "A shared striker is a prime p dividing a leg u = g² + a of c_g and a leg v = (g + 2)² + b of c_{g+2}, with a, b the leg offsets of the two cases. R_ab(2) = (a + b + 4)² − 4ab, and x0 = (a − b − 4)/4 mod p."
- a99. `S(2)`, `H(2)`, private (L931): "S(2) = {7, 11, 13, 23, 29, 31, 37}"; "H(2) = 37"; "Every prime above 37 is private at w = 2."
- a100. `X(g)`, `I(g)` (L936): "X(g) = isqrt(P − 41) with P = (g² + A_g)# (2B.6), g' is the next gear, and I(g) = (g² + A_g, g'² + A_{g'}]."
- a101. `L(g)` (L954): "L(g) says a prime lies in (g² + A_g, g² + 4g + 14]".
- a102. `N_s`, `E`, `P` of 2B.19 (L959): "N_s = q#/2 − s = 15M − s = g·m, E = E_g = m − g and P = m + g."
- a103. Good k (L968): "the odd k with 15k ≤ E and gcd(m² − 225k², M) = 1."
- a104. Top gear (L972): "Call g a top gear of its side when E_g ≤ g, equivalently g ≥ √(N_s/2)."
- a105. `Λ(q)` (L976): "the capacity value of 2C". Defined in 2C, outside L1-981; `R_L` and "admissible" L (L977) are used and not defined in L1-981.

#### b. EXACT LAWS

- b114. 2B.14 (1) fourth-power law (L850-855). Paper and scratch Lean ("[Lean scratch: `c7_0926/C7Fourth.lean` (c7_fourth, c7_iff, c7_fails_below) and `c7_adjud_0926/C7Adjud.lean` ...]"), "[imports Bertrand's postulate ...; Mathlib `Nat.exists_prime_lt_and_le_two_mul`]"; "C7, second round; was 3.4". "For every gear G ≥ 19, M(G) ≥ G'⁴."; "Base: 7·11·13·17·19 = 323323 ≥ 279841 = 23⁴."; "Bertrand is the only import; no Rosser–Schoenfeld or prime-number-theorem bound is used." (L851)
- b115. 2B.14 (2) (L856): "Every natural X ≥ 19: M(X) ≥ nextprime(X)⁴."
- b116. 2B.14 (3) exact domain (L857-859): "For every natural X: M(X) ≥ nextprime(X)⁴ ⇔ X ≥ 19 (c7_iff, c7_fails_below)."; "Among gears, M(G) < G'⁴ exactly at G = 7, 11, 13, 17."
- b117. 2B.14 (4) step law (L860): "For consecutive primes a < b: b⁴ ≤ a⁵ ⇔ a ≥ 5 (step_iff)."; "This is the step G'' ≤ G'^{5/4} that 3.4 lacked."
- b118. 2B.14 (5) fifth-power law (L861): "M(G) ≥ G⁵ for every prime G ≥ 23 ... Among gears, M(G) ≥ G⁵ ⇔ G ≥ 23, and the failure set is exactly {7, 11, 13, 17, 19} (fifth, fifth_iff)."
- b119. 2B.14 (6) small-X ratio (L862-865). GENERAL-REPAIRED, "A finite statement, decided completely, with no import": "6·M(X) < p⁴ for every natural p > X with p ≥ 2; 7·M(X) ≥ p⁴ only at (X, p) = (17, 18)"; "7·M(X) < p⁴ for every prime p > X; 8·M(X) ≥ p⁴ only at X = 17, 18 with p = 19"; "The smallest gap nextprime(X)⁴ − M(X) is 15, at X = 0 and 1." Lean scratch: remark_a, remark_a_tight, remark_a_unique, remark_b, remark_b_tight, remark_b_unique.
- b120. 2B.15 (1) cofactor bijection (L867-873). Paper, "C8, second round; was 3.5", "No import: only the division algorithm and the inverse of a unit mod 30", "For every integer g ≥ 7 coprime to 30, prime or composite": "g divides at most one leg of any copy."; "30j + 1 = gh ⇔ h ≡ u, and 30j − 1 = gh ⇔ h ≡ −u (mod 30)."; "g acts on the struck copy ⇔ h ≥ g. So g does not act ⇔ h ≤ g − 1, with no boundary case."
- b121. 2B.15 (2) count (L874-883): "The number of copies j ≥ 1 with 30j + 1 < g² that g strikes is 2Q + [u < r] + [30 − u < r] = 2⌊g/30⌋ + c(r)"; table r = 1, 7, 11, 13, 17, 19, 23, 29; u = 1, 13, 11, 7, 23, 19, 17, 29; c(r) = 0, 0, 0, 1, 1, 1, 2, 1; block lemma (L883).
- b122. 2B.15 (3) per leg and (4) zero set (L884-886): "Below the square, g strikes Q + [u < r] upper legs and Q + [30 − u < r] lower legs"; "The count is 0 ⇔ g ∈ {7, 11}. So every gear other than 7 and 11 strikes a copy below its own square."; "This is the exact form behind section 4 row 28."
- b123. 2B.16 (1) correspondence (L888-895). Paper, "C11, second round; was 3.8", "No import: only the Chinese remainder theorem and inverses of units mod n", "every pair p < q; no condition d < p": "d·h_q = pc − 2ε, d·h_p = qc − 2ε, and 30dj = pqc − ε(p + q)."; "j ≥ 1 exactly when c ≥ 1, or c = 0 and ε = −1. c is even."; "On the least split copy, ε = +1 ⇔ 0 < R̄ < 15d. R̄ = 15d never occurs. R̄ = 0 ⇔ d = 2 and p ≡ 29 (mod 30)."
- b124. 2B.16 (2) constancy mod 15d (L896): "N(x) = 2x + d and D(x) = x(x + d) are 15d-periodic mod 30d. So R, and with it c, ε and [c ≤ d] of the least split copy, are constant on each class of p mod 15d. This is the argument 3.8 lacked (the record had only mod 30d)."
- b125. 2B.16 (3) least modulus, class level (L897): "c factors through T(d), and for every prime l | T(d) it does not factor through T(d)/l. The valid moduli are closed under gcd. T(d) = 15d ⇔ 12 | d".
- b126. 2B.16 (4) mirror (L898-902). GENERAL-REPAIRED: "R(p\*) = −R(p), so: c(p\*) = c(p) for every class; ε(p\*) = −ε(p) for every class except the single self-mirror class d = 2, p ≡ 29 (mod 30)".
- b127. 2B.16 (5) acting at every split copy (L903-907): "p acts ⇔ dp ≤ qc − 2ε, and q acts ⇔ p(c − d) ≥ d² + 2ε. q acts ⇒ p acts. Both act ⇒ c > d. c > d ⇒ both act, when 2p ≥ d² + 2."
- b128. 2B.16 (6) twin, cousin and sexy pairs (L908). "[certificate]": "For d ∈ {2, 4, 6}, d² + 2 > 2p leaves exactly (7, 11), (7, 13), (11, 17), (13, 19) and (17, 23), settled completely"; "So "both act ⇔ c > d" holds at every split copy of every twin, cousin and sexy gear pair."
- b129. 2B.16 (7) the c ≤ d copy (L909): "c = d never occurs. [c ≤ d] ⇔ 30j < pq. At most one split copy per pair has c ≤ d; it is the least, and q does not act on it."
- b130. 2B.16 (8) local law for c ≤ d (L910-916): "mod 4: c ≡ 0 when d ≡ 2 (mod 4), and c ≡ 2 when 4 | d."; "mod 3: 3 | c ⇔ 3 ∤ d."; "mod 5: 5 | c ⇔ 5 | 2p + d."; "Root rule: c ≤ d ⇔ x(x + d)c' ≡ ε(2x + d) (mod 30d) for some even c' < d"; "Exclusions: no class has c ≤ d when d = 4, 8, 10 or 14. For d = 2 the only such class is p ≡ 29 (mod 30), with c = 0."
- b131. 2B.16 (9) sexy pairs (L917): "For d = 6, c ≤ 6 forces c = 4, which occurs exactly in the classes p ≡ 11 (ε = +1) and p ≡ 73 (ε = −1) mod 90, mirrors of each other."; "This is the only split copy below pq/30, and none exists in other classes. q never acts on it; p acts ⇔ p ≤ 12 − ε, which holds only at p = 11."
- b132. 2B.17 (0) classes (L919-921). Paper, "C12, second round; was 3.9", "No import": "Twin gears lie in g ≡ 11, 17 or 29 (mod 30), with cases (1, 19), (19, 1) and (1, 1). No twin pair has both members in case 19."
- b133. 2B.17 (1) inclusion (L922-925): "Identity in Z[g, a, b]: with w = v − u = 4g − (a − b − 4), 16u − w(w + 2(a − b − 4)) = R_ab(2)."; values "R = 464 = 2⁴·29 at (28, 28); 484 = 2²·11² at (28, 30); 496 = 2⁴·31 at (30, 30); 644 = 2²·7·23 at (28, 10); 592 = 2⁴·37 at (28, 12); 736 = 2⁵·23 at (30, 10); 676 = 2²·13² at (30, 12)."; "So the shared strikers lie in {11, 29, 31} for g ≡ 29 and in {13, 23, 37} for g ≡ 11, 17 (mod 30), and 7 is never shared."
- b134. 2B.17 (2) exact residue law (L926-928): "for every odd prime p, every integer g and all integers a, b: p divides g² + a and (g + 2)² + b ⇔ p | R_ab(2) and 4g ≡ a − b − 4 (mod p). This is the D = 2 case of E7."; "The twelve non-7 residues avoid 0 and −2 mod p. The two 7-residues are 0 and −2, the zero class on the case-1 member."
- b135. 2B.17 (3) and (4) (L929-930): "Mod 7, x² + 28 ≡ 0 only when 7 | x, and x² + 30 is never 0. Every twin pair has a case-1 member, and that member is not 7."; "g ↦ −g − 2 maps the classes 11 ↔ 17 and 29 ↔ 29, swaps (a, b) ↦ (b, a), and x0(b, a) = −x0(a, b) − 2."
- b136. 2B.17 (5) (L931-933): "S(2) = {7, 11, 13, 23, 29, 31, 37}, and at gear level the set is {11, 13, 23, 29, 31, 37} for every twin pair. H(2) = 37 lies below the E8 bound (4 + 58)²/4 = 961. Every prime above 37 is private at w = 2."; "proves derived A6, E9 and the E10 entry H(2) = 37 for every twin pair."
- b137. 2B.18 R1 monotone (L937). Paper, "X10, second round", "No import": "X(g) ≤ X(h) for any gears g < h: g'² + A_{g'} ≥ (g + 2)² + 10 > g² + 28."
- b138. 2B.18 R2 exact step law (L938). "No import": "X(g') > X(g) ⇔ some prime lies in I(g); with no prime in I(g), P' = P."; "The primes in I(g) are ≥ 61, so a prime there gives P' ≥ 61P and X(g') ≥ X(g) + 1."
- b139. 2B.18 R3 field form (L939): "For every n in (g² + A_g, g'²): n is prime ⇔ no prime ≤ g divides n. The rows are every prime ≤ g, including 2, 3 and 5".
- b140. 2B.18 R4 lengths and legs (L940-943): "For twin gears ... |I(g)| = 4g − 14, 4g + 22 and 4g + 4. For d = g' − g ≥ 4, |I(g)| ≥ 8g − 2."; "either leg prime gives X(g') > X(g), and a failure has every integer of I(g) composite."; "Along revealed gears g_i < g_{i+1} (not necessarily consecutive primes) X increases strictly".
- b141. 2B.18 R5 Bertrand spans (L944-949). "[imports Bertrand's postulate ... and Nagura's theorem (... for n ≥ 25 there is a prime in [n, 6n/5]; not in Mathlib)]": "X(h) > X(g) for every later gear h with h² + A_h ≥ 2(g² + A_g) (Bertrand). This holds for every gear h ≥ √2·g + 5."; "For every gear g, some consecutive step inside the run of gears from g to the largest gear ≤ √2·g + 5 is strict."; "(7, 11) is the only consecutive gear pair with g'² + A_{g'} ≥ 2(g² + A_g)".
- b142. 2B.18 R6 Dusart spans (L950-953). "[imports P. Dusart, Ramanujan J. 45 (2018) 227–251, Prop. 5.4 ...]": "For every gear g ≥ 307 and every later gear h ≥ g + g/(16 ln³ g) + 1: X(h) > X(g)."; "It covers every consecutive gear pair with 307 ≤ g < 37361."
- b143. 2B.18 R7 Legendre (L954). Conditional on a hypothesis: "If every interval (n², (n + 1)²) holds a prime (Legendre's conjecture, open; a hypothesis here, not an import), then L(g) holds for every gear g, and X increases strictly at every consecutive gear pair."
- b144. 2B.18 R10 short-interval spans (L955). "[imports R. C. Baker, G. Harman, J. Pintz, Proc. London Math. Soc. (3) 83 (2001) 532–562 ...]": "For gears g < h with y = h² + A_h beyond that threshold and y − y^0.525 > g² + A_g: X(h) > X(g)."
- b145. 2B.19 (1) identities (L958-967). Paper, "C1E, second round", "No import", every prime q ≥ 7: "m is even, and no odd p ≤ q divides m."; "E and P are odd, and P² − E² = 4gm = 2q# − 4s."; "ρ − g² = gE + s + 1."; band "with ⌊(⌊E/15⌋ + 1)/2⌋ members"; "15M/g − E = g + s/g > 0, so gk < M on the band."; "the mirror pair at d = gk survives ⇔ 15gk ≢ ±1 (mod p) ⇔ p ∤ m² − 225k²."
- b146. 2B.19 (2) survivor bijection (L968-971): "x ↦ k = (M − 2x)/g is a bijection from the low-half survivors x with x ≡ s·a_g (mod g) and 30x − s ≥ g² onto the good k ... The inverse is k ↦ (M − gk)/2."; "The mirror is struck on the same leg type, 30(M − x) − s = g(m + 15k) ≥ g², so g acts on it."
- b147. 2B.19 (3) top gear (L972-975): "If g1 < g2 are U⁻ primes of q# − 2s, then 2g1g2 | N_s, so g1 is not top. So each side has at most one top gear, the largest U⁻ prime of that side, and it lies in [√(N_s/2), √N_s)."; "Every non-top U⁻ prime has g < √(N_s/2), m > √(2N_s) and E_g > √(N_s/2) = √(q# − 2s)/2."
- b148. 2B.19 (4) size of the capacity value (L976-979). Paper with "[certificate] the exact check at every prime 23 ≤ q ≤ 1297, and the value at n = 166"; uses "x# ≤ 4^x (Erdős; in Mathlib as `Nat.primorial_le_4_pow`)": "For every prime q ≥ 23 and s = ±1: 2Λ(q)² ≤ q#/2 − s ... Among primes q ≥ 7 it fails exactly at q = 7, 11, 13, 17, 19, for both s."

#### c. UNEXPLAINED REGULARITIES

- c13. (L949) "their endpoints differ at 1097 of the gears ≤ 20000, first at g = 7 (11 against 17)." A count on a stated range; no mechanism.
- c14. (L953) "The first consecutive pair outside the stated condition is (13901, 13903); the first outside the import's own form is (37361, 37363)."
- c15. (L916) "Exclusions: no class has c ≤ d when d = 4, 8, 10 or 14." Listed under the local law (8); no further reason for this list of d.
- c16. (L931) "H(2) = 37 lies below the E8 bound (4 + 58)²/4 = 961." The two values are set side by side; nothing is said about the gap.
- c17. (L933) "That each member of the per-class sets is attained rests on single witnesses (5.13). That each recurs infinitely often is not claimed."
- c18. (L947) R5's third clause "does not follow from the first two alone (g = 59, 5.13)"; the small gears "g = 7, 11, 13, 17 are computed exactly (primes 61, 151, 181, 307 inside (59, 179], (149, 389], (179, 539], (299, 869])."

#### d. OWNER'S WORDS

None in this stretch. No words in L850-981 are attributed to the owner / the human.

#### e. CLOSINGS

- e25. C7's small-case remark (L862). Class (i) by reference: "(GENERAL-REPAIRED; replaces the refuted remark, section 4 row 44)". The row is outside L1-981; the repaired form quotes the instances "(X, p) = (17, 18), where 102102 < 104976 < 119119" and "X = 17, 18 with p = 19, where 119119 < 130321 < 136136" (L863-864).
- e26. The mirror clause of C11 as written (L900-902). Class (i): "The literal "the orientation flips" is refuted by (29, 31) (section 4, row 45)."; "in that class c = 0 and ε = −1 on both sides, and the least split copy is j = (p + 1)/30 with legs (p, q)."
- e27. The acting clause of C11 as written (L907). Class (i): "The unconditional "both act on the least split copy ⇔ c > d" is refuted by (17, 31) (section 4, row 46)."
- e28. The record's wording on sexy pairs (L917). Closed by argument: "The record's wording "exactly one split copy" is false as written, since every pair has two split copies per period pq; the proved form is "the only split copy below pq/30"." Nearest class (ii).
- e29. The gear rows alone in R3 (L939). Class (i): "with the gear rows 7..g alone the statement needs n prime to 30 (n = 60 in the g = 7 window is struck by no gear row and is composite)."
- e30. R5's third clause from the first two (L947). Class (i) by reference: "This clause does not follow from the first two alone (g = 59, 5.13)."
- e31. Strict increase at every consecutive gear pair through R7 (L954). Class (iii), an outside name: "(Legendre's conjecture, open; a hypothesis here, not an import)".
- e32. R10 as a route for consecutive gears (L955). Closed by the form of an outside theorem: "The threshold is not explicit, so this gives nothing at any particular g. For consecutive gears it needs d > h^0.05/2, so twin gears drop out once h^0.05 > 4." Nearest class (iii).
- e33. The acting-both existence clause at non-top gears (L980). Class (iv): "The clause itself is proved at every non-top U⁻ prime only by a counting argument (2C)." (Counting is a type "the working rules exclude as results", L154.)
- e34. The Dusart citation (L950): "the 2010 preprint arXiv:1002.0442 has only a weaker form, so the citation is to the journal version". A correction of a citation. Separately, L37 says "the attribution of one cited import is refuted (row 47)"; row 47 is outside L1-981, and L1-981 does not say which import it is.
- e35. Minimality of T(d) over actual prime pairs (L897): "This is a statement about classes; minimality over actual prime pairs would need every class to hold a prime pair (open, 3B)." Left open by reference; no instance.

#### f. LOOSE ENDS

- f24. (L850) 2B.14 is in scratch Lean files (`c7_0926/C7Fourth.lean`, `c7_adjud_0926/C7Adjud.lean`), not in the kernel; 2B.15 to 2B.19 are on paper.
- f25. (L897) "minimality over actual prime pairs would need every class to hold a prime pair (open, 3B)."
- f26. (L933) "That each member of the per-class sets is attained rests on single witnesses (5.13). That each recurs infinitely often is not claimed."
- f27. (L939) "The top part [g'², g'² + A_{g'}] of I(g) is kept apart." Nothing later in L1-981 returns to it.
- f28. (L944) "Nagura's theorem ... not in Mathlib".
- f29. (L953) The Dusart spans stop covering consecutive gear pairs at "(13901, 13903)" (stated condition) and "(37361, 37363)" (the import's own form).
- f30. (L954) R7 holds under "Legendre's conjecture, open; a hypothesis here, not an import".
- f31. (L955) "The threshold is not explicit, so this gives nothing at any particular g."
- f32. (L956) "Strict increase at every consecutive gear pair (R8) is not proved: see 3.10."
- f33. (L935-956) The items of 2B.18 are numbered R1 to R7 and R10; R8 is named only at L956; no R9 appears in L935-956.
- f34. (L980) "The top gear is open (3.2)."
- f35. (L976-978) `Λ(q)`, `R_L` and the admissible L belong to 2C, outside L1-981; 2B.19 (4) depends on them.
- f36. (L886) "This is the exact form behind section 4 row 28." The row is outside L1-981.

#### g. CONSTRUCTION ARGUMENTS

- g39. 2B.14 (L853-855): "Step: M(G) ≥ G'⁴ gives M(G') = G'·M(G) ≥ G'⁵. Bertrand at n = G' gives G'' ≤ 2G'. G' ≥ 23 ≥ 16 gives G'⁵ ≥ 16G'⁴ = (2G')⁴ ≥ G''⁴. Every prime ≥ 19 is reached from 19 by finitely many next-prime steps, so no step uses a small case or a sweep." Not stopped; limit stated at L859: "Among gears, M(G) < G'⁴ exactly at G = 7, 11, 13, 17."
- g40. 2B.15 (L870-873, L885): "g divides at most one leg of any copy."; "g acts on the struck copy ⇔ h ≥ g. So g does not act ⇔ h ≤ g − 1, with no boundary case."; "So every gear other than 7 and 11 strikes a copy below its own square."
- g41. 2B.16 (2) (L896): "N(x) = 2x + d and D(x) = x(x + d) are 15d-periodic mod 30d. So R, and with it c, ε and [c ≤ d] of the least split copy, are constant on each class of p mod 15d." Stops at L897: "minimality over actual prime pairs would need every class to hold a prime pair (open, 3B)."
- g42. 2B.16 (5), (7) (L903-909): "A gear g on its struck leg g·h acts ⇔ g ≤ h. So p acts ⇔ dp ≤ qc − 2ε, and q acts ⇔ p(c − d) ≥ d² + 2ε. q acts ⇒ p acts. Both act ⇒ c > d. c > d ⇒ both act, when 2p ≥ d² + 2."; "At most one split copy per pair has c ≤ d; it is the least, and q does not act on it." Stops at L907: "The unconditional "both act on the least split copy ⇔ c > d" is refuted by (17, 31)".
- g43. 2B.17 (L923-925, L929): "So an odd prime p dividing u and v has 4g ≡ a − b − 4 (mod p) and p | R_ab(2)."; "So the shared strikers lie in {11, 29, 31} for g ≡ 29 and in {13, 23, 37} for g ≡ 11, 17 (mod 30), and 7 is never shared."; "Every twin pair has a case-1 member, and that member is not 7." Stops at L933: "That each recurs infinitely often is not claimed."
- g44. 2B.18 R2, R4 (L938, L942-943): "X(g') > X(g) ⇔ some prime lies in I(g); with no prime in I(g), P' = P."; "The upper leg g² + B_g of c_g lies in I(g), and the lower leg g'² + A_{g'} of c_{g'} is its right end. So either leg prime gives X(g') > X(g), and a failure has every integer of I(g) composite."; "Along revealed gears g_i < g_{i+1} ... X increases strictly". Stops at L956: "Strict increase at every consecutive gear pair (R8) is not proved: see 3.10."
- g45. 2B.18 R3 (L939): "For every n in (g² + A_g, g'²): n is prime ⇔ no prime ≤ g divides n. ... with the gear rows 7..g alone the statement needs n prime to 30".
- g46. 2B.19 (1), (2) (L966-971): "15M/g − E = g + s/g > 0, so gk < M on the band."; "The mirror is struck on the same leg type, 30(M − x) − s = g(m + 15k) ≥ g², so g acts on it."; "x ≥ 1 holds because gk ≤ gE/15 < M with gk and M odd, so gk ≤ M − 2."
- g47. 2B.19 (3) (L973-975): "If g1 < g2 are U⁻ primes of q# − 2s, then 2g1g2 | N_s, so g1 is not top. So each side has at most one top gear ... The argument uses only that N_s is even and that g1, g2 are distinct odd primes dividing it." Stops at L980: "The clause itself is proved at every non-top U⁻ prime only by a counting argument (2C). The top gear is open (3.2)."

LANE 15 COMPLETE
