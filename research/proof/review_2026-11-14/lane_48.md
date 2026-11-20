# Lane 48 reader report (review 2026-11-14)

Files and line ranges read (list: research/proof/review_2026-11-14/lists/lane_48.txt):

1. research/proof/refiled_by_object.md : lines 1-936 (whole file)
2. research/proof/turn_ledger.md : lines 1-1315 (whole file)
3. docs/proof-search/attempts-map.md : lines 1-510 (whole file)
4. docs/review-2026-08-17.md : lines 1-217 (whole file)
5. docs/synthesis-2026-08-18.md : lines 1-54 (whole file)
6. docs/status.md : lines 1-230 (whole file)

READ STATUS: every line in the lane 48 list was read (3,262 lines in six files, in the order
listed, in chunks with the Read tool; this includes the 675-line appendix of per-turn tables in
turn_ledger.md, lines 641-1315). Nothing in the list was left unread. No file outside the list
was opened.

Conventions: "L123" is a source line number in the document being reported. Items are numbered
per document and per letter (a1, b1, ...). Quotes are the document's words.

---

# Document 1: research/proof/refiled_by_object.md (lines 1-936, whole file)

The document describes itself (L18-19): "This document is a **re-filing only**. Nothing here is
new; every entry is a fact already on the record, moved to the object it is about and cited by
file and node." Its own count (L30): "74 motor entries, 12 wheels entries, 36 clutch entries."

## a. OBJECTS

- a1. THE MOTOR (L6-10): "the bottom machine `{5..q}` on its own. Columns `k = (6k-1, 6k+1)`, the anchor 2, 3, 5 folded into the 6-fold ruler, gear `g` (prime `5 <= g <= q`) striking `k = +-6^{-1} (mod g)`, gear 5 the first turning gear."
- a2. THE WHEELS (L11-13): "the top machine on its own: the primes in `(q, Z]` on the RAW LINE, each striking its multiples, its twin object the pair `(n, n+2)`, its own anchor the wheel of its smallest gears. Written in its own coordinate, never in the bottom's."
- a3. THE CLUTCH (L14-16): "the interaction: every column classified by (bottom state, top state); both open = twin; bottom-open/top-closed = a candidate killed by a top prime; bottom-closed/top-open; both closed."
- a4. Period, openings, record, spectrum (L8-10): "Period `P = prod g`, openings per period `N = prod (g-2)`, record `F(M)` the longest opening-free stretch, spectrum the multiset of gap sizes."
- a5. Window / section / stretch (L21-22): "window = the certified range `(y, y^2]`; section = the window's new part; stretch = a sliding run."
- a6. Status vocabulary (L24-28): KERNEL = "a Lean theorem in `proofs/` named in docs/proofs"; PROOF = "a written proof in docs/proofs or a branch document"; EXACT = "full periods, phase reduction, SAT/LP/ILP or CRT certificates, with the count"; MEASURED = "holds, no mechanism or no completeness"; TARGET = "wanted, never proved".
- a7. Column and fold (L38-39): "Column `k` is the pair `(6k-1, 6k+1)`; the anchor 2, 3, 5 is one object (cycle 30) folded into the ruler, and 5 is the first gear that turns."
- a8. Tooth rule / teeth / arcs / shield (L42-44): "Gear `q` strikes `k` iff `k = +-6^{-1} (mod q)`: two teeth, two arcs, alternating spacings `2u` and `q - 2u`; the shield".
- a9. Separation `d_g` (L49-50): "`3 d_g = 1 (mod g)`, i.e. `d_g = 3^{-1} (mod g)`; equivalently, in the coordinate `n = 6k` every gear's teeth sit at `+-1`."
- a10. Arc `a_g` (L57): "`3 a_g = g -+ 1`, so two gears share an arc iff they are a twin prime pair".
- a11. The effective machine (L62-63): "For every column with `6k - 1 > q`: blocked under `{5..q}` iff blocked under `{5..floor(sqrt(6k+1))}`."
- a12. The mirror and always-open columns (L72-73): "Column 0 and the antipode are always open; the mirror `k -> -k`; the symmetry group of the opening set is exactly `Z/2`."
- a13. `d_0` (L91, L780): the pair `(d_0, d_0)` at column 0; "`d_0` is the column of the first twin pair above the top gear" (L780).
- a14. Frontier `R_min`, `R_max` (L95, L317): "`R_max = P - R_min - L + 1`"; position-length frontier `R_min(L)`.
- a15. All-teeth column (L105): "a column struck by every gear".
- a16. Dominoes (L101-102): "with gear 5 in the machine the openings are isolated points and dominoes, `prod (q-4)` dominoes."
- a17. Adding a gear: copies, deletion phase, chain law, merge law, grammar T1-T5 (L116-119): "The `q'` copies realise every deletion phase exactly once and each opening dies in exactly two of them"; grammar "alphabet `{a, b}`, residue necessity, strict alternation, spacing `>= 2u`, fuel cap".
- a18. The letters (L127-128): "An added gear's kill spacings lie in the two letter values `{2u', q' - 2u'}` with exact `q'` padding, strictly alternating, minimum `2u'`."
- a19. `Q*_J`, `L(M)`, `J_max`, `A_kill`, legal word, chain (L132-134): "`Q*_J > -inf` iff `L(M) >= J - 2`, so `J_max = L + 2` and `A_kill = L + 1`; chain iff legal word".
- a20. `L_bare`, `PSORD`, set `S`, `L_pad` (L138-142): "`L_bare(M) <= PSORD(q' mod 210) <= 5`"; "28-class set `S = {PSORD <= 2}`".
- a21. `capC`, literal chain, exposed members (L144-146).
- a22. The corridor `E_35` (L154-157): "`E_35` (15 residues); endpoint and adjacency laws (294 forbidden pairs); tier A carriers".
- a23. Phase saturation / `A_relax` (L161-165): "A gap word with exposed offsets `X` cannot occur at all if some gear has no admissible phase".
- a24. Exposure cap `EXPCAP` (L178-179).
- a25. `F_2(M)` and the pair / chain statements (L192-197): "`F(M+q') = max(F_2(M), max_{J>=3} Q*_J(M; q'))`"; "the PAIR statement (`J = 2`) and the CHAIN statement (`J >= 3`)".
- a26. `Rest(a)` / the frontier (L206-207): "`Rest(a)` is the most a gap of size `a` gains by fusion."
- a27. Top slack `s(F_old)` (L212-213): "`s(F_old) = q' - Rest(F_old)`"; `N(F_old)`, `n1(F_old)`.
- a28. Fusion rate / junction / interior piece (L217-219).
- a29. Availability gate, `hasM(a)`, letter floor `a_L` (L222-224, L214): "the gate is ONE ROW of the level-2 dictionary"; "the letter floor `a_L = q'/3`".
- a30. Short-letter row, pinned letter `r(a_L)` (L227-230): "The row `(a, a_L)` of the adjacent-pair dictionary"; "`F(M) <= a_L + r(a_L) <= F(M) + 3`".
- a31. Sole striker / record saturation / `n1(F)` (L235-237).
- a32. 2-run, free gear, excess `E(v)` (L240-242): "the excess `E(v) > 0` is exactly 'no free gear'".
- a33. The gear-5 lock (L248-249): "Every maximal blocked stretch of every machine, at every length ... has gear 5 at its coverage-maximal phase."
- a34. The slot rule (L254-255).
- a35. Record set, minimum blocking set (L264-267).
- a36. Flanks, left/right tiling, `b_g^+`, `b_g^-`, `L^+`, `L^-` (L284-288, L295-296).
- a37. Three gear bands at a flank (L291-293).
- a38. `n_J`, `C_r`, `W`, `Z`, merge order (L300-303, L307).
- a39. The ladder (L311-312): "Certified `F` ladder 2, 5, 7, 11, 18, 25, 34, 43, 58; then `F(37) = 88` and `F(41) = 91`".
- a40. Spectrum recursion objects `m_M(v)`, `c_{q'}(v)`, `Merge(v)`, `A(v)`, coupled/uncoupled size (L337-339).
- a41. Phase hole vs span hole (L343).
- a42. Half-column, `Leg(v)`, fibre, halving descent, home column (L358-362): "`Leg(v) = {g : g | 3v - 1 or 3v + 1}`"; "exactly three distances have half-column `c`, namely `2c`, `4c - 1`, `4c + 1`".
- a43. `N(v)` and the glue (L367-371): "re-phasing the right flank by CRT under any two-colouring makes the glued middle column an opening".
- a44. `D_top`, `Rest_2` (L374-376).
- a45. Shadow columns, recolouring move (L383-387): "exactly two single-sided columns (`x_1 - v`, `x_2 + v`)".
- a46. Tooth-counterfactual family (L404-405, L425-426): "27,570 counterfactual machines across five steps"; "exhaustive tooth-counterfactual distribution".
- a47. `A(K)`, the adversary with a free gear set (L437-438).
- a48. Collision deficit `c(g, h; L)`, shared-arc law, arc floor, head collision, block bound (L445-450).
- a49. Gluability (L453).
- a50. The top machine on the raw line (L470-472): "gears = primes in `(q, Q]`, each striking its multiples; its twin object is a pair `(n, n+2)`, so in pair coordinates each gear has teeth at `0` and `-2 (mod g)`, separation 2."
- a51. The wheel anchor (L472-474): "the wheel of its smallest gears `q' q'' q'''` with `(q'-2)(q''-2)(q'''-2)` twin slots per turn; the pair `(-1, +1)` straddling every wheel multiple is open for every gear (its column 0); the reflection `n -> -n - 2` is its mirror".
- a52. Placement, home column, prefix (L521-523): "A top gear is PLACED at its home column `h(g) = round(g/6)`; all placements lie in the prefix `[1, ceil(Z/6)]`"; "a placement is a strike but not a kill".
- a53. Double occupancy (L527-528): "a column carrying two top gears".
- a54. The zones (L535-539): "REPEATING gears `g <= sqrt(6K)` turn past their own square inside the range and have exclusive kills; NON-REPEATING gears `sqrt(6K) < g <= 6K/q'` kill bottom-open columns only at members `g m` with `m < g`; SILENT gears `g > 6K/q'` strike only their own home column."
- a55. Arena and cut (L467-468): "the choice of arena `[0, P)` and the cut `Z = isqrt(6P+1)`".
- a56. The four cells (L580-581).
- a57. The twisted copies (L597-602): "the opening set of a TWISTED bottom machine with teeth `{0, -+2 g^{-1}}` at every bottom gear."
- a58. `X_g`, `X_{g,h}` (L605-606).
- a59. Survivor curve `S(z)` (L611).
- a60. Layer `(y^2, y'^2)` and ledger line (L663-664).
- a61. The square gate (L668-669): "The deepest layer of the walk from `q^2` that hops is the top gear itself IFF `q^2 - 2` is prime".
- a62. The walk from `q^2` (L675-678): "The walk starts ON a tooth of the top gear (`6 k_0 = q^2 - 1`...)"; walk length `L`, next strike `d = 2c mod q`.
- a63. Near-twins (L686-687).
- a64. Islands / the island witness (L695-696): "some island of `[1, d)` is open (`d = 2u_q`, the top gear's next tooth)".
- a65. `Bar(g)`, the reachability landscape (L705-708).
- a66. The cover number `K(d)` (L715).
- a67. The square phase vector (L730): "Real vectors `q^2 mod g`".
- a68. The in-window take curve, `t = ln g / ln Q'` (L739-740).
- a69. Structured families (L754-760).
- a70. Pareto staircase (L767-768).
- a71. Window junctions (L773-775).
- a72. Level-free transfer rule, birth column (L785-790).
- a73. Holders / zero-drop gears (L797-800).
- a74. `F_W`, `L*` (L806-809): "`L*` (the longest blocked run STARTING in the window)".
- a75. Faces of the wall A-E (L828-843).
- a76. Three objects sharing the word "record" (L904-906).

## b. EXACT LAWS (entry id, line, stated status)

Motor:
- b1. M1 column and fold (L38-40) - KERNEL (definitional), docs/proofs/02.
- b2. M2 tooth rule (L42-47) - KERNEL `TwoTeeth.kill_spacing`, `kill_period`, `teeth_letters`, `AnchorChain.neighbour_of_hit`, `Polignac.twin_product_slot`, `twin_split_class_iff`, `own_slot_pin_gap_two`; "Re-verified 493,101,490 checks".
- b3. M3 separation one rational (L49-52) - EXACT, 1,200 of 1,200 cells.
- b4. M4 period and opening count (L54-55) - PROOF (by CRT).
- b5. M5 arcs; twin gears share one; `pi(q) - 2 - pi_2(q)` distinct arcs (L57-60) - PROOF.
- b6. M6 theorem (E) (L62-65) - PROOF (one line); exception set "7 of 7 count matches".
- b7. M7 a gear exposes nothing below its own square (L67-68) - KERNEL `Gear.R_eq_zero_of_below_sq`, `Layer.slot_cap`.
- b8. M8 column 0 and antipode open; mirror; group `Z/2` (L72-74) - KERNEL `Mirror.mirror_gear`, `antipode_open`, `self_mirror_unique`.
- b9. M9 parity of counts (L76-79) - KERNEL `Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one`.
- b10. M10 mirror lever worth one unit; full affine group `(Z/2)^m` (L81-83) - PROOF.
- b11. M11 mirror fixed-point-free on word-legal family (L85-89) - PROOF, gated m11..m23, 185 assertions.
- b12. M12 `F_2 >= 2 d_0` (L91-93) - THEOREM (deletion ladder plus mirror).
- b13. M13 frontier mirror `R_max = P - R_min - L + 1` (L95-96) - EXACT, 88 of 88.
- b14. M14 alignment law (L100-103) - PROOF (full CRT proof, written; check on 103 gear sets).
- b15. M15 all-teeth column blocked run exactly 1 (L105-108) - PROOF (one line).
- b16. M16 record not anchored at alignment points (L110-112) - MEASURED.
- b17. M17 adding a gear: hit law, chain law, merge law, grammar T1-T5 (L116-122) - KERNEL `AnchorChain.copy_phase`, `phase_bijective`, `chain_law`, `hop_zero`; `MergeLaw.interior_gap_mod`, `newgap_le_step`; `TwoTeeth.kills_gap_ge`, `fuel_span_cap`; `WordLegal.legal_iff_noRepeat`, `killable_iff`.
- b18. M18 deletion spacing `>= q - 1`, tight (L124-125) - PROOF.
- b19. M19 the letters (L127-130) - KERNEL (T1-T5, `TwoTeeth.lean`, `MergeLaw.lean`).
- b20. M20 word reduction, same-tooth lemma (L132-136) - KERNEL `WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, `same_tooth`, `same_tooth_window`, `literal_even_span`.
- b21. M21 bare-word cap `L_bare <= PSORD <= 5` (L138-142) - KERNEL `BareAlt.no_bare_run_ge`, `bareAlt_inadmissible_iff`, `S_card`, `psord_le_five`, `psord_ne_four`.
- b22. M22 literal cap `<= 6`, Polignac cap `<= 12` (L144-148) - KERNEL `LiteralCap.literal_chain_le_six`, `cap_six_classes_sharp`, `LiteralCapTable.*`, `PolignacCap.capOf_le_twelve`.
- b23. M23 `L(M) <= 2 floor((F(M+q') - 2)/q') + 1` (L150-152) - PROOF (written).
- b24. M24 the corridor laws (L154-159) - "Partly KERNEL" `Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`, `TierA.*`.
- b25. M25 phase saturation; per-step ceiling 6, 2, 2, 2, 5, 3, 3, 4; `A_relax(M) <= 5` (L161-165) - EXACT.
- b26. M26 peel bound, triple inequality, middle-sum lemma (L167-171) - PROOF (written; "the recorded per-`J` flank envelope's conditional step is flagged").
- b27. M27 legal-word length mechanism (L173-176) - MEASURED.
- b28. M28 exposure cap (L178-181) - THEOREM + EXACT m11..m53.
- b29. M29 record law / phase reduction; `F(17) = 18` (L185-190) - KERNEL `AnchorRecord17.surv_shift`, `record_max`, `F17_eq_18`, `AnchorChain.hop_iter`, `hop_zero`, `hop_one`.
- b30. M30 attainment identity (L192-197) - "Partly KERNEL ... the identity itself written".
- b31. M31 deletion ladder `F_{r+1}(M) <= F(M + r new gears)` (L199-200) - PROOF (written CRT proof).
- b32. M32 saturation: `F(M) < 2u_q` gives `F(M+q) = F_2(M)` (L202-204) - PROOF.
- b33. M33 the frontier `F(M + q') = max_a (a + Rest(a))` (L206-210) - EXACT, 8 rungs, 0 exceptions.
- b34. M34 the top law (L212-215) - EXACT, 8 of 8.
- b35. M35 fusion-rate identity (4, 3 or 2 copies) (L217-220) - PROOF, 137 cells.
- b36. M36 availability gate; `a_hasM <= F_2(M) - a_L` (L222-225) - PROOF + EXACT, 137 cells (68 of 68).
- b37. M37 short-letter row empty above realised top; pinned letter (L227-233) - PROOF (LP duality) + EXACT (CRT row search); lower half REFUTED at 37 -> 41; upper half "survives 9 of 9".
- b38. M38 record saturation (L235-238) - EXACT, exhaustive, 68 record occurrences of eight machines.
- b39. M39 spare-gear lemma (L240-243) - PROOF, 0 counterexamples in 13,616 runs; 133 of 133.
- b40. M40 L4 (L245-246) - PROOF.
- b41. M41 gear-5 lock (L248-252) - PROOF (five cases); exhaustive to `L = 2000`; gated at 62 records and 1.7 million window stretches at 295 rungs.
- b42. M42 slot rule (L254-256) - EXACT at all eight full periods to m31.
- b43. M43 allocation law at records (L258-262) - EXACT, 340 of 348 gear-cells over 62 records.
- b44. M44 record set pinned (L264-269) - EXACT.
- b45. M45 records made at the ends of ordinary lower gaps (L271-276) - EXACT.
- b46. M46 junction theorem (L278-282) - PROOF.
- b47. M47 L6 made exact (L284-289) - PROOF; 0 exceptions in 10.3 million pairs; 0 violations in 2.39 million pairs.
- b48. M48 three gear bands (L291-293) - EXACT (100.00% on 2.28 million cells; middle band `0.796 +- 0.004`).
- b49. M49 flanks coupled by the anchor (L295-298) - EXACT, 0 exceptions in 8.8 million openings.
- b50. M50 branching identity (L300-305) - PROOF.
- b51. M51 mean merge order exactly `q'/(q' - 2)` (L307-309) - PROOF + EXACT (8 real rungs, 21 of 21 family members).
- b52. M52 the ladder past the scan wall, `F(37) = 88`, `F(41) = 91` (L311-315) - EXACT (instrument).
- b53. M53 position-length frontier (L317-321) - PROOF + EXACT; 0 exceptions in 113 period cells and 8,375 window cells; theorem (E) gives `c = 1.25`.
- b54. M54 certified rungs: increment law at six literal steps; `F(37) <= 95` (L323-329) - KERNEL `Increment.increment_law_literal_steps`, `IncCert23/29/31.F_le`, `CaseCert37.F_le`; "false at 31->37 as a general law".
- b55. M55 budget inequality (L331-333) - TARGET, "never a law".
- b56. M56 spectrum recursion (L337-341) - EXACT, 137 of 137 cells; 137/137, 55/55.
- b57. M57 every spectrum hole is a phase hole (L343-344) - EXACT, 7 of 7.
- b58. M58 record isolation by 3 (L346-348) - EXACT.
- b59. M59 uncoupled sizes classified (L350-356) - PROOF + EXACT, 5,505 of 5,505 cells; graded form 10 of 10.
- b60. M60 half-column map, fibre theorem, fixed-point theorem (L358-365) - PROOF; 1,228 gears; 400 of 400; 2,000 columns, 0 exceptions; 11 of 11.
- b61. M61 `N(v) <= F_2(M)` for `v >= 6` (L367-372) - "PROOF of mechanism (the GLUE LEMMA...)"; exceptionless on full periods to m31 (6.4 billion gaps).
- b62. M62 top of the spectrum pinned to `F_2` (L374-377) - EXACT.
- b63. M63 J-run outer law `g_1 + g_J <= F_2` (L379-381) - EXACT, 0 exceptions in 3,278,972 runs.
- b64. M64 shadow and move lemmas (L383-387) - PROOF (178 of 178 failures min miss 1).
- b65. M65 adjacency repulsion / suppression law (L389-394) - MEASURED.
- b66. M66 corridor resonance, golden spectral gap (L396-400) - MEASURED / PROOF.
- b67. M67 teeth-free record law (L404-407) - EXACT, all 27,570 counterfactual machines.
- b68. M68 teeth-free rest (L409-413) - PROOF.
- b69. M69 real-teeth list (L415-423) - MEASURED / EXACT.
- b70. M70 where the real machine sits in its family (L425-430) - EXACT / COMPUTED.
- b71. M71 twin gears help the record (L432-435) - EXACT (5,383 sets, no exception).
- b72. M72 `A(K)` values `K = 1..12`; lemma proved for `K <= 10` (L437-443) - "KERNEL-free certificates".
- b73. M73 collision laws (L445-451) - PROOF + certificates (248,334 real and 67,400 random instances).
- b74. M74 gluability atypical (L453-457) - MEASURED.

Wheels:
- b75. W1 construction rule (L470-479) - "RULE, not yet worked".
- b76. W2 mirror about the origin (L481-484) - EXACT, 0 mismatches over 2,853,543 columns each side.
- b77. W3 column 0 open in the top machine (L486-488) - EXACT, 5 machines, 0 exceptions.
- b78. W4 not periodic, not uniform (L490-495) - EXACT.
- b79. W5 in-range density exceeds independent-gear product by 6-9% (L497-502) - EXACT.
- b80. W6 fair share `|kills - 2P/g| < 1` (L504-508) - EXACT, 0 exceptions (2,338 gears).
- b81. W7 open runs short (L510-513) - EXACT.
- b82. W8 closed-run records 7, 24, 30, 58, 104 (L515-519) - EXACT.
- b83. W9 placement geometry (L521-525) - EXACT (2,338 placements, 0 exceptions).
- b84. W10 double occupancy = twin pairs in `(q, Z]`; `window => placement => survivor` (L527-533) - PROOF.
- b85. W11 the zones (L535-542) - "Named, not yet formalised".
- b86. W12 redundancy lemma (L544-548) - "Named" (one line).

Clutch:
- b87. C1 the route (L561-565) - KERNEL `BlockedSlots.twins_infinite_iff_survivor_in_window`, `survivor_iff_twin`, `survivor_in_window_of_gap_bound`, `Horizon.exists_prime_factor_lt`.
- b88. C2 window is the zero-interaction region (L567-573) - PROOF + EXACT, 5 machines, 0 exceptions.
- b89. C3 twins = both-open + home-only (L575-578) - EXACT, 0 mismatches over 38,889,216 columns.
- b90. C4 the four cells; coupling 1.0197 .. 0.8300 (L580-587) - EXACT.
- b91. C5 runs inside the cells (L589-593) - EXACT.
- b92. C6 twisted copies (L597-603) - EXACT, 4,676 copies, 17,035,903 cofactors, 0 mismatches.
- b93. C7 level of distribution 1 (L605-609) - EXACT, 0 exceptions (2,338 cells; 19,956 pairs).
- b94. C8 survivor curve (L611-616) - EXACT.
- b95. C9 placement residue law (L618-625) - PROOF (one line) + EXACT, 25 pairs, 0 exceptions.
- b96. C10 home column never struck by a bottom gear on the gear's own side (L627-630) - EXACT, 0 violations in 15,549 checks.
- b97. C11 origin law (L632-638) - EXACT.
- b98. C12 twin-free record a joint object (L640-644) - EXACT.
- b99. C13 nothing at the period scale gives the window (L646-649) - EXACT.
- b100. C14 `E = 2D + Q` (L651-656) - EXACT.
- b101. C15 Brun on the clutch (L658-661) - EXACT.
- b102. C16 layer law (L663-666) - KERNEL `Layer.layer_novelty`, `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`, `slot_cap`, `Gear.mem_partners`.
- b103. C17 square gate (L668-673) - EXACT, 0 exceptions in 667 walks (153 open, 514 shut); droppable set exact at 165 rungs.
- b104. C18 walk from `q^2`, top gear's single strike (L675-684) - EXACT, 667 and 2,260 walks; `L < d` above 53 "one exception, `q = 53`"; 0 of 337,011.
- b105. C19 near-twins at most three per rung (L686-693) - MEASURED, exhaustively listed (666 rungs: 502/146/15/3).
- b106. C20 island witness (L695-703) - EXACT, 0 exceptions in 17,748 primes and 52,574 integers to 200,000.
- b107. C21 reachability landscape, doubling law (L705-713) - PROOF + EXACT.
- b108. C22 cover number `K(d)` (L715-721) - PROOF + EXACT (23 arcs, ILP-certified; 324 million residues, 0 exceptions).
- b109. C23 real separation does not drive `K`; mean pairwise overlap `4m/(gh)` (L723-728) - EXACT (72 checks, 0 exceptions).
- b110. C24 square phase vector irrelevant (L730-735) - EXACT.
- b111. C25 in-window take is one curve (L739-745) - EXACT (105,919 gear-rows).
- b112. C26 anchor's rigidity (L747-752) - PROOF + EXACT, 400,000 gear-rows.
- b113. C27 structured-families identity (L754-763) - PROOF + EXACT (661 sections, 130,644 twins).
- b114. C28 window statement reduces to `d_0 <= W` (L765-771) - PROOF + EXACT (2,038 of 2,038 rungs).
- b115. C29 at most two junctions (L773-778) - EXACT, 0 mismatches at 152 rungs.
- b116. C30 `d_0` (L780-783) - EXACT (to 33,317).
- b117. C31 self-feeding, level-free transfer rule (L785-792) - EXACT (832,915 checks, 0 mismatches).
- b118. C32 window stretch vs period record; nested-decreasing holder law (L794-804) - EXACT (one-line proof for the holder law).
- b119. C33 `F_W` is the largest twin gap in `(q, q'^2)` (L806-810) - EXACT.
- b120. C34 first and second moment (L814-826) - PROOF + EXACT; second moment "DEAD BY PROOF"; coupling gears law 0 exceptions in 359,712,683 cells.
- b121. C35 faces of the wall sorted by object (L828-843) - table, no status word.
- b122. C36 what the sorted faces leave (L845-849) - no status word; cites the_wall.md 3, 5a, 5d, 5e.

## c. UNEXPLAINED REGULARITIES (holds with zero or few exceptions; no mechanism given in this document)

- c1. M13 (L95): "`R_max = P - R_min - L + 1`, 88 of 88."
- c2. M21 (L141-142): "`L_pad` is untouched and grows (0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53)."
- c3. M27 (L173-176): `L_g(M)` "predicted to within one unit by an independent-letter model ... while the COUNT of legal windows collapses at the top. MEASURED".
- c4. M33 (L206-208): frontier identity "EXACT, 8 rungs, 0 exceptions"; "The record is made at an interior `a / F_old = 0.58-0.70` at the top three rungs."
- c5. M37 (L231-232): pinned letter upper half "survives 9 of 9 with slack 3, 1, 3, 0, 2, 1, 3, 14."
- c6. M38 (L235-237): "At every one of 68 record occurrences of eight machines, every gear of `M` is the sole striker of a column INSIDE the record gap itself".
- c7. M43 (L258-260): allocation law "340 of 348 gear-cells over all 62 records; the gears below maximum are middle ones."
- c8. M44 (L264-267): "`F(M minus g) < F(M)` for every `g` at m7..m23"; "from m23 the record is ONE residue class mod the period up to mirror".
- c9. M45 (L274-275): "Junctions are closed by exactly three gears taking 3 + 2 + 2. The switch is sharp at rung 19 -> 23".
- c10. M48 (L292): "the middle band strikes at `0.796 +- 0.004`, constant over `q = 59..997`".
- c11. M49 (L295-298): flank coupling by the anchor, "0 exceptions in 8.8 million openings ... Not by L6."
- c12. M53 (L317-320): "`R_min(L) >= 3.25 L` for every `L >= d_0`, 0 exceptions"; the proved constant is 1.25 ("theorem (E) delivers `c = 1.25` unconditionally").
- c13. M57 (L343): "Every spectrum hole is a phase hole, never a span hole (7 of 7)."
- c14. M58 (L346-348): record "isolated by 3 in the gap spectrum at m29 and m31".
- c15. M59 (L354-355): "an uncoupled size is depleted by a factor 12 to 128 against its coupled neighbours (10 of 10)".
- c16. M60 (L364-365): "every record letter lands on the new gear's home column, 11 of 11."
- c17. M62 (L375): "`D_top = F_2 - max` is 0 at six machines and 3 at m31."
- c18. M63 (L379-381): `g_1 + g_J <= F_2` with every middle `>= 6`, "0 exceptions in 3,278,972 runs".
- c19. M65 (L389-392): suppression "`n1` below the rarity null at 34 of 35 top-band cells. MEASURED".
- c20. M66 (L396-398): "big gaps recur at slot separations 35, 70, 105 with left endpoints pinned to `{10, 12, 18} mod 35`" MEASURED.
- c21. M70 (L425-427): "`F` at the 17th-26th percentile ... strengthens with depth: m23 `F` 11.9%, `F_2` 3.1%".
- c22. M71 (L432-434): de-twinning lowers the record at every rung; "mean `F` at fixed gear count is monotone INCREASING in the number of duplicated arcs (5,383 sets, no exception)".
- c23. M72 (L438-440): "`A(K) < (p_{K+1}^2 - 1)/6` holds at every `K <= 12` with margin 2.7-3.8 and `A/W` flat (0.26-0.37)".
- c24. M74 (L453-456): "the real teeth glue at 62.5% against a pooled 9.4%, the 99.6th percentile ... not explained by the count of letter gears".
- c25. W6 (L504-505): "`|kills - 2P/g| < 1` at every gear and every `q`".
- c26. W7 (L510-512): open-run spectrum "geometric decay by about 7.5 per step".
- c27. C4 (L582-584): both-open coupling "1.0197, 0.9455, 0.8659, 0.8451, 0.8300 ... negative and strengthening; the other three cells are within 5% of independence".
- c28. C5 (L591-593): both-closed cell "falls short at `q = 23` (29 against 33): from `q = 23` the top machine leaves an opening inside the bottom machine's record stretch."
- c29. C7 (L606-607): "the true growth is `2^m`, not `3^m`".
- c30. C8 (L613-615): "the position of the minimum is a function of `s` alone across machines whose periods differ by a factor 23"; `c` flat at 1.21-1.39.
- c31. C12 (L640-643): twin-free record "1.85, 2.41, 3.26, 3.10, 3.66 times the SUM of the two machines' own longest closed runs".
- c32. C17 (L668-669): square gate "0 exceptions in 667 walks (153 open, 514 shut)".
- c33. C18 (L677-681): "`L` stays below `d` at every `q` above 53 (one exception, `q = 53` ...)"; top gear "INERT on its own walk ... 0 exceptions"; "0 of 337,011".
- c34. C19 (L688-690): near-twins "0 spots at 502 rungs, 1 at 146, 2 at 15, 3 at 3, never more"; "at every rung `q >= 300` there is a new twin between any two consecutive kills of gear `q`." MEASURED.
- c35. C20 (L695-701): island witness "0 exceptions in 17,748 primes and 52,574 integers to 200,000"; "one class `i = 12 (mod 35)` suffices from `q = 5477`"; "free island sits inside `[1, 0.152 d)` for every prime above 20,000 and its absolute offset never exceeds 2,392".
- c36. C22 (L716): "`K (ln d)^3/d = 6.15 +- 0.20`".
- c37. C28 (L765-768): "From `q = 1427` on, the longest blocked run of the whole prefix `[1, W]` IS the initial run from column 1 (2,038 of 2,038 rungs, 0 exceptions)"; "`(d_0 - 1)/(q/6)` in `[0.97, 1.35]`, median 1.005".
- c38. C29 (L773-778): window has at most two junctions, "0 mismatches at 152 rungs".
- c39. C30 (L780-781): "`d_0 <= q'`, inside the window by a factor 10-58".
- c40. C31 (L790-791): "at `j = +-1`, `i = 0` the admissible gears are exactly `{7, 17, 31}`".
- c41. C32 (L800-803): "gear 5 holds every window record at 164 of 165 rungs. The top gear NEVER removes a survivor from the window's longest stretch (0 of 160), that stretch is a two-piece fusion at every rung, and a fusion of four or more by one gear occurs nowhere in any window".
- c42. C33 (L808-810): "`L*` ... is 24 columns from `q = 23` to 43 and 27 from 47, while `F - 1` climbs 33 to 144."
- c43. C34 (L821, L824-825): "`B(X) = 11.4 (ln X)^2/X`, flat to 6% over a 64-fold range"; open-island count "SUB-POISSON, variance over mean in `[0.76, 0.81]` at all 42 exactly computed `q`" (document says "with an exact mechanism" but does not state it).
- c44. M34 (L213): top slack values "4, 9, 10, 10, 12, 18, 24, 29" (the identity is EXACT 8 of 8; mechanism given only as "the letter floor `a_L = q'/3` against neighbour shortness", L214-215).

## d. OWNER'S WORDS (the document paraphrases; it holds no verbatim owner quotation)

- d1. L3-4: "The owner has split the problem into three objects (theory_tree.md, node R4, THE ANALOGY and the CONSTRUCTION RULE / REFINEMENT of 2026-09-06)" - motor, wheels, clutch (L6-16). Followed through: this document is the re-filing of the whole record under the three objects (L18-19; counts L30).
- d2. L470-479, W1 "THE CONSTRUCTION RULE (owner, 2026-09-06)": "The top machine is written on the RAW LINE: gears = primes in `(q, Q]`, each striking its multiples; its twin object is a pair `(n, n+2)` ... Its own anchor is the wheel of its smallest gears ... Whether a set of its lowest gears structures left/right slots as 2, 3, 5 do is to be asked of the wheel in its own residues." What happened: "RULE, not yet worked ... **[top-alone, and it is the mandate, not a result]**" (L478-479).
- d3. L463-464: "the owner's construction rule says why: until now the wheels were inferred only from the motor's behaviour." What happened: the wheels section has 12 entries, ten of them "[measured only in the clutch]" or "[top-alone]" facts taken from period_scale.md (L464-468).
- d4. L535, W11 "THE ZONES (owner, made exact by the manager)": repeating / non-repeating / silent gears; "the effective top machine on a range is exactly `{q'..sqrt(6K)}`, a gear machine of the same construction with NO anchor." What happened: "Named, not yet formalised" (L540).
- d5. L624-625 and L892-896 (B.3): the placement residue law was "Filed as a wheels fact in the owner's opening list"; the document re-files it as clutch C9 because "its content is residues modulo BOTTOM gears".
- d6. L885-890 (B.2): the walk from `q^2` was "Named in the owner's opening list as a CLUTCH fact"; the document re-files the path as MOTOR and "Only the landing being a TWIN is clutch".
- d7. L881-882 (B.1): pinned_arithmetic.md's flag quoted: "the owner's raw-line view of the top machine, met from the bottom's side"; the one-third separation re-filed as "the WHEELS' separation 2 seen through the bottom's 6-fold" (L878-879).
- d8. L932-936 (B.9): "Near-twins, at most three per rung" "Named as a clutch fact, and it is one - but it is stated in the motor's coordinate"; kept as C19 as "a LADDER fact".

## e. CLOSINGS

- e1. M16, L110-112: record anchored at alignment points - "thin place 3, DEAD in its sharp reading". Basis: "The distance from every record and near-record stretch to the nearest all-teeth column is random (median equal to the random expectation at m11..m23). MEASURED". Class (i) (repo data, a distribution rather than a single instance).
- e2. M33, L209-210: strengthening `Rest(a) <= q'` - "holds at rungs 7..29 and FAILS at 29 -> 31 (max rest 34 > 31)". Class (i).
- e3. M37, L230-232: pinned letter lower half - "REFUTED out of sample at 37 -> 41 (`a_L + r(a_L) = 77` against `F = 88`)". Class (i).
- e4. M54, L324-325: increment law - "false at 31->37 as a general law". Class (i) (rung named, no numbers quoted here).
- e5. M59, L353: "The spectrum rule is dead both ways (24 occurs 1,180 times at m29)". Class (i).
- e6. M61, L371-372: "The `F + 1` law it replaced is DEAD (killed at m29 by 4 at the letter, run `(18, 10, 30)`)". Class (i).
- e7. M63, L381: J-run outer law without the middle condition - "Drop the middle condition and it breaks at once." Class (i), no instance quoted.
- e8. M69, L419-420: chain statement 2f - "REFUTED at 23 -> 29 by a member with gears 5 and 7 real, no adjacent teeth and a pinned incoming tooth, giving 62 > 61". Class (i) (a counterfactual-family member, not the real machine).
- e9. M69, L416-418: the pinned letter's constant 3 by a glue argument - "only 43 of 63 tooth-counterfactual members obey `0 <= E(a_L) <= 3`, range -6..+7, and every step of the glue construction is tooth-invariant, so no glue argument can prove it". Class (ii), cited pinned_letter.md.
- e10. M69, L415-416, L420-422: "The increment law is not generic (violated by 13-22% of the family...)"; "`L` bounded is not structural (max `L` on the family 1, 3, 3, 3, 5 against the real 0, 1, 1, 1, 2 ...)". Class (i) (family data).
- e11. M70, L427-428: coherence - "`F` at the 14th and 22nd percentile of random symmetric spacings, so coherence explains nothing (node 6, face C2)". Class (i) (percentile data).
- e12. M10, L81-83: more mirror levers - "only `c = +-1 (mod P)` preserves adjacency; there is no mod-4 version." Class (ii), PROOF, mirror-parity-laws.md section 7.
- e13. M28, L179-180: exposure cap - "`EXPCAP - L` is unbounded along the ladder (16, 11, 8, 18 ...) and fixed-depth Bonferroni kills nothing among the exposure survivors." Class (i) with an outside name (Bonferroni).
- e14. M24, L159 and M66, L399-400: corridor and position facts - "Constrains where, never how big (face B1)"; "Both under the escape-distance-1 ceiling (face B1)." Class: closed by reference to a wall face; no refuting instance in this document.
- e15. M44, L268-269: record pinning - "Pinning says WHERE the record is, not that an opening is forced into the window." No instance; class (v)/statement of limit.
- e16. M32, L203-204: saturation theorem - "Closed, but in a regime disjoint from every rung." (Closed here = proved; the regime remark is the stop.)
- e17. W8, L515-519 and B.4 L898-902: top machine's closed-run record 7, 27, 114, 378, 1,376 - "sits INSIDE the placement prefix and is an artefact of the home strikes"; corrected to 7, 24, 30, 58, 104. Class (i) (correction from the repo's own data).
- e18. W10, L529-533: doubly occupied placement statement - "is EQUIVALENT to the infinitude of twin primes ... **[top-alone in statement; the equivalence is the conjecture itself]**". Class (iii) ("this is the conjecture"), with the equivalence PROOF cited (period_scale.md 4.4).
- e19. C4, L584-585: both-open coupling deficit - "that deficit is the classical `s = 2` handicap seen as a correlation between two machines." Class (iii).
- e20. C9, L621-623: "placement is a DIMENSION-1 event, double occupancy the dimension-2 one, and that step is the parity barrier, named in the machine's own terms." Class (iii).
- e21. C8, L615-616: "The dimension-2 lower function `f_2(s)` is identically zero for `s <= 4.2664`, precisely where the measured ratio is 1.0000." Class (iii).
- e22. C13, L646-649: period scale giving the window - "Nothing at the period scale gives the window. Twin-free stretches of 502 columns exist inside the period against a window of 83 ... What saves the window is only that it sits in the first 2.4e-6 of the period." Class (i).
- e23. C14, L654-655: switching - "Both sides count the same set and every dyadic split is exact, so switching gives an IDENTITY, not an inequality." Class (i)/(ii) (exact identity at all five `q`).
- e24. C15, L658-661: Brun on the clutch - "Exactness buys nothing: face A is not 'the error terms are too big' but 'the main terms alternate and do not converge at `s = 2`'." Class (i) data (order-2 error = order-3 term at 100%..77.7%) with outside name.
- e25. C22, L720-721: cover number route - "Why it does not close: about `2.7^m` covers (10^54 at `d = 1,120`) against a class density 10^-30 - vacuous by 10^24." Class (iv).
- e26. C23, L723-725: real separation driving `K` - "`K_real` is the MODE of the random-separation distribution at all six arcs". Class (i).
- e27. C24, L730-735: "The square phase vector is irrelevant ... DEAD END recorded: the phase vector being a square." Basis: failure rates 0.029653 against 0.029700 over 6.3 million vectors. Class (i).
- e28. C27, L760-763: located families - "A family defined by residues modulo the lower machine's period can never beat existence, because that period is invertible modulo every gear above it". Class (ii), PROOF + EXACT, structured_families.md.
- e29. C31, L792: "The chain of landings has no rule, as pre-registered." Class (v) (no instance or reason given here).
- e30. C34, L818-821: second moment - "DEAD BY PROOF - any bound strictly below 1 on the fraction of failing `q` implies the twin prime conjecture, and the first moment is a twin count in `(q^2, (q+1)^2)` at `s = 2`, a lower-bound sieve, so the chain never starts". Class (iii) (document calls it "by proof"; the content is "implies the twin prime conjecture" and "a lower-bound sieve").
- e31. C35 table, L832: face A1 sieve dimension - "class-count-only bounds have their lower function vanishing below `s = 4.27` while the window sits at `s = 2`". Class (iii).
- e32. C35 table, L833-835: faces A2, A3, A4 - "the strike budget `sum 2/g` always covers the record stretch"; "the margin through islands equals the unrestricted one and crosses 1 at `q = 53`"; "'the maximum does not exceed what the rate suggests' is never available". Class (iv).
- e33. C35 table, L836: covering side - "the collapse lemma: once the modulus exceeds the interval each fibre holds one column and the second moment collapses to the union bound". Class (iv).
- e34. C35 table, L842: faces D1-D3 transfer - "rare among all phase vectors is not never for real `q`; equidistribution beyond Bombieri-Vinogradov". Class (iii).
- e35. C35 table, L843: faces E1-E4 over-asking - "the per-step ladder contains twin-Bertrand; a dead section is a twin gap of order `4 sqrt x`; `L < d` and the arc witness are twins within `q/3` of `q^2`". Class (iii).
- e36. C33, L806-807: "The window's longest stretch is a twin-gap statement, not a machine statement". Class (iii).
- e37. C19, L690-692: new gear as blocker - "the new gear cannot join two of the lower sieve's gaps into a block: a permanent blocking condition inside a window can never come from the new gear." MEASURED basis (666 rungs). Class (i) data.
- e38. B.8, L925-930: "Face A is not a face of the machine ... Face A (both its sieve and its covering side) is a property of the METHOD".

## f. LOOSE ENDS

- f1. L141-142 (M21): "`L_pad` is untouched and grows".
- f2. L170 (M26): "the recorded per-`J` flank envelope's conditional step is flagged".
- f3. L196-197 (M30): "the PAIR statement (`J = 2`) and the CHAIN statement (`J >= 3`); both are open."
- f4. L92-93 (M12): "This is the obstruction: the pair statement at column 0 reads `2 d_0 <= F + q'`."
- f5. L331-333 (M55): budget inequality "is the TARGET ... certified rung by rung ... never a law"; "Not proved, and said so".
- f6. L231-232 (M37): pinned letter upper half "survives 9 of 9" - no proof stated.
- f7. L438-441 (M72): "the open lemma `A(K) < (p_{K+1}^2 - 1)/6`" - "PROVED for `K <= 10`" only; `A(K)` by reasoning for `K <= 6` only.
- f8. L453-457 (M74): gluability exception "not explained by the count of letter gears ... This is face C's only exception."
- f9. L476-478 (W1): "Whether a set of its lowest gears structures left/right slots as 2, 3, 5 do is to be asked of the wheel in its own residues. RULE, not yet worked".
- f10. L475-476 (W1): "its interaction laws for pairs and `n`-tuples carry the chain and merge laws with letters `{2, g-2}`" - stated in the rule, no result filed.
- f11. L540 (W11): the zones "Named, not yet formalised".
- f12. L546-547 (W12): redundancy lemma "Named as one of the two first things to formalise when the line opens".
- f13. L463 (section 2 head): "Little is on the record" for the wheels.
- f14. L762-763 (C27): "only a rule whose definition involves the gears ABOVE could."
- f15. L845-849 (C36): "Conditions 1, 4 and 5 of the wall's section 3 name one object, the adversarial covering number ... the transfer and the over-asking faces are CLUTCH and are exactly what the adversarial form does not need."
- f16. L591-593 (C5): "from `q = 23` the top machine leaves an opening inside the bottom machine's record stretch" - no follow-up in this document.
- f17. L320-321 (M53): "The frontier constant and the record constant are one number in two coordinates." No follow-up here.
- f18. L208 (M33): "The record is made at an interior `a / F_old = 0.58-0.70` at the top three rungs." No follow-up here.

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

- g1. M5, L57-59: because `3 a_g = g -+ 1`, twin gears share an arc, so `{5..q}` "carries only `pi(q) - 2 - pi_2(q)` distinct arcs and must buy both members of every twin pair." PROOF; no stop stated.
- g2. M6, L62-65: theorem (E): a column above `q` is blocked under `{5..q}` iff blocked under `{5..floor(sqrt(6k+1))}`; exception set "exactly the twin gear pairs striking their own home columns". Stop: used in C28 (L770) "by theorem (E) the top machine is irrelevant inside the window".
- g3. M7, L67: "A gear exposes nothing below its own square." KERNEL.
- g4. M8-M10, L72-83: column 0 and antipode always open by the mirror; "The mirror lever is worth exactly one unit ... only `c = +-1 (mod P)` preserves adjacency; there is no mod-4 version." Stop: L83.
- g5. M9, L76-77: every gap length `>= 2` occurs an even number of times, "so the record never occurs exactly once".
- g6. M11, L85-89: the self-mirror depth-`J` window is never word-legal for `J >= 3`; stop: "`J = 2` is the only depth needing a hypothesis, and there it is exactly `d_0 != F`."
- g7. M12 / C30, L91-93, L781-782: the mirror at column 0 gives `(d_0, d_0)`, "hence `F_2 >= 2 d_0`"; stop: "This is the obstruction" (L92-93) and "the mirror forces `F_2 >= 2 d_0` and nothing more, the slack growing to 8x at m53" (L781-782).
- g8. M14, L100-102: longest run of consecutive openings equals the long arc of the smallest gear; "with gear 5 in the machine the openings are isolated points and dominoes".
- g9. M15-M16, L105-112: the blocked run through an all-teeth column "is always exactly 1 - both neighbours are open, since `6(k +- 1) = +-1 +- 6 (mod g)` vanishes only if `g | 4` or `g | 8`"; stop: M16 "The record is not anchored at the alignment points ... DEAD in its sharp reading."
- g10. M17, L116-117: "The `q'` copies realise every deletion phase exactly once and each opening dies in exactly two of them". KERNEL.
- g11. M21, L138-142: bare alternation capped by `PSORD(q' mod 210) <= 5`; stop: "`L_pad` is untouched and grows".
- g12. M23, L150-152: from attainment and T3, "`L` is `O(F/q')`, not `O(1)`".
- g13. M24, L154-159: corridor laws; stop: "Constrains where, never how big (face B1)."
- g14. M25, L161-165: "A gap word with exposed offsets `X` cannot occur at all if some gear has no admissible phase; since the union has at most `2|X|` elements the whole content sits at gears 5, 7, 11".
- g15. M28, L178-180: "Exposure at word length `m` is decided by the gears `<= 2m + 2` alone"; stop: "`EXPCAP - L` is unbounded along the ladder".
- g16. M30, L192-197: "a legal word is always struck in full somewhere, and every new gap is a merged run with legal middles"; stop: "both are open."
- g17. M32, L202-204: if `F(M) < 2u_q` then `F(M+q) = F_2(M)` exactly; stop: "Closed, but in a regime disjoint from every rung."
- g18. M33, L206-210: frontier `max_a (a + Rest(a))`; "The strengthening `Rest(a) <= q'` would give the budget inequality in one line; it holds at rungs 7..29 and FAILS at 29 -> 31 (max rest 34 > 31)."
- g19. M35, L217-219: an old gap is fused in exactly 4, 3 or 2 of the `q'` copies: "junction availability never collapses, only piece size does."
- g20. M39, L240-242: spare-gear lemma: a free gear gives `F(M) >= a + v`; "the excess `E(v) > 0` is exactly 'no free gear'".
- g21. M40, L245-246: "Every gear is a sole striker in any above-record stretch, teeth-free, in both worlds".
- g22. M41, L248-250: gear-5 lock "PROOF (five cases from the teeth `{+-1} mod 5` and the two flanking openings being non-teeth)"; stop: listed under face B1-B4 "position cannot see length" (L837).
- g23. M44, L264-269: minimum blocking set of the period record is the whole machine; stop: "Pinning says WHERE the record is, not that an opening is forced into the window."
- g24. M46, L278-282: "The junction condition is a congruence mod `q'` and the old machine is periodic mod `P` with `gcd(P, q') = 1`, so ... a junction is an ORDINARY opening and the maximum flank sum at junctions IS `F_2(M)`"; stop: "(closes weak point W5: the flank brick is the pair statement)".
- g25. M47, L284-287: left tiling is the negated right tiling; "forcing exactly two things - a gear acts on both flanks only if `a_g <= S - 2`, and a gear that misses a stretch has `g - a_g >= S + 2`."
- g26. M61, L369-371: glue lemma: "re-phasing the right flank by CRT under any two-colouring makes the glued middle column an opening, so the glued object is an adjacent PAIR, bounded by `F_2` and never by `F`".
- g27. M64, L383-387: "recolouring a gear translates its strikes by `v`, so a strike survives iff `v = 0` or `+-d_g (mod g)` - padded gears move free and never cover the shadow, letter gears keep one tooth, all others lose everything."
- g28. M69, L417-418: "every step of the glue construction is tooth-invariant, so no glue argument can prove it" (the pinned letter's constant 3).
- g29. W9, L524-525: "no column ever carries three top gears ... since a prime triple `g, g+2, g+4` above 3 is impossible".
- g30. W11, L535-540: zones; "So the effective top machine on a range is exactly `{q'..sqrt(6K)}`, a gear machine of the same construction with NO anchor." Stop: "Named, not yet formalised".
- g31. W12, L544-546: "A non-repeating gear's kill of a bottom-open column coincides with a smaller top gear's, because the smallest prime factor of the cofactor `m` is itself a top gear below `g` striking the same column." Stop: named, to be formalised.
- g32. C2, L567-572: "A proper strike of a top gear on a bottom-open column has member `g m` with `m` `q`-rough and `m > 1`, hence the member exceeds `q q' > q^2`, so the top machine cannot kill anything in the window." Stop: "The window is the ONLY region of the period where one machine decides alone, and it is 2.4e-6 of the period at `q = 23`."
- g33. C5, L589-590: "Both cells that need the bottom machine open have longest run exactly 2 at every `q` - gear 5 alone forces it."
- g34. C9-C10, L618-630: home column takes each non-tooth class twice and each tooth class once; "placement is a DIMENSION-1 event, double occupancy the dimension-2 one"; stop: "that step is the parity barrier, named in the machine's own terms."
- g35. C11, L632-638: both machines open and mirror-symmetric at column 0; inside the placement prefix "every top gear sits on its own home column", so the longest both-open stretch starts at column 0. Stop: C13 L648-649 "What saves the window is only that it sits in the first 2.4e-6 of the period."
- g36. C18, L675-681: the walk starts on a tooth of the top gear and "the top gear strikes the whole walk exactly once, at its first column"; "The top gear is INERT on its own walk". Stop: `L < d` is measured (one exception `q = 53`), and listed under E1-E4 (L843) "`L < d` and the arc witness are twins within `q/3` of `q^2`".
- g37. C19, L690-692: "So the new gear cannot join two of the lower sieve's gaps into a block: a permanent blocking condition inside a window can never come from the new gear." Status MEASURED (L692).
- g38. C21, L705-711: "no gear reaches every offset (gear 5 reaches only offsets 1, 3, 4 mod 5)"; doubling law "a gear strikes an offset for exactly `2 chi_g(i)` residue classes of `q`, never an odd number". Stop: face A3 (L834) "the margin through islands equals the unrestricted one".
- g39. C22, L717-721: "a cover with phases is realised by exactly `2^K` residue classes of `q` modulo the product of its gears ... and that product exceeds `q^2` at every `d >= 70`, so a failure PINS `q^2` as an integer." Stop: "Why it does not close: about `2.7^m` covers ... against a class density 10^-30 - vacuous by 10^24."
- g40. C26, L747-751: the anchor's openings sorted modulo any higher gear miss fair share by fewer than 30; stop: "The rigidity is EXHAUSTED at the first gear above the anchor: after it the survivors are the lower machine's pattern, not the anchor's."
- g41. C27, L757-763: "a rule written in the lower machine's residues cancels its own saving ... A family defined by residues modulo the lower machine's period can never beat existence, because that period is invertible modulo every gear above it; only a rule whose definition involves the gears ABOVE could."
- g42. C28, L765-771: "the window statement is `R_min(W) > 1`, i.e. exactly `d_0 <= W`: all of `[q/6, W]` is provably removed from suspicion"; stop: "The location is the bottom."
- g43. C32, L799-800: nested-decreasing holder law: "for a fixed stretch the set of gears holding it up can only shrink as the machine grows, one-line proof".
- g44. C17, L670-673: "the only provably droppable gear set in the window is the square gate `g^2 > 6 top + 1`, exact at all 165 rungs but explaining 11 of 143 zero drops"; "every gear makes an exclusive kill in the window at `Q = 997`, so no proper subset of gears determines the window's openings".
- g45. C6, L597-602: a top gear strikes a bottom-open column iff cofactor and partner are `q`-rough; "the top machine's action on the bottom machine's openings is a union of `2(pi(Z) - pi(q))` coherent twisted copies of the bottom machine". No stop stated.

---

# Document 2: research/proof/turn_ledger.md (lines 1-1315, whole file)

Title (L1): "The turn ledger (R4.c.i, prover, 2026-09-07)". Lines 1-639 are text; lines 641-1315
are the appendix (ten per-turn ledger tables, 60 turns each, and the burnt-family lists for
m <= 12), all read.

Note on the written record: L191 gives the turn-3 families at (5, 10^4) as "(1, 3) 97, (3, 1) 98";
the appendix L913 (and L980, L1047) gives "(1,3) 94, (3,1) 101" for the same turn. Both sum to
195.

## a. OBJECTS

- a1. ENGINE (L13): "primes <= q".
- a2. MANIFOLD (L13): "primes in (q, Q]".
- a3. VALVES (L13-14): "the engine acting inside the manifold's open set".
- a4. EXHAUST (L14): "primes above Q".
- a5. Quiet zone (L14): "(Q, Q^2]".
- a6. CHARGE (L15): "s x P (air s q-smooth, fuel P = 1 or a prime above Q)".
- a7. FAMILY (s, s') (L15-16): "the charge pairs (sP, s'P') at distance 2".
- a8. PURE CHARGE (L16): "family (1, 1) = the twins".
- a9. EMBER (L16-17): "a q-smooth number above Q".
- a10. TURN m (L17): "(mQ, (m + 1)Q]; a pair (n, n + 2) belongs to the turn of its lower member n."
- a11. The onset law (L3-5): "a family (s, s') has no member before turn max(s, s')".
- a12. T_m, B_m, P_m (L28-29): "T_m = charge pairs (n, n + 2) with n in turn m; B_m = those with air on either member; P_m = those with none."
- a13. B_m^fuel, B_m^ember (L30): "B_m^fuel = burnt pairs with both fuels > 1; B_m^ember = burnt pairs with an ember member."
- a14. pi_{m,s}, E_m (L26-28): "pi_{m,s} = the primes in (mQ/s, (m + 1)Q/s]"; "E_m = the embers in turn m".
- a15. A_m, A'_m (L31-32): "the primes P in turn m with P + 2 manifold-open (the prime-led charge pairs); A'_m the same with P - 2."
- a16. I(m), A(m) (L155-156): "the admissible fuelled families with max(s, s') <= m (INVENTORY: q-smooth, gcd | 2, same parity, 4 dividing exactly one of an even pair); A(m) = |I(m)|."
- a17. N_m(s, s') (L157, L227): "the family's count in turn m"; "#{P in pi_{m,s} : (sP + 2)/s' is an integer in pi}".
- a18. Density weight w(s, s') (L481-482): "(2^{[s even]} / (s s')) prod over odd p | s s' of (p - 1)/(p - 2)".
- a19. Scale factor L_m(s, s') (L255-260): "int_{mQ}^{(m + 1)Q} dn / (log(n/s) log((n + 2)/s')) divided by int dn / log^2 n"; "the one non-arithmetic ingredient of the ledger".
- a20. Sigma_inf(q), Sigma(m), Sigma^log(m), Sigma_1(m), Sigma_1^log (L74, L93, L100, L485, L492, L505).
- a21. Charge set C_m (L222-223): "the disjoint union C_m = union over smooth s <= m of s pi_{m,s}, union E_m".
- a22. M_m(d1, d2), the alternating expression (L239-243).
- a23. The counterfactual fuel F (L310): "F = {n > Q : gcd(n, q#) = 1, n = 1 (mod 3)}".
- a24. The three sortings (L285-302): Structural ("proof uses only the imprints and the onsets"), Counting ("proof needs how many primes lie in an interval, or in an interval and a residue class"), ROOT ("the proof would be the conjecture").
- a25. The ledger instruments (L143-150): ledger.py, first_turns.py, valve_count.py, yield_check.py, inequalities.py, counterfactual.py; runs (q, Q) = (5, 7, 11) x (10^3, 10^4, 3 x 10^4) and (5, 10^5), turns 1..60 (L151-152).

## b. EXACT LAWS

- b1. V1, the turn ledger identity (L532-537): "PROVED, 0 exceptions in 600 turns". P_m = T_m - sum over I(m) \ (1, 1) of N_m(s, s') - B_m^ember, 0 <= B_m^ember <= 2 E_m; for m <= 2 the sum is empty.
- b2. V2, structural laws blind to the fuel's primality (L538-544): "PROVED by construction"; "measured: (5, 10^3) m = 1..12 and (7, 10^4) m = 1..6, 0 violations". "ROOT-marker."
- b3. V3, the valve count (L545-550): "PROVED from the inventory, presence measured"; none present earlier "(0 exceptions in 600 turns)"; all present from onset up to m = 8 (Q = 10^3), 19 / 19 / 15 (10^4), 26 / 25 / 22 (3 x 10^4), 49 (5, 10^5).
- b4. A(m) recursion (L464-466): "Closed form as a recursion (exact): A(m) = A(m - 1) unless m is q-smooth, in which case A(m) = A(m - 1) + 2 #{s' q-smooth, s' < m : (m, s') admissible} + [m = 1]." Tables L454-462.
- b5. V4, the yield per turn (L551-559): "MEASURED"; "aggregated over turns 30..60, within 2.2% (T/P) and 1.3% (P/A) at every run with Q >= 10^4, within 4% at Q = 10^3; per turn, square-root scatter."
- b6. Limit share (L505, L511, L515-518): Sigma_inf(q) = 2 prod p/(p - 2) = 10, 14, 154/9; "P_m / T_m -> 1 / Sigma_inf = (1/2) prod (1 - 2/p)"; P_m / A_m -> prod (p - 2)/(p - 1); B/T -> 0.900, 0.929, 0.942. Status: derivation given; "Not new" (L527).
- b7. V5, the first two turns (L560-565): "EXACT scan, every Q <= 10^5, q = 5, 7, 11, 13. P_1 = 0 iff Q in {1, 5}; P_2 = 0 iff Q in {3, 9}." Min P_1 = 25 at Q = 1,031; min P_2 = 17 at Q = 1,071.
- b8. Ember bound C2 (L130, L272): "EXACT, 0 exceptions in 600 turns"; "structural (proved: an ember carries at most (e - 2, e) and (e, e + 2))".
- b9. B_m = B_m^ember for m <= 2 (L55, L130): "the scratch lane's proof"; "in turns 1 and 2, B_m^fuel = 0" (L185).
- b10. C1, B_m < T_m (L271): "holds, 0 exceptions in 600 turns ... min P_m = 6 at (q, 10^3, 24)"; kind "ROOT: it is the conjecture per turn".
- b11. C7, pure charge the largest family (L277): "holds at Q >= 10^4 (420 turns), fails at 10^3" (13 failures at each); kind "counting".
- b12. C3 (L273): "fails at small Q"; holds at Q >= 10^4 on the ledgers; scan last failures Q = 74 / 400 / 726 / 1355 (turn 1), 555 / 1150 / 2963 / 6562 (turn 2).
- b13. C4 (L274): "fails everywhere" (20-29 decreases per ledger).
- b14. C5 (L275): "fails in 9 of 10".
- b15. C6 (L276): "fails in 10 of 10".
- b16. Scorecard V-P1 (L129): "EXACT ... in all 600 turns (10 ledgers x 60); 0 fuelled burnt pairs with max(s, s') > m; the ember term is nonzero in 50 of 60 turns at (5, 10^4), 47 at (5, 3 x 10^4), 51 at (5, 10^5), all 60 at every q >= 7 run".
- b17. Scorecard V-P3 (L131): "HALF EXACT, HALF REFUTED."
- b18. Scorecard V-P5 (L133): "FORM CORRECT, VALUE REFUTED, THEN CORRECTED."
- b19. Scorecard V-P6 (L134): "REFUTED as stated ... CORRECT with the scale factor: aggregate P/A over turns 30..60 within 1.3% of 1/Sigma_1^log at all 10 runs".
- b20. Scorecard V-P7 (L135): "EXACT for P_1, P_2 > 0 on [10^3, 10^5] (all 99,001 Q, q = 5, 7, 11, 13)"; B_1 <= P_1 on the range for q = 5, 7, 11 "but NOT q = 13 (279 failures, last Q = 1355)"; "B_2 <= P_2 REFUTED for q >= 7".
- b21. Pure column independent of q (L181): "The pure column is the same for every q at fixed Q (786; 5,205; 13,318): the count identity turn by turn."
- b22. Unique decomposition (L221-223): "The decomposition n = s P (smooth part times rough part) is unique".
- b23. Prime-led identity (L233-237, L293-294): A_m = P_m + sum N_m(1, s') + #{P : P + 2 in E}; "the engine gear p puts P into a burnt family iff P = -2 (mod p): one class per gear". Listed as structural.
- b24. Alternating expression (L246-248): "the double Mobius sum telescopes to N_m(1, 1) exactly ... an identity with no content of its own."
- b25. Scale factor bound (L260-262): largest L at m = 60 against "the bound ... (log(61 Q)/log Q)^2 = 2.54, 2.09, 1.96, 1.84".
- b26. Ledger self-check (L144-145): "checks every fuel is 1 or a prime above Q: 0 failures in 10 runs".
- b27. Status for the tree (L601-603): "V1, V3 FACT (exact bookkeeping, not routes); V2 ROOT-marker (PROVED ...); V4 a measurement with the mechanism visible (prior art Hardy-Littlewood); V5 FACT (measurement)."

## c. UNEXPLAINED REGULARITIES

- c1. L271, L64-65: P_m > 0 in every one of 600 turns ("min P_m = 6 at (q, 10^3, 24)"). Document's only account: "ROOT: its proof is the conjecture."
- c2. L341-343: "P_1 > 0 for every Q from 6 to 10^5 ... P_2 > 0 for every Q from 10 to 10^5." Document: "The scan is a record, not an argument" (L444-445).
- c3. L277, L279-280: C7 holds at Q >= 10^4, 0 exceptions in 420 turns; "its proof would be the Hardy-Littlewood density of each family".
- c4. L349: "On [10^3, 10^5]: yes for q = 5, 7, 11 (0 failures in 99,001 Q each)" for P_1 >= B_1 (growth-rate account at L353-356: "the embers grow like (log Q)^{pi(q) - 1} while the twins grow like Q / log^2 Q").
- c5. L361-362: "B_1 = 0 never happens on [10^3, 10^5] for any q (some ember always has an open neighbour)."
- c6. L129: the ember term nonzero in "all 60 at every q >= 7 run".
- c7. L348: "P_1 <= P_2 for 3.9% of Q."

## d. OWNER'S WORDS

- d1. L13-17: "Vocabulary as fixed by the owner: ENGINE = primes <= q; MANIFOLD = primes in (q, Q]; VALVES = the engine acting inside the manifold's open set; EXHAUST = primes above Q; quiet zone (Q, Q^2]; CHARGE s x P ...; FAMILY (s, s') ...; PURE CHARGE = family (1, 1) = the twins; EMBER ...; TURN m = (mQ, (m + 1)Q]". Followed: used throughout the document.
- d2. L5-8, the branch question: "per turn, the total charges T_m, the burnt charges B_m and the pure charge P_m = T_m - B_m are counts over the same primes above Q; does any exact relation between T_m and B_m force P_m > 0, and where does the counting face of the wall reappear in the ledger." What happened (L603-605): "answered NO by proof, and the answer locates the wall exactly."
- d3. O1 (L50, L111-112): "The owner's brief writes B_m as the family sum alone"; "(O1) B_m equals the sum over families with max(s, s') <= m of their turn count". What happened (L136): "needs the ember term: B_m^ember > 0 in 50-60 of 60 turns per ledger, at most 2 E_m, and it is ALL of B_m in turns 1, 2".
- d4. O2 (L113-114): "(O2) an inequality B_m <= c(m) T_m with c(m) < 1 for small m may follow from the structure alone". What happened (L137): "REFUTED by proof (V2): the fuel set F = {n > Q coprime to q#, n = 1 mod 3} satisfies every proved valve law and has P_m = 0, B_m = T_m > 0 in every turn".
- d5. O3 (L71-72, L86-87, L115): "Owner's brief: 'it should rise with m as valves open'"; "Owner's brief asks whether B_m / T_m tends to 1"; "(O3) B_m / T_m rises with m as valves open and may tend to 1". What happened (L138): "rises at the onset turns (0.021, 0.088, 0.622, 0.762, 0.819, 0.850, 0.885, 0.903 at m = 1, 2, 3, 5, 9, 15, 30, 60 for (5, 10^4)) and does NOT tend to 1 in m: limit 1 - (1/2) prod_{3 <= p <= q} (1 - 2/p); it tends to 1 in q like 1 - c/(log q)^2". The monotone version C4 "fails everywhere" (L274).
- d6. O4 (L115-116): "(O4) P_1 >= ember charges in turn 1". What happened (L139): "yes on [10^3, 10^5] for q <= 11; no for q = 13 until Q = 1355; no at small Q (last failure Q = 74, 400, 726, 1355 for q = 5, 7, 11, 13)".
- d7. L304, L325: the brief's section 3 deliverable - "The deliverable of section 3 of the brief, stated once. THE STRUCTURAL LAWS OF THE VALVES CANNOT SEPARATE P_m FROM B_m, AND THIS IS A THEOREM, NOT A FAILURE TO FIND THE INEQUALITY (V2)"; and "The sharpest structural statement that is NOT the conjecture (the deliverable)" stated at L325-331.

## e. CLOSINGS

- e1. L38-40 (written before any data): "every inequality B_m <= c T_m with c < 1 is a lower bound on the twin count in the turn in terms of other prime counts, i.e. the conjecture in the turn's coordinates." Class (iii).
- e2. L64-65, L271, L301-302: C1 (P_m > 0) - "ROOT: its proof is the conjecture"; "ROOT (the proof would be the conjecture): C1, B_m < T_m, in every turn; and any B_m <= c T_m with c < 1." Class (iii); no refuting instance (0 exceptions in 600 turns).
- e3. L137, L304-323, L538-544, L609-610: a structural B_m <= c T_m - closed by the counterfactual fuel: "Take F = {n > Q : gcd(n, q#) = 1, n = 1 (mod 3)}. A pure charge would need f and f + 2 both in F, impossible since they differ mod 3; so P_m = 0 in every turn ... B_m = T_m > 0. Measured (counterfactual.py): at (5, 10^3), m = 1..12, T_m = B_m = 3, 11, 43, 64, 98, 112, 106, 106, 129, 129, 124, 142 with P_m = 0 throughout". Class (ii) (construction inside the repo; the refuting object is a counterfactual fuel set, not the primes).
- e4. L274, L611: B_m / T_m monotone - "(5, 10^3, 6: 0.7927 -> 0.7738)"; "20-29 decreases per ledger". Class (i).
- e5. L273: C3 - "(7, 10^3, 2, B = 22 > P = 21)". Class (i); kind "counting".
- e6. L275, L610: C5 - "(5, 10^3, 12, 0.9009); (5, 10^4, 29, 0.9001)". Class (i); kind "counting".
- e7. L276, L612-613: C6, placement density as per-turn lower bound - "fails at (5, 10^4, m = 16) with 0.360 against 0.375, by the scale factor plus fluctuation." Class (i); kind "counting".
- e8. L277: C7 at Q = 10^3 - "(q, 10^3, 12): P = 11 against (3, 1) = 14, all three q". Class (i); kind "counting".
- e9. L131, L614-615: "'Every admissible valve is present at every turn from its onset': fails from m = 20 at Q = 10^4 ((16, 18)), a density." Class (i).
- e10. L133, L616-618: the pre-registered Euler product (3/2) prod p/(p - 2) - "wrong by the even families' 2-adic factor; the data refused it by a uniform 4/3 and the derivation found the error." Class (i) plus corrected derivation.
- e11. L134: V-P6 as stated - "REFUTED as stated (deviations to 25% at Q = 10^4, 13% at 10^5, all one-signed)". Class (i).
- e12. L135: B_2 <= P_2 - "REFUTED for q >= 7: 145 failures at q = 7 (last Q = 1150), 1,331 at q = 11 (last 2,963), 5,398 at q = 13 (last 6,562)". Class (i). (L352-353 gives different failure counts for turn 2: "386 ... 859 ... 2,328 ... 6,395" over all Q >= 1.)
- e13. L245-253, L619-620: the alternating expression as a route - "telescopes to N_m(1, 1) exactly ... an identity with no content of its own. Its content in a sieve would be ... a sieve of dimension 2 on the charge set. That is face A verbatim". Class (ii) for the telescoping, (iii) for the remainder ("the dimension-2 sieve (face A)").
- e14. L296-299: "Counting ... every value in the ledger: T_m, B_m, P_m, N_m(s, s'), A_m, E_m ... C3, C5, C6, C7, and the yield law V4 with its limit." Class (iv).
- e15. L330-331: "Everything the pure charge has to beat is named, placed and bounded by the smooth numbers; whether it beats it is a count of primes." Class (iv).
- e16. L442-446, L565: first two turns - "The scan is a record, not an argument"; "Measurement of the root at one octave; no structural content beyond the ember law." Class (iv)/(iii).
- e17. L319-323, L591-594: "the wall at the turn ledger is face A and nothing else"; "the only thing that separates the primes above Q from the counterfactual fuel is their count and distribution in residue classes, i.e. the dimension-2 sieve on the charges". Class (iii)/(iv).
- e18. L524-528: the limit share - "Prior art for (b): the singular series of Hardy-Littlewood factorises over primes ... Buchstab's ... Not new". Class (iii).
- e19. L572-575: V2 - "outside it, it is the standard observation that sieve axioms are satisfied by sets with no twins (the parity phenomenon's usual witness ...)". Class (iii) label attached to a (ii) result.
- e20. L603-605: node R4.c.i - "the question 'does an exact relation between T_m and B_m force P_m > 0' is answered NO by proof, and the answer locates the wall exactly." Class (ii).
- e21. L629-630: "Root question in disguise: P_m > 0 per turn (C1); any B_m <= c T_m with c < 1; the presence of family (1, 1) in a turn as opposed to the burnt families' presence." Class (iii).
- e22. L631-639: "Genuinely open on the part alone: none of structural kind ... a level of distribution for the charges ... which is face A restated ... a set equidistributed to level 1/2 with no twins would be the parity counterexample, which is why the sieve stops there." Class (iii).

## f. LOOSE ENDS

- f1. L634-636: "An attack, if any, would be on the counterfactual: characterise the fuel sets F (odd, above Q, coprime to q#) for which P_m > 0 is forced in every turn, i.e. which property beyond equidistribution mod small moduli separates the primes from F." Nothing later in the document picks it up.
- f2. L631-634: "The one statement that would move the ledger is a level of distribution for the charges (M_m(d1, d2) against its expected value) strong enough at dimension 2".
- f3. L279-280: C7 at Q >= 10^4 holds with 0 exceptions; "its proof would be the Hardy-Littlewood density of each family" - not proved.
- f4. L551: V4 is "MEASURED" (the per-turn yield law with the scale factor), not proved.
- f5. L445-446: "P_1 = 0 at Q = 5 is the one place (with Q = 1) where the pure charge is absent from a first turn, and no structural law forbids it anywhere."
- f6. L627-628: "Measurement with no structural content: ... the crossovers Q where embers stop outnumbering twins; the extremes of B_1, B_2."
- f7. L355: "the embers' charges are the manifold's record-shorteners (W103)" - cited, not developed here.

## g. CONSTRUCTION ARGUMENTS

- g1. Onset (L3-5, L535-537): "a fuelled burnt pair (sP, s'P') in turn m has sP > sQ so s <= m, and s'P' <= (m + 1)Q + 2 with P' > Q gives s' <= m for m >= 2 and, for m = 1, s' = 2 only with n = 2Q an ember". So only families with max(s, s') <= m can be present. Stop (L131): "presence per turn is a density, the onset bound is the law".
- g2. Ember bound (L54, L119, L272): "an ember carries at most (e - 2, e) and (e, e + 2)", so B_m^ember <= 2 E_m. Stop (L297-298): "E_m is a smooth-number count, elementary but a count"; and (L353-356) the embers "outnumber the twins in the first two turns until Q is in the hundreds or thousands."
- g3. First two turns (L336-339): "In turns 1 and 2 the only fuelled family is (1, 1) (proved), so T_m = P_m + B_m with B_m the ember charges". Stop (L444-446): "The scan is a record, not an argument: P_1 = 0 at Q = 5 is the one place ... and no structural law forbids it anywhere."
- g4. Placement by one class per gear (L234-237): "Every prime P of the turn with an open partner is in exactly one family (1, s'), s' = the air of P + 2; the engine gear p puts P into a burnt family iff P = -2 (mod p): one class per gear". Stop (L276): C6, the placement density as a per-turn lower bound, "fails in 10 of 10 ... counting".
- g5. Alternating expression (L239-253): "Terms with an odd prime dividing both d1 and d2 vanish (p cannot divide n and n + 2)"; the sum telescopes. Stop (L251-253): "That is face A verbatim ... Nothing in the turn structure changes the dimension: the families with p | s and the families with p | s' are the two removed classes of p."
- g6. V2 (L306-323): "Every proved valve law (imprint, port, inventory, onset, air cap, ember law) is proved from three properties of the fuel: it is an integer above Q, it is odd, it is coprime to q#. Primality is never used. So every such law holds verbatim when the exhaust is replaced by any set F of odd integers above Q coprime to q#". Stop (L317-323): "no inequality of the form B_m <= c(m) T_m with c(m) < 1, and no lower bound on P_m, is a consequence of the structural laws ... The one property of the exhaust that separates the real ledger from the counterfactual is that it is the set of PRIMES above Q ... the wall at the turn ledger is face A and nothing else."
- g7. Valve count (L464-466): "A(m) = A(m - 1) unless m is q-smooth ... Only (1, 1) has s = s': gcd(s, s') | 2 with s = s' forces s <= 2, and (2, 2) is not admissible." Also L213: "Turn 7 at q = 5 and turn 11 at q <= 7 open nothing: 7 and 11 are not their air." Stop: the list is exact; counts are densities (V3, L549-550: "a density, not a law").
- g8. The limit share (L499-519): the sum over all admissible pairs is an Euler product; "once every valve is open, the fraction of the manifold's open pairs that the engine leaves open is the fraction of all pairs it would leave open." Stop (L518-519, L527): B/T tends to 0.900, 0.929, 0.942 "never to 1 ... It tends to 1 in q, not in m"; "Not new".
- g9. Unique decomposition (L221-223): "The decomposition n = s P (smooth part times rough part) is unique, so the charge set of turn m is the disjoint union". No stop stated.
- g10. Engine-independence (L181, L199-200): "The pure column is the same for every q at fixed Q"; "(1, 3) and (3, 1) are the same families whatever the engine; only the ember term grows with q."
- g11. Even-family doubling (L133, L483-484): "for an even pair the class also fixes the partner's parity, which doubles its prime chance: the factor 2^{[s even]} that my pre-registration missed".

---

# Document 3: docs/proof-search/attempts-map.md (lines 1-510, whole file)

Title (L1-3): "The attempts map. Round-7 deliverable of the proof-search team's constructor
workstream, 2026-08-18; reframed 2026-08-18 per the user's framing directive." Round-8 amendment
at L468-510.

## a. OBJECTS

- a1. The entry format (L5-6): "record every route as an ATTEMPT -> YIELD -> LIMITING EVENT"; per route "(a) the exact statement of the route, (b) the limiting event, and (c) the yield" (L15-16).
- a2. Event / observation / imported limit / candidate reopening (L6-11): "A limit is only final when it is a pinpointable event with an understood mechanism; a limit based on a trend to infinity is an OBSERVATION ...; a limit imported from the published literature ... is marked as a CANDIDATE REOPENING."
- a3. Status labels (L24-27): "*theorem* (proved, sometimes kernel-checked), *computation* (exact, exhaustive at stated scale), *measured* (reproducible data, no proof), *equivalence* (reformulation at full conjecture strength)."
- a4. Condition X (L31-32): "some window (y, y^2) contains zero twin slots - every slot k (pair 6k-1, 6k+1, both members strictly interior) has a composite member."
- a5. Reduction A (L36): "the all-umbrella slot recurs inside every window."
- a6. Census form (L37-38): "X <=> n1(t) = P(t) and n2(t) = t - P(t) at every prefix - the zero-slack census."
- a7. Floor form (L39-40): "X <=> P(t) = t - D(t) at every prefix, D = the double count".
- a8. Compression form (L41-42): "X <=> the freedom-free cross-root hit schedule S1(t) compresses into distinct slots at mean multiplicity exactly S1/(t - P), every prefix."
- a9. Supply form / master formula (L43-44): "X <=> N(t) - P(t) = B(t) - U(t), right side pure floor arithmetic over the primes and prime gaps below y".
- a10. Limit event I, Abundance (L55-56): "the machine's covering capacity exceeds its covering obligation by a divergent factor - sum 2/q over gears diverges".
- a11. Limit event II, Localisation (L118-120): routes reduce to "primes must appear at density > 1/6 per integer in a short range" or "a prime must appear in an interval of exponent 1/2".
- a12. Limit event III, Parity / second-moment (L193-195): "every inequality that discards positional information down to moments ... lands a factor above X's need".
- a13. Limit event IV, the tautology ring (L294-295): "the ledger is exact in both directions, so every reformulation built from its identities alone is at full conjecture strength."
- a14. Limit event V, extreme-value control of sieve patterns (L478-483): "bounding the GROWTH of the top of a sieved set's gap distribution under one gear-addition ... a statement about the machine's own gap word."
- a15. Per-gear cap (L68): "2(floor(L/q)+1)".
- a16. Pair density s(z) (L83): "(sum 1/q)^2 - sum 1/q^2".
- a17. Pinned-class closed form (L100-102): "{+-u', +-u'(p+1)} - which became the roots-of-unity law, the gap law, and the g=2 guaranteed supply line".
- a18. S_pair(t) and tau(t) (L105-112): "the freedom-free cross-root schedule S_pair(t)"; "tau(t) = (t-P)/S_pair ... the compression dial".
- a19. Onset lag L0(y), onset prefix, forced alternation (L138-139, L150-151): "under X, P(t) = t below the first double".
- a20. The inversion zone, R(t) (L154): "Where R(t) = (S1^2/M2)/(t - P) > 1, second-moment arithmetic alone forces n0 >= 1".
- a21. Layer band and the tower T1/T2/T3 (L169-177).
- a22. The zeroth moment / twin mass P0 (L198-199, L279-280): "the twin mass P(omega_L = 0 & omega_R = 0)"; "the both-unmarked mass".
- a23. Headroom rho(t) (L213-214).
- a24. M_X, M_real, C_CS (L226-230): "M_X = S1/(t-P)"; "M_real = S1/n2"; "C_CS = M2/S1".
- a25. Hazard h(L), kappa (L258-263).
- a26. CUM, margin M(t), excess E(y) (L302-306): "For every y, some run I in (y, y^2) has P(I) > N(I)."
- a27. The product null (L281-282): "independent omega_L, omega_R sides".
- a28. The strip (L350-351, L441-443): "any mirror edge must use positions jointly with signs - the surviving strip"; "beyond moments, short of tautology".
- a29. Load-length frontier, load-1 pattern, saturated run (L408-419).
- a30. alpha*(y), the increment constant (L489-491).
- a31. The two missing lemmas' quantities F2 - F and fuel-merge excess (L494-496).
- a32. The Lean ledger (L399-402): "9 files, green, standard axioms": BlockedSlots, Horizon, Layer, Supply, Census, Bridge, Gear, Polignac, AxiomCheck.

## b. EXACT LAWS

- b1. L33: "Refuting X for every y is the twin prime conjecture (kernel-checked iff, proofs/BlockedSlots.lean)."
- b2. L37: Census form "kernel-checked as Census.census_pinned".
- b3. L34, L39-44: floor, compression, supply forms - "all exact, all interchangeable" (cited to C-4, C-5/M-4, L-4).
- b4. L65-69 (I.1): "sum 2/q >= 1 from y = 13 on; by y = 47 the gears carry 132% surplus"; per-gear cap "exact, now kernel-checked as Gear.R_prefix_le in the R-form".
- b5. L73-75 (I.2): "the optimum is always z = 3, where the condition needs sum 1/q < 1/6 against an actual 0.51 at y = 13; shortfall 3-5x".
- b6. L83-88 (I.3): "s(z) < 1 requires active gears <= 137, hence band top < 139^2 = 19321, hence ln(6L) < 9.87 - but a band that short admits up to 12/ln(6L) >= 1.22 primes per slot (Brun-Titchmarsh)".
- b7. L94-99 (I.4): "prod(q-2) conservation"; "Max stride is insensitive to sharing (+0.02 +- 0.05 slots)"; "sharing is positional by theorem".
- b8. L106-110 (I.5): "tau(t) = (t-P)/S_pair rises monotonically to its window-end max, and that max declines with y (0.314 -> 0.222, y = 503 -> 50021); slack 3.2-4.5x ... exact at 4.17e8 slots". Computation.
- b9. L130-133 (II.1): "X requires P <= N"; "holds only while prime density among +-1 mod 6 members exceeds 1/2, i.e. y below ~e^6 = 403 (measured: P - N = +7 at y = 13 and y = 23; passes with +46 slack at y = 47)".
- b10. L143 (II.2): "310 of 442 real windows realise the forced alternation exactly (twin-free onset prefix)". Computation.
- b11. L148-151 (II.2 yield): "the unconditional onset cap L0(y) <= 27129 for every y (Montgomery-Vaughan, exact crossover at e^12) - a clean absolute theorem - and the forced-alternation lemma (under X, P(t) = t below the first double)".
- b12. L155, L159-162, L164-166 (II.3): "at y = 2003, t* = 24 the histogram forces n0 >= 6"; zone "empty at the computed windows y = 5,000,011 and 10,000,019"; "a finite-domain refuter valid for every y below ~3e6 and sporadically beyond ... kernel-checkable".
- b13. L170-172 (II.4): "the thinnest (4*sqrt(x)+4) occur exactly when (y', y'') is itself a twin".
- b14. L206, L213-214 (III.1): "n2(t) = t - P(t), kernel-checked"; "headroom rho(t) measured 0.4687/0.4785/0.4828 (y = 101/211/503), drifting to 1/2".
- b15. L220-222 (III.1 yield): "the g=2 pins from twins below y as the unique unconditionally guaranteed line item of X's doubles budget (5-9% at every scale and depth ...)".
- b16. L228-238 (III.2): "Bonferroni-2 is vacuous at every scale tested (mean m > 3); the Cauchy-Schwarz/Turan ceiling C_CS = M2/S1 overshoots the need by 1.26x -> 1.58x (y = 211 -> 5003) ... (M_X/M_real = 1.22 -> 1.05)"; "Integer LP refinement of CS: +0.3-0.5%. Third moment: exactly zero conservatively ...; +0.6-2.8% with the legitimate arithmetic cap. Against a 48% chasm at window scale." Measured.
- b17. L246-252 (III.3): Selberg / large sieve "bound n0 from ABOVE (factor ~4 over the HL prediction)"; "beta_2 ~ 4.3-4.9, against the needed exponent 2".
- b18. L262-263 (III.4): "h(1), h(2), h(3) are theorems, kappa(2) limit = 2 - (11/3)C = 0.5448".
- b19. L267-270 (III.4): "gear-37 increment 2.432q > 1.8q [corpus 5.4]"; "compatible for every k once F >= q-1 [corpus 5.5]; k = 4 fuel exists at gears<=29".
- b20. L281-284 (III.5): "The product null ... reproduces variance, tail, AND P0 to ~1.4 points; the real machine sits below the product baseline by exactly the HL correction (ratio 0.85 -> 0.77 down the ladder, observation)."
- b21. L302-306 (IV.1): CUM "exactly equivalent to Reduction A (two lines each way via the slot-cap pigeonhole ...)". Equivalence.
- b22. L319-320 (IV.3): "'the zone revives infinitely often' is equivalent to the twin prime conjecture." Equivalence.
- b23. L328 (IV.4): "the separation equals n0(t) identically". Equivalence.
- b24. L335 (IV.5): "the bands tile the window, so one-band = twin-in-window = Reduction A". Equivalence.
- b25. L348-350: mirror at moment level - "[C-6, theorem, two lines]: k -> -k swaps omega_L/omega_R and fixes m_k; every mirror-augmented moment doubles and every ratio in the programme is invariant."
- b26. L352-354: depth - "[M-6, measured to 0.3%]: the twin mass by depth decile is reproduced exactly by a flat HL 1/ln^2(member) allocation".
- b27. L356-358: phase extremality - "[L-2, exact full enumeration]: ... rank 1716/11550 on overcount in the {5,7,11} space".
- b28. L363-365: "[M-3, 1e-4 precision]: the margin M(t) is GEAR-BLIND - slope across every band boundary p^2 equals matched controls."
- b29. L366-367: "[L-5]: hub-rate/ambient = 0.999-1.006 at the most X-like stretches".
- b30. L383-386: "onset cap L0(y) <= 27129 for every y (MV at e^12); first double-composite slot k = 20 in all of N; deletion spacing (q+-1)/3; the drift-sign event at member e^6 ~ 403".
- b31. L387-393: "Exact laws (all verified, several kernel-checked): the arithmetic census theorem; the roots-of-unity law (doubles = nontrivial square roots of 1 mod active semiprimes); the gap-graded split law ...; the master supply formula (n2 = B - U, exact at every prefix); the g=2 pinning theorem with uniqueness (only twins pin at their own slot - kernel-checked, the first formal fact distinguishing twins from other gaps); the supply/census/bridge identities."
- b32. L399-402: the Lean ledger, "Polignac (28 theorems incl. the ZM-frame per-gap equivalences, the g=2 pinning, the SAME census)".
- b33. L409-411: "the load-1 pattern realised to length 13 at slots 2452-2464, recurring - six L=13 instances to member 7.2e10, first L=14 not yet located". Computation.
- b34. L489-493 (amendment): "With the sharp prime sum the tolerance is alpha*(y) ~ ln y (5.6 at y=101, 13.3 at 10^6) ... **incr <= 2.5q at every consecutive step beyond 47 implies twins infinite** (verified exactly to y = 10^6, worst ratio 0.656; Rosser-Schoenfeld beyond; observed maximum 2.432q at gear 37".
- b35. L494-498 (amendment): two missing lemmas "measured <= 1.24q and <= 1.62q at their separate maxima. The saturation regime (q > F(M)) is already a theorem with alpha = 1".
- b36. L434, L499-500: "F(2,53), in progress at >= 416"; "(running, >= 420) ... alpha=2.5 demands <= 486, alpha=3 demands <= 513."

## c. UNEXPLAINED REGULARITIES

- c1. L146-147: "first double at slot 2.4-3.7 mean (max 9, y-independent), margin never below -1, negative only at t <= 4 for y >= 1e4".
- c2. L106-110: tau max "declines with y (0.314 -> 0.222, y = 503 -> 50021)"; "the decline and the lnln^2 growth of slack are observations, not a wall".
- c3. L133-134: "The density crossover at member e^6 is the event - the same absolute constant that anchors the margin drift [M-3]."
- c4. L170-172, L180-183: thinnest bands "occur exactly when (y', y'') is itself a twin"; "a pinpointable structural fact of the machine that no one has interrogated as a mechanism rather than an obstacle".
- c5. L143: "310 of 442 real windows realise the forced alternation exactly".
- c6. L162: "the decay fit (sup-1) ~ y^-0.6 is an observation, not a wall."
- c7. L214: rho(t) "0.4687/0.4785/0.4828 ... drifting to 1/2".
- c8. L221-222: g=2 share "5-9% at every scale and depth".
- c9. L230-233: C_CS overshoot "1.26x -> 1.58x ... and growing" while "M_X/M_real = 1.22 -> 1.05".
- c10. L305-306: "excess E(y) (measured collapsing to a flat 3, carried by 3-5-slot clusters within ~700 of y)".
- c11. L384: "first double-composite slot k = 20 in all of N".
- c12. L409-411: load-1 pattern to length 13, "six L=13 instances to member 7.2e10, first L=14 not yet located".
- c13. L415-416: "record-run side words are NOT strictly alternating - RLLRRLLLLRLRL at the landmark".
- c14. L492-493: "worst ratio 0.656 ... observed maximum 2.432q at gear 37".
- c15. L496: missing-lemma quantities "measured <= 1.24q and <= 1.62q at their separate maxima".
- c16. L366-367: "hub-rate/ambient = 0.999-1.006".

## d. OWNER'S WORDS

- d1. L3-12: "reframed 2026-08-18 per the user's framing directive. The directive, which this document now follows and which future entries should follow: record every route as an ATTEMPT -> YIELD -> LIMITING EVENT. A limit is only final when it is a pinpointable event with an understood mechanism; a limit based on a trend to infinity is an OBSERVATION that locates missing structure, not a wall; a limit imported from the published literature (a best-known exponent, an unproven standard conjecture) is a fact about human methods, not about the integers, and is marked as a CANDIDATE REOPENING. Understanding a limiting event - why it occurs, what mechanism produces it - is itself a research avenue, and each entry keeps what the attempt yielded." Followed through in this document: every route is written (a)/(b)/(c); trend entries are tagged "observations, not a wall" (L109-110, L162); imported limits are tagged "imported corpus limit ... candidate reopening" (L122-123, L177-179); two "unexamined machine events" are flagged (L179-183, L463); the amendment calls event V "by the framing directive's own standard, the map's best specimen" (L508-510).
- d2. L284-288: "the twin mass is a REPORTING METRIC, not a mechanism (user direction, 2026-08-18) - it tells any proposed argument exactly what it must force and verifies models to fractions of a percent, but improving its measurement is not a path; the forcing must come from mechanism-level structure (placement, pins, alternation constraints)." Followed through: closing note L460-461 "The programme's live directions are, accordingly, not a better inequality but different information".

## e. CLOSINGS

- e1. L46-49 (section 0): the five equivalent forms - "These equivalences are the frame, not routes: each is lossless, which is precisely why none of them alone is progress". Class (iii).
- e2. I.1, L65-67: "sum 2/q >= 1 from y = 13 on; by y = 47 the gears carry 132% surplus ... Works only for y <= 11, never again - the crossover at y = 13 is the event." Class (iv).
- e3. I.2, L73-76: "the optimum is always z = 3, where the condition needs sum 1/q < 1/6 against an actual 0.51 at y = 13; shortfall 3-5x". Class (iv).
- e4. I.3, L83-88: "an exact empty intersection - s(z) < 1 requires active gears <= 137 ... a band that short admits up to 12/ln(6L) >= 1.22 primes per slot (Brun-Titchmarsh) ... Non-vacuous coincidence bound and prime-thin band never coexist". Class (iv), with an outside name.
- e5. I.4, L94-99: "over full periods sharing changes nothing (prod(q-2) conservation - the mechanism is positional, never cardinal) ... Zero new open slots ... The conservation law is the event: sharing is positional by theorem." Class (ii).
- e6. I.5, L106-110: "none exists in any window computed ... slack 3.2-4.5x ... the per-window absence of a binding range is exact at 4.17e8 slots". Class (iv), repo computation.
- e7. II.1, L130-134: "holds only while prime density among +-1 mod 6 members exceeds 1/2, i.e. y below ~e^6 = 403 (... passes with +46 slack at y = 47)". Class (iv) with the passing instance quoted.
- e8. II.2, L140-146: first half "superdense-class (imported corpus limit)" - class (iii); second half "it is FALSE as a universal statement, because 310 of 442 real windows realise the forced alternation exactly (twin-free onset prefix) ... an exact counterexample census, the strongest kind of closure" - class (i).
- e9. II.3, L156-163: "needs P(t) > t - S1^2/M2 ... superdense class (imported corpus limit)" - class (iii); "the zone empties generically - empty at the computed windows y = 5,000,011 and 10,000,019" - class (i).
- e10. II.4, L172-179: the tower - "T1 - a PRIME in every band - is OPEN (Legendre class ...); T2 ... published localisation stops at exponent 0.525 (Alweiss-Luo 2018 ...); T3 - gap exactly 2 - the parity step (246 -> 2), no partial result in the literature ... The route stops at T1 before its twin content engages." Class (iii); document marks T1 and T2 "candidate reopenings".
- e11. Event III head, L193-200: "the classical parity barrier ... As a literature boundary this is an imported corpus limit" - class (iii); machine-side "the entire reality-to-X distance lives in the ZEROTH moment ... which no power moment sees, at any order (0^j = 0 is the mechanism, stated in one line)" - class (ii).
- e12. III.1, L208-218: "degrees of freedom are ZERO on both sides ... the y^2/6 equations collapse to n0(t) = 0 with no residual structure ... Any theorem separating P(t) from its floor at one t IS a twin-existence theorem." Class (ii) for the collapse, (iii) for the remainder ("The parity factor 2, photographed live"; "Motohashi's Siegel-zero linkage").
- e13. III.2, L228-238: moment ceilings - "the union bound gives a floor, never a ceiling; Bonferroni-2 is vacuous at every scale tested ...; ... overshoots the need by 1.26x -> 1.58x ...; Third moment: exactly zero conservatively ... Against a 48% chasm at window scale." Class (iv)/(i) (measured prices).
- e14. III.3, L245-252: "they bound n0 from ABOVE ..., and X asserts n0 = 0 - no upper bound contradicts zero; the direction mismatch is the event ... this is the dimension-2 sieving exponent". Class (ii) for the direction mismatch, (iii) for the vocabulary.
- e15. III.4, L259-270: hazard program - "OVERSUFFICIENT ... in direct tension with the corpus's own quadratic growth reading - at most one is true"; "a regime gap no fixed-order correlation expansion crosses - the regime gap is the event"; "The per-step gear recursion cannot be summed in the elementary form (gear-37 increment 2.432q > 1.8q [corpus 5.4] - since corrected: see the round-8 amendment)"; "chain length k is not boundable from gap structure alone (compatible for every k once F >= q-1 ...)". Class (i) for the gear-37 instance; the closure is reopened at L487-493.
- e16. III.5, L277-288: "the entire distance is P0 ... invisible to every power moment (0^j = 0)"; "improving its measurement is not a path". Class (ii), plus the owner's direction (d2).
- e17. IV.1, L302-304: CUM "exactly equivalent to Reduction A ... There is no ingredient weaker than the conclusion." Class (iii).
- e18. IV.2, L311-313: "at length 1 it IS X; the family adds measurability, not strength". Class (iii).
- e19. IV.3, L317-323: "'the zone revives infinitely often' is equivalent to the twin prime conjecture. The zone is a bottom-twin DETECTOR, never a generator". Class (iii).
- e20. IV.4, L327-331: "the separation equals n0(t) identically - any such theorem is a twin-existence theorem by definition." Class (iii).
- e21. IV.5, L334-336: "the bands tile the window, so one-band = twin-in-window = Reduction A". Class (iii).
- e22. Lever, mirror at moment level, L348-351: "every mirror-augmented moment doubles and every ratio in the programme is invariant. Settled at any moment order." Class (ii).
- e23. Lever, depth, L352-355: "no band structure; the global 0.77-vs-baseline is pure density falloff. Depth alone carries no signal beyond density". Class (i) (measured to 0.3%).
- e24. Lever, phase extremality, L356-359: "merely high on waste metrics (rank 1716/11550 ...), never extremal. No variational handle". Class (i).
- e25. Lever, layer bands through the census, L363-365: "the margin M(t) is GEAR-BLIND - slope across every band boundary p^2 equals matched controls." Class (i).
- e26. Lever, hub enrichment, L366-367: "hub-rate/ambient = 0.999-1.006 ... near-binding regions are not hub-enriched." Class (i).
- e27. Lever, chain/fuel at the binding scale, L368-372: "Chain analysis does not see the binding region L ~ 14-32". Class (i), no instance quoted.
- e28. L417-419: "Priced caveat, flagged: saturated-run persistence at all depths is itself HL-constellation-class". Class (iii).
- e29. L429-431: the zone's finite domain - "Not a route to the conjecture; a genuinely new certificate FORMAT". Class (v) (no reason restated here; the reason is IV.3).
- e30. L487-493 (amendment, a closing reopened): "Corrected closure. Corpus 6a ('per-step increment bounds cannot deliver the constant') holds only for the odd-sum elementary chain and its 1.8 threshold."
- e31. L481-483 (event V defined by exclusion): "No fixed-order moment expansion reaches it ...; no capacity count touches it ...; no prime input appears in it".

## f. LOOSE ENDS

- f1. L179-183, L437-439: "UNEXAMINED MACHINE EVENT ... the thinnest bands sitting exactly at twin endpoints is a pinpointable structural fact of the machine that no one has interrogated as a mechanism rather than an obstacle"; open avenue 6 "uninterrogated as a mechanism".
- f2. L409-413: "first L=14 not yet located; the constellation model expects it within members ~1e11-1e12, and either its address or a quantified model deficit is an event worth having".
- f3. L414-416: "Open: the alternation-word structure of record runs vs the machine's laws".
- f4. L420-423, L494-496: the multiplicative tail route - "an explicit sufficient constant (2.5q) verified to 10^6 and two named missing lemmas": "top-gap anti-clustering (F2 - F = O(q)) and fuel-merge control (excess = O(q))".
- f5. L424-428: the Lean supply program - "remaining formal gaps are PAIRSPLIT's closed-form representative (the m0/b0/i law), the signed multi-gear CORR terms, and U-membership/B-side".
- f6. L429-433: zone certificates - "a genuinely new certificate FORMAT ..., publishable alongside the Polignac frame."
- f7. L434-436, L499-500: "F(2,53), in progress at >= 416, decides the growth-law question (quadratic vs geometric) ...; F(2,59) would confirm"; "(running, >= 420)".
- f8. L440-443, L350-351: "anything that uses positional information jointly with signs at full level (beyond moments, short of tautology - the strip identified in [C-5 sec 16] and narrowed but not emptied by [C-6])".
- f9. L122-125, L177-179: the candidate reopenings - the 0.525 exponent; T1 and T2.
- f10. L260-261: hazard form "in direct tension with the corpus's own quadratic growth reading - at most one is true".
- f11. L200-203: "what the machine has that sieve axioms do not model: freedom-free placement, mirror structure, and all-order exactness [C-5 sec 16] - the parity boundary is a fact about moment-shaped arguments, not about every argument."
- f12. L287-288: "the forcing must come from mechanism-level structure (placement, pins, alternation constraints)."
- f13. L371-372: "binding-region work needs its own instruments (the saturated-run census, M-7/8)."
- f14. L496-498: "The saturation regime (q > F(M)) is already a theorem with alpha = 1, but the consecutive chain never enters it."
- f15. L109-110, L162: trend entries held as "observations, not a wall" (tau decline, lnln^2 slack growth, the y^-0.6 decay fit).

## g. CONSTRUCTION ARGUMENTS

- g1. I.1, L64-67: "A run of L slots receives at most ~2L/q positions from gear q; if sum 2/q < 1 a run cannot be fully covered." Stop: "sum 2/q >= 1 from y = 13 on".
- g2. I.2, L72-76: small gears cover a full period F(z), large gears counted by capacity. Stop: "the optimum is always z = 3 ... needs sum 1/q < 1/6 against an actual 0.51 at y = 13".
- g3. I.3, L81-88: "Under X the doubles demand n2 = N - P must be met by cross-member coincidences of distinct gear pairs (slot-cap lemma)". Stop: "Non-vacuous coincidence bound and prime-thin band never coexist".
- g4. I.4, L93-99: twin-pair gears share tooth structure. Stop: "prod(q-2) conservation - the mechanism is positional, never cardinal ... both guaranteed wasted kills land on already-decided slots (self-block slot, product slot - composite by construction). Zero new open slots."
- g5. II.2, L138-146: "No double can exist before the first double slot (onset lag L0(y)); under X the onset prefix is perfectly fragile - exactly one prime per slot." Stop: "it is FALSE as a universal statement, because 310 of 442 real windows realise the forced alternation exactly"; "the local weapon's reach ends by slot ~4."
- g6. II.3, L154-163: "Where R(t) ... > 1, second-moment arithmetic alone forces n0 >= 1". Stop: "the zone empties generically ... with the mechanism identified (the twin-surplus boost 1 + n0/(t-P) collapsing ~1/ln^2 y, not M2's dispersion)".
- g7. II.4, L169-179: "X at y makes every layer band (y'^2, y''^2) above y twin-free; the induction closes if every band above some point contains a twin." Stop: "The route stops at T1 before its twin content engages."
- g8. III.1, L206-212: demand pinned with zero slack, supply freedom-free floor arithmetic; "hope the system is overdetermined". Stop: "degrees of freedom are ZERO on both sides - the census theorem (horizon) makes the demand side ITSELF gear arithmetic, so the y^2/6 equations collapse to n0(t) = 0 with no residual structure."
- g9. III.5 / event III head, L198-200, L278-281: the X-gap is the both-unmarked mass; "invisible to every power moment (0^j = 0)".
- g10. III.3, L246-248: Selberg and the large sieve "bound n0 from ABOVE ..., and X asserts n0 = 0 - no upper bound contradicts zero".
- g11. III.4, L258-270: "hazard h(L) >= d for all L would give N(L) <= P(1-d)^L and refute X geometrically." Stop: "a regime gap no fixed-order correlation expansion crosses"; "chain length k is not boundable from gap structure alone (compatible for every k once F >= q-1".
- g12. IV.3, L318-320: "every twin (p, p+2) sits in the first slots of the window of any prime just below p, and a revival's fuel IS a bottom twin". Stop: "a bottom-twin DETECTOR, never a generator".
- g13. IV.5, L335-336: "the bands tile the window, so one-band = twin-in-window = Reduction A; only the every-band form buys a height-uniform theorem, and that form is II.4."
- g14. Mirror lever, L348-351: "k -> -k swaps omega_L/omega_R and fixes m_k; every mirror-augmented moment doubles and every ratio in the programme is invariant." Stop: "any mirror edge must use positions jointly with signs - the surviving strip."
- g15. Section 0, L46-49: "each is lossless ... A contradiction must at some point replace an exact quantity with a BOUND, and every bound tried so far has met one of the limit events below."
- g16. Amendment, L487-498: "With the sharp prime sum the tolerance is alpha*(y) ~ ln y ..., so ANY fixed per-step constant delivers: incr <= 2.5q at every consecutive step beyond 47 implies twins infinite". Stop: "The two missing lemmas, both gap-word extreme-value statements: top-gap anti-clustering (F2 - F = O(q)) and fuel-merge control (excess = O(q))"; and "the consecutive chain never enters" the saturation regime.
- g17. L391-392, L220-222: "only twins pin at their own slot"; "the g=2 pins from twins below y as the unique unconditionally guaranteed line item of X's doubles budget (5-9% ...; the other 91-95% alignment-conditional and ample)."

---

# Document 4: docs/review-2026-08-17.md (lines 1-217, whole file)

Title (L1): "Independent review: verification, two corrections, three small theorems, and a
revised target". L3-6: "an independent pass over the handover (`docs/handover.md`) by a fresh
reader ... Everything below was computed from scratch (new code, not the repository's), and the
two corrections concern inferences, not measurements - the handover's measurements all
reproduced exactly."

## a. OBJECTS

- a1. `F_k(y)` and the frame convention (L19-25): "the distance between consecutive uncovered positions equals `3 F_k(y)` exactly; the handover's '`F(2,y) = 1 + max gap`' is the same statement with 'gap' meaning the maximal *blocked run*."
- a2. k-frame and adjacent frame (L22, L28-29): "the adjacent-frame `q | delta^2 - 1` law scaled by 3 (`9 delta_k^2 - 1 = delta_adj^2 - 1`)".
- a3. kappa / the hazard `h(L)` (L22, L43, L55): "For small `L` the hazard has an exact closed form."
- a4. The psi product formula's blocked residues (L26-28): "Blocked residues for the pair `(0, delta)` are `{+-u, +-u - delta}`; collisions give `r_q = 2` iff `q | delta`, `r_q = 3` iff `q | 9 delta^2 - 1`, else 4."
- a5. The deficit `D(L)` and constant `C` (L32-33): "`D(L) = L - sum_{delta<=L} psi_k(delta)`, with `C = 0.396880` recomputed from primes to `10^7`."
- a6. `A`, `B_delta`, `N(L)` (L43-45): "`A = prod (q-2)`, `B_delta = #` of pairs at distance `delta` both exposed (a product over gears), inclusion-exclusion gives `N(2) = P - 2A + B_1`, `N(3) = P - 3A + 2 B_1 + B_2`".
- a7. `m(L)` (L51): "`m(L) = L - sum_{delta<=L} psi_k(delta)`".
- a8. `C_y`, `E_y` (L58): "`C_y = P B_1 / A^2 = prod_{5<=q<=y} (1 - 4/(q-2)^2)` and `E_y = B_1 / A = prod (q-4)/(q-2)`."
- a9. `T_1` (L73): "`T_1 = X({0,1,3})` (three-point correlation, also an explicit product)".
- a10. Form (b) (L86): "`h(L) >= d` for every `L` (form (b), pathway 7.2's target)".
- a11. The geometric bound (L89): "`F_k(y) <= 2 + log P_k / (-log(1-d))`".
- a12. The quadratic law (L91-92): "pathway 7.3's empirical law `F ~ 0.68 y^2 / log y` (k-frame `~ 0.21 y^2 / log y`)".
- a13. The Cramér-model diagnostic (L108): "`F_k * d / log(P_k d)`".
- a14. The regime gap (L132-136): "an expansion in `d` at fixed `L`: it controls `L << 1/d`. The maximal gaps live at `L * d ≈ 8-18` and growing".
- a15. The paired Jacobsthal function (L144-146): "The adjacent-frame pattern `{n : n, n+1 coprime to P(y)}` is the **paired Jacobsthal function** setting of Ziller-Morack".
- a16. Condition X in covering form (L162-163): "every large `c` has a prime `q <= sqrt(c+1)` dividing `c^2 - 1`".
- a17. The weaker needed statement (L175-176): "`N(L) = 0` at `L = (y^2-y)/6`, i.e. a tail bound `N(L) <= P e^{-c L / y}` for any fixed `c > 6`".
- a18. The multiplicative aggregate (L180-181): "the quantity `F(M+q)/F(M)` rather than `F(M+q) - F(M)`".
- a19. Artefacts (L206-210): research/kappa_exact.py, research/kappa_profile.py, research/deficit_scan.py.

## b. EXACT LAWS

- b1. L10-15: Lean - "`lake build` from `proofs/` completes: 966 jobs ... the seven load-bearing theorems depend only on `propext`, `Classical.choice`, `Quot.sound`. Zero occurrences of `sorry`, `native_decide`, `axiom`, `@[implemented_by]` in `BlockedSlots.lean` ... The reduction is sound and machine-checked, both directions."
- b2. L19-21: "`F_k(y)` for `y = 7..23` - all six values match"; "`F_k(29) = 43`, `F_k(31) = 58` by segmented sieve over the full periods (`1.08e9` and `3.34e10` positions) - match."
- b3. L22: "k-frame `min kappa` at `y = 7..23` - all six values match to the printed digits; argmin is `L = 2` throughout."
- b4. L23-25: item 17 (CRT collapse) "confirmed at `y = 13, 17`".
- b5. L26-31: the psi product formula - "Checked against direct pattern counts for 150 deltas at `y = 19`: exact agreement."
- b6. L32-36: deficit - "Global minimum `D = 0.5448` at `L = 2` over `L <= 10^6`, never lower"; `D(L)` = 2.27, 4.72, 8.04, 10.87 at `L` = 100, 10^3, 10^5, 10^6.
- b7. L47-51: exact kappa(2) table (0.6805 at y = 23 down to 0.5661 at 10007); "The limit is `kappa(2) -> 2 - psi_k(1) - psi_k(2) = 2 - (11/3) C = 0.54477`"; "Every small-`L` kappa converges to `m(L)` ... from above." Exact evaluation (Python rationals).
- b8. L61-62: theorem L = 1 - "`h(1) >= d` is `A^2 >= P B_1`, i.e. `C_y <= 1`. True term by term." Proved.
- b9. L64-70: theorem L = 2 - "`B_2 = (8/3) B_1` exactly"; "(11/3) C_y + E_y <= 2 ... equals `86/45 = 1.9111` at `y = 7`. Hence `h(2) > d` for **all** `y >= 7`." Proved.
- b10. L72-75: theorem L = 3 - sufficient condition "`(17/3) C_y + (14/3) E_y <= 3`, which is decreasing and holds from `y = 17` (value `2.9023`); the cases `y = 7, 11, 13` were checked exactly in integers. Hence `h(3) > d` for all `y >= 7`." Proved.
- b11. L77-78: "The same scheme mechanises for any fixed `L`: the limit condition is exactly `m(L) > 0` ..., the finite-`y` corrections are monotone products, and each fixed `L` becomes a finite verification." Stated, not carried out beyond 3.
- b12. L86-89: "If `h(L) >= d` for every `L` ... then `N(L) <= P (1-d)^L` ... giving `F_k(y) <= 2 + log P_k / (-log(1-d))`." Derived.
- b13. L92-97: "the quadratic law crosses the geometric bound at `y ≈ 400`" (table: 5569 against 5300 at y = 401). Exact evaluation.
- b14. L104-108: fit table - `F/(y^2/lny)` 0.167 .. 0.206 "(rising)"; `F/(theta/d)` 0.383 .. 0.461 "(flat, 37 an outlier)". Measured.
- b15. L113-114: "at `y = 29` and `y = 31` the tail hazard rate is `2.2-3.7 times d`". Measured.
- b16. L133-134: "`F_k * d = 8.6` at `y = 29`, `10.8` at 31, `~18` at 47". Measured.
- b17. L147-151: "**Reduction A is the difference-2 case of Ziller-Morack Conjecture 6.**"; "The Lean formalisation here is sharper in one respect: it proves the twin case is an *equivalence*, not merely sufficiency."
- b18. L196-200: "**`F(2,53) >= 416`**"; "the geometric-law ratio `F*d/theta` is `0.454`"; "the quadratic coefficient `F_k/(y^2/ln y)` falls to `0.196`". Computation in progress.

## c. UNEXPLAINED REGULARITIES

- c1. L22: "argmin is `L = 2` throughout."
- c2. L34-36: deficit minimum "`D = 0.5448` at `L = 2` over `L <= 10^6`, never lower"; `D(L)` "roughly `0.7-0.8 * log L` and still rising".
- c3. L106-108: `F/(theta/d)` "sits flat near `0.44-0.46`" ("37 an outlier").
- c4. L113-114: tail hazard "`2.2-3.7 times d` ... with only a slow compression from 29 to 31 (deep-tail dips `3.38 -> 2.15/1.80`)".
- c5. L133-134: `L * d` at the maximal gaps "`≈ 8-18` and growing".
- c6. L198-200: at the F(2,53) lower bound the ratio "is `0.454`, continuing the flat `0.44-0.46` band".

## d. OWNER'S WORDS

none. (The document is an independent reviewer's pass; the only instruction it cites is the handover's "own instruction to re-derive rather than inherit", L3-4, and "the handover predicted it", L141-142.)

## e. CLOSINGS

- e1. L38-41, L47-53: the handover's "settling near `0.68`" - "They are not settling; they are drifting down, and the limit is computable exactly"; exact table 0.6805 (y = 23) .. 0.5661 (y = 10007), limit 0.5448; "the margin should be quoted as `0.545`." Class (i) (exact evaluation in the repo).
- e2. L84-100: holding pathways 7.2 and 7.3 together - "**at most one of the two is true**: either `kappa(L) >= 0` fails somewhere beyond `y ~ 400`, or the quadratic growth law is wrong. The handover holds both without noticing the conflict." Basis: the inequality L86-89 and the crossover table L95-97 (5569 against 5300 at y = 401). Class (ii).
- e3. L102-117: the quadratic growth law - "The data favours the geometric side"; fit table L104-106; "The single-residue analogue supports this too ... (Maier-Pomerance shape)". Class (i) data, stated as not decisive ("On the range `y <= 47` the two laws differ by less than the scatter", L110), plus an outside name.
- e4. L121-123, L171-174: form (b) as the vehicle - "**drastically oversufficient** for the conjecture"; "**Form (b) pointwise ... should not be the vehicle.** It is oversufficient ..., its truth at large `y` is genuinely uncertain (section 4), and its provable region ... is separated from the needed region (`L ~ F`) by the regime gap." No refuting instance; reasons stated (oversufficiency, regime gap).
- e5. L132-137: fixed-order correlation expansions at the maximal gaps - "No correlation expansion of fixed order says anything there ... The large-`L` half is an extreme-value/large-deviation statement about the sieved pattern". Class (iii)/(v): stated as a limit of the method with the measured `L * d` values.
- e6. L152-161: the needed bound in dimension 2 - "For two residues (dimension 2) no such bound is known ... `beta = beta_2 ≈ 4.3-4.9`, against the needed `y^2` ... The gap between `beta_2` and 2 is the parity/dimension barrier ... first-order (capacity) arguments die at `sum 2/q > 1`, and second-order control at the needed scale is exactly what sieve theory below the parity barrier cannot deliver." Class (iii).
- e7. L147-149: "**Reduction A is the difference-2 case of Ziller-Morack Conjecture 6.** The bound is conjectured there, not proved". Class (iii).
- e8. L162-164: `covering_of_not_infinite` - "a covering-system statement whose refutation is again the sieving-exponent question." Class (iii).
- e9. L187-192: "the statement is exactly as hard as the twin prime conjecture (the Lean iff), it sits one log-power and a constant beyond a hypothetical dimension-2 Iwaniec theorem that does not exist, and no elementary route in this corpus - or found in this review - crosses the parity barrier." Class (iii).
- e10. L81-82: the handover's adjacent-frame `h(1)` - "is the grid artefact (item 17a)". Cited, no instance here.

## f. LOOSE ENDS

- f1. L125-128, L183-186, L194-202: "One more exact value, `F(2,53)` (and ideally 59, 61), would separate the fits ... is the next data point this programme should buy"; in progress at "`F(2,53) >= 416`"; "termination of the search decides."
- f2. L177-182: "The right question is whether any lossy, pattern-specific argument can certify an exponential tail at this drastically sub-optimal rate. That is where I would look next: the merge transform/chain condition (2.14) gives per-gear control of run growth, and what is missing is an aggregated version whose loss per gear is bounded by a constant factor rather than additive in `q` ... Multiplicative accounting has not been tried in this corpus (5.4 and 7.1 are both additive)."
- f3. L136-137: "Any serious attack on form (b)/(c) must say what it does about `L ~ 1/d` and beyond; nothing in the current corpus does."
- f4. L77-78: fixed-`L` scheme "mechanises for any fixed `L`" - carried out for L = 1, 2, 3 only.
- f5. L99-100: "either `kappa(L) >= 0` fails somewhere beyond `y ~ 400`, or the quadratic growth law is wrong" - undecided in the document.
- f6. L190-192: "a pattern-specific improvement of the dimension-2 sieving exponent" named as one of two possible next programmes.
- f7. L148-150: "no `h_2` values are computed there (so this repository's `F(2,y)` table to `y = 47` appears to be genuinely new data for the difference-2 slice)".

## g. CONSTRUCTION ARGUMENTS

- g1. L26-31: "Blocked residues for the pair `(0, delta)` are `{+-u, +-u - delta}`; collisions give `r_q = 2` iff `q | delta`, `r_q = 3` iff `q | 9 delta^2 - 1`, else 4 ... the gear-3 mechanism drops out of the collision arithmetic as claimed." No stop stated.
- g2. L43-52: small-`L` hazard by inclusion-exclusion over products; "Every small-`L` kappa converges to `m(L)` ... from above." Stop (L79): "What it does **not** give is uniformity in `L`".
- g3. L57-75: the three theorems: `C_y`, `E_y` "strictly decreasing in `y` (every new factor is `< 1`)"; "`B_2 = (8/3) B_1` exactly (collision factors at `q = 5, 7`)". Stop (L174): "they are the easy sliver."
- g4. L86-89: "If `h(L) >= d` for every `L` ... then `N(L) <= P (1-d)^L`, so the maximal blocked run `R` satisfies `1 <= N(R) <= P (1-d)^R`". Stop (L99-100): "at most one of the two is true".
- g5. L132-137: "The kappa expansion ... is an expansion in `d` at fixed `L`: it controls `L << 1/d`." Stop: "The maximal gaps live at `L * d ≈ 8-18` and growing ... nothing in the current corpus does."
- g6. L175-182: what is needed is "a decay rate `~ 6/y`, a factor `~ y / (3 log^2 y)` *below* the true rate"; the merge transform / chain condition "gives per-gear control of run growth". Stop: "what is missing is an aggregated version whose loss per gear is bounded by a constant factor rather than additive in `q`".

---

# Document 5: docs/synthesis-2026-08-18.md (lines 1-54, whole file)

Title (L1-3): "The folded machine: synthesis of the 2026-08-17/18 session. One connected account
of everything built and verified in this session's bottom-up programme."

## a. OBJECTS

- a1. One gear (L8-10): "Per six rotations: one left-kill and one right-kill bracketing a shield, three misses. Slot space: teeth at +-u summing to q (mirror), u = round(q/6) = the gear's own pair (self-blocking), shield at 0 centred in the short umbrella, umbrellas 1/3 + 2/3 and growing, kill density 2/q -> 0."
- a2. Composite gear (L15-16): "Any subset is a composite gear: +-1 walk, family by sign product, self-blocks its product's pair, teeth summing to its modulus".
- a3. The crossed cloud (L16-17): "2^n - 2 mixed lifts, mirror-paired with complementary signatures, placed by slip."
- a4. Root territory (L21): "Each gear's root territory opens at its own square (shadowed below; square, then coprimes)."
- a5. Crossed double-kills (L23): "Overlaps = crossed double-kills."
- a6. Deciding acts / pseudo-twins / fragile slots (L23-24): "Deciding acts = pseudo-twins (kills beside a prime, fragile slots)".
- a7. Semiprime re-entry (L24-25): "direct semiprime re-entry of the machine's own output".
- a8. The square gate and permanent floors (L29-30): "square gate: q^2 - 2 primality sets permanent floors at 5, 7, 13, 19, 29, 37, 43, 47..."
- a9. Downward exclusion (L31-32): "nested horizons + partner luck, bottoming at the first pseudo-twin owner."
- a10. A layer of the advancing tower (L32-33): "the retiring square plus one to three y*c semiprimes."
- a11. The tree of classes (L36-37): "Classes branch q-2 per gear (turn law), never extinct, prune provably sound - the constructor tree-shaped".
- a12. The diagonal and the all-umbrella set (L37-38): "Twins are where the diagonal (all remainders in lockstep) hits the all-umbrella set."
- a13. The sideways step / stride of the state walk (L41-42): "The sideways step when a branch dies = the stride of the state walk (single-point-failure chains anchored on coincidence hubs)".
- a14. Fuel words (L42-43).
- a15. Reduction A (L45-47): "whether the all-umbrella slot always recurs inside the window".

## b. EXACT LAWS

- b1. L10-12: "One symmetry (the pair structure mirrored at the shield) yields the teeth sum, centred shield, symmetric pattern, and half-period axis." (L50: "the walk laws" listed as kernel-proven.)
- b2. L15-16: composition preserves the laws - "(verified through triples)".
- b3. L22-23: "Territories collapse upward (9, 6, 2, 0 in the 13-window); the top gear's is beyond the horizon (proved; verified y = 13..79)."
- b4. L24-26: "the low gears are near-100% deciding. Half of all blocking is direct semiprime re-entry of the machine's own output; at the twin-deciding margin, exclusively so." Measured (census).
- b5. L29-30: the square gate - "q^2 - 2 primality sets permanent floors at 5, 7, 13, 19, 29, 37, 43, 47..."
- b6. L30-31: "Finding the first twin needs only sqrt-depth (6 of 75 gears at y = 389)."
- b7. L32-33: one layer "adds an explicit short list: the retiring square plus one to three y*c semiprimes" (L51: "the layer law" session-proven).
- b8. L36-37: "Classes branch q-2 per gear (turn law), never extinct, prune provably sound ... generating every twin in-window at every scale run."
- b9. L42-45: "exact chain arithmetic; fuel words rare or absent; k = 4 first sighted at y = 29"; "the kappa margin (limit 0.5448 at L = 2; proven positive for L <= 3 at every y)"; "F(2,53) >= 420 standing; diagnostics lean geometric".
- b10. L46-47: "Reduction A, machine-checked equivalent to the twin prime conjecture."
- b11. L50: "Kernel-proven: the reduction (iff), window self-sufficiency, the walk laws."
- b12. L50-52: "Session-proven: the horizon theorem, the layer law, h(1..3) >= d at every y, k-frame deletion spacing (q +- 1)/3, the span law, the root ordering."
- b13. L52-53: "Measured at scale: the censuses (band attribution, chain fuel, coprime territories, minimal subsets)."

## c. UNEXPLAINED REGULARITIES

- c1. L24: "the low gears are near-100% deciding."
- c2. L24-26: "Half of all blocking is direct semiprime re-entry of the machine's own output; at the twin-deciding margin, exclusively so."
- c3. L30-31: "Finding the first twin needs only sqrt-depth (6 of 75 gears at y = 389)."
- c4. L22: "Territories collapse upward (9, 6, 2, 0 in the 13-window)".
- c5. L42-44: "fuel words rare or absent; k = 4 first sighted at y = 29; fuel abundance plausibly explains the gear-37 anomaly".

## d. OWNER'S WORDS

none.

## e. CLOSINGS

- e1. L40-47, L53: "The one open quantity, in every costume ... All one number: whether the all-umbrella slot always recurs inside the window - Reduction A, machine-checked equivalent to the twin prime conjecture"; "Open: VI only." Five named quantities (sideways step, stride growth, kappa margin, growth law of F, recurrence of the all-umbrella slot) are identified with the conjecture. Class (iii).

## f. LOOSE ENDS

- f1. L53-54: "Open: VI only. Every tool of this session - sign law, slip paths, state walk, ledgers, censuses, territory maps - is machinery pointed at it."
- f2. L43-44: "fuel abundance plausibly explains the gear-37 anomaly" - stated as plausible, no test cited.
- f3. L45: "F(2,53) >= 420 standing; diagnostics lean geometric" - undecided.
- f4. L17-18: the crossed cloud is "placed by slip"; "what is not self-similar is exactly the cloud's placement." No law of the placement is given.
- f5. L31-32: downward exclusion rests on "partner luck".

## g. CONSTRUCTION ARGUMENTS

- g1. L8-12: one gear: "Per six rotations: one left-kill and one right-kill bracketing a shield, three misses ... One symmetry (the pair structure mirrored at the shield) yields the teeth sum, centred shield, symmetric pattern, and half-period axis." No stop stated.
- g2. L15-18: "Any subset is a composite gear ... The only new object is the crossed cloud ... The machine is self-similar at all 2^n scales; what is not self-similar is exactly the cloud's placement." Stop: the cloud's placement (L18).
- g3. L21-23: "Each gear's root territory opens at its own square (shadowed below ...) ... the top gear's is beyond the horizon (proved; verified y = 13..79)."
- g4. L29-31: "The whole window needs essentially every gear (square gate ...). Finding the first twin needs only sqrt-depth".
- g5. L31-33: "Downward exclusion = nested horizons + partner luck, bottoming at the first pseudo-twin owner. One layer of the advancing tower adds an explicit short list".
- g6. L36-47: "Classes branch q-2 per gear (turn law), never extinct ... Twins are where the diagonal (all remainders in lockstep) hits the all-umbrella set." Stop (L41, L46-47): "The sideways step when a branch dies" is "the one open quantity"; "whether the all-umbrella slot always recurs inside the window".

---

# Document 6: docs/status.md (lines 1-230, whole file)

Title (L1-4): "Where the programme stands. A single statement of what the twin conjecture reduces
to in this programme's terms, what is proved, what is not, and why each attempted route fails."

## a. OBJECTS

- a1. Twin pair and gear (L8-9): "A twin pair is `(6k-1, 6k+1)`. A prime `q >= 5` divides one member exactly when `k = +- 6^{-1} mod q`, so gear `q` blocks two residues mod `q`; gear 3 never acts".
- a2. Certified twin slot (L9-11): "Slot `k` is a genuine twin, certified by the gears up to `y`, exactly when it is exposed to all of them **and** `6k + 1 <= y^2`".
- a3. Slot 0 and the exposed pattern (L13-14): "Slot `k = 0` is exposed for every gear set ... the exposed pattern is periodic with period `P = prod q` and symmetric about 0."
- a4. `F_k(y)` (L14-15): "Gaps of the exposed pattern are at most `F_k(y)`".
- a5. The adjacent frame (L29-31): "every odd prime, gear 3 included, blocks the adjacent pair `{o, o+1} mod q`."
- a6. Hazard, `d`, kappa (L82-83): "the hazard condition `h(L) >= d` for every `L`, equivalently `kappa(L) >= 0` where `kappa(L) = (h(L)/d - 1)/d`."
- a7. Teeth (L43-44): "`6^{-1} = (q+1)/6` or `q - (q-1)/6`".
- a8. The +-1 walk (L45-46).
- a9. Self-blocking (L47-48): "the lower tooth of gear `q` is the index of the pair containing `q`; twin gears share their lower tooth".
- a10. Window identity (L49): "`survivors(y, K) = T(6K+1) - T(y)` for `6K+1 <= y^2`".
- a11. Tooth budget (L50): "per rotation, one shield, two killers, `q-3` misses".
- a12. Minimal size law (L51-53).
- a13. Minimal forbidden configuration (L54-55).
- a14. gcd form (L56): "`m` is a twin slot iff `gcd(36m^2 - 1, primorial(sqrt(6m+1))) = 1`".
- a15. Generating polynomial (L57-58): "`prod (q - 2 + 2x)`, whose coefficients count slots threatened by exactly `j` gears".
- a16. Factorised spectrum (L59): "`Ehat(k) = prod_q ehat_q(k t_q mod q)`".
- a17. The merge transform (L63-64): "adding gear `q` is `q` copies of the old pattern, each thinned at a different phase, laid end to end".
- a18. The chain condition (L66-68): "a chain of `k` deletions merges `k+1` gaps, and the partial sums of the interior gaps must stay in `{0,1}` or `{0,-1}` mod `q`."
- a19. Deletion-spacing lemma (L69-70); saturation theorem and `F2(M)` (L71).
- a20. Bite distance and `J(m0)` (L73-75): "`min((u_q - m) mod q, (-u_q - m) mod q)` per gear"; "`J(m0) = sum_J prod (1 - E(m0+i))`".
- a21. The constant `C` (L85): "`F(y) <= C sum_{3<=q<=y} q` for a constant `C <= 1.8`".
- a22. The offset vector as one translate (L95-105): "the offset vector `(o_q)` is exactly a single residue `c mod P`".
- a23. The clustering factor (L167-168): "its maximum gap against its mean gap, `F(z) * d_z`."
- a24. Pair weight psi (L217-218): "`psi(delta) = 3C prod_{q|delta} (q-2)/(q-4) prod_{q|delta^2-1} (q-3)/(q-4)`".

## b. EXACT LAWS

- b1. L18: "**The twin prime conjecture follows from `F_k(y) <= (y^2 - y)/6` for all large `y`.**" Derived L13-16.
- b2. L20-25: "Measured, this holds with a factor of about 2.5 and the ratio is flat" - table y = 7..43, `F_k` = 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103; ratio 0.714 .. 0.342.
- b3. L31-33: "Verified as `F_adjacent = 3 F_k` and `F2_adjacent = 3 F2_k` for seven and six gear sets respectively."
- b4. L35-37: adjacent-frame `h(1) = d/(1-d)` "is an artefact of the finer grid. In `k`-space the minimum of `h/d` sits at `L = 2`".
- b5. L43-44: teeth - listed under "What is proved".
- b6. L45-46: the +-1 walk - proved ("since every prime gear is `1` or `5 mod 6` and the units mod 6 are closed under multiplication").
- b7. L47-48: self-blocking - proved.
- b8. L49: window identity - "exact".
- b9. L50: tooth budget - "universal".
- b10. L51-53: minimal size law - "that bound is attained ... **any `(q-1)/2` positions are simultaneously exposable to gear `q`**".
- b11. L54-55: "**large gears force nothing new**: within a box of length 16, gears 29 to 47 add no minimal forbidden configuration beyond gears to 23". Computation at stated range.
- b12. L56: gcd form - proved.
- b13. L57-58: generating polynomial - proved.
- b14. L59: factorised spectrum - "agreeing with FFT to `1.1e-16`".
- b15. L63-65: merge transform - "every exposed point is deleted in exactly 2 of the `q` laps. Verified against direct construction on full gap histograms".
- b16. L66-68: chain condition - "Verified exact in 15 cases".
- b17. L69-70: deletion-spacing lemma - "consecutive deletions are at least `q-1` apart ... Tight".
- b18. L71: saturation theorem - "if `q - 1 > F(M)` then `F(M+q) = F2(M)` exactly. Checked over 48 pairs."
- b19. L73-75: bite distance "verified to `k = 10^16`".
- b20. L83-84: "Measured minimum `kappa` in `k`-space settles near `0.68`". Measured.
- b21. L85-86: `F(y) <= C sum q` with `C <= 1.8` "closes section 1 for `y >= 29`. Measured `C` peaks at `1.354`."
- b22. L88-89: "Proved special cases: `h(1), h(3), h(6), h(9)` in the adjacent frame, and `kappa(L) >= 1` verified over all 1.67 million block starts to `L = 5 * 10^6`."
- b23. L97-105: "**By CRT the offset vector `(o_q)` is exactly a single residue `c mod P`** ... The `P` offset vectors are precisely the `P` translations of one pattern, and nothing else." Proved.
- b24. L109-115: "**`F(2,y) = 1 + ` the maximum gap of `{ n : n, n+1 both coprime to P(y) }`**"; "attains `F(2,y)` exactly at `y = 7, 11, 13, 17, 19, 23, 29`, ratio `1.000` in all seven cases".
- b25. L133-143: the `sum 2/q` table (1.021 at y = 13, 1.657 at y = 47, overlap 132.3%); "Capacity arguments therefore work only up to `y = 11`".
- b26. L156-163: two-scale table - "best z" = 3 at every y = 13..47, product 3.064 .. 4.970.
- b27. L170-176: clustering table - `F(z) d_z` from 1.00 (z = 3) to 18.06 (z = 47).
- b28. L217-219: "`kappa(L) = L - sum_{delta<=L} psi(delta)` to second order and `mean psi -> 3` exactly."

## c. UNEXPLAINED REGULARITIES

- c1. L20-25: the ratio `F_k / ((y^2 - y)/6)` "holds with a factor of about 2.5 and the ratio is flat".
- c2. L86: "Measured `C` peaks at `1.354`."
- c3. L88-89: "`kappa(L) >= 1` verified over all 1.67 million block starts to `L = 5 * 10^6`."
- c4. L37, L83-84: the minimum of `h/d` "sits at `L = 2`"; minimum kappa "settles near `0.68`".
- c5. L54-55: "gears 29 to 47 add no minimal forbidden configuration beyond gears to 23" (box of length 16).
- c6. L156-160: "The best threshold is always `z = 3`".
- c7. L170-176: the clustering factor "runs from equal to the mean gap at `z = 3` to 18 times it at `z = 47`, and keeps growing".
- c8. L197-198: per-gear conditional marginals "*rise* under conditioning, by up to 63%".
- c9. L200-201: "the offsets blocking `L` are jointly below average only when `L mod q >= q/4`".
- c10. L212-214: "the aggregate `C` is well behaved - the two pieces of each increment trade off against each other".

## d. OWNER'S WORDS

none.

## e. CLOSINGS

- e1. L130-143, L185: capacity / usefulness counting - "`sum 2/q > 1` from `y = 13`"; "**Capacity arguments therefore work only up to `y = 11`, and never again.**" Class (iv).
- e2. L147-163, L186-187: two-scale capacity counting - "short by a factor of 3 to 5, and the shortfall grows without bound since `sum 1/q` diverges". Class (iv).
- e3. L188: "monotonicity of the margin in the gear set - false, the ratios peak then fall". Class (i), no instance quoted on the line (the ratio row is L25).
- e4. L189: "the universal bound `h >= 1/(F_h - L)` - circular, presupposes `F_h`". Closed as circular; no instance.
- e5. L190: "log-concavity of `N` - false at `L = 3`". Class (i).
- e6. L191: "tail-fraction bounds - too crude from `L = 6`". Class (iv).
- e7. L192-193: "the per-`j` recipe - it does scale, 2548 contributing terms at `L = 39` rather than `5.5e11`, but it gives one condition per `L` and the tight `L` do not terminate". Reason stated; no refuting instance.
- e8. L194-196: "finite automaton over the gap word - the antidictionary is infinite, and the automaton's letter statistics count which words *can* occur, a quantity independent of `y`, while `n_j` counts how often they *do* and scales with `P`. Weighting it needs the `n_j` themselves". Class (iv)/(ii).
- e9. L197-198: "per-gear conditional marginals - they *rise* under conditioning, by up to 63%, so gear exhaustion is not a per-gear effect". Class (i).
- e10. L199: "weak negative association - fails narrowly at small `L`". Class (i), no instance quoted.
- e11. L200-201: "per-gear usefulness for the step form - the offsets blocking `L` are jointly below average only when `L mod q >= q/4`". Class (i).
- e12. L202-203: "bounding the chain length `k` from gap structure - `(k-1)(q-1) <= sum h_j <= (k-1) F(M)` is vacuous whenever `F(M) >= q-1`, which is the regime that matters". Class (ii).
- e13. L204-205: "per-step increment bounds - the gear-37 step reaches `2.432 q`, above the `1.8` needed, so summing per-step bounds cannot give `C`". Class (i). (Document 3, L487-493, records this closure as corrected in round 8.)
- e14. L91-126: covering-design freedom - "There is no covering-design freedom: every configuration is one translate"; "**the obstruction is not combinatorial fitting.**" Class (ii) (CRT).
- e15. L35-37: the adjacent-frame "free" case `h(1)` - "an artefact of the finer grid". Class (ii).
- e16. L123-124, L226-230: "bounding it is the Jacobsthal problem"; "That is the Jacobsthal problem for a pair, and the capacity barrier of section 5 is why it has resisted every elementary attempt here". Class (iii).
- e17. L221-224: "What section 5 rules out, in one line: **anything that bounds `F` by comparing how much the gears can cover against how much needs covering.**" Class (iv).
- e18. L176-180: "**That growing clustering factor is the entire difficulty.** ... Section 4a rules out the other reading - that the difficulty is a design question".

## f. LOOSE ENDS

- f1. L212-214: "a bound on the **average** increment `F(M+q) - F(M)` over gears up to `y`, since the per-step version is closed but the aggregate `C` is well behaved".
- f2. L215-216: "a lower bound on `kappa(L)` uniform in `L`, which needs no exact minimisation - in `k`-space the requirement is only `kappa >= 0` against a measured `0.68`".
- f3. L217-219: "control of the average of the pair weight `psi(delta)`".
- f4. L79-81: "Only the bound of section 1" is not proved.
- f5. L209: "Anything that sees the *clustering* rather than the average."
- f6. L73-75: "a closed-form method for the next twin prime, which did not exist before: the bite distance ... and the explicit `J(m0)` ... form" - stated, not used further in this document.
- f7. L54-55: "large gears force nothing new" is stated only "within a box of length 16, gears 29 to 47".

## g. CONSTRUCTION ARGUMENTS

- g1. L8-11: gear `q` blocks two residues; "gear 3 never acts, since `6k +- 1` is never divisible by 3"; a slot is certified when `6k + 1 <= y^2` "since a larger prime factor would have to exceed `y`."
- g2. L13-18: "Slot `k = 0` is exposed for every gear set - every gear divides 0, so every gear shields rather than threatens - and the exposed pattern is periodic ... and symmetric about 0. Gaps of the exposed pattern are at most `F_k(y)`, so an exposed slot exists in `(y/6, y/6 + F_k(y)]`." Stop (L79): "Only the bound of section 1" is unproved.
- g3. L29-37: "Gear 3 there confines the exposed set to one class mod 3, so every adjacent-frame gap is 3 times a `k`-space gap"; "the adjacent-frame `L = 1` has no `k`-space counterpart, so `h(1) = d/(1-d)` ... is an artefact of the finer grid."
- g4. L45-46: "every gear and every sub-machine steps the 6-cycle by exactly `+-1` per rotation, since every prime gear is `1` or `5 mod 6` and the units mod 6 are closed under multiplication".
- g5. L51-53: "gear `q` can be forced to block one of a set `S` only when `|S| >= (q+1)/2` ... **any `(q-1)/2` positions are simultaneously exposable to gear `q`**."
- g6. L63-65: "adding gear `q` is `q` copies of the old pattern, each thinned at a different phase, laid end to end; every exposed point is deleted in exactly 2 of the `q` laps."
- g7. L66-70: "`F(M+q)` is determined by the old gap word and `q` alone ... consecutive deletions are at least `q-1` apart, from `delta >= 3` and `delta = 0, +-1 mod q`." Stop (L202-203): the chain-length bound "is vacuous whenever `F(M) >= q-1`, which is the regime that matters".
- g8. L71: "if `q - 1 > F(M)` then `F(M+q) = F2(M)` exactly."
- g9. L95-105: "By CRT the offset vector `(o_q)` is exactly a single residue `c mod P` ... which is a **translate** of the single pattern". Stop (L123-124): "**the obstruction is not combinatorial fitting.** `F` is the maximum gap of one explicit pattern, and bounding it is the Jacobsthal problem."
- g10. L130-143: "Gear `q` covers about `2L/q` positions of a run of length `L`, so any argument that bounds `F` by comparing total capacity against `L` needs `sum 2/q < 1`. It is not". Stop: `y = 13` (1.021).
- g11. L147-163: "The gears `<= z` can cover a run of length `F(z) - 1` outright, so in a window of length `L` they leave at least `L/F(z) - 1` positions uncovered, and the gears in `(z, y]` must cover those at a cost of at most `2(L/q + 1)` positions each." Stop: "The best threshold is always `z = 3` ... that sum is already `0.51` at `y = 13`."
- g12. L194-196: "the automaton's letter statistics count which words *can* occur, a quantity independent of `y`, while `n_j` counts how often they *do* and scales with `P`."

---

# Totals

| document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1. research/proof/refiled_by_object.md | 76 | 122 | 44 | 8 | 38 | 18 | 45 |
| 2. research/proof/turn_ledger.md | 25 | 27 | 7 | 7 | 22 | 7 | 11 |
| 3. docs/proof-search/attempts-map.md | 32 | 36 | 16 | 2 | 31 | 15 | 17 |
| 4. docs/review-2026-08-17.md | 19 | 18 | 6 | 0 | 10 | 7 | 6 |
| 5. docs/synthesis-2026-08-18.md | 15 | 13 | 5 | 0 | 1 | 5 | 6 |
| 6. docs/status.md | 24 | 28 | 10 | 0 | 18 | 7 | 12 |
| total | 191 | 244 | 88 | 17 | 120 | 59 | 97 |

LANE 48 COMPLETE
