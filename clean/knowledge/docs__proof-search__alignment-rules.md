# docs/proof-search/alignment-rules.md

## Objects

1. Column (L17-18): "A **column** `k` is the pair `6k-1, 6k+1`. Gears 2 and 3 are built into the columns, so the machine starts at gear 5."
2. Gear, teeth, openings (L20-22): "Gear `q` **strikes** column `k` iff `k = +u_q` or `k = -u_q` (mod `q`), where `u_q = 6^{-1} mod q = round(q/6)` and `6 u_q = q -+ 1`. Those two residues are the gear's **teeth**. The other `q-2` residues are the gear's **openings**."
3. Machine (L24-25): "`M = {5..y}` has one gear per prime up to `y`. Its **openings** are the columns every gear leaves open: `prod (q-2)` of them per period `P = prod q`."
4. Window and kernel route (L27-29): "its certified range -- the columns whose numbers lie below the square of the next prime. The **kernel route** is that a machine opening lying in `(y, y^2]` IS a twin pair".
5. Section (L31): "the window's new part, `p^2 < 6k+1 < q'^2`, where `p` is the previous gear."
6. Stretch (L33): "a run of consecutive columns anywhere in the period."
7. Record `F(M)` and `F_j(M)` (L35-37): "the longest stretch with no opening, in the max-gap convention"; "`F_j(M)` is the largest sum of `j` consecutive gaps".
8. Alignment (L39-41): "the gears' openings coinciding at a column. The live question is where and when a new gear's openings line up with the openings of the machine below it, inside the window."
9. Budget inequality (L43-44): "`F(M + q') <= F(M) + q'`. It is the **target**."
10. Status tags `[kernel]`, `[exact: <scope>]`, `[measured: <scope>]`, `[open]` (L52-57): "A measurement never becomes a law here, however many machines it holds at."
11. J-run (L61-63): "a run of `J` consecutive gaps of `M` (equivalently a stretch spanning `J+1` consecutive openings) ... In this document that object is a **J-run**".
12. `F_2(M)` versus `F(2,y)` (L67-70): "`F_2(M)` is the depth-2 spectrum ... `F(2,y) = 3 F(y)` is the member-unit twin ladder in the adjacent (halved) frame."
13. Blocked-count convention (L74-75): "`F_bc = F - 1`".
14. Letters (L79-83): "`u' = round(q'/6)`, `c = 6^{-1} mod q'`, `d' = 2u' = 2c`, `a = d'`, `b = q' - a`"; "A gap value `v` is a **legal letter** iff `v mod q' in {0, +a, -a}`; `0 mod q'` is **padded**, `+-a` **literal**. `L(M)` is the length of the longest realised legal word".
15. Shield, short umbrella, long umbrella (L101-105): "`k = 0 mod q` is not a tooth"; "short umbrella (length `2u'-1` ...)"; "long umbrella has length `q - 2u' - 1`".
16. Twin-gear shared tooth and its four CRT classes (L134-137): "the four CRT classes `k = +u', -u', +u'(p+1), -u'(p+1) (mod p(p+2))`".
17. Antipodal columns and `W_1(g)` (L157-164): "The antipodal columns `(P +- 1)/2`"; "`W_1(g)` (the count of gaps of length `g` per period)".
18. Double-kill columns, product blocks, crossed kills, crossed cloud (L195-202): "exactly **4** double-kill columns: the CRT lifts of the four sign choices"; "a **crossed cloud** of `2^n - 2` mixed lifts".
19. Corridor `E_35` and carrier (L220-224): "`E_35 = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}`"; "base residues whose partial sums all stay in `E_35` (the **carrier**)".
20. Copies / laps and the phase bijection (L287-291): "period `P q'`, which is `q'` **copies** (laps) of the old pattern laid end to end"; "`j -> -u' - jP (mod q')` is a **bijection** of `Z_{q'}`".
21. Turn law daughter classes (L300-302): "an open class `k_0` ... spawns `q'` daughter classes `k_0 + tP`, of which exactly two are struck ... and `q'-2` survive, the shield-child among them."
22. Class tree and the sideways step (L306-318): "a node at level `i` is a residue class mod `P_i`"; "**the sideways step**: following open branches controls OPENNESS, not POSITION."
23. Two-class set and chain depth `D_g` (L331-335, L548-549): "a common two-class set `{r, r+d_g} mod g`"; "`D_g` = the longest run of consecutive lower openings whose residues lie in one two-class set".
24. Merge transform (L355-357): "Every gap of `M + q'` is either a gap of `M`, or the merge of a MAXIMAL run of consecutive `M`-openings all struck by one phase of `q'`."
25. Alphabet `Lambda(M)` (L366-368): "`Lambda(M) = {v <= F(M) : v = 0 or +-2c mod q'}`, about `3F/q'` letters."
26. Padded link and supply (L416-427): "A link is **padded** iff its two openings share a residue mod `q'` -- the same tooth, one lap apart"; "`supply(M,q') = hist_M[q']`".
27. Padded-link shape (L438): "Two padded links separated by `j` literal links".
28. Firing residue and fuel site (L459-463): "a SINGLE firing residue"; "every fuel site fires exactly once, at the closed-form address `j = (fire - p) P_old^{-1} (mod q')`".
29. Sparing count and chain multiplicity (L474-476, L484-486): "SPARED in exactly `q' - |X u (X+s)| (mod q')` copies"; "The number of copies in which a run of `k >= 2` consecutive lower openings is struck ENTIRELY".
30. Dictionary `D_m(M)` (L490-491): realised `m`-tuples of consecutive gaps.
31. Realisability CSP (L502-507): "by CRT a column IS a phase vector `(a_q)`"; conditions "(open)" and "(cover)".
32. Layer and its novel workload (L522-526): "One layer is one prime retiring into the working set, horizon advancing `y^2 -> y'^2`."
33. Shadow law object (L532-533): "a gear supplies nothing below `q^2` -- its ledger line opens at `q^2`."
34. Record law, phase reduction (L546-551): "`F_bc(M+g) + 1 = max over such runs (over all phases r) of (gap before) + (run span) + (gap after)`".
35. Nested next-opening formula (L573-576): "`nextG x = nextM^[k+1] x` when the first `k` lower openings after `x` are hits and the `(k+1)`-st is not".
36. Word-legal spectrum `Q*_J` (L716-718): "each middle in `V = {0, +s, -s} mod q'` AND the letter word T3-alternating".
37. `k`-site; word list `W(q')`, compatible word, `FS_max` (L609-618): "a `k`-site is `k` consecutive old openings whose spacing word is a legal killed word of `q'`"; "`FS_max(w;M) = max over occurrences of w of (gap before + gap after)`".
38. Deletion ladder (L636): "`F_j(M) <= F(M + the next j-1 primes)`".
39. Lap-phase transfer (L654-657): "`k |-> (k mod P, (k mod q_1, ..., k mod q_r))` is a bijection".
40. `J_max`, `A_kill` (L668-669): "`J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`".
41. Qualifying spectrum `Q_j` (L706-707): "`Q_j(M; a)` = max sum of `j` consecutive gaps whose `j-2` middles are all `>= a = 2u'`."
42. Spectrum-plus-depth certificate (L724-726): "`F(M+q') <= max_{2 <= J <= J_max} F_J(M)` with `J_max = A_kill + 1`".
43. `Phi_J`, `m_min(J)`, `Delta_J`, `eps(v)` (L747, L754, L758-759): "`Delta_J = Q*_J - F_2(M)`"; "`eps(v) = Phi(u) - Phi(v) - x` for a realised legal word `v = u.x`".
44. `PSORD`, `S`, `L_bare`, `L_pad` (L803-805, L831-832): "`L_bare(M) <= PSORD(q' mod 210) <= 5`"; "`L_pad` the longest realised legal word using at least one non-bare letter".
45. Literal chain / literal cap / Polignac cap (L812-815, L824-826): "A literal chain (built purely from the gear's own two teeth, every member in the corridor `E mod 35`)".
46. `EXPCAP` (L839-840): "`EXPCAP(M) = max{m : S_m > 0}`".
47. Killer profile and `y*` (L844-846): "`y*`, the smallest gear prefix whose OPEN constraints make the CSP infeasible."
48. Independent-letter model and exact null for `L` (L859-861, L869-870): "the T3 alternation transfer matrix (growth rate `p0 + sqrt(p+ p-)`)"; "Exact finite-automaton expectations of the longest legal run over `N = prod(q-2)` gaps."
49. Kleene matrix `K` (L883-885): "On states `(opening index i, tooth s)` ... `F(M+q') = L (x) K* (x) R` in max-plus."
50. Potential `h` (L889-892): "three ONE-STEP, ONE-OPENING inequalities: `(C1) h(i,s) >= d_i`; `(C2) h(i,s) >= d_i + h(i+1,s')` ...; `(C3) d_{i-1} + h(i,s) <= F(M) + q'`."
51. Survivor generator `SIGMA` (L900-904): "`F_j(M+q') = L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R`".
52. Increment law (L916): "`F(M + q') - F_2(M) <= s_min(q') = min(2u', q' - 2u') = 2u'`."
53. Triple inequality and `Delta_3` (L942-944).
54. Record genealogy / ancestor (L1001-1003): "the `M`-openings inside `(k, k+F)` are the deleted chain and the ancestor is the `(L+1)`-gap run they cut."
55. Mirror involution, sign involutions, self-mirror run (L1023-1039).
56. `d_0`, wrap gap (L1072-1074): "`wrap = P - x_{N-1} = x_1 = d_0`, `= 2,3,3,5,5,5,7,7,7,10` at m7..m41."
57. Kernel window `W`, square gate, pseudo-twin (L1090-1098): "`k in (q/6, W]`, `W = (q'^2-1)/6`"; "halts at the first `q` with `q^2 - 2` prime (the **square gate**)".
58. Divisibility lattice of a section (L1176-1179): "`K_s(p -> q') = s x { m in (p^2/s, q'^2/s) : no prime factor below s }`"; "`blocked(p -> q') = union over s of s * open_{<s}((p^2/s, q'^2/s))`".
59. Provenance and death rung (L1172-1174, L1196-1203).
60. Walk from `q^2`, layered closure (L1216-1223): "the layered closure `W_g = W_{g-} + hits of g`".
61. Onset lag `L0(y)` and `L*` (L1237-1238): "the lag from the window's start to the first column with BOTH members composite"; "`L* = 27129`".
62. Whole anchor cycles (L1246-1248): "A cycle `j` (three whole twin slots) is untouched by gear `q` iff `j mod q` avoids six residues".
63. Tooth-counterfactual family (L1258-1263): "keeps the gears and the mirror symmetry (teeth at `+-v_q`) and lets `v_q` range over `{1..(q-1)/2}`."
64. Admissible `(a,b,a)` (L1310-1311).
65. `CORRCAP(q', F)` (L1386-1387): "the longest T3-legal word with values `<= F` whose prefix-sum walk stays inside `E mod 35`".
66. Counter chain (L1401-1402): "`A_m >= S_m = S^(0)_m >= S^(2)_m >= S^(4)_m >= D_m` (abstract T3 words; exposure survivors; "`E_0(w) = prod_g c_g(X)`" (L1405).
67. `L*(y)` (L1415): "`min{L : the level-2 (Sherali-Adams) covering relaxation proves RUN(L) impossible}`".
68. Depth-2 slack `S_2`, the 2F wall (L1445-1447): "`S_2 = F + q' - F_2`".
69. Coverability spectrum `COV(M)` (L1462-1463): "`{ L : an interval of L consecutive columns is coverable by the gears 5..M, with both flanking columns spared }`".
70. Renewal factor and renewal ladder (L1471-1482): "a closed-form lower bound on `P(no opening strictly between | both endpoints exposed)` at separation `v`".
71. Jacobsthal-square condition (L1519-1521): "`8F <= q'^2 - (eps + 12) q' + 16`, `eps = F_2(M) - F(M)`".
72. `Ghat` (L2046-2047): "the gap-weighted opening transform `Ghat(m) = sum_o g(o) e(-mo/P)`".

## Laws, each with its status

Section 1 (columns and one gear)
1. Tooth rule (L91-97): strikes iff `k = +-u_q (mod q)`; tooth distances `2u_q` or `q - 2u_q`. "`[kernel]` (`TwoTeeth.kill_spacing`, `kill_spacing_min`, `kill_period`, `teeth_letters`, `gear_side`), asserted numerically for every prime gear `5..199` and to `q = 100000`".
2. The shield (L101-106): "`[exact: gears 5..47, tabulated to 1009]`".
3. Self-blocking law (L107-112): "every gear strikes the column that contains itself." "`[exact: gear table 5..47]`".
4. Teeth never adjacent (L113-119): "`[kernel]` (`AnchorChain.neighbour_of_hit`, from `6u = 1` alone, every gear at once)"; "`P(x+1 open | x is a g-hit) = P(open) * g/(g-2)`" "`[exact: full period {5..23}]`".
5. Incoming gear's letters (L123-130): "`3a = q' -+ 1` exactly". "`[kernel]` (`TwoTeeth.teeth_letters`)"; "asserted at all 2,258 primes `11..20000`"; "(`LiteralCap.s_eq`)".
6. Tooth sharing between twin gears, and R6 the roots-of-unity law (L134-144): "column `k` is struck by both `q` and `q'` iff `36 k^2 = 1 (mod q q')`". "`[kernel]` (`Polignac.twin_product_slot`, `Corridor.product_slotOf`, `twin_product_pin`, `twin_pin_self_block`, `twin_pin_le`, `twin_split_class_iff`, `twin_mirror_slot`, `own_slot_pin_gap_two`); `[exact: 60/60 twin pairs to 2000, 81 pairs to 3000]`".
7. Sharing conserves survivors (L146-150): "survivors per period are `prod(q-2)` regardless of phases." "`[exact: proved; asserted at every machine]`".
8. Column 0 always open (L154-156): "`[exact: elementary]`".
9. Antipodal columns open; `W_1(g)` even for `g >= 2` (L157-164): "`[kernel]` (`Mirror.antipode_open`, five lines, no residues; instantiated `antipode_exposed11`, `antipode_exposed29 : Exposed29 539141103` ...)".
10. Alignment law (L167-174): "**The longest run of consecutive openings of a gear set equals the long arc of its smallest gear**". "`[exact: zero failures over 103 gear sets, research/alignment.py]`".
11. Points and dominoes (L182-188): "`[exact: corollary; checked at {3,5,7}: 9 singletons, 3 dominoes, 15 points in 12 runs]`".
12. Mod-3 law `3 | F_h(y)` (L189-191): "`[exact: proved; checked against all thirteen known F_h values]`".
13. Two and three gears jointly (L195-205): "`[exact: verified for sets of one to four gears; all six pairs and all four triples from {5,7,11,13} worked in full; crossed formula verified for all 28 pairs to 29]`".
14. Lone-pair record falls, triples rise (L207-209): "**gaps grow through accumulation of gears, never through the size of one pair.**" "`[exact: all pairs and triples from {5,7,11,13}]`".
15. Crossed-coincidence address; `g = 2` unique with `b0 = 1` (L211-216): "`[exact: all 2850 pairs 5 <= q < q' <= 400, and 753,378 pairs at y = 10007, zero failures]`".
16. Corridor (L220-226): "`[kernel]` (`Corridor.exposedSet`, `exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count = 294`, `no_chain_of_forbidden`; `TierA.carrier`, `mem_carrier_of_chain`, `no_chain_of_carrier_empty`)".
17. Completeness lemma `q <= 2n` (L228-236): status disputed between harvests, `n <= 5` versus `n <= 3` ("Both readings agree on the bound itself; they differ on how far it is claimed to have been pushed").
18. The 32-cap (L240-247): "`[kernel]` (`Corridor.exists_class_in_run`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le`, `n2_packing`)".
19. Adjacent-gap exclusion law (L248-254): "`[exact: proved; cross-checked against full-period censuses m11..m31, 1,589 populated lag-1 cells, zero in a forbidden class]`".
20. AP lemma, mod 5 (L258-262): "`[exact: proved, verified exhaustively over all (r,g) mod 5 with g invertible]`".
21. Openings AP theorem (L263-267): "`[exact: proved; full periods m13..m29, zero violations; ...]`".
22. Escape distance = 1 (L269-277, again L1374-1382): "`[exact: all 1225 pairs, plus a general argument]`". Section 2 (adding a gear)
23. Copies and phase bijection (L287-298): "`[kernel]` (`AnchorChain.copy_phase`, `phase_bijective`, machine-free); the \"exactly 2 copies\" count `[exact: m11..m23, hr_twoclass_r30.py A, 2N hits]`".
24. Turn law (L300-304): "`[exact: verified against brute force over all sub-machines of up to three gears from 5..29 and all their open classes, zero mismatches, research/slip_algebra.py]`".
25. Class tree never extinct (L306-310): "`[exact: proved]`".
26. Hit law (L326-330): "`[kernel]` (`AnchorChain.teeth_eq_phase`, `hop_zero`); `[exact: full period of every machine {5..23}, no exception]`".
27. Chain law and chain table (L331-342): "`[kernel]`, both directions, every gear at once (`AnchorChain.chain_law`, `teeth_eq_phase`); admissible-gap list `[exact: full periods {5..23}]`".
28. Neighbour-of-a-hit (L348-351): "`[exact: full period {5..23}]`".
29. Merge law (L355-361): "`[kernel]` for the bound form (`MergeLaw.newgap_le`, `newgap_le_step`, `newgap_le_max`, `Spectrum.merged_eq`); `[exact: the ENTIRE gap histogram reproduced against direct construction at four extensions, and `F = 18, 25, 34, 43, 58, 88` at the six steps 13->17 .. 31->37]`".
30. T1 the alphabet (L366-368): one of "five statements, all kernel-checked" (L363).
31. T2 residue necessity (L369-373): "`[kernel]` (`MergeLaw.interior_gap_mod`, `floor_of_mod`, `Machine23/29/31/37.merge_alphabet`)".
32. T3 strict alternation, padded letters transparent (L374-380): "`[kernel]` (`TwoTeeth.spacing_from_lo/_hi`, `next_kill_of_lo/_hi`, `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`, `AnchorChain.no_two_up`, `no_two_down`)".
33. T4 deletion spacing (L381-387): "`[kernel]` (`TwoTeeth.kills_gap_ge`, `kill_spacing_min`); tightness `[exact: measured minima 12/12, 18/16, 18/18, 24/22]`".
34. T5 fuel-span cap (L388-391): "`[kernel]` (`TwoTeeth.fuel_span_cap`, `fuel_le`)".
35. Saturation (L400-404): "If `q - 1 > F(M)` then `F(M+q) = F_2(M)` EXACTLY." "`[exact: proved + 48 (M,q) pairs, zero violations]`".
36. Padded-link witness (L416-419): "`[exact: two verified witnesses]`".
38. Padded cost per frame (L430-433): no tag ("recorded as NOT a frame conflict").
39. Padding count bound (L434-437): "`p <= F/q + 5/6`. `[kernel]` (`padding_count_le`, no axioms)"; "`padding_three_not_excluded`".
40. Shape law (L438-442): "`[exact: every prime to 4000; j = 2, 4 proved]`".
41. Adjacent equal padded links (L443-450): "`[kernel]` (`TierA.equal_padding_forbidden_classes`, `_card = 12`, `padding_shape_dichotomy` as an iff, `no_adjacent_padded_41`)".
42. Gear 3 forbids adjacent padded links for `d = 0 mod 6` (L451-455): "`[exact: proved; all probes q' < 400]`".
43. Firing (L459-465): "`[exact: derived and verified with zero violations over 13,062 sites at 19->23 and 29->31; all four `k=4` sites of machine 29 fire, at `j = 12, 30, 0, 18`]`".
44. Sparing count and sharp `s_min` threshold (L474-483): "`[exact: proposition + exhaustive at m11/m13/m17 (945/10,395/155,925 runs, j <= 7), sampled at m19/m23]`".
45. Multiplicity of a chain (L484-489): "`[exact: every maximal run of >= 2 hits at m11..m23 -- 8 / 72 / 1,088 / 11,722 / 243,816 runs]`".
46. Depth-0 dictionary-monotonicity lemma (L490-498): "`[exact: proved, three lines; arities 2,3,4 at all six exact pairs 13->17 .. 31->37, arities 5,6,7 at the small steps]`".
47. Realisability CSP (L502-513): "`[exact: proved (CRT, one line); decider `research/crt_dict.py` gated on 2,013 tuples ...; the corpus ladders `F = 7,11,18,25,34,43,58,88` and `F_2 = 11,16,25,31,39,55,68` recovered with no period]`".
48. Layer law (L522-530): "`[kernel]` (`Layer.layer_novelty`, `Layer.minFac_lt_or_eq`, `Layer.eq_mul_prime_of_minFac_eq`); `[exact: the nine layers 13->17 .. 43->47; ...]`".
49. Shadow law (L532-535): "`[kernel]` (`Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq`)". Section 3 (the record of the bigger machine)
50. Record law, phase reduction (L546-558): "`[exact: {5..7} .. {5..29} and at 31/37 (full lower periods) and 41 (a deliberate 36.9% partial sweep whose two headline answers are still exact)]`; `[kernel]` at machine 17 at BOTH ENDS (`AnchorRecord17.record_max` ...; `surv_shift`, `phase_is_machine`, `gap18_realized`, `F17_eq_18`; 17 per-phase `decide +kernel` in `AnchorRecord17Core`)".
51. Nested next-opening formula (L573-581): "`[kernel]` as a theorem abstract in the machine (`AnchorChain.hop_zero`, `hop_iter`, `hop_one`); `[exact: equal to the walk at every column on full periods {5,7} .. {5..19}]`".
52. Attainment identity, Theorem (R68) (L585-598): "**`max( F_2(M), max_{J >= 3} Q*_J(M ; legal for q') ) = F(M + q')`, exactly.**" "`[exact: proved both ways (r22 Kleene identity; r26 standalone CRT proof); computed exactly at eight steps m11..m37 (`qstar.py`), two out-of-scan confirmations `Q*_max(43;47) = 118 = F(47)` and `Q*_max(47;53) = 145 = F(53)`, and the same vehicle then computed `F(59) = 161` ...]`; and `[exact: 27,570 tooth-counterfactual machines, zero exceptions]`".
53. Exact record algorithm (L609-613): "`[exact: six steps, 18, 25, 34, 43, 58, 88]`".
54. Word-indexed identity (L614-620): "`[exact: 6/6 steps; binding words (4), (6), (13), (8,15), (10), (10)]`".
55. Transfer to any even gap (L622-629): "`[exact: 14 of 14 configurations (d = 2,4,6,10,12,30; machines {3,5,7,11} .. {3..17}; q' = 13,17,19; all CRT phases), identity exact, 0 soundness violations, 0 firing misses]`".
56. Compatibility and corridor never interact (L631-632): "`[exact: holds because q' > 7]`".
57. Deletion ladder (L636-646): "`[exact: proved; asserted at all 32 (M,j) pairs where both sides are known exactly, one equality (`F_2(17) = 25 = F(19)`), tightest non-equality `F_2(37) = 90` against `F(41) = 91`]`".
58. Lap-phase transfer (L654-661): "`[exact: proved (CRT) + two-sided anchors ...]`".
59. R89 (L668-677): "`Q*_J(M; q') > -inf` **iff** `L(M) >= J - 2`." "`[kernel]` over an abstract opening enumeration (`WordLegal.chain_iff_word`, `word_of_window`, `window_of_word`, `qstar_iff_word`, `jmax`, `akill`), with one named hypothesis (periodicity of the gap residues), instantiated at m11/m13/m17 (`L = 1` at each); `[exact: 16/16 ...]`"; corpus row "`L = 1,1,1,2,1,3,3,2,2,2,4,3` at m11..m53. `[measured: m11..m53]`".
60. `D_g = A_kill` (L682-689): "`[exact: identity by argument; 7 for 7 by two vehicles built four rounds apart in different languages]`".
61. Same-tooth lemma (R90) (L691-697): "`[kernel]` (`WordLegal.same_tooth`, `same_tooth_window`, `literal_even_span`, hypothesis `2c != 0` discharged from `6c = 1`); `[exact: 38 realised legal words, 0 violations]`".
62. `F_j` spectra (L701-705): "`[exact: full period m13..m31; m37/m41 rows are prefix LOWER bounds]`".
63. `Q_j` margins (L706-715): "`+4, +10, +9, +10, +13, +3` at 11->13 .. 29->31. `[exact: full period m11..m31]`".
64. `Q*_J` (L716-723): "`Q*_J <= Q_J` pointwise and `max_J Q*_J = F(M+q')` exactly." "`[exact: two-sided anchors 88 = F(37) at 31->37 and 58 = F(31) at 29->31]`".
65. Spectrum-plus-depth certificate (L724-735): "`[exact: proved; table verified at ten steps]`".
66. Peel bound, Theorem D (L736-744): "`[exact: proved, hypothesis-free]`".
67. Middle-sum lemma, Theorem A (L745-753): carries "`[CORRECTION 2026-09-05, docs/proofs/16: the envelope form silently assumes the MEASURED Delta_J <= s_min; what T1-T3 prove is Phi_J <= Q*_J - m_min(J) <= F(M+q') - m_min(J)]`".
69. Palindrome dichotomy (L766-770): "`[measured: exhaustive per cell]`".
70. The `F_3` wall (L771-781): "`[exact: script-verified and gated, f3_middles_r30.py]`".
71. Spectrum bound on `L` (L784-799): "**`L(M) <= 2 F(M+q')/q' + 1`.**" "`[exact: PROVED, unconditional given R68 and T3; verified at 12 corpus machines (173 gates) and 165,584 counterfactual machines with ZERO violations ...]`".
72. Bare-word uniform cap (L800-811): "`[kernel]` (`BareAlt.bareAlt_inadmissible_iff`, `no_gapWord`, `no_bare_run`, `no_bare_run_ge`, `S_card = 28`, `psord_le_five`, `psord_ne_four`, `psord_eq_one_iff/_two_iff/_five_iff`, `fitsB_of_open`, `open_of_gapWord`, `inadmissible_iff_capC`), instantiated at m23/m37/m41/m43".
73. Literal cap (L812-823): "`[kernel]` both ways (`LiteralCap.no_run_seven`, `s_eq`, `literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`, `cap_spectrum_counts`), verified against every prime `<= 5000`, 0 mismatches."
74. Polignac cap (L824-830): "`[kernel]` (`PolignacCap.cap_gcd_*`, `capOf_le_twelve`, no axioms at all; each cap checked sharp)".
75. `L = max(L_bare, L_pad)` (L831-838): "`[measured: m11..m53; L_pad(47) = 3 measured ...; L_pad(53) = 3 DERIVED ...]`".
76. EXPCAP (L839-843): "`[exact: proved; asserted numerically at every (M,m) cell m11..m53]`".
77. Killer profile (L844-858): "`[measured: exact CRT decisions at m19..m41; 0 realised, 0 undecided at the full machine; ...]`".
78. `L` as a density statistic (L859-868): "`[measured: exact censuses and exact CRT decisions]`".
79. Exact null for `L` (L869-879): "`[exact: two independent routes agreeing to three decimals; m41..m47 rows labelled PROXY]`".
80. Kleene identity (L883-888): "`[exact: verified at m11..m29; the identity itself is not kernel-checked]`".
81. The potential (L889-899): "`[kernel]` for the certificate direction (`Potential.IsPotential`, `chain_le_potential`, `D_of_potential`, `merged_le_of_potential`; `Potential19`, `PotentialLadder`)".
82. Survivor generator (L900-913): "`[exact: proved for every j; verified exact, full period, seam-stitched at every scannable step ...]`; `[kernel]` at 11->13 (`Gen11.gen_zero = 11`, `gen_one = 16`, `Gen11Sound.generator_sound` ..., independence gated by `DepAudit.lean`)".
83. Increment law (L916-938): "`[kernel]` at all six LITERAL steps, both halves, hypothesis-free (`Increment.increment_law_literal_steps`, 1,749 jobs; ...; `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`). It is NOT kernel-checked as a general statement"; "`[measured: 11 of 12 testable corpus steps, failing only at the padded 31->37 by +8]`".
84. Triple inequality and `Delta_3` (L942-949): "`[exact: the reduction proved; the table verified, literal middles separated from padded]`".
85. Anchor line's own increment row (L950-959): "`[exact: full period, eight rungs]`".
86. Lower side forced (L963-966): "`F(M+q') >= F_2(M)` with no computation". "`[exact: every rung {5}+7 .. {5..23}+29]`".
87. What the new gear must do; decompositions (L967-975): "`[exact: every computable rung]`".
88. Shape of the extremal stretch (L976-981): "`[exact: 132 maximisers, full period]`".
89. Record gaps are isolated (L982-989): "`[exact: full period, seven machines]`".
90. Ordinary at the bottom, made at the top (L990-1000): "`[exact: full period {5..11} .. {5..23}]`".
91. Record genealogy (L1001-1011): "`[exact: computed by residue arithmetic on the column, no scan; every record column re-verified at its own machine]`".
92. When the record is scan-free (L1012-1019): "`[exact: consequence of R68 plus the counted census; named, not built]`".
93. The involution (L1023-1026): "`[kernel]` (`Mirror.mirror_gear`, instantiated at m11 and m29)".
94. Full symmetry group is `Z/2` (L1027-1035): "`[exact: proved + brute-forced over all 92,400 affine maps at m11 and all `2P` rotations and reflections at m11/m13]`".
95. Self-mirror stretch located (L1036-1044): "`[exact: proved; verified against exact full-period `W_j` censuses at m11..m29 for every `j <= 12` ...]`; the counting half `[kernel]` (`Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one`, `self_mirror_unique`), instantiated only at m11."
96. Self-mirror stretch never word-legal at depth `>= 3` (L1045-1052): "`[exact: proved; gated at m11..m23, J = 2..7, 185 assertions]`".
97. Mirror on records / transfer coordinates (L1053-1061): "`[exact: proved + verified on all 24 exact record stretches on file (150 gates) ...; kernel-checked as `CrtSlots.mirror_59`]`".
98. Word reversal (L1062-1071): "`[exact: proved; gated on the exact 4-tuple dictionaries at m23/29/31/37 ... and on two CRT transfer supersets ...]`".
99. `F_2 >= 2 d_0` and `d_0` closed form (L1072-1077): "`[exact: theorem + closed form; gated at 15,217 counterfactual machines]`". Section 4 (inside the window)
100. Window identity (L1084-1091): "`[kernel]` (`Horizon.exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt` with the strict bound `p < y`; `BlockedSlots.survivor_iff_twin`, `twins_infinite_iff_survivor_in_window`); `[exact: ... `survivors(y,K) = T(6K+1) - T(y)`, verified at `y = 11..1009`]`".
101. Square gate (L1095-1099): "`[exact: minimal certifying sets verified y = 13..59]`".
102. Whole-window statement (L1105-1110): "`F(q) < W(q) - q/6` forces an opening in the window"; "Measured `F/W = 0.25` flat from `q = 5` to 53"; "`[measured: the ratio, q = 5..59]`; `[exact: the implication is arithmetic]`; the budget inequality holds at every computable rung through 59 (203 against budget 204 at 53->59)."
103. Adjacent-frame conditional theorem (L1112-1117): "`F(2,y) <= 354 + alpha(S(y) - 328)`, checked at every prime in `[53, 10^6]`, zero failures ...; beyond `10^6` by Rosser-Schoenfeld." "`[exact: conditional theorem, checked to 10^6]`".
104. Where the worst stretches sit (L1124-1134): "`[exact: full-period computation, research/anchor235/period_vs_window.py]`"; "`[measured: to q = 5000; mirror pairing exact at every machine]`".
105. Three "how short" statistics (L1136-1146): 0.663; 0.684; `q^0.51` against `2q ln q` (worst 0.544).
106. Every section holds a twin (L1150-1159): "`[measured: 667 sections to q' = 5003]`"; "observed/predicted 1.0028 over `1000 <= q' <= 5003`".
107. Inside the section the machine below is exact (L1167-1174): "`[exact: forced]`; `[measured: 667 sections to q' = 5003 -- gear `p` is the death rung of at most 3 columns in its section, and of NONE at 77% of sections with q' >= 500]`".
108. Section's blocked word is the divisibility lattice (L1176-1183): "`[measured: gated over 666 sections, with the per-gear bands contiguous]`".
109. Residue vectors uniform (L1187-1195): "`[measured: 667 sections, twin_provenance_r29.py, 8/10 gates]`".
110. Provenance (L1196-1203): "`[measured: 130,664 new twins over 667 sections]`".
111. Blocked-run assembly (L1204-1212): "`[measured: 667 sections, exploratory, not pre-registered]`".
112. Walk from `q^2` (L1216-1229): "`[exact: research/anchor235/slot_walk.py; all landings verified twins]`"; "**every landing is a twin prime pair** ... `[exact: 667 primes]`".
113. Onset law (L1237-1243): "`L0(y) <= L* = 27129` for every `y`, unconditionally (via Montgomery-Vaughan ...). `[exact: unconditional theorem of the programme]`".
114. First double column `k = 20` (L1244-1245): "`[exact]`".
115. Whole anchor cycles (L1246-1253): "`[exact: below 10^8, 156 such cycles, all on the rule]`". Sections 5-7
116. Holds on every tooth-moved machine (L1267-1276): record law "`[exact: 27,570 members]`"; spectrum bound on `L` "at every one of 165,584 counterfactual rows, zero violations".
118. Gears 5 and 7 through the bare alternation (L1310-1326): "`[exact: exhaustive on the family]` The necessity direction is `[kernel]` (`BareAlt.no_gapWord`)."
119. Twin machine a low-`F` outlier (L1330-1339): "`[exact: exhaustive m7..m23, pinned at m23; the rows are NESTED, so no p-value is claimed]`".
121. CORRCAP (L1386-1397): "`4, 2, 3, 5, 25, 25, 11, 5` at 19->23 .. 47->53 and **INFINITE from 53 -> 59 on**". "`[exact: explicit automaton on the 35 x 3 corridor states with cycle detection, GATE B5 r31; R75's row reproduced 9/9]`".
123. Pairwise convexity stops at m19 (L1414-1423): "`[exact: soundness proved; every claimed bound carries an exact rational dual verified in integer arithmetic; the m19 SDP verdicts are numerical and flagged]`".
124. Congruence-class potentials certify nothing (L1424-1426): argument given, no tag.
125. L1 character bound blind to the teeth (L1429-1431): "provably BLIND to the teeth: `sum_m |Shat(m)|/P = prod_q S_q/q` does not depend on `v_q`".
127. `COV(M)` (L1459-1470): "`[BUILT in round 20: research/cov_sat.py, mechanic.md K1 - exact spectra with complete hole lists at m11..m37, m41 complete; the harvest's NOT BUILT tag was stale. Round 32: research/cov_sat_r32.py adds F(61) >= 171, F(67) >= 175, F(71) >= 185 as verified lower bounds; UNSAT cost grows 6-11x per rung, so no upper bound past m41.]`".
128. Multi-lag exposure bound and renewal ladder (L1471-1484): "`[rigorous inequality; the factor is NAMED and NOT BUILT]`"; ladder "built and rigorous".
129. Jacobsthal-square condition (L1519-1524): "true at 8 of the 13 corpus steps, failing only at the five small ones."

## Regularities whose mechanism is open

1. L207-208: "The record of a lone **pair** falls as the pair grows (5 at 5x7, 4 at 5x11 and 7x11, 3 at 11x13) while triples give 7, 7, 6, 6".
2. L245-246: 32-cap "Escalation-checked: adding gears does not lower it through gear 23."
3. L266-267: "the longest run of equal consecutive gaps is 3-4 at every machine, with `g = 5` exactly every time".
4. L339-346: chain-table depths `2, 1, 2, 2, 2, 3` at layers 7..23; "**the depth is not an algebraic consequence.**"
5. L390-391: T5 "Saturated only at 11->13 and 19->23; one below elsewhere."
6. L440: shape `j = 3` "4% of abstract pairs but 0 of 546 actual primes `11..4000`".
7. L477-479: "the smallest span at which two points of one run are hit in the same copy is `4, 6, 6, 8, 10` at m11..m23 -- exactly the smallest realised legal letter each time."
8. L528-529: "seven of nine owe nothing in-band at all, the exceptions being 221 = 13x17 beside prime 223, and 437 = 19x23 beside prime 439".
9. L649-650: "`F(M+q') - F_2(M)` is 3 at 29->31, 1 at 37->41, 0 at 41->43."
10. L677: "`L = 1,1,1,2,1,3,3,2,2,2,4,3` at m11..m53" (non-monotone; L2015-2016).
11. L708-709: `Q_j` margins "`+4, +10, +9, +10, +13, +3`"; L711-713 "the word-free margin collapses from `~0.45q'` to `0.10-0.11q'` at machines 29 and 31, while the word-restricted margin does not".
12. L741-742: triples with both flanks above `s_min` "measured 0, 0, 16, 4, 24, 131, 205, 317 at m11..m37".
13. L751-752: "measured `Phi_J <= F_2 - b` at every non-empty literal even-`J` cell, margins +5 (m19), +10 (m29), +9 (m31)."
14. L754-758: "every LITERAL cell lies in `[-3, +4]` at m11..m41, and the excess SHRINKS with depth (`Delta_5 = 0` exactly at both machines where `J = 5` exists); confirmed out of sample at machine 53"; "OPEN".
15. L763-765: "`|eps| <= s_min` is `[measured: 14/14 literal cells]`"; "`max |eps| = 4` along maximising chains over 12 cells against `s_min` running 4..14."
16. L766-770: palindrome dichotomy: "At every measured cell the maximising word is unique up to reversal"; at `J = 5` "unique and SELF-REVERSE".
17. L773-774: "At every other machine m11..m37 the `F_3` maximiser's middle is not a legal letter of any class."
18. L792-793: (PARITY) "TIGHT at m11, m13, m29" (and L2026-2027 "at 13-88% of counterfactual rows").
19. L833, L836-838: "`L_pad = 0,0,0,1,1,1,2,2,2,2,3,3` ... it takes every value 0..3 and it GROWS"; "The four machines where `L > L_bare` (m37, m41, m43, m53) are exactly the `S`-machines whose record is carried by a word containing the padded letter `q'`."
20. L840-843: EXPCAP row "`1,1,1,4,2,3,5,18,13,10,5,21`"; "`EXPCAP - L` is NOT bounded (16, 11, 8, 18 ...)".
21. L846-851: killer profile "BIMODAL and EMPTY IN THE MIDDLE"; "**No extension at any machine was attributed to the open constraint of a gear above 7.**"
22. L861-865: independent-letter model "predicts the longest legal run to WITHIN ONE UNIT at every scanned machine"; "The free screens ... are exactly ONE LENGTH too generous at 7 of 8 next-prime cells."
23. L866-868: "the next prime is USUALLY but not always the maximising gear (m23: `L_31 = 2 > L_29 = 1`; m37: `L_53 = 3 > L_41 = 2`)".
24. L873-874, L877-879: "Alternation costs a uniform 12-14%; dependence between consecutive gaps is a factor 0.43-1.00, NOT monotone in the machine"; "at m19 the order-1 null moves only 3% of the way, so the dependence that limits `L` there is beyond lag 1."
25. L895-897: potential "tail depths NOT growing with the machine (4, 3, 5, 4); `(C2)` holds with EQUALITY in every branch at every machine and its deepest branch is always that machine's own `no_big_run`."
26. L926-929: increment law "`[measured: 11 of 12 testable corpus steps, failing only at the padded 31->37 by +8]`; confirmed OUT OF SAMPLE at 53->59".
27. L944-946: "`Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0` -- **bounded by a constant while `s_min` grows linearly**".
28. L947-949: "The literal triple inequality holds at EVERY step including 31->37 (70 <= 80)".
29. L953-954: "`F' - F_2 = 1,0,0,2,0,3,4` against `s_min = 2,4,4,6,6,8,10`".
30. L976-979: "Of the 132 stretches attaining `F_j` at m19/m23/m29 ..., ZERO are literal and ZERO are qualifying: the attaining shape is always two near-maximal flanks with the machine's SMALLEST gaps interior (2,3,4,5,7)".
31. L982-988: "The neighbours of every record gap are small"; "**No explanation is on record for why a record-size gap of a CRT word has only small neighbours**".
32. L985-986: "`F_2(47) = 134` is attained at `[54,80]`, containing NEITHER a maximal gap."
33. L990-1000: "the record is MADE at the top three or four layers, where each gear removes 2-3 survivors a random stretch would keep"; "The three longest gaps of every machine share the profile to within one survivor"; "The top layer carries 1 to 3 survivors, ALL on the top gear's teeth".
34. L1003-1005: "The ancestor is ALMOST NEVER the `F_J(M)` maximiser (1 of 8) -- it is a RUNNER-UP, by 2 to 14 -- but its largest gap is itself a merged run one level down (7 of 8) ... For the `F_J` records the largest gap is merged one machine down in 12 of 12."
35. L1019: "Winners get shallower as machines grow: `k_win = 3` at 31->37 and 37->41, `k_win = 1` at m41."
36. L1106: "Measured `F/W = 0.25` flat from `q = 5` to 53".
37. L1109-1110: "the budget inequality holds at every computable rung through 59 (203 against budget 204 at 53->59)."
38. L1116-1117: "the observed maximum is `2.432 q` at gear 37."
39. L1131-1134: "the worst runs sit DEEP in the period, in mirror pairs ... **never at the window**. The run the pattern happens to have AT `q'^2/6` is short." `[measured: to q = 5000 ...]`
40. L1139-1146: the three shortness figures (0.663 worst at `q' = 137`; 0.684 at 29->31 falling by band; "grows like `q^0.51` while the section grows like `2q ln q`").
41. L1150-1154: "Every section holds a twin"; minima "rising **2, 6, 10, 21, 51**" / "**2, 3, 6, 7, 19, 21, 42, 51, 68**".
42. L1157-1158: "Aligned count per section `= anchor-open x prod_{7 <= g <= q}(1 - 2/g) x 0.66-1.0`"; "observed/predicted 1.0028".
43. L1172-1173: "gear `p` is the death rung of at most 3 columns in its section, and of NONE at 77% of sections with q' >= 500".
44. L1187-1190: residue classes of new twins "uniform over the tooth-avoiding classes to total variation 0.0026 (mod 5), 0.0033 (mod 35 ...) and 0.0097 (mod 385 ...)".
45. L1196-1203: "The two sides of a new twin are INDEPENDENT"; "a gear `> p/2` about HALF the time (46-48% ...)"; "`q'` itself appears in NO provenance."
46. L1204-1212: "single-kill levels are 58-63% of the depth and the top single-kill chain 46-48%, in every band"; "the top five levels are single-kill in 100% of trees"; "60% of merges are EXTENSIONS and 40% JOINS in every band, the median join ratio is exactly 1/2"; "the top of the tree is UNBALANCED (... ~1:3)".
47. L1224-1229: "**every landing is a twin prime pair**; walk length median 19, maximum 265 at `q = 4637`"; "the position of an open whole cycle inside a section is uniform (quartiles 0.24, 0.48, 0.74)."
48. L1240-1242: "max `L0 = 17` (at `y = 13`), `L0 = 0` in 153/442 ..., and the first double sits at column ~2-4 with no growth in `y`."
49. L1249-1251: whole cycles "1226 sections, 1088 with no open cycle, 121 with one, 16 with two, 1 with three; ... longest dry stretch 50 sections".
50. L1303-1304: "Excluding wrap-pair members the minimum slack is 8/6/6/5/4/9, positive at every step."
52. L1320-1322, L1326: "all 22 pinned `L = 3` rows have `v_5 = 2`"; "every old gear above 7 explains under 1% at every step"; "the SMALLEST letter gives the SHORTEST words."
53. L1330-1334: twin machine "at the 20.0 / 18.1 / 26.4 / 17.1 / 11.9 percentile ... never the minimum"; "STRENGTHENS WITH DEPTH"; mechanism "OPEN with three candidates dead" (L1339).
54. L1344-1345: "all moved positions agree with each other -- **the real class is the odd one out.**" (mechanism offered for the sign only, L1355).
55. L1380-1382: "`MF_3 mod 35`, `MF_3 mod 385` and `MF_4 mod 35` are identical at every step".
56. L1402-1405: "**`S^(2)_m = S^(4)_m = S_m` at all 21 measured cells (m19..m37)**"; "`min E_0/N` ... growing in both `m` and `M`".
57. L1445: "`S_2 = F + q' - F_2`, measured 9..49 and growing roughly with `q'`."
59. L1474-1475: exposure bound "Measured SHORT by a factor 2-29."
60. L1619-1620: legal alphabet "growing 1,2,2,3,3,3,4,5,6."
61. L1652-1653: "`A_4` (three gap values, phase-free, 14,368 states) is EXACT at all seven scannable steps."
62. L1711-1716: "padding switches on and off with `q' mod 35`"; padding share "erratic and non-monotone, off the exponential by 20-1000x".
63. L1723-1725: gap-value law "multiplicative and arithmetic, with a three-line closed form (`c_5 c_7`), accounting for about a quarter of what was called noise."
64. L1739-1740: holes: "the tightest is 0.7059 at m23, so `> 0.70 F` holds".
65. L1756: flank envelope "holds WITHIN every step (19/19); the envelope follows OCCURRENCE COUNT, not span."
66. L1776-1778: "the exact loss rule `loss = sum phi(hole+1)`".
67. L1781-1783: "a monotone DOWNWARD ladder `129.776 -> 125.659` at m13..m37."
69. L1998-2000: classes `gcd(e,105) = 15` and `105` "have the SMALLEST increments of all `d` tested (max 0.632 and 0.483 against 1.235 for twins)."
70. L2029-2030: "`A_relax` is non-monotone (`1,2,2,3,2,3,4,2,2` at m11..m41)".
71. L2047-2048: `Ghat` "mean-field part is closed form and carries 69-77% of the energy".
72. L2059-2063: "Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?" ... "No teeth-arithmetic separator of the three open `Phi` rows was found".
73. L2069-2071: "`spearman(L, n_0) = +0.311` beats both `a_min` and `min(n_a, n_b)`, and `n_0` does not depend on `v_{q'}` at all"; "UNCLAIMED."
74. L2072-2076: "the richest classes are `+-s` of the SMALL gears ... and this is NOT the naive endpoint-survival prediction (`v = 2 mod 5` at 1.70 beats `v = 0` at 1.16). UNEXPLAINED."
75. L2086-2087: "the multiplicity residue (`onset/Y_5`, a near-constant factor 1.37-1.41) is the only part still unexplained."
76. L2113-2114: "the tier-C residual GROWS (4 at `y=13` to 96 at `y=23`)."
77. L428-429: "at `q' = F(M)` exactly the supply is 2, precisely the number of maximal gaps in the period."

## Construction arguments

1. L28-29, L1084-1086: "a machine opening lying in `(y, y^2]` IS a twin pair, because a composite there has a prime factor strictly below `y`."
4. L107-108: "every gear strikes the column that contains itself."
5. L113-116: "`3^{-1} = +-1 mod q` would force `q | 2` or `q | 4`. So if column `x` is struck by `q` then `x+1` is not."
6. L137-138: "each twin gear pair marks the window above it at exactly two deterministic columns and wastes at least two strikes per window on already-dead columns."
7. L154-155: "Gear `q` strikes `+-6^{-1} mod q`, never 0, so column 0 is an opening at every machine."
8. L157-164: "a gear striking either would divide 2 or 4 ... So the antipodal gap has length 1 at every machine";
9. L169-172: "by CRT every relative phase of the other gears occurs somewhere in the period, so there is a position at which none of their teeth falls inside the smallest gear's long arc ...; adding gears cannot shorten it because it cannot remove that position."
10. L182-183: "With gear 5 present the longest run is 2, so in column space **the opening set is exactly a disjoint union of isolated points and dominoes**".
11. L189-190: "Gear 3 blocks one of any two adjacent columns and gear 5 one of any three spaced 3 apart, which is where the mod-3 law on the record comes from".
12. L195-202: "exactly **4** double-kill columns"; "A machine of `n` gears is ONE composite gear ... plus a **crossed cloud** of `2^n - 2` mixed lifts".
14. L221-224: "an empty carrier forbids that configuration at every machine forever, with no scan."
15. L228-230: "A shape with `n` prescribed open columns can be blocked by gear `q` only if `q <= 2n` (two teeth forbid at most `2n` of `q` phases, and CRT makes the gears independent)."
16. L240-243: "any 33 consecutive columns contain a column with both members composite, and a stretch of columns each carrying a prime member is at most 32 long -- unconditionally, at every scale, from two gears."
17. L248-251: "by the completeness lemma only gear 5 can block a 3-point shape, so the list is COMPLETE."
18. L258-261: "four terms of an arithmetic progression with difference coprime to 5 occupy four distinct residues mod 5, and three residues cannot hold four. So there are NO four openings in arithmetic progression with common difference `q'`".
19. L263-265: "An AP of `L` openings has common difference divisible by every gear `q < L+2`".
20. L271-274: "any residue exclusion is evaded by a `+-1` slide in one component." (itself a stop for the corridor line)
21. L287-294: "**the `q'` copies realise every deletion phase exactly once, and each opening of `M` is deleted in exactly 2 of the `q'` copies, one per tooth.**"
22. L306-309: "adding a gear splits each node into `q'` children and kills exactly 2. The tree is **never extinct**".
23. L331-335: "two consecutive openings of the lower machine are both struck by gear `g` at some phase **iff their gap is `0` or `+-d_g mod g`**".
25. L369-371 (T2): "every interior gap of a struck run is `0`, `+2c` or `-2c mod q'`".
26. L374-378 (T3): "Two equal nonzero classes in a row would need `3c` or `-3c in {+-c}`, i.e. `q' | 2` or `q' | 4`.
28. L388-389 (T5): "at most `~3L/q'` aligned strikes in an interior span of `L`, closed form, every gear, forever."
29. L400-402: "No chain of two or more strikes can exist (its interior gap would need to be `>= q-1 > F(M)`), and every adjacent pair of old gaps IS merged somewhere, because each opening is struck in some lap."
30. L410-412: "deleted points are consecutive openings, so `p_k - p_1 >= (k-1)(q-1)` and `<= (k-1) F(M)`".
31. L421-422: "A padded link's interior gap is a positive multiple of `q'` and is one of `M`'s own gaps, so `q' <= F(M)` is NECESSARY."
32. L434-435: "Each padded link consumes a gap `= 0 mod q'`, so a run of span `<= F(M+q')` carries `p <= F(M+q')/c_d`".
33. L439-440: "`j = 2` ALWAYS IMPOSSIBLE (by the AP lemma) ...
34. L443-445: "Two adjacent padded links put three consecutive openings at `r, r+g, r+2g mod 35` ... a 3-term AP inside `E_35`. Impossible for exactly the 12 classes".
36. L459-463: "Inside a chain, kills sit at the two teeth alternately, so the spacing word's FIRST entry fixes the orientation and hence a SINGLE firing residue ... **every fuel site fires exactly once**".
37. L474-477: "if its span is `< s_min(q') = min(a,b)` then `|X u (X+s)| = 2(j+1)` and all `2(j+1)` hitting copies are distinct".
38. L484-486: multiplicity "`0` if the gap word is illegal, `1` if it is legal and contains a literal letter, `2` if it is legal and every letter is padded".
39. L490-493: "a realised `m`-tuple of consecutive gaps SURVIVES adding a gear, because the pattern forbids at most `2(m+1) < q'` phases and CRT supplies a lap with an admissible one".
40. L502-509: "by CRT a column IS a phase vector ... The period never appears".
41. L522-526: "The newly activated gear's ENTIRE novel workload is (1) ... and (2) ... Everything else in the fresh band is closed by the old gears."
42. L532-535: "a gear supplies nothing below `q^2` ... So a gear first matters at all in its own section".
43. L553-554, L567-569: "the record of the next machine is a maximum, over `g` phases, of \"gap before + run span + gap after\" computed on one lower period"; "a run of one deleted opening merges exactly two lower gaps".
44. L585-589 (R68): "some translate `x + jP(M)` with `jP(M) = r (mod q')` is a run of `M` with the same gaps in which `q'` strikes EVERY interior."
45. L611-613: "Because every site fires exactly once per new period, **residues drop out of the record question entirely**".
48. L654-657: lap-phase transfer.
49. L668-671 (R89): "legality constrains only the middles."
50. L682-685: "both count co-deletable runs of consecutive `M`-openings, and word legality (\"prefix-sum range `<= 1`\") IS \"all in one two-class set\"."
51. L691-694 (R90): "A padded middle leaves the tooth fixed, a literal middle flips it ... A LITERAL even-`J` chain therefore starts and ends ON THE SAME TOOTH".
52. L707-708: "Every qualifying merged stretch is such a sum, so the budget inequality follows from `Q_{ell+2} <= F(M) + q'`."
53. L720-722: "not one is congruent mod 53 to a legal letter, so it can never be merged".
54. L724-731: spectrum-plus-depth certificate; "one extra unit of `A_kill` admits one more level of the `F` ladder, costing 7-16 units, while the budget gains only `q' - q'_prev` (4 to 6)."
55. L736-739: "Deleting either flank of a word-legal `J`-run leaves a word-legal `(J-1)`-run".
56. L745-750: "the `J-2` middles alternate between classes `a` and `b` ... **The flank envelope collapses at rate `q'` per two levels -- which is why the deep layers are the cheap ones.**"
58. L776-777: "The recurrence is a residue event with base rate `3/q'`, so it WILL recur".
59. L788-790: "class minima are `a`, `b`, `q'`; T3 makes two consecutive nonzero letters sum to `>= q'`; attainment gives `span <= G - 2`".
60. L800-803: "A BARE word ... is forced by T3 to be one of the two alternations, and a realised word's prefix-sum offsets are OPENINGS of `M`, so they fit inside the exposed set of every gear, in particular inside the corridor `E_35`."
61. L812-819: "never has more than 6 members, for every gear forever ... The mechanism is that a literal chain is an interleaved two-phase walk of period 70 mod 35."
62. L824-829: "**12 is the absolute ceiling over all Polignac configurations, for every gear, forever.**"; "gear 3 FILTERS the candidate list rather than breaking a run".
63. L839-840: "A word of length `m` survives phase saturation at `M` iff it survives at the sub-machine `{g in M : g <= 2m+2}`."
66. L885-887: "`K` is nilpotent of index `k_max`, so `K*` is a finite sum, but **the identity names no truncation depth**".
67. L889-893: "Necessity `h = K* (x) R`; sufficiency because any super-solution dominates the star."
68. L900-905, L910-911: "Between two aligned runs there is exactly ONE surviving opening"; "So the two-gap statement at `M+q'` DESCENDS -- it is layer 0 of the same algebra one gear down".
69. L916-919: "Reading, and the reading is a labelled hypothesis: `2u'` is the smallest positive legal letter, so one more aligned link buys at most one small letter over the old two-gap maximum -- unless the link is padded, when it is worth a full `q'`."
70. L942-944: "Both `(g_L + w)` and `(w + g_R)` are 2-runs of `M`, so with NO hypothesis `g_L + w + g_R <= F_2(M) + min(g_L, g_R)`".
73. L973-975: "old gaps are mixed parity and `q'` is odd, so any gap parity has a tooth arrangement".
75. L1012-1017: "**So `F(M+q')` is scan-free precisely when the record is carried at depth `L >= 3`**".
76. L1023-1025: "Column `k` is struck iff some gear divides `6k-1` or `6k+1`, which is invariant under `k -> -k`. So the opening set is exactly closed under negation".
77. L1027-1033: "only `c = +-1 mod P` preserves ADJACENCY".
78. L1036-1041: "`N` odd gives exactly ONE self-mirror run per depth ... `W_j(g)` is EVEN for every `g` of the wrong parity with no computation".
79. L1045-1052: "`J` odd: its central middle is the antipodal gap, of length 1, and 1 is a legal letter only if `3 = +-1 mod q'`. `J` even `>= 4`: its two central middles are both `d_0`, and T3 forbids two equal nonzero classes ... \"at most one word-legal `J`-run exceeds the budget\" therefore proves there are NONE."
80. L1053-1060: "A search that has found one maximiser is provably incomplete, and the partner's address is `P - k - s`."
81. L1062-1065: "`#occ(w) = #occ(reverse w)` exactly and realisability is reverse-invariant".
82. L1072-1074: "By the mirror the two gaps around column 0 are `(d_0, d_0)`, so `F_2 >= 2 d_0` at every symmetric two-tooth sieve".
84. L1105-1108: "`F(q) < W(q) - q/6` forces an opening in the window **whatever the pattern does at `q^2`.**" and "if the budget inequality holds at every rung then ... `F/W <= 3/ln y < 1` for `y > 20`: an opening in every window, twins infinite."
85. L1167-1171: "Every composite below `q'^2` has a prime factor `<= p`. So inside the section `p -> q'` the gears `5..p` are EXACT ... and the new gear `q'` does nothing in its own section, its first strike being `q'^2`".
86. L1176-1180: "**a new twin is a column that no such scaled open word reaches on either side.**"
87. L1192-1195: "For the proof this says: killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and the vectors that land are the generic ones -- the kill would have to remove every class at once, not a pattern." The entry ends there.
88. L1216-1217: "the walk lands on an opening of `{5..q}`, and that opening IS a twin pair."
90. L1246-1248: "under gears `7..Q` the open cycles are a fixed pattern of period `prod q` with `prod (q-6)` open cycles per period."
91. L1267-1276: the record law holds at every tooth-moved machine, "**So the counterfactual obstruction is an obstruction to BOUNDING `Q*_J`, not to the record law** ... Only the SIZE of `Q*_J` is arithmetic."
93. L1318-1320: "so its `L <= 2` there is decided by gears 5 and 7 ALONE -- and IS admissible at 19->23 `(8,15,8)`, where `L = 2` is a fact about the higher gears."
94. L1345-1349, L1352-1354: "A number `s* x m` in the tooth class is clean iff its cofactor `m`, smaller by the factor `s*`, is prime -- likelier than for a full-size number"; "**the real teeth of every gear sit exactly on the residue class where the relaxed machine's survivors are densest**".
95. L1388-1393, L1395-1397: "padded letters step by `j q' mod 35` and `gcd(q',35) = 1`, so once `F/q'` is large the steps fill `Z_35` and the corridor acquires a cycle"; "The bare alphabet is two letters at every machine forever, which is exactly why `PSORD <= 5` is uniform and `L_bare` is capped while `L_pad` is not." (a stop for the corridor line)
96. L1405-1409: "`E_s < 1` cannot happen at fixed `s` until the exposure half has already killed the word. **A uniform bound on `L` needs the cover half at FULL depth (`2^{|Y|}` per word) on a candidate set that is itself unbounded in `M`.**"
97. L1424-1426: "a potential that is a function of `k mod m` for a proper divisor `m` of the period forces `0 >= m`, because every class mod `m` contains a blocked column."
98. L1429-1431: "`sum_m |Shat(m)|/P = prod_q S_q/q` does not depend on `v_q`".
100. L1459-1466: "A gap of exactly `v` at machine `M` means `v-1` consecutive columns ALL struck with both endpoints spared. That is not a residue-marginal question about `v`, it is a covering-feasibility question about the gear set".
101. L1471-1477: "exposure is a CONJUNCTION so it factorises by CRT ... **The missing factor is exactly the dropped condition**".
102. L1596-1599: "a `k`-run occupies at most 2 copies and exactly 1 unless every letter is padded, WHATEVER `k` is. The term that breaks the one-class argument is the minimal in-copy hit distance `s_min ~ q'/3`".
103. L1676-1678: "`F` is not a statistic of the order permutation at all (a permutation records order; `F` needs the metric)."
104. L1680-1681: "any rule carrying a bounded number of teeth per gear must under-block."
105. L1729-1731: "`R_J` is span-preserving, so the only object it adds is the quotient by an involution".
106. L1741-1743: "because `W_1(1)` is the only odd histogram entry and `1 = 1 mod p` for every `p`, `alpha_1(p)` is ODD at every gear, so the pole phase is unattainable at EVERY gear."
107. L1839-1841: "`k -> -k` swaps `omega_L/omega_R` and fixes `m`, so all mirror-augmented moments double and every ratio is invariant."
108. L1849-1850: "`p^2` is the excluded near edge, so the candidates are 1-3 columns each credited with probability `~1.7/ln p`, giving 75-80% zero."
109. L1871-1872: "it halts at the first `q` with `q^2 - 2` prime, because a gear's square is its first root kill."
110. L1902-1904: "the escape indicators for one prime come from a CYCLIC SHIFT of a fixed pattern, and cyclic-shift families are not negatively associated in general."
111. L1913-1915: "if `S` lies inside two residue classes mod `q_n` the last gear covers it alone; the induction must be SPREAD-AWARE."
112. L1956-1957: "pinning needs `q - 2 = 1`, which happens only at gear 3."
113. L2193-2195: "it does not iterate, because computing `F` two gears ahead needs the new gap WORD rather than its maximum; `add_gear` supplies the new histogram exactly but the ordering costs `A q` to materialise."
---

## The owner's words

No sentence of the human is quoted in this document. One mention of a human instruction:
1. L2201-2205: "**No matrix or transfer-matrix formulation of the machine exists** anywhere in the archive or the early design documents. The matrix frame first appears as a HUMAN DIRECTIVE for round 20." The directive's wording is not given.
(`anchor-235.md` 10.)"
Predictions and pre-registrations on record, attributed by the document to lanes or to "pre-registration", not to the human: L778-779 ("Prediction on record: `F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` have non-legal middles" -- no

## Open leads

Section 9 of the document is itself a list of these ("Only items the record itself flags as open,
unbuilt or unstated", L2005). Its 58 numbered items are reported first with the document's own
numbers, then the four "absences" of 9.6, then loose ends stated in sections 0-8 that section 9 does
not list. Section 9.1, the crux (L2008-2031)
1. (9.1 item 1) L2010-2014: "**Is `L_pad(M)` bounded?** This is now the WHOLE of requirement (B) ... What is left is the COVER half at full depth on the NON-BARE words only." (also L838 "**Nothing on record bounds `L_pad`.**")
2. (item 2) L2015-2018: "**Is `L(M) = A_kill - 1 = D_g - 1` bounded at all?** Open; `L(47) = 4` is the current maximum and the row is non-monotone." (also L680, L689)
4. (item 4) L2023-2025: "**(D2), the depth-2 slack `S_2 = F + q' - F_2`** ... \"no instrument on record supplies it\"."
5. (item 5) L2026-2028: "**Is the spectrum bound on `L` tight infinitely often?** ... Cheap test named: the full 23->29 family."
6. (item 6) L2029-2031: "**The uniform order.** Nothing says which `m` makes `A_m` nilpotent and tight; ... the cover half is the only supplier."
Section 9.2, named constructs not built (L2033-2055)
7. (item 7) L2035-2037: "**The coverability spectrum `COV(M)`** ... Proposed at the end of round 17/19, never built." The same document at L1467-1468 says "`[BUILT in round 20: research/cov_sat.py ...; the harvest's NOT BUILT tag was stale.`" and at L1544 says "both named in the record and neither built". The three statements stand side by side.
8. (item 8) L2038-2040: "**The renewal factor** ... \"That single factor is the ENTIRE remaining gap between the rigorous exposure bound and sufficiency. I did not build it.\""
9. (item 9) L2041-2044: "**The counted occurrence census of every realised legal word by CRT enumeration at m41..m47** ... NAMED, NOT BUILT; it is what makes `F(M+q')` scan-free at the short-word steps, and what would decide the three failing `Phi` rows at m31."
10. (item 10) L2045-2049: "**Is `Ghat` computable below a scan?** The whole layered walk -- and therefore the anchor-235 floor -- reduces to that ONE object".
11. (item 11) L2050-2052: "**The phase-saturation ceiling of the PADDED alternation family** ... NAMED, NOT BUILT."
12. (item 12) L2053-2055: "**`c_q(g1,g2)` at the padded lag, and the full gap correlation function** ... \"bigger build, and where the complexity actually lives\", explicitly not built."
Section 9.3, open questions in words (L2057-2121)
13. (item 13) L2059-2063: "**Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?**"
14. (item 14) L2064-2066: "**Is there a statement \"the padded letter's flank envelope obeys a DIFFERENT law\", or is the padded letter simply where the literal analysis stops applying?** Named, unanswered."
15. (item 15) L2067-2068: "**Why does a record-size gap of a CRT word have only small neighbours?** Named as \"the part with no teeth in it at all\"."
16. (item 16) L2069-2071: "`spearman(L, n_0) = +0.311` ... an unstated statement about the OLD machine's gap histogram at multiples of `q'`. UNCLAIMED."
17. (item 17) L2072-2076: "**The residue law of the gap histogram and its machine-independent phase** ... UNEXPLAINED. And the residue law does NOT predict the holes."
18. (item 18) L2077-2079: "**Does the family-wide record law survive the ASYMMETRIC family** ...? ... Cheap at m11/m13, NOT RUN."
19. (item 19) L2080-2081: "**Is `d_0` the whole depth-2 story?** ... is `F_2 <= max(2 d_0, F + c)` for a small `c` on the family?"
20. (item 20) L2082-2084: "**The `{5,7}` admissibility cap at the corpus rungs** ... Named as the next step, UNCLAIMED."
21. (item 21) L2085-2088: "**Prove the onset law, or find its first failure.** The natural next test is 41->43".
22. (item 22) L2089-2091: "**The mechanism of the low-`F` outlier is OPEN** with three candidates dead; the effect is an INTERACTION spread over the whole tooth vector, not a main effect of any gear."
23. (item 23) L2092-2094: "**Does partial level 3 (triple moments on selected gear triples) certify `L = 25` at m19, and WHICH triple is the obstruction?** Named construct, not built."
24. (item 24) L2095-2097: "**A mod-4 lever** ... the two remaining candidates (a free `Z/4` action on a subset of configurations, or a pairing not induced by a map of `Z_P`) are untouched." (also L1035)
25. (item 25) L2098-2102: "**The first-moment transfer** ... what is missing is not a sharper inequality but an unconditional TRANSFER of that first moment ...
26. (item 26) L2103-2106: "**The query count / decision cost** ... the RATIO to that cap is unbounded and the count is strategy-dependent".
28. (item 28) L2110-2111: "**Whether `lim L0 = 32`** over all gears (the 32-cap) -- ... run only through gear 23." (also L245-247 "nobody has run it")
29. (item 29) L2112-2115: "**Uniformity of the near-top word grammar** -- named as \"the one open piece\" of a machine-independent `alpha_1`; never closed."
31. (item 31) L2119-2121: "**Identifying a factor-restriction mechanism that is neither order-type nor congruence-type** -- or showing the two types are exhaustive". Section 9.4, formalisation gaps (L2123-2155)
32. (item 32) L2125-2127: record law derived in the kernel from the walk.
33. (item 33) L2128-2129: "**The depth-sum identity's kernel GLUE**".
34. (item 34) L2130-2132: "**The generator's soundness bridge above 11->13**".
35. (item 35) L2133-2135: "**`Census29P` / `Census31P` are one-period claims and will not be kernel-checked**".
36. (item 36) L2136-2137: "**The (A) word-list ENUMERATION as a kernel object** -- currently computed, not checked; proposed as a target and not executed."
37. (item 37) L2138-2140: "**`F_2(59) <= 173` carries a span condition** ... the upper half needs `F(61)`, which the project does not own".
38. (item 38) L2141-2143: "**The mirror lever where it pays** ... at machine 29 the base case `opSeq(N-1)` is not reachable by a walk".
39. (item 39) L2144-2147: "**Formalising the spectrum `F_j` / per-`J` runs** -- assessed and deliberately NOT built (\"formalising `F_j` would formalise a route already known not to close (D)\")".
40. (item 40) L2148-2150: "**The `n > 3` gear inclusion-exclusion** ... nothing conceptually new, deferred."
41. (item 41) L2151-2152: "**The quantitative half of the `g = 2` uniqueness theorem** ... PRICED, NOT FORMALISED."
42. (item 42) L2153-2155: "**The exponential-witness construction** -- stated but not machine-checked". Section 9.5, computations named and not run (L2157-2197)
43. (item 43) L2159-2160: exact m41 4-tuple census "the remaining paid population is 711,279 reverse classes".
44. (item 44) L2161-2163: "**`F(2,53)` / `F(2,59)`** -- named as the decisive measurement and never completed ... Every strategic choice in the growth-law question depends on it."
45. (item 45) L2164-2166: "**The `y = 19` decision for Ziller-Morack Conjecture 6** -- honest status UNDECIDED".
46. (item 46) L2167-2168: "**The `k_win >= 4` hunt at machines 31, 37, 41** -- running at filing, outcome not on record."
47. (item 47) L2169-2170: "**The `L = 15` saturated-run hunt** -- never landed; last status 69.5%".
48. (item 48) L2171-2172: "**The 31->37 site-residue histogram over the full 3.34e10 period** -- still running at write-up, no result reported later."
50. (item 50) L2176-2177: "**Extending the AP lemma to gear 7** (\"do SIX openings in `q'`-AP become forbidden?\") -- offered at round 16; no round reports it."
51. (item 51) L2178-2179: "**The medium-medium adjacency question for `alpha_1`** ... never reported as closed."
53. (item 53) L2182-2184: "**The 37->41 and 41->43 next-step padded tests** -- priced but not run; confirming that their winners are literal would show the padded tier is intermittent rather than growing."
54. (item 54) L2185-2187: "**The falsification criteria (a)-(e) for the `k_max` census** ... filed, not resolved."
55. (item 55) L2188-2189: "**The closed form for the multiplicity growth `S_pair/n2`** -- no closed form fitted ...; never returned to."
56. (item 56) L2190-2192: "**The layer-band descent** -- STOPPED after one page at limit event T1, and flagged as an UNEXAMINED MACHINE EVENT: the thinnest bands sit exactly at twin endpoints, \"so far treated only as an obstacle; uninterrogated as a mechanism\"." (Compare closing 174, L1878-1880, where the same observation is closed as "EXACT BUT TRIVIAL ... a DENSITY ARTEFACT".)
57. (item 57) L2193-2195: "**`add_gear` iterating on its own** -- it does not iterate, because computing `F` two gears ahead needs the new gap WORD rather than its maximum".
58. (item 58) L2196-2197: "**Reflection pairing and window-and-divisor lockstep** -- two routes named \"worth trying next\" in the twin-prime-program and never returned to under those names."
Section 9.6, absences (L2199-2212)
59. L2201-2205: "**No matrix or transfer-matrix formulation of the machine exists** anywhere in the archive or the early design documents."
60. L2206-2208: "**No gear-order sorting rule exists.**"
61. L2209-2210: "The words CORRIDOR and LITERAL CAP do not appear in the early design documents at all".
62. L2211-2212: "The lateral archive file has NO ROUND 19; the constructor file has NO ROUND 7 ...; the mechanic file ends at ROUND 17."
Loose ends stated in sections 0-8 and not listed in section 9
63. L230-236: the harvest disagreement on the completeness lemma (`n <= 5` against `n <= 3`) is printed and not resolved.
66. L570-571: "To collect the saving the kernel needs the opening LIST as an object."
67. L620: "`FS_max` is the sole open input."
68. L778-779: "Prediction on record: `F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` have non-legal middles." No outcome is given.
69. L798-799: "`c_A = 4` is a LITERAL-letter constant, so that closure is conditional on the open padded case."
70. L834-835: "`(35,71,35)` undecided at 6e7 nodes".
72. L875: "m41..m47 rows labelled PROXY".
73. L887-888: Kleene identity "is not kernel-checked".
74. L897-899: "The CONVERSE is not formalised, and a potential valid at every machine at once is not known".
75. L965-966: "The upper side `F' - F_2` is the whole content."
76. L1044: the mirror counting half "instantiated only at m11."
77. L1116-1117: "The open link is the per-step statement itself".
78. L1150-1155: "Two binnings are on record and they report different minima, so both are printed ... The two agree in kind, not in bin structure."
79. L1192: "8/10 gates" (the two gates that did not pass are not named).
80. L1232-1233: "no formula collapsing the recursion has been found."
81. L1355: "it explains the SIGN, not the size."
83. L1421: "the m19 SDP verdicts are numerical and flagged".
84. L1470: "no upper bound past m41."
85. L1483-1484: "What it is checked against still carries a fitted constant `lambda`."
86. L1663-1664: "any earlier use of an individual `Q_j` from that table must be re-checked."
87. L1724-1725: the closed form `c_5 c_7` accounts "for about a quarter of what was called noise" (the rest is not accounted for in the text).
88. L1804-1805: "Only the recursion form, intersected with the transfer's own emissions, survives."
89. L1935-1936: "At most one of the two is true." (which is not said)
90. L1959: "no corridor CAP on `F_2 - F` was found."
