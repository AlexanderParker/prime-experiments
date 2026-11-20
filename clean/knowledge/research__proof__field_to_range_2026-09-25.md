# research/proof/field_to_range_2026-09-25.md

## Objects

- [4.a.1] Copy and M: "Copy j = (30j−1, 30j+1), and M = M_q = q#/30" (L6).
- [4.a.2] Survivors: "S_q = {j : gcd(900j²−1, M) = 1}" (L7).
- [4.a.3] Upper set: "U_q = the primes in (q, isqrt(q#)], and g_max = max U_q" (L8).
- [4.a.4] Acting: "Gear g acts on copy j iff g² ≤ 30j+1" (L9).
- [4.a.5] Teeth: "a_g = 30⁻¹ mod g; t_g = 15⁻¹ = 2a_g mod g; σ_g = m_g = min(t_g, g−t_g)" (L10).
- [4.a.7] "T = the lower legs of revealed copies, i.e. p ≡ 29 (mod 30) with p and p+2 prime" (L12). (The symbol T is also used as T(s) in the height split, L548, and as the striker set T(s_i), L452.)
- [4.a.9] T-rule: "a composite has a prime factor at or below its square root. The range map (3.8) lists these as its consequences: acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime; below-square strikes are redundant" (L14).
- [4.a.10] Field-to-range dictionary: "Copy j is column 5j"; "Gear g ≥ 7 strikes copy j iff j ≡ ±a_g (mod g)"; "A column distance m = 5D becomes a copy distance D"; "Gear 5 is in the lower set and never strikes a copy" (L107-112).
- [4.a.11] Kernel definitions: "StrikesBy p n := p | 6n−1 ∨ p | 6n+1. TwinCentre s := 6 | s ∧ (s−1) and (s+1) are prime. Struck q n := ∃ p prime with 5 ≤ p ≤ q striking n. Gear q p := p is prime ∧ 5 ≤ p ≤ q" (L125); "Kill q u x := x ≡ ±u (mod q) and 4u < q" (L187); "Rung s s′ := TwinCentre s′ ∧ (s−1)² < s′−1 ∧ s′+1 < (s+1)²" (L205).
- [4.a.12] TB(q): "TB(q) ⇔ every j ∈ [1, M_q) has P(j) ≤ q or P(j)² ≤ 30j+1" (L240).
- [4.a.13] Striker set Str_{U_q}(j), ActStr, Home (L245, L297).
- [4.a.14] F_g (set): "F_g = {j : P(j) = g, j not a home copy of g}" (L259). The same symbol is a number at L355: "F_g = min(a_g, g−a_g) = (m·g ± 1)/30".
- [4.a.16] V1 model: "legs 30j±1, gears U_q, cutoff H_q"; representative heights "h(r) = min{j ≡ r (mod M) : q′ | 900j²−1, q′² ≤ 30j+1}"; blame "b ≡ q′", conditions F1–F3 (L267-270). V2: "B = 30 + q#·t ..." (L272-274).
- [4.a.17] Range(q), C_q^act, C_q^free: "Range(q) ⇔ 0 ∉ C_q^act"; "some range survivor has both legs prime" (L307-309); free covers (L317-322).
- [4.a.18] R0, R = R(q; g_1), G_1, G_2, S_σ: "R(q; g_1) = max(R0, the spans of maximal chains of consecutive survivors in g_1's acting teeth)" (L333-335, table L338-344).
- [4.a.19] κ_g: "σ_g = (κ_g·g ± 1)/15, with κ = 1, 2, 4, 7 for g ≡ ±1, ±7, ±11, ±13 (mod 30)" (L377).
- [4.a.20] Comb count c_g(W) (L384); copy E2 record R(g,h) (L386).
- [4.a.21] Γ_q(k) and E_q: "E_q = {g ∈ (q, √q#] : σ_g ≤ Γ_q(4)}" (L393); values of Γ_q(3,4,5) (L410); "j*(S) = ((15S+1)²−1)/30" (L395).
- [4.a.22] Γ_k(i), D_g(i), Δ_k^±: "D_g(i) = max{k : g | Γ_k(i)}, with Γ_k(i) = gcd(30s_i+1, Δ_k⁺)·gcd(30s_i−1, Δ_k⁻) and Δ_k^± = gcd over m < k of P_m(15P_m ∓ 1)" (L444).
- [4.a.23] T(s_i), A(s_i): striker and acting-striker sets of consecutive survivors (L452-453).
- [4.a.24] Nodes: "V_q = T ∩ (q, q#−2]" (L484); "V_q = L_q ⊔ W_q, so Leaf(q) ⇔ L_q = W_q = ∅" (L507); Good(s), NS, NC, RANGE, Reach (L490-497). (The symbol L_q is also the lower gear set in "acting gears of L_q + U_q", L311, L315, L598, and a count "L_q = 0, 1, 3, 10, 26, 93", L35.)
- [4.a.25] M*_29: "With gears 7..29 plus every prime in (29, 29#) except 59 and 61, and acting dropped, the machine spares exactly copy 2" (L505).
- [4.a.26] E(k) and hper: "E(k) = 'no acting gear of G = 7..isqrt(q#) strikes k', and P = the product of G" (L539).
- [4.a.27] d*: "d* = min{d odd : gcd(225d²−1, M) = 1}" (L557).
- [4.a.28] c*: "c* = 10⁻¹ mod M" (L94); copy antipode "(M+1)/2 and its partner (M−1)/2" (L93).
- [4.a.29] Total blame map: "Which acting-based statement forbids a total blame map on the range?" (L636); "The blame b ≡ q′ is total and satisfies F1–F3" (L269).

## Laws, each with its status

Verification run (section 0; "Every check below had 0 failures unless a result says otherwise", L25):
- [4.b.1] Lean sources: "All 85 named theorems and defs were found in the cited files"; "0 `sorry` tokens in code in the 16 Ladder*/Mirror/Periodic/TwoTeeth/MergeLaw/AnchorChain files and the 7 Range*.lean files"; "The Lean was not rebuilt" (L28-30).
- [4.b.2] "Survivors: 4, 44, 494, 7424, 126224 at q = 7..19, and 2650724 at q = 23. Each equals prod(g−2) − 1" (L33); revealed copies "4, 19, 152, 1517, 19017 ... 298408"; "L_q = 0, 1, 3, 10, 26, 93 at q = 7..23" (L34-35).
- [4.b.3] "The survivor palindrome j ↔ M−j holds at q = 7..23" (L36).
- [4.b.5] "The acting and acting-free patterns of all gears 7..isqrt(q#) differ exactly on the twin copies with 30j−1 ≤ isqrt(q#): 0, 1, 3, 10, 26 copies. No copy is acting-struck but acting-free unstruck" (L40); "Revealed under acting = both legs prime. The acting-dropped spared set = W_q"; "The acting-deleted survivors are exactly the survivors with a composite leg" (L41-42).
- [4.b.6] "E1 analogue: an upper gear that strikes consecutive survivors at gap d divides d(225d²−1)" (L45).
- [4.b.7] Run records over the whole range "identical with and without acting": one upper gear 0, 2, 2, 2, 2; two 0, 3, 4, 4, 4; three 0, 4, 5, 5, not run (q = 7..19) (L46-52); witnesses L54.
- [4.b.8] "Central survivor pairs: (2,5), (36,41), (498,503), (8506,8511), (161656,161667). Each central gap equals d* = 3, 5, 5, 5, 11" (L57).
- [4.b.9] "The three-term shared-striker law holds for every s in [1, M/2)" (L58). "V1: every class has a lap k with q' | 900j²−1 and q'² ≤ 30j+1. The maximum k is 6, 6, 12, 16, 16" (L59).
- [4.b.10] "Γ_2 law, parts (a) and (b), holds on every consecutive survivor pair. Doubled incidences: 2, 14, 214, 3282" (L62). "Lift law ...: 0 failures in 3388, 41800, 150200 and 632200 tests" (L63).
- [4.b.11] "Acting-dropped overlap, first differences": 29, 59, 179, 809 (L65-69).
- [4.b.12] "Tooth and κ law: 2259 primes 7..20000"; "15σ_g = g−1 holds at 275 gears, all ≡ 1 (mod 30)"; "Pair law: primes 7..400"; "Copy E2 formula R(g,h): 351 pairs of gears 7..113. Values: 2 in 276 pairs, 3 in 72, 4 in 3"; "Alternating covers mod 899: 29-first at 463, 31-first at 433"; "F_g law: 78495 primes 7..10⁶" (L72-77).
- [4.b.13] "C_7^free: the best cover over all 143 phases is 3 of 4"; "q = 11 phase c: the uncovered set is {2, 27}, and −kM ≡ c_g (mod g) for k = 22370436767022" (L80-81).
- [4.b.14] "(1197, 1213; 241): 1197 and 1213 are consecutive survivors at q = 107, 109, 113, 127, 131, 137 and 139 ... The legs are 35909 = 149·241, 35911 (prime), 36389 (prime) and 36391 = 151·241, with 241² = 58081" (L82-85).
- [4.b.15] Nodes at 29#: "6469692419, 6469692809 and 6469693079 are twin lower legs. There is no twin copy in (6469693079, 6469694039) and none in (6469694039, 6469694969)" (L88-90).
- [4.b.16] "The copy antipode (M+1)/2 and its partner (M−1)/2 have exactly one machine striker, 7, at every q = 7..113"; c* "revealed: 5 (q = 7) and 54 (q = 11); deleted: 901 ..., 11912 ..., 96997 ... and 743643" (L93-96).
- [4.b.17] "Copy M−1 is deleted by an acting upper gear at q = 11..23"; "There are 20 {59,61}-smooth numbers in (1, 29#]. The only pair at distance 2 is (59, 61)" (L99-100).
The kernel holds only five_consecutive and four_consecutive"; "Three-gear records: exhaustion over the first eight gears"; "E3′ exact recursion: the draft table marks it PROVED, but its text says 'verified 7..23'"; "E5: elementary, with no kernel entry"; "Residue collapse: exact by CRT; the census was verified at 11→13 and 13→17"; "AlmostAll and ShortInterval contain twin counts (flagged)"; "Excluded as single-machine certificates: mirror_exposed11/29, antipode_exposed11/29, periods_odd, LadderCertificate and LadderPratt" (L115-121).
- [4.b.19] G1 kernel (LadderWidening, LadderCovering, LadderDepth): widening_member, widening (Lemma B), twin_column_strikers, twin_slot_persists, prime_of_unstruck_member (Lemma A), leaf_is_sieve_data, each with its statement (L127-132).
- [4.b.20] G1 draft statements: E5 origin square lemma "(elementary; no kernel entry; verified for 75 consecutive pairs to q′ = 400)"; window conservation "T(q′) = T(q) − [q′+2 prime] + N(q², q′²]"; C2; C3; C4; self-similarity (L133-141).
- [4.b.21] G2 kernel: struck_periodic, tooth_of_class, align_single_hole, not_maxGapBelow_of_single_hole (LadderWidening); holes_in_covered_run, thin_band E4e (LadderFields); copy_phase, phase_bijective, hop_iter (AnchorChain); newgap_le, newgap_le_step (MergeLaw); exists_unstruck (LadderCovering) (L146-156).
- [4.b.22] G2 draft statements: E3, E3′, E4c, E4d, residue collapse, E4f (L159-164).
- [4.b.23] G3 kernel (LadderFields unless marked): no_adjacent E1, strike_two ("p strikes n and n+2 ⇒ p ∈ {5, 7}"), alternating_case, five_consecutive E2a, four_consecutive E2b, neighbour_of_hit (AnchorChain), class_count, gear_count (L169-176). Draft: E2 exact; three-gear records "6, 5, 4 or 3 by the tooth-distance multiset; F({5,7,g}) = 6" (L179-180).
- [4.b.24] G4: C1 and C5 (kernel struck_classes, invSix_spec); strike_distance, strike_distance_ge (LadderFields); TwoTeeth: kill_spacing, next_kill_of_lo / next_kill_of_hi, kill_period ("three consecutive kills span exactly q"), spacing_from_lo / spacing_from_hi, kills_gap_ge, fuel_span_cap, fuel_le; AnchorChain: teeth_eq_phase, chain_law ("a common phase exists ↔ y−x ∈ {0, ±d}"), no_two_up / no_two_down; MergeLaw: interior_gap_mod, floor_of_mod (L184-200).
- [4.b.25] G5 kernel files: LadderDichotomy (Good, NoConsecutiveLeaves, NoSingleRung, good_step, chainHyp_of_dichotomy, depthHyp_of_dichotomy, twins_unbounded_of_dichotomy, good_six); LadderDepth; LadderInfinite ("Depth.bound (s+1 ≤ 8^(2^k)) and infinite_iff_depthHyp"); LadderAlmostAll ("chainHyp_of_almostAll (a count hypothesis, flagged)"); LadderShortInterval; LadderProduct; LadderRegion (L205-211).
- [4.b.26] G6: D1 "(§4, CRT)"; Periodic: next_shift, op_shift, index_reduce, gap_mod; Mirror: mirror_gear, antipode_open, self_mirror_unique, even_card_involution, window_count_even, none_of_at_most_one; LadderEuclid: lower_member_rough, lower_member_rough_upto, upper_member_iff (L215-231). Standing range forms (section 2):
- [4.b.27] G1.1 TB formula: "PROVED; 0 mismatches at q = 7..23; TB(q) false at q = 7..23"; two set forms; "Negation: some j ∈ [1, M) has P(j) > max(q, √(30j+1)). This holds exactly at the revealed range copies, so the negation is the range statement at q" (L239-243).
- [4.b.28] G1.2 Row 3: PROVED; q = 7..23: "A survivor j ∈ [1, M) is revealed ⇔ Str_{U_q}(j) ⊆ {30j±1}" (L244-246).
- [4.b.29] G1.3 Row 1, shadowing (W1): PROVED; tallies at q = 7..23 "home strikes 0, 2, 6, 21, 65, 266; shadowed strikes 0, 7, 92, 1173, 16238, 288945" (L247-249).
- [4.b.31] G1.5 Row 4, persistence (W2): "PROVED; 15 pairs in {7..23}" (L251).
- [4.b.32] G1.6 Row 6: "Survivors with 30j+1 ≤ q² are revealed (q = 7..23)" (no status word) (L252).
- [4.b.33] G1.7 Row 7, region law (W3): PROVED: "revealed ⇔ P(j)² > 30j+1"; "In the stratum 30j+1 ≤ q′², the only non-revealed survivor is j = (q′²−1)/30, when q′² ≡ 1 (mod 30) and q′²−2 is prime. Instances: j = 12 at q = 17 (361 = 19²) and j = 28 at q = 23 (841 = 29²)" (L253-255).
- [4.b.34] G1.8 Row 9, conservation on the range: PROVED: "Inside the old range, q′ strikes survivors of q only by acting, except at its home copy"; "At 23→29, R(29) ∩ [1, M_23) = R(23) \ {1}" (L256-258).
- [4.b.35] G1.9 Row 11: PROVED: "Non-revealed survivors = ⊔_{g∈U_q} F_g ... g acts on every member of F_g" (L259).
- [4.b.36] G1.10 Row 10: per-leg acting thresholds; "A two-factor leg g·r with g ≤ r is acted on only by g" (no status word) (L260-262).
- [4.b.38] G1.12 Row 13, V1: "PROVED; exists for every q ≥ 7"; "The blame b ≡ q′ is total and satisfies F1–F3. Maximum laps: 6, 6, 12, 16, 16, 23 at q = 7..23" (L266-270).
- [4.b.39] G1.13 Row 14, repaired V2: PROVED; "Existence for every q ≥ 7 follows by Dirichlet" (L271-274).
- [4.b.40] G1.14 Row 15, repaired: PROVED: "TB(q) ⇔ no j ∈ [1, M) with 30j−1 > q has both legs prime" (L275-277).
- [4.b.41] G1.15 Row 16: "MEASURED, flagged": "Every leg shape (30j+a, 30j+b) with d ≤ 60 has a revealed survivor at q = 7, 11, 13" (L278).
- [4.b.42] G1 joint redundancy: "PROVED; holds in U": "S_q ∩ ⋃_{i≤k} Str(g_i) = S_q ∩ (⋃_{i≤k} ActStr(g_i) ∪ Home(g_1..g_k))"; "At most one non-acting striker per leg" (L295-300).
- [4.b.43] G2.1 Formula (1) and acting localisation (3): "PROVED; q = 7..23": "Range(q) ⇔ 0 ∉ C_q^act" (L306-309).
- [4.b.44] G2.2 Formula (2): PROVED: "the translate kM + [1, M−1] is fully deleted by acting gears of L_q + U_q ⇔ (−kM mod g)_g ∈ C_q^free. The map k ↦ (−kM mod g)_g is bijective mod prod(U_q)" (L310-313).
- [4.b.45] G2.3 Item (19), joint form: "PROVED; q = 7..23" (L314-316).
- [4.b.46] G2.4 Free covers: "C_7^free = ∅, by exhaustion of 143 phases"; "C_11^free = ∅, by exhaustive branch-and-bound and by HiGHS. The largest cover is 42 of 44 ... which leaves {2, 27} uncovered"; "Emptiness of C^free is sufficient for Range(q), not necessary" (L317-322).
- [4.b.47] G2.5: "Acting deletion persists upward by multiples of P. g_max² ≤ 30M at every q" (L323-325).
- [4.b.48] G2.6: "(4) is definitional. (11): the g / 2 / 1 / 0 translate classification. (13) is CRT. (12): the class distance is (15g)⁻¹ mod p (8184 tests at q = 13)" (L326-330).
- [4.b.49] G2.7 covered-run items: "(6) holes ≤ 2⌈L/g_1⌉ on a covered run: PROVED; counting, flagged. (7) R(q; g_1) = max(R0, ...): PROVED. (8), upper half, R ≤ G_{2⌈R/g_1⌉}: PROVED by the tooth count (counting, flagged). R ≤ G_2 is measured at q = 7..23. (10) S_σ ≥ R: PROVED"; table R0, R, longest run, G1, G2 at q = 7..23 (L331-344).
- [4.b.50] G2.8 E4c origin form: "PROVED where D < g": "g | s+s′, D ≡ ±t_g (mod g), D ≥ σ_g and g ≤ 30D+2. A same-leg pair forces g | D. There were 0 same-leg pairs at q = 11..23" (L346-349).
- [4.b.51] G2.9 Alternating tooth-class instances: MEASURED (q = 17 survivors 1735, 1736, 1737, 1741; q = 23 survivors 27322, 27326, 27327, 27330) (L350-353).
- [4.b.52] G2.10 Item (17): "PROVED; primes to 10⁶": "F_g = min(a_g, g−a_g) = (m·g ± 1)/30 ... 4F_g ≤ g ⇔ m ∈ {1, 7}" (L354-356).
- [4.b.53] G2.11 Item (16): "hop_iter applies on the range. newgap_le's hteeth survives restricting kap to acting strikes" (L357). G2.12 aligning instance at q = 7 (L358-360).
- [4.b.54] G3.1 Tooth law: "PROVED; 2259 gears to 20000" (L376-378).
- [4.b.55] G3.2 Pair law and cofactor law: PROVED: "For 0 < D < g: g strikes j and j+D ⇔ D ∈ {σ_g, g−σ_g} ... Both strikes act ⇔ h ≥ g. The gears at copy distance D ≤ 4 are {7, 11, 23, 29, 31, 59, 61}" (L379-383).
- [4.b.56] G3.3 Comb count: PROVED (L384).
- [4.b.57] G3.4 Copy E2 record: PROVED: "R(g,h) = 2 + [{g,h} ∩ {7, 29, 31} ≠ ∅] + [{g,h} ∈ {{7,11}, {7,23}, {29,31}}]. Checked on 946 pairs of gears 7..211"; triples "560 triples of gears 7..67 give record 3 in 165 triples, 4 in 218, 5 in 155 and 6 in 22" (L385-388).
- [4.b.58] G3.5 Alternating classes: PROVED: "Among gear pairs 7..211, only (29, 31) gives an alternating cover" (L389-391).
- [4.b.59] G3.6 Four-runs: PROVED (cases 1 and 2) (L392-394).
- [4.b.60] G3.7 Repaired (13): PROVED (L395-397).
- [4.b.61] G3.8 Revealed with and without acting: PROVED: "Without acting: revealed ⇔ both legs prime and both > √q#. The differences are 1, 3, 10, 26, 93, 332 at q = 11..29" (L398-401).
- [4.b.62] G3.9 Partial status: "The survivor form of five_consecutive is proved only where Γ_q(5) < q′ (q = 11, 13). The one-gear bound 'no 3 consecutive survivors' is proved only where Γ_q(3) < q′ (q = 11..23)" (L402-404).
- [4.b.63] G3.10 Capacity: "PROVED; counting, flagged" (L405).
- [4.b.64] G3.11 "Measured, identical with and without acting": two gears "3, 4, 4, 4, 4, 4 at q = 11..29"; one gear "2 at q = 11..29"; three gears "4, 5, 5, 6 at q = 11..19 (exhaustive); 6 at q = 23 (acting only)"; Γ_q(3,4,5); "No two-gear 5-run at q = 11..29" (L406-411).
- [4.b.65] G4.1 Centre law: PROVED (L429).
- [4.b.66] G4.2 Tooth sets: PROVED: "Teeth 1 apart occur only at g = 7, and 2 apart only at g = 29, 31. Survivors: 71569574 at q = 29 and 2075517674 at q = 31" (L430-434).
- [4.b.67] G4.3 Spacing, corrected: PROVED: "Any three g-struck copies span ≥ g. On the copy line, three consecutive teeth span exactly g" (L435-438).
- [4.b.68] G4.4 chain laws on the range (teeth_eq_phase, chain_law "apply verbatim with u = a_g and d = 2a_g") (L439). G4.5 Interior gaps: "PROVED by the direct residue argument" (L440-442).
- [4.b.69] G4.6 Γ_k formula: PROVED; "Γ_2 incidences: 0, 2, 14, 214, 3282, 49273 at q = 7..23; 954764 at q = 29; 17261126 at q = 31. Γ_3 = 0 at q = 7..31. Realised depth is 0 at q = 7 and 2 at q = 11..31" (L443-446).
- [4.b.70] G4.7 Bounds: PROVED: "D_g ≥ 2 ⇒ g ≤ 15F_1 + 1. D_g ≥ 3 ⇒ g ≤ min(F_2, (15F_1+1)/8). m_g ≤ (7g+1)/15" (L447-450).
- [4.b.71] G4.8 (16′): "(a)–(d) PROVED; (e) MEASURED": "(e) The unrestricted equality T∩T = A∩A holds at every i for q = 7..31" (L451-456).
- [4.b.72] G4.9 Onset: PROVED: "Acting on the first member of a chain gives acting on every later member. Coincidence holds above (15F_1+1)². There are 0 non-acting doubled pairs at q = 7..31 (measured)" (L457-460).
- [4.b.73] G4.10 "Mirror law and 'the only common centre is copy 0': PROVED" (L461).
- [4.b.74] G4.11 (14) lift law for the new gear q′: PROVED: "q′ doubles exactly one lift when 225G² ≡ 1 (mod q′), and two lifts when q′ | G" (L462-464).
- [4.b.75] G4.12 (15) doubled-pair decomposition: PROVED (L466-468).
- [4.b.76] G4.13 Per-gear minima: "MEASURED count": "every upper gear strikes a survivor at q = 11..23; the minima are 1, 5, 21, 76, 350" (L469).
- [4.b.77] G5.1 Node identity: "PROVED; elementwise at q = 7..29": "V_q = T ∩ (q, q#−2]" (L484).
RANGE ⇔ all good ⇔ Reach from 29 is unbounded; NS ⇒ NC; leaf_iff_terminal; Reach is an initial segment; not_parent_unique; no_node_region_17" (L489-497).
- [4.b.81] G5.5 Row 8, corrected: MEASURED: "NS holds at all 6,155,198 nodes ≤ 29#−2" (L502-504).
- [4.b.83] G5.10 Counts table: MEASURED |V|, |L|, |W| at q = 7..29; "|V_29| is odd" (L513-525).
- [4.b.85] G6.2 Three-term mirror striker law: "PROVED; q = 7..19 here"; "Height split: T(s)² + T(M−s)² = q# + 2" (L545-548).
- [4.b.86] G6.3 Range copies: PROVED: "Range(q) ⇔ some survivor in [1, M−1] is revealed" (L549-551).
- [4.b.87] G6.4 Lift law: PROVED: "g ∈ U strikes s + kM ⇔ k ≡ −s·M⁻¹ ± (q#)⁻¹ (mod g). g acts on s + kM ⇔ k ≥ 1 or g² ≤ 30s+1" (L552-554). G6.5 pointwise discrepancy "all in lift 0" (L555).
- [4.b.88] G6.6 Coincidence law: PROVED (L556). G6.7 Palindrome: PROVED: central gap = d* = 3, 5, 5, 5, 11, 11 at q = 7..23 (L557).
- [4.b.89] G6.8 Mirror pairs: PROVED: "Range(q) ⇔ some mirror pair of survivors is not doubly deleted" (L558-560). G6.9 Antipodes: PROVED (L561-563). G6.10 Involution lemma: PROVED: "Mirror non-invariance of 'revealed' is shown by instance at q = 11..23" (L564).
- [4.b.90] Section 3 status: "Every item above uses acting only through the T-rule or its listed consequences (acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime), or as a pointwise height inequality"; "No standing statement in any group forbids a total blame map"; "G1 row 12 (ii) and rows 4 and 9 do not use acting essentially" (L628-632).

## Regularities whose mechanism is open

- [4.c.1] Run records "identical with and without acting" (L46); G3.11 "Measured, identical with and without acting" (L406). (Repaired (13), L395-397, is a proved statement about the least number of covering gears with and without acting above j*(S); the measured identity of the records is listed separately.)
- [4.c.2] "No two-gear 5-run at q = 11..29" (L411); two-gear record 4 at q = 13..29 (L407). Open from q = 17 on (L647).
- [4.c.3] "R ≤ G_2 is measured at q = 7..23" (L334).
- [4.c.4] "There were 0 same-leg pairs at q = 11..23" (L349).
- [4.c.5] "Γ_3 = 0 at q = 7..31. Realised depth is 0 at q = 7 and 2 at q = 11..31" (L446).
- [4.c.7] "There are 0 non-acting doubled pairs at q = 7..31 (measured)" (L460).
- [4.c.8] "With raw strikes, every upper gear strikes a survivor at q = 11..23; the minima are 1, 5, 21, 76, 350" (L469).
- [4.c.9] "Copy M−1 is deleted by an acting upper gear at q = 11..23" (L99).
- [4.c.10] "Every leg shape (30j+a, 30j+b) with d ≤ 60 has a revealed survivor at q = 7, 11, 13" (L278), MEASURED, flagged.
- [4.c.11] "NS holds at all 6,155,198 nodes ≤ 29#−2" (L504).
- [4.c.12] "Across all s in [1, M/2) at q = 7..19, b(s) = b(M−s) occurs 0, 0, 0, 255 and 1982 times" (L575), listed "Unresolved".
- [4.c.13] V1 "Maximum laps: 6, 6, 12, 16, 16, 23 at q = 7..23" (L270).
- [4.c.14] "TB(q) false at q = 7..23" (L239), i.e. the range statement holds at every machine tested.

## Construction arguments

- [4.g.1] T-rule (L14): "a composite has a prime factor at or below its square root", with consequences "acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime; below-square strikes are redundant".
- [4.g.2] E5 and window conservation as carried (L134-137): "q′ fills at most one hole of machine q in its window, and that hole was never a twin slot"; "Structurally, the only slot a machine loses is (q′, q′+2), and every slot gained is a new twin at the top." No continuation in this record ("no kernel entry").
- [4.g.3] D1 (L215): "each joint period of a finite gear set contains exactly prod(g−2) ≥ 1 unstruck columns."
- [4.g.4] Shadowing W1 (L248): "Take a survivor j, a leg L and g ∈ U_q with g | L and L < g². Then L = g, or h = lpf(L) satisfies q < h < g and h² ≤ 30j+1." Completed (PROVED).
- [4.g.6] Row 9 (L257): "Inside the old range, q′ strikes survivors of q only by acting, except at its home copy." Completed (PROVED).
- [4.g.7] Row 10 (L262): "A two-factor leg g·r with g ≤ r is acted on only by g."
- [4.g.8] Joint redundancy (L295-300): strikes of the upper gears on survivors equal acting strikes plus home copies; "At most one non-acting striker per leg." Completed (PROVED; holds in U).
- [4.g.9] Formula (2) (L311, L597): "acting is complete at k ≥ 1, since g_max² < 30kM"; the translate is fully deleted iff its phase vector is a free cover.
- [4.g.11] Spacing (L436-438): "Consecutive g-struck survivors differ by ≡ 0 (same leg) or ±t_g ... Any three g-struck copies span ≥ g." Completed (PROVED).
- [4.g.12] Onset (L458): "Acting on the first member of a chain gives acting on every later member." Completed (PROVED).
- [4.g.13] Non-periodicity (L544): "Revealed has no period: copy j + pP has lower leg p(1+30P)." Completed.
- [4.g.14] Height split (L548): "T(s)² + T(M−s)² = q# + 2. A gear with g² ≤ (q#+2)/2 acts on at least one member; a gear with g² > (q#+2)/2 acts on at most one."
- [4.g.15] Acting in G4 (L607): "Acting enters only as the per-gear onset g² ≤ 30s_i+1, applied on top of tooth-set facts that hold with acting dropped". Stops there (section 3 is a listing).
- [4.g.16] Mirror pairs (L559-560): "Single-gear deletion needs g | q# ∓ 2 with g² ≤ 30s+1. Range(q) ⇔ some mirror pair of survivors is not doubly deleted."

## The owner's words

none. (The only mention of the owner is L465: "Tower flag, left to the owner: this reads the range of q′ as q′ periods of machine q", a flag raised for the owner, not the owner's words; listed under f.)

## Open leads

Section 4, "Open (open questions)":
Which acting-based statement forbids a total blame map on the range?" (L636).
- [4.f.2] G1: "Does a variant with legs of size about 30j, real thresholds, cutoff √q# and least-residue heights admit a total blame for some q? None was found for shapes with d ≤ 60 at q ≤ 13" (L639).
- [4.f.3] G2: "Is C_13^free empty? Is C_q^free empty for every q?" (L642-643).
- [4.f.4] G2: "Is there an origin-phase many-gear form of the covered-run laws? None was produced" (L644).
- [4.f.5] G2: "What rule gives the positions of the two-gear alternations?" (L645).
- [4.f.6] G3: "Can two upper gears strike 5 or more consecutive survivors for some q? This is open from q = 17 on" (L647); "Is there a k-gear bound in k alone?" (L648); "Does Case 2 of the four-runs need a gear striking 3 of the 4? UNRESOLVED" (L649).
- [4.f.7] G4: "Does the census admit depth 3 at larger q, and is such a window realised?" (L651); "What law governs the realised centre residues (s_i + s_{i+1}) mod g?" (L652); "Is there a survivor form of 'no blind gears' for any q?" (L653).
- [4.f.8] G5: "NS and NC" (L655); "Is there an involution preserving the revealed copies?" (L656); "A structural link between L_q and W_q was not attempted" (L657).
- [4.f.9] G6: "Body (12)" (L659; also "Unresolved. Body (12)", L575); "Is there a non-affine map pairing the survivors so that no pair is doubly deleted?" (L660); "What law decides the status of c*?" (L661); "How are the deleting gears distributed on doubly-deleted mirror pairs?" (L662).
- [4.f.10] L465: "Tower flag, left to the owner: this reads the range of q′ as q′ periods of machine q." Nothing later in the document. Section 5, "Unfinished computations":
- [4.f.11] G1: "Row 12 (ii) was checked literally only to q = 19. q = 29 (about 2·10⁸ copies) was not run. The shape search was not run for larger q or d. No Lean entries exist for rows 2, 3, 9, 11–15 or E5" (L667-669).
- [4.f.12] G2: "q = 13 free cover: HiGHS reached its 230 s limit, and the DFS prefix [1, 300] was not decided within 150,000 nodes. q ≥ 17 was not attempted. The offset-2 and offset-3 column forms were not rerun. No Lean for acting-complete, the E4c origin form, the phase bijection, phase to height, or acting localisation" (L672-675).
- [4.f.13] G3: "The 5-run search at q ≥ 31 (6.7·10⁹ copies) was not run, and the designed g-triple search was not run either. Three-gear records at q = 29 were not computed; at q = 23 the search ran with acting only. This record's rerun stopped at q = 17. The Jacobsthal-type existence route was not completed" (L678-680).
- [4.f.14] G4: "Depth for q ≥ 37 was not measured. The bottom-of-range scan covered only copies < 3·10⁵ at q = 37..199. The Γ formula was checked against direct striking only at q ≤ 23 ... No Lean for the centre law, Γ_k, the depth bounds or the transition identity" (L683-685).
- [4.f.15] G5: "Node 59 (59# ≈ 1.9·10²¹) is out of reach. The G5 Lean file is scratch only and not registered in the lakefile. Argued in prose only: the Depth.bound tower, the product readings, the node-window claim, the order non-implications, and the models U′_q and M*_29" (L688-690).
- [4.f.16] G6: "The variant-machine test of the acting clauses at large q was not run. R ≥ D was evaluated only at q = 7..23. Joint identity (2) was enumerated only on six sub-machines. No Lean for the pair law, height split, lift-0 concentration, coincidence law, d*, or non-periodicity of revealed" (L693-696).
- [4.f.17] Section 0: "The Lean was not rebuilt" (L30); three-upper-gear record at q = 19 "not run" (L52).
- [4.f.18] Rows with no status word: Row 6 (L252) and Row 10 (L260-262).
