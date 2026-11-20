# research/proof/law_register.md

## Objects

1. The wheels / the manifold (l.3-4, l.36-38): "the top machine, the primes in `(q, q#]` on the raw
   line, teeth at `0` and `-2`, dominoes `{x, x + 2}`".
2. ENGINE, VALVES, EXHAUST (l.36-40): "ENGINE = the primes up to `q`"; "VALVES = the engine acting
   inside the manifold's open set (formerly "the clutch")"; "EXHAUST = every tier above the
   manifold".
3. Free / loaded manifold, core / tail gears, `D(U)` (l.40-42): "A *free* manifold has every gear
   above `2m`; a *loaded* one has small gears; *core* gears are those `<= L + 1`, *tail* gears the
   rest; `D(U)` is the domino cost."
6. Slots, arcs and the shield (W1-W2, l.81-82): "two teeth at `0`, `-2`, separation 2; `g - 2`
   slots"; "the slots form two arcs, `g - 3` and `1`; the singleton is the shield `n = -1`".
7. Domino (W3, l.83): "a gear's struck set is a disjoint union of dominoes `{x, x+2}`".
8. The origin clump (W6, l.86): "every `n` in `[-(q'-1), q'-3]` open except `0` and `-2`, two
   maximal runs of `q' - 3`".
9. The mirror (W7, l.87): "`n -> -n - 2` preserves the open set; unique fixed point the shield".
10. The affine symmetry group (W8, l.88; W70, l.170): "`n -> c(n+1) - 1`, `c = +-1` mod every gear".
11. The run spectrum and `A(L)` (W11, l.91): "the second difference of `A(L) = prod(g - 2 - L)`".
12. The record `F_top(G)` as an exact cover (W16, l.96): "the largest `L` such that `[0, L)` is
    covered by one phase per gear, each contributing a singleton, a domino `{x, x+2}`, or (if
    `g <= L+1`) the long letter `{x, x+g-2}`. No flanks".
13. The conjugacy (W19, l.99): "`n -> 6^{-1}(n + 1)` carries the wheels' open set exactly onto the
    same gears' opening set in the motor's column coordinate".
14. The gear zone (W21, l.101; W55, l.150): "for `1 <= n <= Q - 2` the pair `n` is open iff `n` and
    `n + 2` are both `q`-smooth".
15. The gap census `N_d(G)` and `E_g(S)` (W22, l.107).
16. The universal signature `c_e(d)` (W23, l.108).
17. Moments `M_k(d)` and the covering number `r(d)` (W25-W26, l.110-111; W92, l.206): "`r(d)` the
    least number of pieces `J_p = {p-2, p} n [1, d-1]` (`p != 2, d`) covering `[1, d-1]`".
18. Traces and waste (W29, l.114): "a **perfect tiling for even `m`** and ... exactly one unit of
    waste for odd `m`".
19. The range record `F_range(N)` (W32, l.117): "`F_range(N) = max{d : W/c(d) <= N} - 1`".
20. The corridor of the wheels (W34, l.119): "the smallest gears give a corridor of density
    `>= 0.58`, uniformly filled".
21. The mex form (W39, l.129; W41, l.131; W66, l.166): "the next open pair after `x` is
    `x + mex{(-x) mod g, (-x-2) mod g : g in G}`".
22. The triple record `F_3` (W43-W44, l.133-134): "three teeth `0, -1, -2`".
23. The all-struck count `C(j)` (W45-W46, l.135-136): "`F_top = max{j : C(j) > 0}`".
24. The hop (W47, l.137): "`g` hops at the landing `y` iff `y = 0` or `-2 (mod g)`".
25. The per-gear transform (W49, l.139): "`u_g^(a) = -(1 + omega_g^{2a})/g`".
26. The striker-parity bit (W51-W52, l.141-142): "`#even - #odd = prod(g - 4)` exactly".
27. The correlation `B(d)` (W53, l.143): "`B(d) = prod_g c_g(d)`".
28. `F_zone` and `s(q)` (W56-W57, l.151-152; W64, l.159): "`F_zone = max_i (s_{i+1} - s_i - 1)` over
    the `q`-smooth-pair list below `Q`"; "`s(5)`, the largest `n` with `n` and `n + 2` both
    `{2,3,5}`-smooth".
29. `L*(q)` (W59, l.154): "`exp exp(1/2 + sum_{p<=q} 1/p - M)`".
30. The core/tail rule and domino cost (W62, l.157; W87, l.201): "`D(U) = sum over maximal step-2
    runs per parity class of ceil(run/2)`".
31. Tooth count `t_g` (W68, l.168): "`t_g = |{0,-2} mod g|`".
32. `F_2`, `F_3`, `F_col` in the anchor rescaling (W72, l.172).
33. The certified column mex `M_B(x)` (W73, l.173).
34. Admissible numbers of the zone (W76, l.181): "`n = s P` with `s` `q`-smooth and `P` either 1 or
    a prime `> Q`".
35. The family decomposition (W79, l.184): "the disjoint union, over `q`-smooth pairs `(s, s')`
    with `gcd(s,s') | 2`, of `{(sP, s'P') : s'P' - sP = 2}`".
37. Window, core, tail count (l.194-195): "window `[0, L)`, `core(L) = {g <= L + 1}`, `t(L) =
    #{g > L + 1}` the tail count".
38. Pieces, ends-joining pieces (W86, l.200).
39. Pieces `J_p`, covers, `C_t(d)`, `P_G(e)`, `Delta` (l.212-214).
40. The cover polynomial (W97, l.221): "`sum_e c_e(d) z^e = sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`".
41. The half-turn's two windows (W101, l.225): "the even cells of `[0, L)` become the window
    `[0, ceil(L/2))` and the odd cells the window `[H, H + floor(L/2))` at `H = (W_core + 1)/2`".
42. `A_g(L)`, `Lcap2`, core density `rho` (W102, l.226): "`rho = sum_{g <= F+2} 2/g`".
43. The cut recursion (l.246-247): "`cut_k =` the period of tier `k` `=` the lower edge of tier
    `k + 2`".
44. Tier and raised split (l.256-258): "a *tier* is the primes in `(cut_{k-1}, cut_k]` with `cut_k`
    the product of tier `k`'s primes; a *raised split* reads the manifold's laws at a tier above the
    first".
45. The three gear zones of a range (X14, l.268): repeating, non-repeating, silent.
46. Exhaust depth (X18, l.272): "a number carrying `j` exhaust gears is `>= p_1^j`".
47. Real-teeth record vs free-class record (l.353-364, l.425-430): "Call `F_top` the **real-teeth
    record** (or the `D = 2` paired Jacobsthal value) and `h_2` the **free-class record**".
48. Doc 20's `A(K)` (l.382-383): "frees the **primes** and keeps `D = 2`".

## Laws, each with its status

W1-W21 (source `top_machine_1.md`):
1. W1 (l.81) two teeth, `g - 2` slots - KERNEL `strikesR_iff`, `card_open_residues`.
2. W2 (l.82) two arcs `g - 3` and 1, shield `n = -1` - KERNEL `open_residues`,
   `not_strikes_neg_one`.
3. W3 (l.83) the partner law - KERNEL `partner`, `strikes_iff_domino`, no hypothesis.
4. W4 (l.84) the forbidden gap 4 - KERNEL `open_of_open_add_four`, `no_gap_four`, no hypothesis.
5. W5 (l.85) wheel count `prod (g - 2)` - KERNEL `wheel_count`, engine `card_filter_crt`.
6. W6 (l.86) shield, antipodes, origin clump - KERNEL `shield_open`, `two_open`, `neg_four_open`,
   `clump_open`, `origin_clump`.
7. W7 (l.87) the mirror - KERNEL `strikes_mirror`, `open_mirror`, `mirror_fixed_iff`.
8. W8 (l.88) affine maps `(Z/2)^m` - KERNEL `affine_group`, `affine_group_form`,
   `exists_symmetry`, `sign_count`; "Corrected at **W70**".
10. W10 (l.90) the alignment law (run `q' - 3`, chain `q' - 2`, start counts) - KERNEL `run_lt`,
    `run_attained`, `chain2_lt`, `chain2_attained`.
11. W11 (l.91) the run spectrum - "PROOF + MEASURED, 12 wheels every `L`, 0 mismatches".
12. W12 (l.92) the chain law - KERNEL `chain_law`.
13. W13 (l.93) the merge law - KERNEL `merge_law`.
15. W15 (l.95) adjacent pairs `prod(g - 4)`, member-sharing `prod(g - 3)` - "KERNEL as `pair_corr`
    at `d = 1, 2`".
16. W16 (l.96) the record is an exact cover - "PROOF (exact, by CRT); validated against the
    full-period scan 15 of 15".
17. W17 (l.97) the parity law `F_top = 2m - (m mod 2)` when every gear `> 2m + 1` - "KERNEL, **as
    an equality**: `parity_core`, `parity_upper`, `parity_attained`, `parity_law`".
18. W18 (l.98) universal record multiplicity (18, 24, 480, 720 at `m = 3..6`) - "MEASURED, 14
    large-gear wheels, 0 exceptions; derived from W25, hence conditional on its open vanishing".
19. W19 (l.99) the conjugacy - KERNEL `conjugacy`, `strikes_iff_col`, `exists_column`,
    `conjugacy_census`.
20. W20 (l.100) no fold (equidistributed mod 2, 3, 6 "within 2 per class in every wheel") -
    "MEASURED, 12 wheels".
21. W21 (l.101) the gear zone - "PROOF; sharpened and kernel-checked at **W55**". W22-W38 (`top_machine_2.md`):
22. W22 (l.107) the gap census law - "PROOF (CRT + inclusion-exclusion); **not in the kernel**".
23. W23 (l.108) the universal signature - "PROOF (mechanism) + MEASURED `d <= 16`".
24. W24 (l.109) `N_3` and `N_5` share the universal signature; equal counts iff every gear exceeds 7
    - "PROOF; 16 wheels including a `6.7e9` full period".
25. W25 (l.110) the degree law - "MEASURED; rests on the **open** vanishing `M_k(d) = 0` for
    `k < r(d)`, verified to `d = 16` (open item O-W1)".
26. W26 (l.111) `r(d)` is the parity covering number for every `d <= 16` except `d = 4` -
    "MEASURED, `d = 1..16`; census record = cover record 15 of 15".
27. W27 (l.112) `prod (g - e)` odd iff `e` even - "PROOF (second, independent proof of W9),
    `d <= 16`".
28. W28 (l.113) joint census is the CRT product; unique total collision at the origin - "PROOF
    (CRT) + MEASURED, 14 tuples, deviation 0".
29. W29 (l.114) the collision law / zero waste - "PROOF (one line) + MEASURED, 1,354 triples,
    `L <= 12`; waste 11 of 11, `m = 2..12`".
30. W30 (l.115) record of a triple 5 without gear 7 and 6 with; quadruple 8 and 9 - "MEASURED,
    exhaustive: 1,540 triples, 7,315 quadruples, 0 exceptions".
31. W31 (l.116) the sub-threshold reduction - "MEASURED, 90 comparable cases, `m = 3..8`, 0
    exceptions; formula at **W62**".
33. W33 (l.118) record blocks pinned modulo the small gears - "MEASURED, one wheel, full period".
34. W34 (l.119) no set of top gears can anchor - "PROOF (a count) + MEASURED, 7 wheels; uniform
    descent 5 of 5".
35. W35 (l.120) no direction (palindrome) - "MEASURED, 6 wheels (23 in d5); mechanism = W7".
36. W36 (l.121) the metric anchor - "MEASURED, 14 wheels; components proved at W6/W10/W17".
37. W37 (l.122) the removal law - "MEASURED, 16 steps over four chains".
39. W39 (l.129) the mex form - KERNEL `mex_form` (`IsLeast`), `mexS_le`.
40. W40 (l.130) location bound in mex form - KERNEL `mexS_le_parity`.
41. W41 (l.131) general mex form - "PROOF; 24,000 in-use walks, 160-443 gears, 0 mismatches".
42. W42 (l.132) the counting bound `L <= 2m/(1 - 2H_S)` - PROOF.
43. W43 (l.133) twin-candidate mex form - KERNEL `triple_mex_form`, `mexT_le`.
44. W44 (l.134) the triple record `F_3(G) = 3m` exactly - KERNEL `triple_law`, `triple_upper`,
    `triple_attained`.
45. W45 (l.135) the `C`-identities - "PROOF; all five identities, 10 wheels, 0 mismatches".
46. W46 (l.136) closed form of `C(j)` - "PROOF; 6 wheels, 0 mismatches; `T` brute-forced to
    `j = 12`".
47. W47 (l.137) the hop law and the collapse - "PROOF; 12 layers, 391,048 positions, 0 exceptions;
    sharp in the other order".
48. W48 (l.138) nested form and lazy cost - "PROOF + MEASURED, 7 wheels".
49. W49 (l.139) the per-gear transform - "PROOF + exact DFT, 5 wheels, 32,077 frequencies, max error
    1.1e-16".
50. W50 (l.140) full spectral support - "PROOF; minima 3.3e-07 to 3.1e-05, never 0".
51. W51 (l.141) the striker-parity bit - "PROOF (one character sum per gear); 10 wheels, exact".
52. W52 (l.142) the XOR run reaches the record - "MEASURED, 10 of 10 wheels, both parities of `m`".
53. W53 (l.143) the correlation is a true product - KERNEL `corr_prod`, `pair_corr`.
54. W54 (l.144) the holes (`d = 4`; triple view `d = 2`, `3`) - KERNEL `no_pair_gap_four`,
    `no_start_gap`. W55-W65 (`top_machine_4.md`):
55. W55 (l.150) the gear-zone identity - KERNEL `smooth_zone`, `smooth_zone_num`,
    `wheels_smooth_zone` (= X7).
56. W56 (l.151) the in-use record is the largest gap of a finite list - "PROOF (from W55); 36
    machines + 24 sweep points, 0 exceptions".
57. W57 (l.152) the proved lower bound `F_range >= sqrt(N) - s(q) - 2` - PROOF.
58. W58 (l.153) no bound of the parity kind - "PROOF + MEASURED, 36 machines".
59. "classifies 35 of 36
    machines".
60. W60 (l.155) the ceiling on union bounds - PROOF.
61. W61 (l.156) in use the tail is empty - "MEASURED, 26 of 27 in-use machines".
62. W62 (l.157) the core/tail rule - "PROOF from W16 (sketch; being closed in `top_machine_7.md`); 0 mismatches on 13 known records, 89 sets decided".
64. W64 (l.159) no saturation, `F_range = Q - 160 - u` at `q = 5` - "PROOF (two exact causes) +
    MEASURED, 24 + 12 points".
66. W66 (l.166) the sharp mex criterion - "PROOF (one line) + MEASURED, 94,774 positions, 18 wheels,
    0 exceptions; predicts "0 failures" at 26 of 26 gear sets".
67. W67 (l.167) exactly one gap length has an odd count - "PROOF (from W7) + MEASURED, 15 wheels".
68. W68 (l.168) every counting law is a tooth-count law - "PROOF + MEASURED, 23 wheels, 0
    mismatches everywhere".
69. W69 (l.169) the two ceilings corrected - "PROOF (mechanism) + MEASURED, 14 of 14".
70. W70 (l.170) the symmetry group corrected, order `2^{#odd gears}` - "PROOF + brute force at
    `W = 30, 70, 105, 165, 210, 286, 385`".
71. W71 (l.171) the sharp parity threshold - "PROOF + MEASURED, 35 gear sets, 7 boundary pairs, 0
    exceptions; tiling/parity equivalence 28 of 28".
72. W72 (l.172) the anchor rescaling law - "PROOF (mechanism) + MEASURED, **30 of 30 exact**";
    validation "`6 F(M)` against the **real** twin-candidate max gap at `p_n#` by direct sieve, **7
    of 7 exact**, `n = 3..9`".
73. W73 (l.173) the certified column mex - "PROOF (self-certifying) + MEASURED, 890,501 walks, 0
    mismatches".
74. W74 (l.174) the hop collapse transfers - "PROOF + MEASURED, 18 pair layers, 4 column layers,
    10,860 hits, 0 exceptions".
75. W75 (l.175) the anchoring dichotomy - "PROOF + MEASURED, 23 wheels". W76-W85 (`top_machine_6.md`):
76. W76 (l.181) the zone rule - "PROOF; KERNEL as `quiet_zone` (= X8); 45 machines, every cell of
    `[1, Q^2]`, 0 exceptions".
77. W77 (l.182) the two edges, no transition band - "PROOF; 45 of 45".
78. W78 (l.183) the stratification - "PROOF; every dyadic stratum of `(10^4, 10^8]`, 0 violations
    among 5.4 million".
79. W79 (l.184) the family decomposition - "PROOF; 1,510 families at `q = 5`, `Q = 10^4`; 0
    forbidden gcds among 5.4 million pairs".
80. W80 (l.185) the exact count; each family's count independent of `q` - "PROOF + MEASURED, 13
    machines, 0 mismatches".
81. W81 (l.186) the walk in the zone - "PROOF (from W76) + MEASURED, 11,489,920 positions, 0
    mismatches; 600,000 pair walks".
82. W82 (l.187) alignments always occur (prime-gap lower bound) - "PROOF; 48 machines, 0
    exceptions; truth is 3.22 to 24.00 times the floor".
83. W83 (l.188) the record profile is a U - "MEASURED, stratum tables at 7 machines, positions at
    48"; "the bottom stratum makes the record at 28 of 48 machines".
85. W85 (l.190) W4 and W24 survive onto the range - "PROOF (W4 inherited, the argument is local) +
    MEASURED (the near-equality)"; "0 in 49,433,381 gaps". W86-W94 (`top_machine_7.md`):
86. W86 (l.200) the piece law - KERNEL `trace_subset_domino`, `trace_card_le_two`,
    `trace_one_parity`, `ends_join_iff`, `trace_crosses_parity_iff`.
87. W87 (l.201) the matching lemma - KERNEL `domCost_union_parity`, `domCost_run`,
    `piece_one_parity`, `card_le_two_mul_of_coveredBy`; "exhaustive `2^L` subsets, `L <= 14`, 32,766
    sets, 0 mismatches".
88. W88 (l.202) the loaded record rule - KERNEL `cost_le_tail_of_coverable`,
    `coverable_of_cost_le_tail`, `loaded_record_rule`, `record_set_eq`, `record_isGreatest_iff`,
    `coverable_mono`; "6,659 gear sets (5,006 loaded) against full-period scans, 13 known records,
    8,855 triples/quadruples, 0 mismatches".
89. W89 (l.203) the capacity bound - "PROOF (one line from W86); 37 sets, 0 violations, equality at
    all 10 free sets".
90. W90 (l.204) the parity law, derived - KERNEL `boundary_cost`, `boundary_greatest`,
    `parity_law_of_rule`, `rule_gives_parity_law`, `parity_law_agrees`.
91. W91 (l.205) the sharp threshold, derived - "PROOF; 8 values of `m`, 3 of `q'` each, 0
    mismatches; 7 boundary pairs of W71 reproduced".
92. W92 (l.206) the moment vanishing - "PROOF (Boolean-cube expansion of `f^k`); `d = 2..26`
    exact".
93. W93 (l.207) `r(d) = D(d - 1)` - "PROOF ...; `d = 2..26`, 0 mismatches".
94. W94 (l.208) the degree law's converse - "MEASURED (24 of 24); **PROVED at W95**". W95-W102 (`top_machine_8.md`; l.214-215: "None of these rows is in the kernel yet; all are written
in `Finset` shape"):
95. W95 (l.219) the non-cancellation, with the sign - "PROOF ...; `d = 2..26`, 0 mismatches; 34
    minimum covers each with `mu = (-1)^r`".
96. W96 (l.220) the minimum-cover count in closed form - "PROOF ...; `d = 2..26`, 0 mismatches; 8 of
    8 published multiplicities".
97. W97 (l.221) the universal signature is a cover polynomial - "PROOF; every coefficient
    `d = 2..26`, 0 mismatches".
98. W98 (l.222) the universal census as a cover sum - "PROOF ...; 27 universal `(d, G)` cases, 0
    mismatches; transfer matrix to `d = 22` against brute force".
99. W99 (l.223) the bijection - "PROOF; 8 scan/W22 cases, 0 mismatches".
100. W100 (l.224) the second moment - "PROOF; `d = 3..26`, 0 mismatches".
101. W101 (l.225) the half-turn law - "PROOF (CRT) + MEASURED, 19,896 phase vectors, 0 mismatches; 6,659 records re-decided".
102. W102 (l.226) the parity-refined capacity bound - "PROOF + MEASURED, 6,659 sets, 0 violations". X1-X8 (`docs/proofs/23-stack-and-exhaust.md`; l.232-233 "Kernel: `proofs/MachineStack.lean`, 48
declarations, zero sorries, no `native_decide`"):
103. X1 (l.237) a gear exceeding a window length has at most one multiple in it - KERNEL
     `card_dvd_window_le_one`.
104. X2 (l.238) at most two pair positions - KERNEL `card_strikes_window_le_two`.
105. X3 (l.239) stride containment - KERNEL `spans_two_below`, `stride_containment`.
106. X4 (l.240) the lower tier's pattern repeats in full - KERNEL `strikes_add_period`,
     `isOpen_add_period`, `tier_pattern_repeats`.
107. X5 (l.241) non-containment - KERNEL `lt_prod_of_two_le`, `not_spans_self`, `not_spans_below`.
108. X6 (l.242) the exhaust cap - KERNEL `exhaust_home_or_echo`, `openNum_iff_prime`,
     `open_iff_twin`, `stack_open_iff_twin`, `wheels_open_iff_twin`.
109. X7 (l.243) the zone law - KERNEL `smooth_zone_num`, `smooth_zone`, `wheels_smooth_zone`.
110. X8 (l.244) the quiet zone - KERNEL `quiet_zone`. X9-X24 (`exhaust_1.md`):
111. X9 (l.263) self-similarity - "MEASURED, 4 tiers, 18,095,756 residues, 15 checks each, 0
     exceptions; PROOF in one line (each proof mentions only `q'` and `m`)".
112. X10 (l.264) the run-start count has exactly one exception (`L = 1`) - "PROOF (the shield `-1`
     is the only open residue outside the long arc; the step-2 order has one arc) + MEASURED, 4
     tiers, every `L`, 0 exceptions".
113. X11 (l.265) the zone laws at a raised split - "MEASURED, 4 machines, 21,669,556 cells, 0
     exceptions".
114. X12 (l.266) `CutMono` from `q = 5` - KERNEL `four_mul_lt_prod_gearsIoc`, `cut_two_gt_four_mul`,
     `cut_succ_gt_four_mul`, `cutMono_of_five_le`.
116. X14 (l.268) the three gear zones, exact counts - "PROOF (counting multiples) + MEASURED, 4
     ranges, identity exact".
117. X15 (l.269) the redundancy lemma, range form - "PROOF ...; 7,357,725 strikes at
     `N = 10^5..10^7`, 0 exceptions; ready for the Formalist".
118. X16 (l.270) silent gears in pair coordinates - "PROOF (one line) + MEASURED, 5,019 silent
     gears, 0 exceptions".
119. X17 (l.271) two home strikes per open pair - "PROOF (X6 plus both members prime) + MEASURED,
     57,344 incidences, 2.000 per open pair, 0 neither".
120. X18 (l.272) the first non-redundant height `p_1^2` and the depth bound - "PROOF + MEASURED (961
     at `q = 5`, 44,521 at `q = 7`, 0 earlier)".
121. X19 (l.273) the exhaust's share above the window - "MEASURED, exact counts to `10^8` at both
     bases".
122. X20 (l.274) `F_range = max(F_smooth, F_quiet)` - "MEASURED, 9 machines, winner predicted at
     all 9".
123. W78 with 0 exceptions at 4 machines".
124. X22 (l.276) the U-profile is not universal - "MEASURED, 4 machines, full strata tables".
125. X23 (l.277) W24 transfers exactly - "MEASURED, 4 manifolds, 0 exceptions".
126. X24 (l.278) a tier's family `(1,1)` does not depend on the split - "MEASURED, 2 values of `Q`,
     2 splits". Not numbered:
127. The cut recursion (l.246-249): "**NEW as an object, STANDARD TOOL for every ingredient**, and
     organisational only".
128. The domination `F(M) - 1 <= A072753` (l.363-364): "is a theorem: `D = 2` is one competitor in
     the maximum"; "Verified exhaustively: A072753 = 2, 4, 10, 24, 31 reproduced at `{5}..{5..17}`,
     and `F(M) - 1` = 1, 4, 6, 10, 17 on the same sets" (l.360-362).

## Regularities whose mechanism is open

Rows whose status is MEASURED (or a measured rider on a proved row) and for which the register
gives mechanism: open:
1. W32 (l.117): the range record matches the first-hit formula "within one unit at 19 of 21
   checkpoints"; "it cannot be a theorem in general - `W/c(d)` is a mean spacing and long gaps are
   not evenly spread - so **the exactness is the finding**, and it is the thing to try to break".
2. W33 (l.118): "eight blocks of `{7..31}` in four mirror pairs summing to `W - 33`, two residues
   mod 1001"; "measured on one wheel; too thin to claim".
4. W24 uniqueness (l.109): "`(3,5)` the only coincident pair and `4` the only identically zero
   length, `d <= 16`".
5. W52 (l.142): "the longest run of ones of the striker-parity bit equals `F_top` exactly", 10 of 10
   wheels; "its proof needs the zero-waste statement".
6. W59 (l.154): the closed form "classifies 35 of 36 machines" (the one exception is not
   described).
7. W61 (l.156): "MEASURED, 26 of 27 in-use machines" (the one exception is not described).
8. W65 (l.160): "the zone wins in 26 of 36, and each `q` has one crossover `N` after which it wins
   for good".
9. W82 (l.187): "truth is 3.22 to 24.00 times the floor".
10. W83 (l.188): "the record per dyadic stratum falls then rises; the bottom stratum makes the
    record at 28 of 48 machines" (X22, l.276, later gives a mechanism: "family starvation").
11. W85 (l.190): "the distance-3 / distance-5 counts agree to 0.02% exactly when 7 is not a gear".
12. W88 boundary (l.202): "moving one gear across it breaks the rule at 605 of 6,659 sets".
14. W102 regime (l.226): "exact on all 1,653 free sets and on every set with core density
    `rho ... < 0.376` (3,184 of 3,184 below 0.3), never exact above `rho = 0.7`"; "the first loose
    set is `{9,13,17,19,23,25}`".
15. X19 (l.273): the share "0 on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6%".
16. X20 (l.274): winner predicted at 9 of 9; crossover "`Q ~ 2 x 10^3` at `q = 5` tier 3, above
    `10^4` at `q = 7`".
17. Verdict 1 (l.360-363): `F(M) - 1` and A072753 are "**equal at `{5,7}` only, strictly below at
    `{5}` and at every set from `{5,7,11}` on** (6 against 10; 87 against 117 at `{5..37}`)".
18. W72 validation (l.172; l.375-376): `6 F(M)` equals the real twin-candidate max cyclic gap
    "seven times out of seven" ("12, 30, 42, 66, 108, 150, 204").
19. Measured first, mechanism supplied later in the same register (listed for completeness): W18 (l.98)
-> W95/W96 (l.219-220); W25/W26 (l.110-111) -> W92/W93 (l.206-207); W31 (l.116) -> W62/W88
(l.157, l.202); W94 (l.208) -> W95; W30 (l.115) "corroborating W17/W71"; W38 (l.123) "an immediate
corollary of W17"; W64's constant 160 (l.159) -> "IS `s(5)`".

## Construction arguments

1. W3 -> W4 (l.83-84): "every strike has a partner strike of the same gear at distance exactly 2"; "`n`, `n + 4` open implies `n + 2` open; a gap of exactly 4 is impossible".
2. W6 / W10 (l.86, l.90): "the clump attains the run ceiling with no search, so W10's lower bound
   needs no CRT"; "longest run of open pairs `= q' - 3`".
3. W7 / W35 (l.87, l.120): the mirror "halves every exhaustive search; forbids any drift argument".
4. W13 (l.93): "every gap of `M + g` is a gap of `M` or a merge of consecutive gaps whose interior
   openings `g` strikes" - "the ladder step".
6. W17 (l.97): "every gear `> 2m + 1` implies `F_top = 2m - (m mod 2)`. The record is decided by the
   parity of the gear COUNT and by nothing else".
7. W28 (l.113): "all `m` gears strike on exactly `2^m` classes, of which exactly two (`n = 0`,
   `n = -2`) have every gear on the same tooth - **the origin is the unique total collision, and
   the clump is its shadow**".
8. W29 (l.114): "with every gear `> L + 1`, no three distinct traces pairwise intersect
   (pairwise-intersecting distance-2 dominoes lie in a span of 2). Hence the record cover is a
   **perfect tiling for even `m` and carries exactly one unit of waste for odd `m`**".
9. W34 (l.119): "an anchoring gear needs `g - 2 <= 2`, i.e. `g <= 4`, so **no set of top gears can
   anchor, for any split**".
10. W39 (l.129): "if every gear `> 2m`, the next open pair after `x` is `x + mex{...}`. `O(m)`
    operations, no scan, no period".
11. W42 (l.132): "`L <= 2m/(1 - 2H_S)` ... valid when `H_S < 1/2`".
12. W44 (l.134): "a solid triomino tiles, a gapped domino does not"; "the defect `-(m mod 2)` is
    caused by the tooth *separation*, not the tooth *count*".
13. W46 / W50 (l.136, l.140): ""All open" is a per-gear condition and gives one product; "all
    struck" is not, and gives a signed sum"; "a product vanishes iff a factor does ... a signed
    sum's positivity is not a support question".
14. W47 (l.137): "if `g > F_G + 3` the hop chain is at most 2, and a double hop occurs iff
    `y = -2 (mod g)` and the lower gap is exactly 2".
15. W55 (l.150): "for `1 <= n <= Q - 2` the pair `n` is open iff `n` and `n + 2` are both
    `q`-smooth".
16. W60 (l.155): "a union bound over covering patterns controls lengths only to
    `d <= 2 log N / log q'`; the in-use record exceeds it by 4 to 520".
17. W61 (l.156): "certified covers give `F_top >= Q`, so every gear is a core gear; the parity
    apparatus measures nothing".
18. W75 (l.175): "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` or `g = 2`".
20. W79 -> W84 (l.184, l.189): the zone's open pairs are "a finite union of **linear twin-prime
    problems**"; "an upper bound needs a lower bound on the density of open pairs in a short
    interval above `Q`, which is a linear twin-prime problem. Bounded below by ordinary prime gaps,
    unbounded above".
21. W82 (l.187): "any prime gap in `(Q, 2Q]` free of `q`-smooth numbers is a run of struck pairs, so
    the zone record is at least the largest such gap".
22. W86 (l.200): "in a window of length `L` a tail gear (`g > L + 1`) shows a subset of one
    distance-2 domino, inside one parity class; a gear can join the two ends of the window **iff**
    `g <= L + 1`".
23. W88 (l.202): "`[0, L)` is coverable iff `min over core phase vectors of D(U) <= t(L)`"
    ("sufficiency by assigning one piece per tail gear and CRT").
24. W90 / W91 (l.204-205): "the defect is the one cell with no partner in its own parity class"; "at
    `q' = 2m + 1` the single core gear offers one ends-joining piece; even `m` leaves runs of `m`
    and `m - 1` (cost `m > t`), odd `m` leaves two runs of `m - 1`, even, cost `m - 1 = t`".
25. W101 (l.225): "multiplying by `2^{-1} mod W_core` conjugates teeth `{0, -2}` to `{0, -1}`".
26. W102 (l.226): "a capacity bound is a density bound with slack of order `1/(1 - rho)`, and the
    in-use manifold sits at `rho > 1`". Stops there ("**before** the window regime").
27. X1-X4 (l.237-240): "a gear `g` exceeding a window length `P` has at most one multiple in the
    window"; "hence it strikes at most **two** pair positions"; "a gear two tiers up strikes at most
    two pair positions of any window of the lower tier's period"; "the lower tier's pattern repeats
    **in full**".
28. X5 (l.241): "`g < prod G` for `|G| >= 2` ... so no gear spans its own tier ... **Room appears
    exactly two floors up and not before**".
29. X6 (l.242): "for `C < n <= C^2` and any divisor `p > C`, either `n = p` (home strike) or `n` has
    a prime factor `<= C` (echo) - **no primality of `p` is used**. Hence on `(C, C^2]` a pair the
    primes `<= C` leave open **is** a twin prime".
30. X13 (l.267): "below the threshold `(cut_0, cut_1]` holds at most one dyadic interval, so
    Bertrand supplies one prime, and one prime `<= b` never exceeds `b`".
31. X15 (l.269): "`n = gm <= N < g^2` forces `m < g`, whose least prime factor is a smaller gear".
32. X16 (l.270): "a gear `g > N/2` touches exactly the two pair positions `g` and `g - 2` of
    `[1, N]`, both containing the number `g`".
33. X17 (l.271): "every pair the primes `<= Q` leave open receives exactly two exhaust strikes, both
    home, from the gears `n` and `n + 2` themselves".
34. X18 (l.272): "a number carrying `j` exhaust gears is `>= p_1^j`, so the depth at height `x` is
    at most `floor(log_{p_1} x)`".
35. X21 (l.275): "the bottom stratum `(Q, 2Q]` of a tier's quiet zone holds only primes and
    cut-smooth numbers, so its open pairs are the tier's family `(1,1)` - twin primes above `Q` -
    plus pairs with a smooth member".
36. X22 (l.276): "the bottom stratum is family-starved only while the smooth list is thin".
37. X10 (l.264): "the shield `-1` is the only open residue outside the long arc; the step-2 order
    has one arc".
38. Verdict 1 (l.355-356, l.363-364): "by CRT, `a` and `D` give **any** two residues mod each
    prime, independently"; "The domination `F(M) - 1 <= A072753` is a theorem: `D = 2` is one
    competitor in the maximum".
39. W72 (l.172): "`F(G+{2}) = 2F_2(G)+1`, `F(G+{3}) = 3F_3(G)+2`, `F(G+{2,3}) = 6 F_col(G) + 5`"
    (the sub-lattice coordinate, teeth `{0, -2r^{-1}}`).
---

## The owner's words

1. l.36-43: "**Vocabulary since 2026-09-07 (the owner's, canonical).** ENGINE = the primes up to
   `q`; MANIFOLD = the primes in `(q, q#]` as a machine on the raw line ...; VALVES = the engine
   acting inside the manifold's open set (formerly "the clutch"); EXHAUST = every tier above the
   manifold."

## Open leads

2. W79 (l.184): "This is where to push"; "a referee will call it bookkeeping unless something is
   *done* with the family structure"; verdict 5 (l.409): "that is the one place to push". Nothing
   later in the file does anything with the family structure.
3. No such test is recorded in the file.
4. W18 (l.98): "an exact per-period identity, which survives being combined with a density
   estimate. More promising than the extremal statement alone"; W99 (l.223): "the shape a density
   estimate can be attached to". No density estimate is attached anywhere in the file.
5. W17 (l.97): "the base of any induction that adds small gears to a large-gear core"; W39 (l.129):
   "the right primitive for an induction that adds small gears one at a time, and cheap to
   formalise". No such induction appears in the file.
6. W24 (l.109): "the "same class count implies same polynomial" mechanism generalises" - not taken
   further.
7. W25 (l.110): "the only located mechanism that makes a gap count *not grow* with the gear set - a
   genuine lever on record-stretch questions"; W92 (l.206): "the lever named at W25 is now a
   theorem". No use of the lever on a record-stretch question is recorded.
8. W31 (l.116): "this is where the leverage is"; W62 (l.157): "If anything here reaches the target,
   it goes through W31/W62". Followed to W88 (l.202) "it decides records, not the window" and W101
   (l.225) "what is left is a complexity question, class (b)".
9. W56 (l.151): "What was not located anywhere: any study of the gap structure of the
   Stormer-Lehmer list itself."
10. W22 (l.107): "**not in the kernel**" (the register row; objects_ledger.md l.715 says "the gap
    census law in the kernel (L22 / W22, round 37)").
11. l.214-215: "None of these rows [W95-W102] is in the kernel yet".
12. X15 (l.269): "ready for the Formalist".
13. X6 (l.242): "Read Holt 2026 before writing this up".
14. X10 (l.264): "W10's statement should carry `L >= 2`".
15. l.250-252: "**Bertrand is what is actually needed for tier non-emptiness**, and the file should
    say so."
16. Verdict 5 (l.415-417): "A live neighbour worth reading: **van Doorn & Tang** ...".
17. l.388-389: "What doc 20 **should** cite is **A072753 itself**".
18. W22 (l.107): "**Cite Brown in any write-up**".
19. Coverage limits 2026-09-06 (l.461-472): "Three sources could not be read: Hagedorn's 2009 paper
    ..., Eckford Cohen's *An analogue of a result of Jacobsthal*, and the OEIS pages
    A288815/A048669/A048670"; arXiv PDFs "read via ar5iv HTML ... possibly missing remarks buried in
    proofs".
20. Coverage limits 2026-09-07 (l.488-502): (iv) "whether they normalise by `2^{-1}` (W101's map)
    is therefore not known"; (v) "the counts of minimum edge covers of paths (W96's ingredient) were
    not checked against a sequence page"; (vi) "No search was run for the difference-formula shape
    of W98 outside Brown and Holt"; (vii) "Nothing was searched for X19's Buchstab framing".
21. W52 (l.142): "attractive because the parity bit has a product formula while the record does
    not" - cautioned in the same cell, not taken further.
22. W45 (l.135): "**the sharpest re-expression located**: it makes the real-teeth (`D = 2`)
    two-class record the support edge of an exactly computable function" - no later use recorded.
23. W33 (l.118): "measured on one wheel; too thin to claim" - not extended.
24. W35 (l.120): "Publish as a lemma, never as a discovery".
