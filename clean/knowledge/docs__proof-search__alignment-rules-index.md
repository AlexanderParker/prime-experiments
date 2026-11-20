# docs/proof-search/alignment-rules-index.md

## Objects

- D2.a1 A1 (15-17) Tooth: "gear q strikes k iff k = +-u_q (mod q), u_q = 6^{-1} mod q = round(q/6), 6u_q = q -+ 1; the other q-2 residues are openings; tooth-to-tooth distances are 2u_q and q - 2u_q, summing to q."
- D2.a2 A2 (24-26) Shield and umbrellas: "k = 0 mod q is a shield (q divides the midpoint), at the exact centre of the short umbrella (length 2u'-1); the long umbrella has length q-2u'-1; the two arcs are locked at ratio 1:2".
- D2.a3 A7 (58-59) Wrap gap: "by mirror closure the largest opening is P - x_1, so wrap = d_0".
- D2.a4 A8 (64-65) Antipodal columns "(P +- 1)/2".
- D2.a5 A10 (79-81) Points and dominoes: "the opening set is a disjoint union of isolated points and dominoes; n_1 = prod(q-4) dominoes, prod(q-2) - 2prod(q-4) singletons".
- D2.a6 A11 (87-88) Anchor-open columns: "the anchor 2,3,5 leaves open exactly k mod 5 in {0,2,3} (numbers 1,11,13,17,19,29 mod 30); every machine's openings are a subset."
- D2.a7 A16 (125-126) The two frames: "the adjacent frame is the column machine scaled by 3: F(2,y) = 3 F_k(y)".
- D2.a8 A17 (132-134) The separation family: "gear q blocking two residues at arbitrary separation s_q; the adjacent frame is s_q = 1, the column frame s_q = 3^{-1}; F depends on the separation VECTOR."
- D2.a9 A18 (138-140) Corridor E_35 and carrier: "gears 5 and 7 leave open exactly 15 residues mod 35; every opening of every machine lies in E_35, and a stretch's partial sums must all stay in E_35 (the carrier)."
- D2.a10 A20 (154-156) Both-composite classes: "the (5,7) both-composite classes {1,34} mod 35 have max cyclic gap 33".
- D2.a11 A21 (163-164) The landmark: "the L* = 13 landmark sits at column 2452 = 2 mod 35, at the corridor mouth".
- D2.a12 A23 (175-176) Endpoint set: "a mod 35 in A(G) = {r in E : (r+G) mod 35 in E}, |A| in 3..15".
- D2.a13 B1 (219-222) Double-kill columns: "the joint machine has period qr, (q-2)(r-2) openings and exactly 4 double-kill columns -- the CRT lifts of the four sign choices; two same-sign (product blocks at qr and its mirror), two mixed-sign (crossed kills)."
- D2.a14 B2 (227-230) Composite gear and crossed pair: "the genuinely new object is the crossed pair, at X_crossed = 1 + q((-2 q^{-1}) mod r)."
- D2.a15 B3 (235-237) Accumulation model: "a machine of n gears is one composite gear plus 2^n - 2 mixed lifts, mirror-paired with sign complement".
- D2.a16 B4 (243-245) Coincidence hubs: "column 141 = (845,847) = (5x13^2, 7x11^2) carries teeth of 5, 7, 11, 13 at once ...; likewise columns 24 and 596."
- D2.a17 B9 (271-273) Gap-graded split: "m0 = (-2 q^{-1}) mod g, b0 = (2 + m0 q)/g, i = (q'-b0) q^{-1} mod 6, x = (q'(b0+iq)-1)/6, mirror at P - x".
- D2.a18 B14 (311-313) End zones: "gear q's clean end zone is +-h_q around every multiple of 30q (h_q = q, or 7q for the class +-7)".
- D2.a19 B16 (326-327) One gcd: "m is open to every gear in S iff gcd(36m^2 - 1, prod S) = 1".
- D2.a20 B18 (338-340) Generating polynomial: "p(x) = prod_q (q - 2 + 2x); the coefficient of x^j counts columns struck by exactly j gears".
- D2.a21 B19 (346-349) Class tree and turn law: "adding gear q splits each class into q children and kills exactly two, at t = (+-u_q - k_0) P^{-1} mod q".
- D2.a23 B21 (362-364) "the CYCLE SLIP |P_S - P_T| and the MACHINE SLIP P_S mod q must be kept apart".
- D2.a24 C1 (369-372) Laps/copies: "the new period is q' copies of the old; copy j deletes the openings whose residue sits on a tooth as seen from that lap; the pair shifts by -P mod q' per lap".
- D2.a25 C2 (379-382) Merge: "every gap of M+q' is either a gap of M or the merge of a maximal run of consecutive M-openings all struck by one phase of q'"; "F(M+q') = max(F_2(M), max over compatible w of [span(w) + FS_max(w;M)])".
- D2.a26 C3 (391-394) Letters and alphabet: "{2c, -2c} mod q' = {a, b}, a + b = q', a = 2u', 3a = q' -+ 1"; "Lambda(M) = {v <= F(M) : v = 0 or +-2c mod q'}, about 3F/q' letters."
- D2.a27 C5 (404-406) T3 grammar: "nonzero-class spacings strictly alternate, |#a - #b| <= 1; padded spacings keep the tooth".
- D2.a28 C8 (427-430) Chain condition: "adding gear q merges k+1 old stretches exactly when the k interior openings all lie in {phi, phi+s} mod q, s = 3^{-1} mod q".
- D2.a29 C12 (456-458) Fuel: the "inventory of 3-gap words permitting k=4".
- D2.a30 C17 (491-492) Realisability CSP: "a gap tuple occurs as consecutive gaps of M iff the (open) and (cover) system on phase vectors is feasible; the period never appears."
- D2.a31 C18 (499-500) "FREE_q(X) = Z_q \ ((X mod q) u ((X - s_q) mod q)), s_q = -2 x 6^{-1} mod q".
- D2.a32 C19 (509-510) The walk: "every point of the transfer's WALK -- struck interiors included -- is an M-opening".
- D2.a33 C20 (517) Dictionary D_m(M).
- D2.a34 C21 (524-528) The two-class copy picture.
- D2.a35 C22 (536-538) Firing residue: "the spacing word's first entry fixes the orientation and hence a single firing residue, density 1/q' per lap".
- D2.a36 C24 (548-550) A layer's workload: "y^2 (owed iff y^2-2 prime) plus y c for primes c in (y, y'^2/y)".
- D2.a37 C27 (572-575) The graded window: "gears <= z are exact on columns whose members stay below nextprime(z)^2; gear q is NEEDED iff it owns a pseudo-twin in the window".
- D2.a38 C28 (582-583) Square gate: "descending exclusion of gears halts at the first q with q^2 - 2 prime".
- D2.a39 D1 (589-590) Padded link: "a link is padded iff its two openings share a residue mod q' -- the same tooth, one lap apart -- so its interior gap is 0 mod q', hence >= q'."
- D2.a40 D2 (598-599) Supply: "supply(M,q') = hist_M[q'] is one lookup."
- D2.a41 D3 (605-607) Padded cost: "a padded link costs q' in column units, 3q' halved, 6q' in members"; "the per-gap padding cost c_d".
- D2.a42 D5 (622-624) Padded-run shapes: "two padded links separated by j literal links".
- D2.a43 D9 (650-651) Obstruction table: "a shape is unobstructed iff corridor-feasible AND spectrum-affordable".
- D2.a44 D10 (659-660) "TIER = how many gaps merge; PADDING = whether the links connect."
- D2.a45 D11 (663-667) Padded-link count z of a run; winner anatomy "[kill]--37--[kill]--12--[kill] at k = 9,463,664,103, span 49 = q' + B, flanks 28+11, excess 20 = +0.541 q'".
- D2.a46 D12 (673-674, 678) Enhancement at a padded lag ("gear q is enhanced at lag g iff q | 3g - 1 or q | 3g + 1") and "sigma(q')".
- D2.a47 E1 (683-684) Record law: "max(F_2, max_J Q*_J) = F(M+q') exactly."
- D2.a48 E2 (692-693) k-sites: "F(M+q') = max over k >= 1, over k-sites, of o[i+k] - o[i-1]".
- D2.a49 E3 (698-699) Word-indexed identity with "W(q') determined by q' mod 210" and FS_max.
- D2.a50 E7 (721-723) "D_g = longest run of consecutive lower openings with residues in one two-class set".
- D2.a51 E8 (733-734) "nextG x = nextM^[k+1] x when the first k lower openings after x are hits; term cap D_g."
- D2.a52 E9/E10 (741-743, 749-750) A_kill, L(M), J_max: "Q*_J > -inf iff L(M) >= J-2; J_max = L+2, A_kill = L+1."
- D2.a53 E14 (779-780) "eps(v) = Phi(u) - Phi(v) - x; Delta_J = Delta_{J-1} - eps, Delta_2 = 0".
- D2.a54 E15 (788-790) The F_3 wall: "Phi(q') + q' <= F_3(M) trivially, with EQUALITY at m31".
- D2.a55 E16 (796-797) Spectrum-plus-depth certificate: "F(M+q') <= max_{2 <= J <= J_max} F_J(M), J_max = A_kill + 1".
- D2.a56 E17 (806) Deletion ladder: "F_j(M) <= F(M + the next j-1 primes)."
- D2.a57 E18 (812-813) Lap-phase transfer: "a maximal run of M'-openings is exactly a pair (run of consecutive M-openings, phase tuple) meeting the endpoint/survivor/cover conditions."
- D2.a58 E19 (821-823) Survivor generator: "with the SKIP letter SIGMA, F_2(M+q') = L K* SIGMA K* R and F_j(M+q') = L K* (SIGMA K*)^{j-1} R".
- D2.a59 E20 (831-832) Kleene identity: "F(M+q') = L (x) K* (x) R in max-plus; K nilpotent of index k_max".
- D2.a60 E21 (838-839) The potential h with (C1)-(C3).
- D2.a61 E22 (846-847) Q_j / qualmax_j: "with middles >= 2u' and T3-legal."
- D2.a62 E26 (874-877) k_win and par trading.
- D2.a63 E28 (892-893) The bridge: "an occurrence of a length-ell word plus its two flanks IS ell+2 consecutive gaps".
- D2.a64 E29 (901-902) Span-resolved envelope H_ell(s).
- D2.a65 E30 (907-911) The record's ancestor ("a RUNNER-UP at 7 of 8 steps").
- D2.a66 F1 (990-992) Spectrum bound: "L(M) <= 2T+1 (SIMPLE), <= 2T+1-p (letter-aware), <= max(2T, 2 floor((G-2-a_min)/q') + 1) (PARITY), T = floor((G-2)/q'), G = F(M+q')".
- D2.a67 F2 (1000-1002) PSORD and S: "PSORD = 1 on 24 classes, 2 on 4, 3 on 14, never 4, 5 on {37,53,83,127,157,173}; S = {PSORD <= 2} has 28 of 48 classes."
- D2.a68 F4 (1018-1020) Literal cap: "a literal chain has at most 6 members at every gear forever; the cap is a function of q' mod 210 -- 2 on 24 classes, 3 on 4, 4 on 14, 6 on {37,53,83,127,157,173}, never 5."
- D2.a69 F5 (1028-1030) Polignac cap: "the literal cap depends only on gcd(e,105)".
- D2.a70 F6/F7 (1036-1037, 1042-1043) "A literal chain is an interleaved two-phase walk of period 70 mod 35"; "the walk's state space (position mod 105, parity) is a SINGLE cycle of length 210".
- D2.a71 F8 (1049-1050, 1056-1057) A_relax: "A_relax tests ONE candidate cycle, while A_m is nilpotent only when every legal cycle is broken".
- D2.a72 F10 (1065-1067) Alternation ceiling: "ceil(M -> q') = min{k : FREE_q(X(A_k)) = {} for some q <= y} - 1".
- D2.a73 F11 (1074-1075) CORRCAP: "the longest T3-legal word with values <= F whose prefix-sum walk stays in E mod 35".
- D2.a74 F12 (1083-1084) EXPCAP and the sub-machine lemma: "a word of length m survives phase saturation at M iff it survives at {g in M : g <= 2m+2}".
- D2.a75 F13 (1090-1091) Cover-half order: "N(M) ... the smallest m at which A_m is acyclic; max(2, A_relax) <= N <= A_res".
- D2.a76 F14 (1098-1099) Tail run: "T the longest run of consecutive gaps >= 2u'".
- D2.a77 F17 (1116-1118) Fixed-depth counters S^(2)_m, S^(4)_m, S_m and "min E_0/N".
- D2.a78 F18 (1125-1126) Killer profile: "cover-only (y* = 0) or a corridor kill (y* = 7 for the pure alternations, y* = 5 from m37 on)".
- D2.a79 F19/F20 (1135-1136, 1144-1145) The independent-letter model and "the exact null for L".
- D2.a80 F22 (1159-1160) Boundary grammar: "a machine-independent superset of 3,798 half-shapes".
- D2.a81 F24 (1174-1176) Side-word admissibility: "admissible iff some phase makes every prime side avoid every small-gear tooth".
- D2.a82 F26 (1190-1191) "REVERSE-COMPLEMENT is the machine symmetry" on side-words.
- D2.a83 G1 (1199-1200) The involution: "the opening set is exactly closed under k -> -k; k = 0 is its only fixed column; on indices o_t -> o_{N-t}."
- D2.a84 G2 (1205-1207) Sign multiplications: "the affine maps preserving the opening set are the 2^m sign multiplications ...; #fix(sigma_S) = N / prod_{q in S}(q-2)."
- D2.a85 G4 (1221-1223) The self-mirror run: "exactly one self-mirror run per depth, at t_j = -j/2 (mod N), span 2 o_i (j even) or P - 2 o_{M-i} (j odd)"; g_j*.
- D2.a86 G6 (1236-1237) Mirror in transfer coordinates: "k' = (P - k - s) mod P with reversed interior offsets and flanks, residues r -> (P - r) mod q''".
- D2.a87 G7 (1243-1245) Palindrome fixed point: "#occ(w) is odd iff w occurs at k_w = -s/2 (mod P)."
- D2.a88 H1 (1264-1265) Depth-sum: "sum_{j >= 1} W_j(g) = prod_q c_q(g) = N2(g) -- every ordered pair of openings at lag g is the endpoint pair of exactly one run."
- D2.a89 H2 (1274-1278) The local factor: "c_q(g) = q-2 if q | g; q-3 if g = +-2u_q mod q (the literal-link lag); q-4 otherwise"; "c_q(g) = q - nu_q({0,2,6g,6g+2})".
- D2.a90 H4 (1297-1299) Paired Holt recursion: "n_g(M+q') = sum over words w with sum(w) = g of coef(w) n_w(M), coef(w) position-free".
- D2.a91 H5 (1307-1309) Interior disjunction: "density(gap exactly g) = sum_{T subset interior} (-1)^{|T|} D({0,g} u T), D(S) = prod_q c_q(S)/q".
- D2.a92 H6 (1317-1320) Renewal ladder: "for ANY subset Y of the interior offsets, #{k mod P : X open, Y blocked} = sum_{T subset Y} (-1)^{|T|} prod_q c_q(X u T)".
- D2.a93 H7 (1326-1332) Multi-lag exposure bound and "THE RENEWAL FACTOR" (the dropped "no opening strictly between" condition).
- D2.a94 H9 (1345-1347) Suppression: "suppression(j) = F_j - qualmax_j ~ lambda (j-2) ln(1/p_1)".
- D2.a96 H13 (1376-1377) Flank order statistic: "maxflank(w) ~ 2.05 ln(occ(w)) ... FS_max(w) ~ 2.77 ln(occ(w))".
- D2.a97 H16 (1403-1405) Counted word census occ(w).
- D2.a98 H17 (1412-1413) Holes: "gap values absent below the record".
- D2.a99 H19 (1431-1435) Corridor resonance: "large gaps recur at fixed column distances -- multiples of 35".
- D2.a100 H20 (1441-1442) Pinning law (LAW A): "the neighbourhood word of a near-top gap pins its address mod 385 to <= 4 offsets".
- D2.a101 H25 (1480-1484) Odometer order: "sorting openings by CRT phase vector (lex), the adjacent differences take EXACTLY 2n distinct values at n gears"; "an explicit bijection Phi: [0,N) -> O (a generalised van der Corput point set)".
- D2.a102 H26 (1489-1491) COV-SAT / COV-COUNT: "the per-period occurrence count of an alignment is the number of models of the CNF projected to phase variables; count 0 is one UNSAT."
- D2.a103 H27 (1501-1503) Inflation onset: "onset(M -> q') = min span of [(D_4(q'') \ D_4(q')) INTERSECT the transfer's own emissions]".
- D2.a104 H28 (1511) Delta-profile: "delta_q(e) = min(e mod q, q - e mod q)".
- D2.a105 H36 (1572-1576) `three_gear_master`: "distinct + 12 pair side classes = 6 single side classes + 8 triple side classes".
- D2.a106 H39 (1594-1595) "the stride from any open column is the MEX of the union of the gears' tooth schedules".
- D2.a107 H40 (1602-1604) Blocked-stretch anatomy: "maximal stretches are bracketed by coincidence hubs (entry and exit are TRIPLE kills, the mid-run column a deep hub ...)".
- D2.a108 I1 (1612-1613) The window identity: "the admissible pattern and the twins coincide exactly on (y, y^2]: survivors(y,K) = T(6K+1) - T(y)."
- D2.a109 I2 (1620-1622) Window and section: "the kernel's window (q/6, W], W = (q'^2-1)/6, is the opening stretch of the pattern of gears 7..q and includes every lower section."
- D2.a110 I5 (1646-1649) Tolerance: "alpha*(y) = [(y^2-y)/2 - 354]/[S(y) - 328]".
- D2.a112 I10 (1687-1693) Death rung: "the previous gear p enters only through p m with m prime in (p, q'^2/p)".
- D2.a113 I11 (1695-1697) Divisibility lattice: "blocked(p -> q') = union over s of s * open_{<s}((p^2/s, q'^2/s))".
- D2.a114 I13 (1711-1715) Provenance of a new opening.
- D2.a116 I16/I17 (1732-1733, 1739-1742) The walk from q^2 and the layered walk: "stepping by residue tests only from the column holding q^2".
- D2.a117 I19 (1751-1753) Whole anchor cycles: "a cycle is untouched by gear q iff j mod q avoids six residues".
- D2.a118 I20 (1759-1760) Onset lag L0(y): "the lag from the window's start to the first column with both members composite".
- D2.a119 I22 (1771-1773) Rule capacity: "a T <= y^2 where the candidate columns outnumber the maximum possible strikes".
- D2.a120 I23 (1778-1783) Joint umbrella and stack certificate: "inside a window a twin IS a column whose joint umbrella exists over the certifying set; each gear's distance to its next tooth is min((u_q - m) mod q, (-u_q - m) mod q)."
- D2.a121 I25 (1797-1799) Closed-form target: "minimise CRT(v) above a given bound subject to v_q not in {0, -2} for every gear q <= y."
- D2.a122 I26 (1805-1811) Forcing channels and the forcing budget.
- D2.a123 I31 (1844-1849) Phase floor and the hyperbolic block "where c = floor(6m/q) is constant".
- D2.a124 I32 (1854-1855) "Ehat(k) = prod_q ehat_q(k t_q mod q) with t_q = (P/q)^{-1} mod q".
- D2.a125 I33/I34 (1864-1866, 1871-1874) Absolute landmarks: "L* = 13 sits at columns 2452-2464 at every scale"; "the first L=14 at k = 46,133,660,494".
- D2.a126 I36/I37 (1884, 1890-1892) maxload(L); "load-extremal runs ... and length-extremal stretches ... are DIFFERENT families".
- D2.a127 I38 (1897-1899) persistence(L).
- D2.a128 I39 (1905-1908) Fresh blocks: "gear q's fresh blocks sit at qr with r running over the PRIMES in band/q".
- D2.a129 I40 (1914-1916) The gear-at-infinity frame.
- D2.a130 I41 (1923-1925) Reduction A in umbrella language.
1. Tooth-counterfactual family `V(y)` (L1940-1943): "keep the gears and the mirror symmetry (teeth `+-v_q`), let `v_q` range over `{1..(q-1)/2}`; every member has the same period, the same `prod(q-2)` openings and the same per-gear density -- only positions move." Sizes "`|V(y)| = 30 / 180 / 1440 / 12960` at m11/13/17/19". Use: "a clean null model for every alignment statistic" (L1943).
2. Pinned family (L1957, L1944): "pinning `v_{q'} = round(q'/6)`"; "m23 exhaustive in the pinned family (12,960)".
3. Bare alternation / `{5,7}`-admissibility (L1980-1984): the real machine's alternation words `(6,11,6)`, `(6,13,6)`, `(10,19,10)`, `(8,15,8)` tested for being "`{5,7}`-admissible".
5. Section-view counterfactual (L2009-2014): "moving gear 13's teeth to ANY other `v`"; the tooth class compared "among the columns no gear but `s*` touches" against "the cofactor model `ln n / ln(n/s*)`".
6. `{5,7,11}` two-teeth space (L2019-2021): the phase vector `+-u'` ranked on "overcount" and "lone" among 11,550 members; "the degenerate `{5,7}` mirror space".
7. Case-split covering certificate (L2027-2031): "\"machine `y` has a fully blocked stretch of width `W`\" is a covering polytope with one 0/1 variable per phase tuple of every gear and pair; an infeasibility certificate is an exact rational DUAL proving `F(y) <= W` from the primes alone -- no census, no period, no word list. Fixing the phases of the `k` smallest gears (the CASE SPLIT) shrinks the position set; a certificate in every case certifies the rung."
8. Restricted covering vehicle `RelaxStar(gears, W, held, ws, openpts)` (L2041-2043): "runs the composed covering LP on `[0,W)` minus what the held gears strike minus the required-open positions."
9. `reflect` and `hits` (L2065): "`reflect(hits(q,r,W)) = hits(q, (1-W-r) mod q, W)` with `reflect(i) = W-1-i`".
10. Boundary-blocked translation and value classes (L2074-2077): "if `pos(ws+t) = pos(ws) - t` as subsets of `[0,W)` ... with `rho(i) = i - t`"; "the VALUE CLASSES of a case split are exactly the orbits of {mirror, translation}".
11. `L*(y)` (L2085): "(the level-2 Sherali-Adams threshold)"; "Vacuity ratio `L*/F`" (L2087).
12. Overlap-counting function (L2093-2095): "`f(L) = maxgroupkills(group,L) + sum over remainder of maxkills(q,L)`, and `f(L) >= L` is necessary for a run of `L` to be coverable".
13. Extremal covering, its incidences / efficiencies / multiplicity (L2101-2105): "the extremal covering leaves NO gear idle"; "146 incidences, 1.973 per position"; multiplicity histogram "`{1:56, 2:63, 3:37, 4:10, 5:5, 6:2}` at `y=31`".
14. Residual involution (L2113): "`R(o) = (L-2-o) - s (mod q)` broken by pre-assigning gear 5".
15. Pinned-gears lower-bound construction (L2119-2121): "pin every gear up to `z` at offset 0 and spend one gear from `(z,y]` on each remaining position".
16. Left-taut covering `Cov(L)` (L2127-2129): "`Cov(L)` holds iff there is a covering additionally leaving column `-1` unstruck by every gear; consequently every gear may drop its two offsets `q-2, q-1`."
17. CRT-tuple scan (L2134-2137): "quantifying over the CRT TUPLE with per-gear shifts gives the same 5,005 cases with every modulus a single digit and decision-tree depth `<= 13`."
18. `N(L)` and the covering-count bound (L2149-2151): "`N(L) <= P(1-d)^L`, whence `F_h(y) <= ceil(log P / -log(1-d))`".
19. The single pattern (L2160-2162): "the offset vector is exactly a single residue mod `P`, so the uncovered set is a TRANSLATE of the single pattern `{n : n, n+1 both coprime to P}`".
20. Exposure set `W_q(S)` (L2170-2172): "`W_q(S) = {s-1, s : s in S} mod q`, gear `q` is FORCED to strike one of `S` exactly when `W_q(S) = Z_q`".
21. Minimal forbidden configurations / gap words, the antidictionary (L2185-2196): spans by "restricting positions to multiples of 3 and minimising span"; "(Letters are gap/3.)" (L2196).
22. `w(S)` (L2204-2206): "`|W_q(S)| = w(S)` for every gear `q > span(S) + 1`", "seeing only size and adjacency, never placement".
23. `c_j(L)` (L2212-2214): "`N(L) = sum_j c_j(L) prod_{L < q <= y} (q - j)` with `c_j(L)` independent of `y`".
24. Gap identity, `G(L)`, hazard `h(L)` (L2238-2240): "`N(L) = sum over gaps g of max(0, g-L)`, so `G(L) = N(L) - N(L+1)` and `h(L) = 1 - N(L+1)/N(L)`".
25. `kappa(L)` and `C_y` (L2246-2252, L2262): "`C_y = prod(1 - 4/(q-2)^2)`"; "`kappa(L) = L - sum_{delta <= L} psi(delta) + small`".
26. Pair weight `psi` (L2257-2260): "`psi(delta) = 3C prod_{q | delta} (q-2)/(q-4) prod_{q | delta^2-1} (q-3)/(q-4)` with `C = 0.396880415`".
27. Repulsion form (L2269-2271): "`kappa(L) >= 1` says exactly that conditioning on an open column at 0 REDUCES the expected number of open columns in `(0,L]` by at least `d`".
28. Helpers (L2276-2279): "one offset serves two positions exactly when their distance equals that gear's tooth separation, i.e. `q | 3 delta - 1` or `q | 3 delta + 1`".
29. The domino, `rho(L)` (L2292-2294): "gear `q` blocks the adjacent pair `{o,o+1}` and no later position can share a domino with position 0".
30. Spread (L2299-2301): "every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions of a run of length `i`".
31. Sub-problems of smallest-gear-first splitting (L2307-2310): "removing the smallest gear splits `[0,L)` into its `q_1 - 2` open residue classes, each reindexing to an interval of length `L/q_1` with the remaining separations rescaled to `s_q q_1^{-1} mod q`".
32. The hole problem (L2324-2329): "in the HOLE problem gear 3 must AVOID the hole"; "`F_2(y) = 1 + max run coverable except for one interior position`".
33. Increment constant `C` (L2341): "`F_adjacent(y) ~ C sum_{3<=q<=y} q`".
34. Minimal admissible diameters `w(k)` (L2349-2351): "`w(k) = 2, 6, 8, 12, 16, 20, 26, 30, 32, 36, 42` for `k = 2..12`".
35. The route (A)(B)(C)(D)(E) (L2357-2362): word list / literal span / padded span / flank bound / both-flanks-maximal.
36. Literal-word margin (L2379-2380): "`min over each step's compatible words of F + q' - span - FS_max`".

## Laws, each with its status

- D2.b1 A1 (15-22) Tooth rule. "[kernel]" (`TwoTeeth.kill_spacing`, `kill_spacing_min`, `kill_period`, `teeth_letters`, `gear_side`; `LiteralCapTable.tripled_teeth_antipode`), "asserted for every gear 5..199 and to q = 100000".
- D2.b2 A2 (24-29) Shield and umbrellas. "[exact: gears 5..47; tabulated at 5,11,17,23,29,41,101,1009]".
- D2.b3 A3 (31-36) Self-blocking, low tooth = the gear's own column. "[exact: gear table 5..47]".
- D2.b4 A4 (38-42) "low teeth run 1,1,2,2,3,3,4,5,5,6,7,7,8 and a value appears twice exactly when column u' is a twin pair." "[exact: gear list to 47]".
- D2.b5 A5 (44-50) Teeth never adjacent; "P(x+1 open | x a g-hit) = P(open) g/(g-2) exactly". "[kernel]" (`AnchorChain.neighbour_of_hit`); "[exact: full period {5..23}]".
- D2.b6 A6 (52-56) Column 0 always open; "survivors per period are prod(q-2) regardless of phases." "[exact: elementary, asserted at every machine]".
- D2.b7 A7 (58-62) "wrap = d_0 = 2,3,3,5,5,5,7,7,7,10 at m7..m41." "[exact: nine machines, cyclic_close_r25.py]".
- D2.b8 A8 (64-69) Antipodal columns open; "W_1(g) is even for every g >= 2 and the record gap never occurs once." "[kernel]" (`Mirror.antipode_open`).
- D2.b9 A9 (71-77) Alignment law: "the longest run of consecutive openings of a gear set is the long arc of its smallest gear, q_min - 2u_min - 1 (5->2, 7->4, 11->6, 13->8, 17->10)". "[exact: 103 gear sets, research/alignment.py]".
- D2.b10 A10 (79-85) Points and dominoes; "the prod(q-2k) family collapses at k = 3 and needs q >= 6(k-1)." "[exact: corollary; checked at {3,5,7}]".
- D2.b11 A11 (87-92) Anchor-open columns. "[exact: definitional; kernel-adjacent through Machine19.expT / Corridor.Exposed]".
- D2.b12 A12 (94-100) "a gear q >= 7 hits exactly six anchor-open numbers per run of 30q, one per anchor-open class ..., and leaves q-6 cycles wholly untouched". "[exact: every prime 11 <= q <= 5000]"; limits: "clean ends hold from q = 37 on with listed exceptions at 11,13,17,19,29,31."
- D2.b13 A13 (102-107) The +-1 walk. "[exact: measured for every sub-machine of up to four gears from 5 to 59]".
- D2.b14 A14 (109-114) Gear-3 and gear-5 blocking laws; "F_h = 0 mod 3". "[exact: proved; the mod-3 law checked against all thirteen known F_h]".
- D2.b15 A15 (116-123) Mod-3 dichotomy: "3 | F_d(y) for every gear set iff 3 does not divide e iff d != 0 mod 6". "[kernel]" (`three_survivors_congr`, `three_dvd_gap`, `no_mod_law_above_three`, `F_zero_mod_three`, ...); "[exact: full periods y = 11..23, 15 gap classes]".
- D2.b16 A16 (125-130) "F(2,y) = 3 F_k(y), F2_adjacent = 3 F2_k". "[exact: seven gear sets for F, six for F_2]".
- D2.b18 A18 (138-145) Corridor E_35. "[kernel]" (`Corridor.exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count = 294`, `no_chain_of_forbidden`; `TierA.carrier`, `mem_carrier_of_chain`, `no_chain_of_carrier_empty`).
- D2.b19 A19 (147-152) Completeness lemma: "a shape with n prescribed openings can be blocked by gear q only if q <= 2n." "[exact: proved]"; "harvests disagree on the reach".
- D2.b20 A20 (154-161) 32-cap / horizon theorem: "a prime-carrying run is at most 32 long, at every scale, forever." "[kernel]" (`Corridor.exists_class_in_run`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le`, `n2_packing`); "escalation-checked through gear 23".
- D2.b21 A21 (163-167) Corridor mouth pins the landmark. "[exact: through gears <= 23]".
- D2.b22 A22 (169-173) Load ceiling "P_run <= L - minB(L)", asymptote "1 - 730/5005 = 0.854". "[exact: proved from the B-class census]".
- D2.b23 A23 (175-181) Endpoint law; "G = 34 mod 35 forces a mod 35 in {3,18,33}". "[kernel]" (`Corridor.endpoint_law`, `endpoint_law_34`); "[exact: every gap in five full periods]".
- D2.b24 A24 (183-188) Adjacency law: "the allowed set is empty for 294 of the 1,225 pairs mod 35." "[kernel]" ("decide +kernel, no native_decide, 22 s").
- D2.b25 A25 (190-196) Adjacent-gap exclusion law (mod 5): 6 of 25 classes impossible. "[exact: proved; full-period censuses m11..m31, 1,589 populated lag-1 cells, zero forbidden]".
- D2.b26 A26 (198-203) AP lemma: "no four openings in arithmetic progression with common difference q', for every prime q' > 5". "[exact: proved, verified over all (r,g) mod 5 with g invertible]".
- D2.b27 A27 (205-209) Openings AP theorem: "an AP of L openings has common difference divisible by every gear q < L+2". "[exact: proved; full periods m13..m29, zero violations]".
- D2.b28 A28 (211-216) Strict-alternation cap = 6 (gear 5 alone). "[exact: proved; max strict alternation 6, at column 19125 at both scales, letters LRLRLR]".
- D2.b29 B1 (219-225) Pairwise coincidence is always exactly 4. "[exact: worked in full for all six pairs from {5,7,11,13}]".
- D2.b30 B2 (227-233) Composite-gear lift. "[exact: pair table 5x7 .. 11x13]".
- D2.b31 B3 (235-241) Accumulation model; "all four triples from {5,7,11,13} have exactly 8 coincidence columns." "[exact: verified to n = 3, with worked lists]".
- D2.b32 B4 (243-248) Coincidence hubs. "[exact: the four triples from {5,7,11,13}]".
- D2.b33 B5 (250-253) "pair records 5, 4, 4, 4, 4, 3; triples 7, 7, 6, 6." "[exact: all pairs and triples from {5,7,11,13}]".
- D2.b34 B6 (255-258) "the {5,7} window is columns <= 8; its openings 2, 3, 5, 7 are (11,13), (17,19), (29,31), (41,43) -- every twin in the window." "[exact: machine {5,7}]".
- D2.b35 B7 (260-262) 5x7 map: "period 35, 15 openings, cyclic gap word 2,1,2,2,3,2,5,1,5,2,3,2,2,1,2, record 5". "[exact]".
- D2.b36 B8 (264-269) Roots-of-unity law: "column k is hit by the pair {q,q'} iff 36k^2 = 1 mod qq'". "[exact: verified both directions on the full y=47 window]".
- D2.b37 B9 (271-276) Gap-graded split law. "[exact: all 2850 pairs q < q' <= 400; 753,378 pairs at y = 10007, zero failures]".
- D2.b38 B10 (278-286) "g = 2 is the unique gap that pins at the bottom of every window." "[kernel]" (`twin_pin`, `twin_pin_le`, `twin_split_class_iff`, `twin_mirror_slot`, `twin_product_slot`, `own_slot_pin_gap_two`); "[exact: 81 twin pairs to 3000; uniqueness scan over all pairs q < q' <= 400 found 20 own-column pins, ALL g = 2]".
- D2.b39 B11 (288-294) Tooth-sharing classes of a twin pair; "the mixed class IS the twin-product column (6u'(p+1) - 1 = p(p+2))". "[exact: 60/60 twin pairs to 2000]"; "[kernel] for the product slot".
- D2.b40 B12 (296-300) Redistribution law: "over full periods sharing changes nothing." "[exact/tested: 400 draws per configuration]".
- D2.b41 B13 (302-309) Slot-level sharing: "two gears share a column in exactly 4 residue classes mod qq'". "[exact: slot_interact.py; nine gears 37..71 below 300000 give untouched 50,141 against prod(1-1/q) x anchor-open = 50,165]".
- D2.b42 B14 (311-318) End-zone alignment (a negative): "EXACT SEARCH over n in [1369, 10^7] for all gears 37 <= q <= sqrt(n): zero solutions". "[exact: search; expected fraction 3.1e-2 with 2 gears, 3.8e-14 with 15]".
- D2.b43 B15 (320-324) "the columns struck by every gear at once are exactly the square roots of unity mod the period, scaled by 6^{-1}; 2^n of them." "[exact: sets of one to four gears; crossed formula for all 28 pairs to 29]".
- D2.b44 B16 (326-331) Whole machine as one gcd. "[exact: 11,996 checks across five gear sets, zero disagreements]"; "[kernel]" (`centreSurvivor_iff_twin`).
- D2.b45 B17 (333-336) Refinement law: "open(A u B) = CRT(open A, open B)". "[exact]".
- D2.b46 B18 (338-344) Generating polynomial. "[exact: 30 gear sets of sizes 1-5, zero mismatches]".
- D2.b47 B19 (346-352) Class tree, turn law, non-extinction ("prod(q-2) >= 1 always"), sound prune. "[exact: verified against brute force over all sub-machines of up to three gears from 5..29]"; "[exact: proved]" for non-extinction and the prune.
- D2.b48 B20 (354-360) Sideways-step obstruction. "[exact: statement of the open problem, equivalence-strength]".
- D2.b49 B21 (362-365) Machine slip versus cycle slip. "[standing naming rule]".
- D2.b50 C1 (369-377) Lap/copy structure and the phase bijection. "[kernel]" (`AnchorChain.copy_phase`, `phase_bijective`, machine-free); the 2-copy count "[exact: m11..m23]".
- D2.b51 C2 (379-389) Merge law. "[exact: proved + the whole gap histogram reproduced at four extensions; F = 18,25,34,43,58,88 at six steps]"; "[kernel] for the bound form" (`MergeLaw.newgap_le`, `newgap_le_step`, `newgap_le_max`, `Spectrum.merged_eq`) "plus a four-rung hypothesis-free ladder (`Ladder.D_ladder`, 11->13 .. 19->23)".
- D2.b52 C3 (391-395) T1. "[kernel]" (`TwoTeeth.teeth_letters`); "asserted at all 2,258 primes 11..20000".
- D2.b53 C4 (397-402) T2 residue necessity. "[kernel]" (`MergeLaw.interior_gap_mod`, `floor_of_mod`, `Machine23/29/31/37.merge_alphabet`).
- D2.b54 C5 (404-410) T3. "[kernel]" (`TwoTeeth.spacing_from_lo/_hi`, `next_kill_of_lo/_hi`, `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`, `AnchorChain.no_two_up`, `no_two_down`); "asserted on every run of every full joint period at 11->13 .. 29->31".
- D2.b55 C6 (412-420) T4 deletion spacing. "[exact: proved (three-line mod-q case analysis); tightness measured 12/12, 18/16, 18/18, 24/22]"; "[kernel]" (`TwoTeeth.kills_gap_ge`, `kill_spacing_min`).
- D2.b56 C7 (422-425) T5 fuel-span cap "k <= 1 + span/(2u') <= 1 + 3 span/(q'-1)". "[kernel]" (`TwoTeeth.fuel_span_cap`, `fuel_le`).
- D2.b57 C8 (427-436) Chain condition / chain law. "[kernel] both directions, every gear" (`AnchorChain.chain_law`, `teeth_eq_phase`); "[exact: full periods {5..23}; independent k-frame implementation at machines 13,17,19,23]".
- D2.b58 C9 (438-443) Hit law: "the fraction of landings with no hit is exactly 1 - 2/g". "[kernel]" (`AnchorChain.teeth_eq_phase`, `hop_zero`); "[exact: full period of every machine {5..23}]".
- D2.b59 C10 (445-448) The frame trap. "[recorded error, corrected]".
- D2.b60 C11 (450-454) "all 62 k=3 runs at (gears <= 19, q = 23) have interior word (8,15) or (15,8), span exactly q, 31 of each orientation". "[exact: complete anatomy at (gears <= 19, q = 23)]".
- D2.b61 C12 (456-462) Fuel census: "at gears <= 23 the complete inventory of 3-gap words permitting k=4 is EMPTY; at gears <= 29 and q = 31 there are exactly FOUR qualifying triples, all the word (10,21,10)". "[exact: machines <= 23, <= 29, <= 31, the last streamed over period 3.34e10]".
- D2.b62 C13 (464-469) Fuel non-monotone: "k=3 fuel pairs are 70,964 / 2 / 0 / 0 / 224 and the k=4 triples 216 / 0 / 0 / 0 / 0 at q = 37/41/43/47/53". "[measured/exact: machine <= 31]".
- D2.b63 C14 (471-476) Saturation theorem: "if q - 1 > F(M) then F(M+q) = F_2(M) exactly". "[exact: proved + 48 (M,q) pairs, zero violations]".
- D2.b65 C16 (484-489) Anatomy of the maximising chain; "Excess F(M+q) - F_2(M) reads 15, 6, 6, 0, 3, 9, 18." "[measured/exact: seven steps]".
- D2.b66 C17 (491-497) Realisability CSP. "[exact: proved (CRT); gated on 2,013 tuples at m11/13/17 against a pruned inclusion-exclusion counter, set-equal to full-period censuses (D_4(23), 15,696 tuples)]".
- D2.b67 C18 (499-507) Phase saturation. "[exact: proved, two lines; gated sound against the entire realised-word record -- 37 words at five steps, 0 false kills on 291,675 realised m37 4-tuples]".
- D2.b68 C19 (509-515) Walk screen. "[exact: proved sound; asserted at every step that no realised tuple is removed; walk-screened == walk+emission at all six steps]".
- D2.b69 C20 (517-522) "D_m(M) subset D_m(M+q') for every prime q' > 2(m+1)." "[exact: proved, three lines; seven pairs and arities 2,3,4,5; hypothesis SHARP -- first failure at m = 6,7,8,9 for q' = 11,13,17,19]".
- D2.b70 C21 (524-534) Two-class copy picture. "[exact: proposition, three-line CRT; exhaustive at m11/m13/m17 and sampled at m19/m23; every maximal run of >= 2 hits at m11..m23 -- 8/72/1,088/11,722/243,816 runs]".
- D2.b71 C22 (536-541) Firing law. "[exact: zero violations over 13,062 sites]".
- D2.b72 C23 (543-546) Firing is binary. "[exact]".
- D2.b73 C24 (548-556) Layer law and horizon theorem. "[kernel]" (`Horizon.exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt`; `Layer.layer_novelty`, `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`); "[exact: verified y = 13..79; nine layers 13->17 .. 43->47, seven owing nothing in-band]".
- D2.b74 C25 (558-563) Shadow law: "a gear supplies nothing below q^2". "[kernel]" (`Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq`).
- D2.b75 C26 (565-570) Composite root law. "[kernel]" (`same_census_once`, `same_left_own_value`); "[exact: 13-window worked in full]".
- D2.b76 C27 (572-580) Graded depth and the necessity law. "[exact: verified y = 13..59]".
- D2.b77 C28 (582-586) Square gate: "prime at 5, 7, 13, 19, 29, 37, 43, 47; composite at 11, 17, 23, 31, 41, 53, 59". "[exact: computation, correcting the earlier coprime-stopper hypothesis]".
- D2.b78 D1 (589-595) The padded link. "[exact: two verified witnesses at machine 31, q' = 37, with addresses]".
- D2.b79 D2 (597-603) Onset gate: "q' <= F(M) is necessary for any padded link." "[kernel]" (`TierA.onset_gate`, `padding_at_most_one_below_onset`, "[propext] only").
- D2.b80 D3 (605-610) Padded cost per frame. "[exact: proved one line each way; measured for d = 6, 12, 30]".
- D2.b81 D4 (612-620) Padding lemma: "F_2(M) < 2q' says two padded links can never be adjacent. Companion: if 2q' > F(M) every padded link has size exactly q'." "[exact: every computed step, confirmed over full periods -- padded gaps 0, 0, 86, 6, 2090, 26367 at 13->17 .. 31->37, all of size exactly q', 0 adjacent pairs, max 1 per run]".
- D2.b82 D5 (622-627) Shape law: "j=0 feasible 50%, j=1 32%, j=2 ALWAYS IMPOSSIBLE, j=3 4% of abstract pairs but 0 of 546 actual primes, j=4 ALWAYS IMPOSSIBLE; feasibility is a function of q' mod 210." "[exact: every prime to 4000; j = 2 and j = 4 proved by the AP lemma]".
- D2.b83 D6 (629-635) 50/50 residue law: impossible "for exactly the 12 classes {1,4,6,9,11,16,19,24,26,29,31,34}". "[kernel]" (`TierA.no_adjacent_padded_41`, `equal_padding_forbidden_classes`, `_card = 12`, `padding_shape_dichotomy` "as an iff").
- D2.b84 D7 (637-642) Gear 3 forbids adjacent padded links for d = 0 mod 6. "[exact: proved one line; computed over all probes q' < 400 -- d=2: 34/74; d=4: 40/74; d=6 and 12: 74/74; d=30: 72/72]".
- D2.b85 D8 (644-648) The 37->41 knife-edge: "the census turns on F_3(37) >= 96 against a measured prefix of 95." "[exact]".
- D2.b86 D9 (650-656) The obstruction table (per-step costs and shortfalls). "[exact/measured]".
- D2.b87 D10 (658-661) Padding is tier-blind. "[exact/structural]".
- D2.b88 D11 (663-671) At 31->37: "z=0 114,750,740 runs, max flanked span 71; z=1 26,366 runs, max 88 -- the true record ...; z >= 2: 0. Literal-only would give 71, not 88." "[exact: full period, found independently by two lanes]".
- D2.b89 D12 (673-679) Padded-lag law. "[exact: zero mismatches]".
- D2.b90 E1 (683-690) Attainment theorem (R68) and record law. "[exact: proved both ways; eight steps m11..m37; two out-of-scan confirmations 118 = F(47) and 145 = F(53); F(59) = 161 computed on machine 23's period, ratio 5.3e11; 27,570 counterfactual machines, zero exceptions]".
- D2.b91 E2 (692-696) Exact record algorithm. "[exact: six steps -- 18, 25, 34, 43, 58, 88]".
- D2.b92 E3 (698-703) Word-indexed identity. "[exact: 6/6 steps; binding words (4), (6), (13), (8,15), (10), (10); transfers verbatim to every even d, 13/13, with tier_1 = F_2(M) exactly in every row]".
- D2.b93 E4 (705-710) General-gap merge law. "[exact: 14 of 14 configurations, identity exact, 0 soundness violations, 0 firing misses]".
- D2.b94 E5 (712-714) Degenerate gear (q' | e): "F(M+q') = F_2(M) exactly." "[exact: both degenerate cases]".
- D2.b95 E6 (716-719) "gcd(35,q') = 1, so the tooth condition is CRT-independent of the mod-35 carrier." "[exact: holds because q' > 7]".
- D2.b96 E7 (721-731) Phase-reduction record law. "[exact: {5..7} .. {5..29}, and 31/37 full lower periods, 41 at 36.9% partial with both headline answers still exact]"; "[kernel] at machine 17 at both ends" (`AnchorRecord17.record_max`, `surv_shift`, `phase_is_machine`, `F17_eq_18`).
- D2.b97 E8 (733-739) Nested next-opening formula. "[kernel]" (`AnchorChain.hop_zero/hop_iter/hop_one`); "[exact: equal to the walk at every column on full periods {5,7} .. {5..19}]".
- D2.b98 E9 (741-747) D_g = A_kill. "[exact: identity by argument; 7 for 7 by two vehicles built four rounds apart in different languages]".
- D2.b99 E10 (749-755) Word reduction R89. "[kernel] over an abstract opening enumeration" (`WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, "one named periodicity hypothesis"), "instantiated at m11/m13/m17"; "[exact: 16/16 against the recorded rows]".
- D2.b100 E11 (757-762) Same-tooth lemma R90. "[kernel]" (`WordLegal.same_tooth`, `same_tooth_window`, `literal_even_span`); "[exact: 38 realised legal words, 0 violations]".
- D2.b101 E12 (764-769) Middle-sum lemma (Theorem A). "[exact: proved from T1-T3]; measured Phi_J <= F_2 - b at every non-empty literal even-J cell, margins +5, +10, +9."
- D2.b102 E13 (771-777) Peel bound (Theorem D): "Q*_J <= Q*_{J-1} + min(g_L, g_R)". "[exact: proved, hypothesis-free; the flank consequence asserted at all 27,570 counterfactual machines]".
- D2.b104 E15 (788-794) The F_3 wall; "excess F_3 - (F_2 + s_min) is +1,+1,-3,-4,+1,0,+5,-7 at m11..m37." "[exact: script-verified and gated, f3_middles_r30.py]".
- D2.b105 E16 (796-804) Spectrum-plus-depth certificate. "[exact: proved; table verified at ten steps; certifies 8 of 9 steps whose spectrum is complete]".
- D2.b106 E17 (806-810) Deletion ladder. "[exact: proved (three lines, CRT); asserted at all 32 (M,j) pairs where both sides are known, one equality F_2(17) = 25 = F(19)]".
- D2.b107 E18 (812-819) Lap-phase transfer. "[exact: proved (CRT) + two-sided anchors, m31 ladder 68/85/90/91/90/88 reproduced entrywise; every witness CRT'd to the target machine and re-verified slot by slot]".
- D2.b108 E19 (821-829) Survivor identity / generator. "[exact: proved for every j; verified exactly at j = 2 at six steps ...]"; "[kernel] at 11->13" (`Gen11Sound.generator_sound`, "F_1..F_4(13) <= 11,16,23,26", `DepAudit.lean`).
- D2.b109 E20 (831-836) Kleene identity. "[exact: verified at m11..m29]; the certificate direction [kernel]; the identity itself is not kernel-checked."
- D2.b110 E21 (838-844) The potential. "[kernel] for the certificate direction" (`Potential.IsPotential`, `chain_le_potential`, `D_of_potential`, `merged_le_of_potential`, `Potential19`, `PotentialLadder`).
- D2.b111 E22 (846-854) Word-free criterion Q_j. "[exact: full period m11..m31; equality at 7 of 8 steps]"; "[kernel]" (`MergeLaw.newgap_le_max`, `D_of_qualmax`, `Spectrum.merged_le_of_qual_flat_all`), "instantiated at five hypothesis-free rungs plus two dictionary rungs."
- D2.b113 E24 (862-866) "Q_7(31) = 88 = F(37) exactly". "[exact: machine 31 full period, 3.343e10, 725 s; m41 from a 0.08% prefix]".
- D2.b114 E25 (868-872) The tier table. "[exact: full period]".
- D2.b115 E26 (874-882) k_win and par trading: "k_win <= 3 at all seven measured steps". "[measured/derived 7/7, independently confirmed]".
- D2.b116 E27 (884-890) "correlation(excess share, N3 per opening) = -0.03 over seven steps". "[measured: seven steps]".
- D2.b117 E28 (892-899) Bridge / flank identity. "[kernel]" (`Spectrum.merged_eq`, `merged_le_spectrum`, `merged_le_of_shallow`); "[exact: identity]".
- D2.b118 E29 (901-905) Span-resolved envelope. "[exact: 44 pairs]".
- D2.b119 E30 (907-916) Record shape and genealogy. "[exact: full-period censuses; every record column re-verified at its own machine]".
- D2.b120 E31 (918-924) Record gaps are isolated; "F_2 - F = 2,2,4,5,7,6,5 against q' - s_min = 5,7,9,11,13,15,19". "[exact: full period at seven machines; measured y = 17..29]".
- D2.b121 E32 (926-933) Ordinary at the bottom, made at the top. "[exact: full period {5..11} .. {5..23}]".
- D2.b122 E33 (935-937) Where the record first shows. "[exact: three machines]".
- D2.b123 E34 (939-942) "F(M+q') >= F_2(M) with no computation; the best one-kill run equals F_2 at every rung." "[exact: every rung {5}+7 .. {5..23}+29]".
- D2.b124 E35 (944-947) Chain skeleton at the maxima. "[exact: y = 17..29]".
- D2.b125 E36 (949-953) Interior gaps of the record chain are minimal-stride; "F' - F_2 = 1,0,0,2,0,3,4 against s_min = 2,4,4,6,6,8,10". "[exact: full period, eight rungs, with chain counts]".
- D2.b126 E37 (955-962) Increment law "F(M+q') - F_2(M) <= s_min(q')". "[kernel] at all six LITERAL steps, both halves, hypothesis-free" (`Increment.increment_law_literal_steps`, 1,749 jobs; sharpness `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`); "[measured: 11 of 12 corpus steps, failing at the padded 31->37 by +8; confirmed out of sample at 53->59]".
- D2.b127 E38 (964-967) Triple inequality; "Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0". "[exact: the reduction proved; the table verified]".
- D2.b128 E39 (969-974) Delta_J bounded: "every literal cell lies in [-3,+4] at m11..m41". "[measured: 13 cells, exact per cell, three independent vehicles; OPEN]".
- D2.b129 E40 (976-980) Palindrome dichotomy. "[measured: exhaustive per cell]".
- D2.b130 E41 (982-987) Composition migration. "[measured: four machines]".
- D2.b131 F1 (990-998) Spectrum bound on L. "[exact: PROVED, unconditional given R68 and T3; 12 corpus machines (173 gates) and 165,584 counterfactual machines, zero violations]".
- D2.b132 F2 (1000-1009) Bare-word uniform cap. "[kernel]" (`BareAlt.bareAlt_inadmissible_iff`, `no_gapWord`, `no_bare_run`, `S_card = 28`, `psord_le_five`, `psord_ne_four`, `inadmissible_iff_capC`), "instantiated at m23/m37/m41/m43, three independent vehicles agreeing element for element".
- D2.b133 F3 (1011-1016) "L = max(L_bare, L_pad)". "[exact: theorem]; [measured: L_pad = 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53]; L_pad(53) = 3 is DERIVED."
- D2.b134 F4 (1018-1026) Literal cap theorem. "[kernel] both ways" (`LiteralCap.no_run_seven`, `s_eq`, `literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`, `cap_spectrum_counts`); "verified against every prime <= 5000, 0 mismatches."
- D2.b135 F5 (1028-1033) Polignac cap: "12 is the absolute ceiling over all Polignac configurations, for every gear, forever." "[kernel] (all eight cap_gcd_* and capOf_le_twelve depend on NO axioms at all; each cap checked sharp)."
- D2.b136 F6 (1035-1040) mod-105 = mod-210. "[exact: exhaustive over every prime q' <= 1200 coprime to 105; class invariance per d over ~300 primes each]".
- D2.b137 F7 (1042-1047) Single-cycle reduction. "[exact: single-walk max run = all-starts max run, zero mismatches over all 8 gap classes x 48 classes]"; "the enabling lemma exists_mul_mod_eq is [kernel]."
- D2.b139 F9 (1059-1063) psMax = capC, distribution "{2:24, 3:4, 4:14, 6:6}". "[kernel]" (`AlternationOrder.ps_max_eq_capC`).
- D2.b140 F10 (1065-1072) Alternation ceiling: "ceilings 6, 2, 2, 2, 5, 3, 3, 4 at 31->37 .. 61->67 against measured A_kill = 4, 3, 3, 3, 5, 4." "[exact: script-verified, gated; A_kill(47->53) = 5 sat EXACTLY at its ceiling]".
- D2.b141 F11 (1074-1081) CORRCAP "4, 2, 3, 5, 25, 25, 11, 5 at 19->23 .. 47->53, and INFINITE from 53->59 on". "[exact: an explicit automaton on the 35 x 3 corridor states with cycle detection; R75's row reproduced 9/9 by two lanes]".
- D2.b142 F12 (1083-1088) EXPCAP row "1,1,1,4,2,3,5,18,13,10,5,21 at m11..m53". "[exact: proved; asserted at every (M,m) cell m11..m53]".
- D2.b143 F13 (1090-1096) "measured N = 2,2,2,3,2,3,4,3,3 at m11..m41". "[exact: decided by CRT at m11..m41, research/cover_order.py, reproducing R75's hand-computed row by a different vehicle]".
- D2.b144 F14 (1098-1102) Tail-run cap; "T = 3, 2, 4, 3, 4, 5 across 11->13 .. 29->31." "[exact: theorem, one line]".
- D2.b145 F15 (1104-1108) Span law "span >= floor((k-1)/2) q". "[exact: proved]".
- D2.b146 F16 (1110-1114) Literal span law. "[exact: verified, route_transfer_audit.py]".
- D2.b147 F17 (1116-1123) Fixed-depth counters: "S^(2)_m = S^(4)_m = S_m at all 21 measured cells (m19..m37)". "[exact: proved for fixed-depth truncations given the measured EXPCAP growth];
- D2.b148 F18 (1125-1133) Killer profile. "[measured: exact CRT decisions at m19..m41, 0 realised and 0 undecided at the full machine; cover-only verdicts at m19/m23 re-derived by a direct period scan]".
- D2.b149 F19 (1135-1142) "L is a density statistic; its last unit is not." "[measured: exact censuses, exact CRT decisions, one model used as an instrument]".
- D2.b150 F20 (1144-1150) The exact null for L. "[exact: two independent routes agreeing to three decimals; m41..m47 rows labelled PROXY]".
- D2.b151 F21 (1152-1157) "exactly 2 candidates per k". "[exact]".
- D2.b152 F22 (1159-1164) Boundary grammar: "cross-machine full-shape recurrence is ZERO (0/24, 0/20, 0/102, 0/30, 0/22)". "[exact: superset; negative on stabilisation]".
- D2.b153 F23 (1166-1172) k = 4 fuel-site census: "exactly 4 sites with word (10,21,10) ... and ZERO sites for the grammar's other permitted word (21,10,21)"; "At 31->37 there are 216 k=4 sites in BOTH orientations." "[exact: machine 29 and machine 31 full periods]".
- D2.b154 F24 (1174-1181) Finite word language (gears <= 13): "all 2^L words admissible through L = 4, first exclusions at L = 5 ..., plateau by L = 18, EMPTY FROM L = 33 ON". "[exact: gears <= 13]".
- D2.b155 F25 (1183-1188) Word recurrence. "[measured: y = 3163, 10007; all 757 observed words admissible, zero failures]".
- D2.b156 F26 (1190-1195) Mirror and parity laws on words. "[exact: parity proved; the distribution measured]".
- D2.b157 G1 (1199-1203) "[kernel]" (`Mirror.mirror_gear`), "instantiated at m11 and m29."
- D2.b158 G2 (1205-1211) The full symmetry group is Z/2. "[exact: proved + brute-forced over all 92,400 affine maps at m11 and all 2P rotations and reflections at m11/m13]".
- D2.b159 G3 (1213-1219) "W_1(g) is even for every g >= 2; only the count of gaps of size 1 is odd; record gaps come in mirror pairs summing to P - F." "[exact: proved + measured; record multiplicities 12,20,20,4,2,4,[2],[4] at m13..m41, all even]"; kernel halves `Mirror.even_card_involution`, `window_count_even`, `none_of_at_most_one`, "instantiated at m11."
- D2.b160 G4 (1221-1226) Self-mirror stretch located; "g_j* = j (mod 2)"; "at depth 2 it is 2 d_0." "[exact: proved; verified against the exact full-period W_j censuses at m11..m29 for every j <= 12]".
- D2.b161 G5 (1228-1234) "The self-mirror stretch is never word-legal at depth >= 3." "[exact: proved; gated at m11..m23, J = 2..7, 185 assertions]".
- D2.b162 G6 (1236-1241) "k + k' + s = P". "[exact: proved + all 24 exact record stretches on file (150 gates); the two F_2(59) maximisers an exact mirror pair including flanks, kernel-checked as CrtSlots.mirror_59]".
- D2.b163 G7 (1243-1248) "#occ(w) = #occ(reverse w) exactly". "[exact: proved; gated on the exact 4-tuple dictionaries at m23/29/31/37 and on two CRT transfer supersets]".
- D2.b164 G8 (1250-1254) "F_2 >= 2 d_0." "[exact: theorem + closed form; gated at 15,217 counterfactual machines]".
- D2.b165 G9 (1256-1261) Mirror closure of record stretches. "[exact: full periods to y=23; streamed 1.078e9 for y=29]".
- D2.b166 H1 (1264-1272) Depth-sum identity. "[exact: proved, one line; integer-exact m11..m29 for g = 1..64]"; "[kernel] in both halves at m13" (`DepthSum.window_depth_unique`, `depth_partition`, `local_factor_{5,7,11,13}`, `depth_sum_at_13`, `depth_sum_hl_form`).
- D2.b167 H2 (1274-1285) Local factor. "[exact: proved; gears 5..31 at all lags, zero mismatches; 16,500 brute-force checks for the n-point form, gears 5..43, n = 1..5]"; "[kernel] at four gears."
- D2.b168 H3 (1287-1295) c_5 c_7 and missing stretch lengths. "[measured: full periods m19, m23, m29]".
- D2.b169 H4 (1297-1305) Paired Holt recursion. "[exact: four rungs including the full WORD-census level (6,714 words at 5005->85085; 10,489 at 85085->1616615); paper proof elementary]".
- D2.b170 H5 (1307-1315) Interior disjunction. "[exact: object; measured convergence against exact full-period counts at m19]".
- D2.b171 H6 (1317-1324) Renewal ladder. "[exact: proved (inclusion-exclusion + CRT) + every bound asserted >= the exact full-period census where one exists]".
- D2.b172 H7 (1326-1334) Multi-lag exposure bound. "[exact: rigorous inequality; measured SHORT by a factor 2-29]".
- D2.b173 H8 (1336-1343) Anti-correlation law: "a strong deficit at lag 1 (EXACT ZERO at m11..m17), a rebound above independence at lag 2, independence restored by lag 4-5". "[measured: joint gap-pair census, m11..m29]".
- D2.b175 H10 (1356-1361) Shallow flatness. "[measured 6/6 and 7/7; neither half proven; m37/m41 are prefix lower bounds]".
- D2.b176 H11 (1363-1368) Ordering of the three lemmas. "[exact: implications; the middle one measured false]".
- D2.b177 H12 (1370-1374) Compatibility restriction is load-bearing. "[exact: from the measured spectra plus the fuel census]".
- D2.b178 H13 (1376-1383) Flank order-statistic law. "[measured: 12 word-steps]".
- D2.b179 H14 (1385-1394) Structural suppression: "every well-sampled compatible word sits BELOW the null at p = 0.0000 ... THE EXCEPTION: (10,21,10) at 29->31". "[measured: full period, 14-row table]"; "ONLY (i) IS A THEOREM."
- D2.b180 H15 (1396-1401) Target in occurrence form. "[measured/derived: r20; four tests]".
- D2.b181 H16 (1403-1410) Counted word census. "[exact: full period, gated five ways -- count = prod(q-2), weighted sum = P, max = F, max pair = F_2, every table mirror-symmetric]".
- D2.b182 H17 (1412-1420) Hole list; "five of six holes are filled by the very next gear, no hole is ever CREATED below the previous machine's F". "[exact: full period m11..m29, four transitions]".
- D2.b183 H18 (1422-1429) Residue law of the gap histogram. "[measured: full period, machines 11, 17, 23, 29, every entry moving monotonically and settling]".
- D2.b184 H19 (1431-1439) Corridor resonance. "[measured: full-period exact counts, five machines]"; closed form in `corridor-eigenvalue-closed-form.md`.
- D2.b185 H20 (1441-1448) Pinning law. "[exact: containment 0 fails in 206 words, machines 13-29, full periods; tightness 71-85%]".
- D2.b186 H21 (1450-1455) Address pinning of the record stretch. "[exact: per machine, y = 13..29, streamed 1,078,282,205 for y=29]".
- D2.b187 H22 (1457-1462) Minimum separation of record stretches. "[measured: full periods, gears <= 11..23]".
- D2.b188 H23 (1464-1470) Two maximal stretches are never adjacent. "[exact: machines 13, 17, 19, 23; the tier-A piece kernel-checked as Machine13.no_11_11_chain with no period scan]".
- D2.b189 H24 (1472-1478) Near-top gap grammar. "[measured: y = 13..29]".
- D2.b190 H25 (1480-1487) Two-n gap reordering. Fried-Sos)]".
- D2.b191 H26 (1489-1499) Exact-count route; "RECORD MULTIPLICITY LADDER: the record gap occurs exactly 4, 2, 4, 2, 4 times per period at m23, m29, m31, m37, m41". "[exact: every model CRT'd to its column and machine-verified; ...]".
- D2.b192 H27 (1501-1509) Inflation-onset law. "[measured: refined form 31 of 31 across six output arities and two screens; simple form 16 of 25; causal version 8/8]".
- D2.b193 H28 (1511-1518) Delta-profile. "[exact: exhaustive; precision and recall 100% up to gears <= 13]".
- D2.b194 H29 (1520-1526) Extension versus compromise. "[exact: for the computed machines; persistence measured ...]".
- D2.b195 H30 (1528-1536) Paired-Jacobsthal values; "Twins are the easy end". "[exact: exhaustive to y = 17; y = 19 only a lower bound]".
"[exact: all 31 classes at gears <= 13]".
"[exact: every prime q' <= 1200 coprime to 105, all 8 classes; independently reproduced in the kernel]".
- D2.b198 H33 (1550-1555) Slot-cap at gap 2d. "[kernel]" (`proofs/Polignac.lean`).
- D2.b199 H34 (1557-1561) Per-gap reduction `gapPairs_infinite_iff_survivor_in_window (d)`. "[kernel]".
- D2.b200 H35 (1563-1570) Placement, injectivity, counting primitives. "[kernel]" (`proofs/Placement.lean`, `proofs/Polignac.lean`).
- D2.b201 H36 (1572-1579) Side classes and the three-gear master identity. "[kernel]; verified first over 105 pairs, 210 ordered pairs, 60 two-sided triples, and 5 gear triples x 5 window lengths to t = 5005."
- D2.b202 H37 (1581-1584) Semiprime refinement. "[kernel]".
- D2.b203 H38 (1586-1592) One-kill lemma. "[exact]; [kernel] in R-form" (`Gear.R_prefix_le`).
- D2.b204 H39 (1594-1600) Mex of the tooth schedules. "[exact: verified to agree with the walk]".
- D2.b205 H40 (1602-1609) Anatomy of a blocked stretch. "[exact: machine {5..19}, full walk recorded]".
- D2.b206 I1 (1612-1618) Window identity. "[exact: y = 11..1009]"; "[kernel]" (`BlockedSlots.survivor_iff_twin`, `twins_infinite_iff_survivor_in_window`, `Horizon.twin_of_no_prime_factor_lt`).
- D2.b207 I2 (1620-1627) Full-period figures at q = 7..23 (period, worst run, W, open in window, run entering the window). "[exact: full-period computation]".
- D2.b208 I3 (1629-1635) Worst stretches sit "deep in the period, in mirror pairs ..., never at the window; the run at q^2/6 is at most 0.663 of the section (worst at q = 137) to q = 5000." "[measured: to q = 5000; mirror pairing exact]".
- D2.b209 I4 (1637-1644) "F(q) < W(q) - q/6 forces an opening in the window"; "measured F/W = 0.25 flat from q = 5 to 53". "[measured: the ratio]; [exact: the implication]; the budget inequality holds at every computable rung through 59 (203 against 204 at 53->59)."
- D2.b210 I5 (1646-1653) Tolerance theorem. "[exact: conditional theorem; checked at every prime y in [53, 1e6], zero failures, worst ratio 0.6557 at y = 113; beyond 1e6 by Rosser-Schoenfeld]".
- D2.b211 I6 (1655-1662) The two lemmas "measured <= 1.24q and <= 1.62q at their separate maxima". "[exact: the tolerance arithmetic; the two lemmas measured, open]".
- D2.b212 I7 (1664-1667) "F_k(y) <= (y^2-y)/6 holds with a factor of 2.3 to 3". "[measured: every gear set to the corpus limit]".
- D2.b213 I8 (1669-1674) "the maximal blocked stretch tracks ~0.45-0.49 log^3(member)/6 columns". "[measured: y = 101..100003; 27.4M twins generated and verified]".
- D2.b214 I9 (1676-1685) "every one of 667 sections to q' = 5003 holds a twin; G_S/|S| is below 1 everywhere, max 0.684 at 29->31". "[measured: section_probe_r29.py, 8 of 9 gates; the failure S4 is a bookkeeping error]".
- D2.b215 I10 (1687-1693) "gears 5..p are exact in the section and q' does nothing in its own section". "[exact: forced]; [measured: 667 sections -- gear p is the death rung of at most 3 columns, and of NONE at 77% of sections with q' >= 500]".
- D2.b216 I11 (1695-1701) Divisibility lattice. "[measured: gated over 666 sections, per-gear bands contiguous]".
- D2.b217 I12 (1703-1709) Residue vectors uniform: "TV 0.0026 (mod 5), 0.0033 (mod 35), 0.0097 (mod 385)". "[measured: 667 sections, 8/10 gates]".
- D2.b218 I13 (1711-1716) Provenance. "[measured: 130,664 new twins over 667 sections]".
"[measured: 667 sections, exploratory, not pre-registered]".
- D2.b220 I15 (1726-1730) "every section to q = 5000 holds a twin". "[exact: to q = 5000, section_trend.py]".
- D2.b221 I16 (1732-1737) Walk from q^2. "[exact: slot_walk.py, all landings verified twins]".
- D2.b222 I17 (1739-1744) Layered walk: "667 walks, EVERY landing a twin pair; walk length median 19, maximum 265 at q = 4637"; "total hops equal the walk length in every walk (an identity ...)". "[exact: 667 primes, layered_walk.py]".
- D2.b223 I18 (1746-1750) First opening past q^2. "[measured: to q = 5000]".
- D2.b224 I19 (1751-1757) Whole anchor cycles: "1,226 sections, 1,088 with no open cycle, 121 with one, 16 with two, 1 with three". "[exact: below 10^8, 156 such cycles]".
- D2.b225 I20 (1759-1765) "L0(y) <= 27129"; measured "max L0 = 17". "[exact: unconditional theorem; measurements exact]".
- D2.b226 I21 (1767-1769) "The first double column is k = 20." "[exact]".
- D2.b227 I22 (1771-1776) Rule capacity forces an opening "for 75 values of y between 6 and 88". "[exact: corrected figure]".
- D2.b228 I23 (1778-1786) Umbrella jumping. "[exact: scaled to y = 100003, 1.67e9 columns, 27,412,929 twins, 180,504 quadruplets]".
- D2.b229 I24 (1788-1795) "The gap has no closed form." "[exact: three implementations cross-checked on 28,000 consecutive odd n, zero disagreements]".
- D2.b230 I25 (1797-1803) Closed-form target; "the unit-pair count equals the twin count below y^2 exactly at y = 5..29". "[exact: restatement]".
- D2.b231 I26 (1805-1814) Forcing channels: the self-certifying family is 10 columns "with nothing further to k = 300000". "[exact/measured to k = 300000; the deficit becomes permanent at k = 50]".
- D2.b232 I27 (1816-1822) "for any depth z, twin columns and non-twin columns share every residue up to z". "[exact: explicit construction at five depths]".
- D2.b233 I28 (1824-1830) Constraint concentration. "[measured at k0 = 1e9, 1e12, 1e14, 1e16]".
- D2.b234 I29 (1832-1836) "4,327 events, 4,327 root, 0 redundant." "[exact: measured 4327/4327]".
- D2.b235 I30 (1838-1842) Fragile columns. "[measured: one window at one scale]".
- D2.b236 I31 (1844-1852) "MAXIMUM GEARS SHARING A BLOCK = 1." "[exact/measured]".
- D2.b237 I32 (1854-1862) Spectrum factorises. "[exact: agrees with a direct FFT to 1.1e-16 across all 5005 frequencies for (5,7,11,13)]".
- D2.b238 I33 (1864-1869) Absolute landmarks. "[exact: one absolute segmented scan of k = 1..1.2e10]".
- D2.b239 I34 (1871-1877) Record-run addresses. "[exact: exhaustive scan, independently verified]".
- D2.b240 I35 (1879-1882) "P-rate plus n2-rate = 1." "[exact: within the examined records]".
- D2.b241 I36 (1884-1888) Load-length frontier. "[exact/measured at three scales]".
- D2.b242 I37 (1890-1895) Two extremal families. "[measured: y = 1009, 3163, 10007]".
- D2.b243 I38 (1897-1903) Persistence. "[exact at L=1; conjectural for L >= 2]".
- D2.b244 I39 (1905-1912) Fresh-block recursion. "[exact: by law L3, computed over all 1e6 candidate pairs to midpoint 6e6, 168 bands]".
- D2.b245 I40 (1914-1921) Gear-at-infinity frame. "[exact: steps 1-5 proved; step 6 open and equal to Reduction A]".
- D2.b246 I41 (1923-1929) Reduction A in umbrella language. "[exact: the alignment law proved; the localisation open, kernel-checked equivalent to the conjecture]".
- D2.b247 I42 (1931-1937) README observation. "[informal observation, predating everything else]".
1. J1 the family (L1940-1946): same period, same `prod(q-2)` openings, same per-gear density. Status "`[exact: exhaustive at m11..m19; m23 exhaustive in the pinned family (12,960)]`".
2. J2 record law family-wide (L1948-1953): "`max(F_2(M), max_{J>=3} Q*_J(M;q')) = F(M+q')` EXACTLY at every one of 27,570 counterfactual machines, zero exceptions." Status "`[exact: 27,570 members]`".
4. J4 `L` not capped on the family (L1964-1970): "max `L` over the full family is 1, 3, 3, 3, 5 at 7->11 .. 19->23 against the real machine's 0, 1, 1, 1, 2". Status "`[exact: exhaustive at five steps, 165,584 rows]`".
5. J5 residual violators not a congruence on `F(M)` (L1972-1978): sensitivity "34.0% at 17->19 and 5.6% at 19->23"; "94.4% of residual violators are not congruent to a legal letter". Status "`[exact: pinned family, three steps]`".
6. J6 where the teeth enter `L` (L1980-1990): "`P(L>=3 | bare alternation {5,7}-admissible)` = 0.006 / 0.101 / 0.272 / 0.320 and `P(L>=3 | not admissible)` = 0.0000 / 0.0000 / 0.0001 / 0.0000 at 13->17 .. 23->29".
7. J7 twin machine a low-`F` outlier (L1992-1999): "`F(twin)` sits at the 20.0 / 18.1 / 26.4 / 17.1 / 11.9 percentile at m11..m23". Status "`[exact: exhaustive m7..m23, pinned at m23]`".
10. J10 real phase vector not extremal for anything else (L2019-2023): "`+-u'` ranks 1716th of 11,550 on overcount and 2536th on lone". Status "`[exact: full enumeration]`".
11. K1 case-split covering certificate (L2027-2039): "ten rungs 7->11 .. 41->43, the eleventh 47->53 at `W = 171` by 8,077 certificates, tight `F` at five machines (`F(19) <= 25`, `F(23) <= 34`, `F(29) <= 43`, `F(31) <= 58`, `F(37) <= 88`)". Status "`[exact: rational duals re-checked from their own integers; kernel-transcribed at 19->23 (`CaseCert23`), 29->31 (`CaseCert31`), 31->37 (`CaseCert37`, 385 cases in 35 tiers) and three increment rungs (`IncCert23/29/31`)]`".
12. K2 restricted covering vehicle (L2041-2053): "scan-free exact `F_2(19) = 31` and `F_2(23) = 39`". Status "`[exact: rational arithmetic on every verdict ...]`; kernel-checked at the 19->23, 29->31 and 31->37 rungs."
13. K3 lowest-blocker identity (L2055-2062): "`1 + #{(a,b) : a<b, both strike x, no gear below a strikes x} = #{a : a strikes x}`". Status "`[kernel]`, NO AXIOMS (`CaseSplit.lowest6`, `lowest7`, `CaseSplit5.lowest5`, `degpos5/6/7`)".
14. K4 mirror as a symmetry of the certificate (L2064-2072). Status "`[exact: theorem with proof; gated at every gear of m11..m47 at W = 74, 95, 104, 132; 385/385 transcribed certificates re-verified from JSON alone at 31->37]`".
15. K5 boundary-blocked translation (L2074-2082): class counts "11 of 35 at m37 `W=95 k=2`; 14 of 35 at m41 `W=104 k=2`", "1,391 classes against 2,503 orbits" at m53. Status "`[exact: theorem; 484 translation transcriptions from 330 of 385 certificates, every one re-verified from JSON]`".
16. K6 pairwise convexity computes the record through m17, stops at m19 (L2084-2091): "`L*(y)` ... equals `F` exactly at m11, m13, m17 (7, 11, 18); at m19 `L* = 27` against `F(19) = 25`". Status "`[exact: soundness proved; every claimed bound carries an exact rational dual verified in integer arithmetic; the m19 SDP verdicts are numerical and flagged]`".
17. K7 overlap counting (L2093-2099): "`y=23: 34 true vs 50`; `y=29: 43 vs 135`; Status "`[exact: certificate, measured to y = 43]`".
18. K8 extremal covering exhausts every gear (L2101-2108). Status "`[exact: witnesses at y = 19, 23, 29, 31]`".
19. K9 translation and reflection symmetry of coverings (L2110-2117): "`F(2,y) = 129, 174, 264, 273, 309`" at `y = 29..43`; "`F(2,47) = 354`, `F_k(47) = 118`". Status "`[exact: y <= 47; all eleven values y = 5..41 recomputed from L = 1 with the break in place, every one matching]`".
20. K10 elementary lower bound on the record (L2119-2125): "`F(2,y) >= max{L : |S(2,z) cap [0,L)| <= pi(y) - pi(z)}`". Status "`[exact: computable by finite check]`".
21. K11 left-taut equivalence (L2127-2132). Status "`[exact: exhaustive over ALL offset tuples, y = 11/13/17, at every L from 1 to F+2, zero mismatches]`".
22. K12 CRT-tuple scan technique (L2134-2138). Status "`[kernel-validated technique]`".
24. K14 covering-count conjecture (L2149-2156): "`N(L) <= P(1-d)^L`". Status "`[open]`; verified with zero violations for every gear set containing 3 up to `P = 4.8e6`, and exhaustively at `y = 19, 23, 29, 31` over 4.8e6, 1.1e8, 3.2e9 and 1e11 offset vectors, worst ratio exactly 1.000000."
25. L1 CRT collapse (L2160-2168): "`F(2,y) = 1 + the maximum gap of that pattern`". Status "`[exact: proved (short CRT); the all-offsets-1 configuration attains `F(2,y)` exactly at y = 7..29, ratio 1.000 in all seven cases, the last by segmented sieve over 3.2e9 positions]`".
26. L2 exposure criterion "(the master rule)" (L2170-2174): "`#{m : every position of m+S is open} = prod_q (q - |W_q(S)|)`". Status "`[exact]`".
27. L3 minimal size law (L2176-2183): "gear `q` can be forced to strike one of `S` only if `|S| >= (q+1)/2`, and the bound is ATTAINED". Status "`[exact: proved with an attaining construction; exhaustive to q = 19, the construction checked for all 45 odd primes below 200]`".
28. L4 minimal span grows like `1.9q`; large gears force nothing new (L2185-2192): "`span = 6, 12, 18, 24, 30, 36, 42, 54, 60` at `q = 5..31`, ratio 1.20-1.94; gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`". Status "`[exact: minima by bitmask DP; the gear census exhaustive inside a box of word length 16, reproduced at a smaller box]`".
29. L5 minimal forbidden gap words of the small gears (L2194-2197): "gear 5 forbids ten (`11, 13, 16, 24, 31, 42, 61, 121, 151, 222`); gear 7 seventeen; gear 11 one hundred and seventy, of lengths 5 to 9; gear 13 has one of span 24." Status "`[exact: enumeration]`".
30. L6 admissibility is factor-closed (L2199-2202). Status "`[exact]`".
31. L7 factorisation law (L2204-2210): "`|W_q(S)| = w(S)` for every gear `q > span(S) + 1` (the threshold is `span+1`, not `span`)". Status "`[exact: verified with zero exceptions for L = 9, 12, 15, 18 against gear sets to 31 once the threshold was corrected]`".
32. L8 `c_j(L)` decomposition (L2212-2218). Status "`[exact: verified by reassembling N(L) at y = 13, 19, 23, 31]`".
33. L9 per-`J` recipe does scale (L2220-2227): "visits only 2, 4, 10, 19, 61, 181, 289, 721, 2548 subsets at `L = 1..39` against `2^39 = 5.5e11`; EVERY visited subset contributes". Status "`[exact: built and measured -- an explicit REVERSAL of the earlier \"does not scale\" judgement]`".
34. L10 tight `L` are a short fixed list (L2229-2236): "ranked, the tight starts are `1, 6, 3, 21, 15, 9, 24` with 30, 39, 45, 54 behind". Status "`[measured: y = 13..401; y=23 computed twice independently; y=29 and 31 over 3.2e9 and 1e11 offset vectors]`".
35. L11 gap identity and hazard form (L2238-2244): "the target `N(L) <= P(1-d)^L` is exactly `h(L) >= d` for every `L`". Status "`[exact: zero mismatches for gear sets {3,5,7} through {3,5,7,11,13,17}, 22,275 gaps in a period of 255,255]`".
36. L12 proved hazard cases and the extremal gear set (L2246-2255): "`L=1` is `C_y = prod(1 - 4/(q-2)^2) <= 1`, true term by term; `L=3` reduces to `prod(1-2/q)^2 >= prod(1-4/q)` ...; `L=6` uses `C = (8/3)B` exactly and `Y = 0` by the gear-5 law; `L=9` holds from `y = 17` with `y = 7, 11, 13` checked exactly in integers. `{3,5,7}` IS the extremal gear set". Status "`[exact: proved for every y at L = 1, 2, 3 in the column frame -- \"to my knowledge, the first cases of form (b) proved in the k-frame\"]`".
37. L13 pair weight `psi` (L2257-2267): "the MEAN of `psi` is exactly 3 (running means 2.6926 .. 2.99976 to `L = 3e5`)". Status "`[exact: closed form checked against direct pattern counts for 150 deltas at y = 19 and against measured kappa at y = 100003 for thirteen L; the closing inequality `sum psi <= L-1` verified over every block start to L = 5e6 (1.67M cases), minimum 1.6343 at L = 6]`".
38. L14 repulsion form (L2269-2274): "`v(1) = v(2) = 0` outright". Status "`[exact: identity; measured margins]`".
39. L15 helper condition (L2276-2282). Status "`[exact: zero mismatches over gears 5 to 299 and delta 1 to 39]`".
40. L16 adjacency annihilated at gear 3 (L2284-2290): "hence `h(1) = d/(1-d)` exactly". Status "`[exact; measured]`".
41. L17 the domino (L2292-2297): "`rho(L) <= rho(1)`". Status "`[exact: verified at every L up to F_h for y = 7..19, peak always at L = 1]`".
42. L18 spread lemma (L2299-2305). Status "`[exact: proved; measured for q = 5, 7, 11, 29]`".
43. L19 smallest-gear-first splitting (L2307-2314). Status "`[exact: algebra; sub-problem negative correlation measured with zero violations for {7,11,13}, {7,11,13,17}]`".
45. L21 hole mechanism (L2324-2332): "`F_2 = 21, 33, 48, 75, 93, 117, 165` at `y = 7..29`, exact in all seven cases". Status "`[exact: mechanical account, validated against the pattern]`".
46. L22 maximal gaps strongly isolated, early form (L2334-2339). Status "`[measured: y = 19, 23, 29]`".
47. L23 increment constant `C` (L2341-2347): "`C` measured between 0.808 and 1.354"; "`C <= 1.8` suffices for every `y >= 29`". Status "`[exact: steps 2 and 3 elementary; C measured over thirteen exact values]`".
48. L24 the disjunction, priced (L2349-2355): "over `(43, 1849]` an 8-tuple of diameter 26 averages 1.192 primes, so some `m` must carry two -- verified directly, 666 such `m`, the best at `m = 1601` carrying 7 primes among the 8 offsets". Status "`[exact]`".
49. L25 route (A)-(E) as the archive left it (L2357-2365): "(A) ... PROVEN, formally partial (the enumeration is computed, not checked); (B) ... PROVEN and now universal over every even gap; (C) ... PROVEN, closed in the kernel at r19; (D) flank bound: OPEN, the sole gap; (E) both-flanks-maximal: PROVEN but later recorded OFF-TARGET." Status "`[as recorded at the end of round 19]`".
50. L26 (D) is the hypothesis localised, not weaker (L2367-2371): "equivalent to `incr_k <= q'`, localised to `<= 6` pinned words per step". Status "`[exact: equivalence; margins measured]`".
51. L27 (D) as a mid-tail x mid-tail pair-sum bound (L2373-2377). Status "`[open at every step; margin >= 0.19q' measured]`".
52. L28 margin trajectory, literal words (L2379-2384): "+12 (0.923q', word (4)), +10 (0.588, (6)), +12 (0.632, (13)), +14 (0.609, (8,15)), +20 (0.690, (10)), +16 (0.516, (10)) at 11->13 .. 29->31". Status "`[exact: full period, six steps]`".

## Regularities whose mechanism is open

- D2.c1 A7 (59-62) "wrap = d_0 = 2,3,3,5,5,5,7,7,7,10 at m7..m41";
- D2.c2 A21 (163-167) The longest saturated stretch sits at the corridor mouth: "at gears <= 17 and <= 19 the extremal corridor's absolute start IS column 2452". Through gear 23 only.
- D2.c3 A23 (180-181) "measured concentration EXCEEDS the forcing (at m19 all twenty records sit at the single residue 5 of nine allowed)."
- D2.c4 A27 (207) "the longest equal-gap run (measured 3-4 everywhere, g = 5 every time)".
- D2.c5 A12 (99-100) "clean ends hold from q = 37 on with listed exceptions at 11,13,17,19,29,31."
- D2.c6 A22 (172-173) "reality sits far below (0.52 at L = 100)" the proved ceiling 0.910.
- D2.c7 B5 (250-253) "pair records 5, 4, 4, 4, 4, 3; triples 7, 7, 6, 6" - "the record is a property of the SET, not of the largest gear"; n = 2 and 3 only, mechanism: open.
- D2.c8 B13 (305-308) "0.512 of the teeth land on already-blocked columns, entirely by this rigid sharing"; "untouched 50,141 against prod(1-1/q) x anchor-open = 50,165".
- D2.c9 B14 (314-315) "closest calls -- missing one gear's zone never past n = 1680, two never past 2478, three never past 3550."
- D2.c10 C11 (450-452) All 62 k=3 runs are the minimal alternation "(8,15) or (15,8), span exactly q". At that size only.
- D2.c11 C13 (464-469) Fuel counts "70,964 / 2 / 0 / 0 / 224"; "gap 16 next to 31 never occurs; 18 next to 35 occurs 224 times"; "a hypothesis about the increment anomaly, supported by data, open."
- D2.c12 C16 (484-489) "below the threshold every interior gap is what the condition demands" (each within 1 of a multiple of q); "k never exceeds 3 in any maximum observed there."
- D2.c13 C27 (577-578) "measured depth needed 7, 11, 15, 20 at y = 41, 109, 197, 389, averaging 0.42 sqrt(6y)."
- D2.c14 C24 (554-555) "nine layers 13->17 .. 43->47, seven owing nothing in-band".
- D2.c15 C7 (424-425) The fuel-span cap is "saturated only at 11->13 and 19->23".
- D2.c16 D5 (623) "j=3 4% of abstract pairs but 0 of 546 actual primes".
- D2.c17 D9 (652-656) "31->37 j=1 86 vs 85 (short ONE) ... 37->41 j=1 96 vs >= 95 (short ONE)";
- D2.c18 D12 (678-679) "sigma(q') spans 3.3x while the measured supply share spans 330x -- endpoint arithmetic accounts for about a tenth of the erraticity; the rest is the interior."
- D2.c19 D2 (601) "supply(29,41) = 0 despite F(29) = 43".
- D2.c20 E31 (918-924) "neighbours of every record gap are small"; "NO explanation is on record for why a record-size gap of a CRT word has only small neighbours".
- D2.c21 E30 (907-911) "of 132 stretches attaining F_j at m19/m23/m29, ZERO are literal and ZERO are qualifying -- the shape is always two near-maximal flanks with the machine's smallest gaps interior; and the ancestor of a record is a RUNNER-UP at 7 of 8 steps (deficit 2-14), whose largest gap was itself merged one machine down at 7 of 8 (12 of 12 for F_J records)".
- D2.c22 E26 (874-882) "the merged maximum is nearly independent of depth"; "k_win <= 3 at all seven measured steps"; "winners get SHALLOWER as machines grow."
- D2.c23 E36 (950) "F' - F_2 = 1,0,0,2,0,3,4 against s_min = 2,4,4,6,6,8,10".
- D2.c24 E38 (965) "Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0, bounded while s_min grows linearly."
- D2.c25 E39 (969-973) "every literal cell lies in [-3,+4] at m11..m41 and the excess shrinks with depth ... OPEN".
- D2.c26 E40 (976-978) Maximisers: "a reversal PAIR and never a palindrome at J = 3, 4; unique and SELF-REVERSE at J = 5".
- D2.c27 E14 (783-786) "max |eps| = 4 along maximising chains over 12 cells against s_min running 4..14"; "eps = O(1) is a CANCELLATION, not a smallness (d = 27, g_out = 28 at m31)."
- D2.c28 E21 (840-841) Potential tail depths "4, 3, 5, 4 -- not growing."
- D2.c29 E16 (801-802) "every A_kill <= 3 step certifies (+10 to +24) and both failures ... plus the single +3 squeaker are A_kill >= 4 steps".
- D2.c30 E34 (940) "the best one-kill run equals F_2 at every rung."
- D2.c31 E33 (935-937) "right after 19^2 the periodic word already shows its record" (three machines).
- D2.c32 E32 (926-929) "the record is made at the top three or four layers ...; the top layer carries 1-3 survivors, ALL on that gear's teeth".
- D2.c33 E12 (768-769) "measured Phi_J <= F_2 - b at every non-empty literal even-J cell, margins +5, +10, +9."
- D2.c34 E27 (884-889) "zero long-chain fuel still yields substantial excess (23->29: N3 = 0, share 0.44) and huge fuel yields small excess (29->31: N3 = 13000, N4 = 4, share 0.20)."
- D2.c35 F4 / F2 (1019-1020, 1001) The literal cap is "never 5"; PSORD is "never 4" (kernel `no_cap_five`, `psord_ne_four`). mechanism: open.
- D2.c37 F18 (1127-1128) "no extension at any machine was attributed to the open constraint of a gear above 7; the profile is bimodal and empty in the middle."
- D2.c38 F19 (1135-1141) The independent-letter model "predicts the longest legal run to within one unit at every scanned machine", "while the COUNT of legal runs collapses at the top (4 vs 279 at m29; ...)"; "the free screens are exactly ONE LENGTH too generous at 7 of 8 next-prime cells."
- D2.c39 F22 (1161-1162) "cross-machine full-shape recurrence is ZERO ...; observed halves are 3.2% of admissible and essentially disjoint per machine."
- D2.c40 F23 (1168-1169) "ZERO sites for the grammar's other permitted word (21,10,21). The grammar allowed two words; arithmetic selection realises one."
- D2.c41 F24 (1177-1179) "plateau by L = 18, EMPTY FROM L = 33 ON, matching the B-gap horizon computed independently."
- D2.c42 F20 (1149-1150) "at m19 it moves only 3% of the way, so the dependence there is beyond lag 1."
- D2.c43 F17 (1116-1117) "S^(2)_m = S^(4)_m = S_m at all 21 measured cells".
- D2.c44 F8 (1050-1051) "the six exceptional classes are exactly the litcap-6 classes."
- D2.c45 G8 (1253-1254) "on the counterfactual family the ONLY depth-2 failure in 14,616 exhaustively enumerated machines is exactly this stretch (d_0 = 25 against F = 26)."
- D2.c46 G7 (1245-1246) "the audit found 46% of 27,946 s had been spent deciding the SECOND member of a reverse pair" (a process observation recorded in the entry).
- D2.c47 H18 (1422-1429) "the richest classes are the letter values of the small gears"; "it is NOT the naive endpoint-survival count (v = 2 mod 5 at 1.70 beats v = 0 at 1.16) -- UNEXPLAINED; and it does NOT predict the holes."
- D2.c48 H17 (1413-1417) Holes "at the TOP of the spectrum (0.82F..0.98F) with one exception"; "five of six holes are filled by the very next gear, no hole is ever CREATED below the previous machine's F".
- D2.c49 H19 (1432-1435) "separation 70 exceeds separation 35 at every machine"; "the SAME classes rich at every machine (m17/m19: 10,12,17,18 in an exact four-way tie)".
- D2.c50 H20 (1442-1445) "gear 5 pinned to exactly one offset by every near-top word (206/206 across five machines) ...; the full mod-385 address is unique for 87% and <= 4 ALWAYS."
- D2.c51 H21 (1450-1453) "maximal gaps concentrate into 1-2 endpoint classes mod 35 ...; at y = 23 and 29 the maximal gap is UNIQUE up to mirror."
- D2.c52 H22 (1457-1459) "minimum separation 0.45-2.29% of the entire primorial period".
- D2.c53 H23 (1464-1465) "the class-level adjacency test returns EMPTY" at y = 13, 17, 19, 23.
- D2.c54 H26 (1493-1495) "the record gap occurs exactly 4, 2, 4, 2, 4 times per period at m23, m29, m31, m37, m41 -- O(1) per period while the period grows six orders of magnitude."
- D2.c55 H27 (1505-1509) Onset law "31 of 31"; "a near-constant factor (onset/Y_5 in a band of width 0.042), and the third factor is unexplained."
- D2.c56 H3 (1288-1290) "three of the four gap values absent below F across three machines carry the minimum" c_5 c_7 = 3.
- D2.c57 H8 (1337-1338) Lag-1 "EXACT ZERO at m11..m17", "a rebound above independence at lag 2".
- D2.c58 H9 (1347-1348) "ALL 15 machine-depth pairs hold (corrected values 4.7-15.1, bounded and non-growing)" with a fitted lambda.
- D2.c59 H10 (1357-1359) "F_4 - F ... ratios 0.57-0.88, flat at 0.79-0.88 for six of seven machines with no downward trend."
- D2.c60 H13 (1376-1378) "2.77 matching lambda = 2.73 fitted independently from the stretch-sum tail at m29."
- D2.c61 H14 (1385-1387) "every well-sampled compatible word sits BELOW the null at p = 0.0000, by a deficit that GROWS with the machine".
- D2.c62 H28 (1514-1516) "the rule is exactly "e is extremal iff (delta_3..delta_13) = (1,1,1,3,6)", satisfied by 16 of 7,507 differences, all 16 attaining F = 75."
- D2.c63 H30 (1529-1531) Conjecture-6 margin "non-monotone with a one-off dip at 13 (3.8% against 10.0, 28.6, 40.0, 29.4)."
- D2.c64 H40 (1605-1606) "18 of the 24 blocked columns die to EXACTLY ONE gear".
- D2.c65 I3 (1629-1632) The worst stretches are "never at the window" to q = 5000; "it is not that the record is small, it is that the record is somewhere else".
- D2.c66 I4 (1638) "measured F/W = 0.25 flat from q = 5 to 53".
- D2.c67 I8 (1669-1671) The maximal blocked stretch "tracks ~0.45-0.49 log^3(member)/6 columns across the whole measured range".
- D2.c68 I9 (1676-1678) "every one of 667 sections to q' = 5003 holds a twin; G_S/|S| is below 1 everywhere, max 0.684 at 29->31".
- D2.c69 I10 (1691-1692) "gear p is the death rung of at most 3 columns, and of NONE at 77% of sections with q' >= 500".
- D2.c70 I14 (1719-1722) "single-kill levels 58-63% of the depth ... in every band; the top five levels single-kill in 100% of trees pooled over q' >= 1000; 60% extensions and 40% joins in every band; median join ratio exactly 1/2 through the middle".
- D2.c71 I17/I18 (1739-1740, 1746-1748) Every one of 667 walks lands on a twin; "walk length median 19, maximum 265 at q = 4637"; "the position of an open whole cycle inside a section is uniform".
- D2.c72 I20 (1762) "max L0 = 17" over 442 windows against the proved bound 27129.
- D2.c73 I26 (1807-1808) The self-certifying family stops at ten columns "(k = 1,2,3,5,7,10,12,17,18,33) ... with nothing further to k = 300000."
- D2.c75 I13 (1711-1715) "the two sides are INDEPENDENT (TV 0.024 ...)";
- D2.c76 I34 (1876-1877) "L* = 13 stood from member 1.5e4 to 2.8e11".
- D2.c77 I19 (1753-1755) Open-cycle share "rising 0% to 13%; longest dry stretch 50 sections (q = 7079..7549)."
- D2.c78 I5 (1652-1653) "the observed maximum is 2.432q at gear 37" against the needed "2.5q".
1. L1948-1953: the record law holds "EXACTLY at every one of 27,570 counterfactual machines, zero exceptions"; called "STRUCTURAL" but no derivation in range; "whether the record law needs the mirror at all is untested (U18)".
2. L1967: "EVERY deepest word at every step is LITERAL." mechanism: open.
3. L1970: "the real machine is at or below the family median at every step" (for `L`). mechanism: open.
4. L1981-1982: "`P(L>=3 | not admissible)` = 0.0000 / 0.0000 / 0.0001 / 0.0000 ... with 0 of 4 / 605 / 19,408 / 1,340 bare-letter `L>=3` words inadmissible";
5. L1992-1999: twin machine at the 11.9-26.4 percentile of `F`, "never the minimum", placement "STRENGTHENS WITH DEPTH"; "the mechanism is OPEN with three candidates dead" (L1999).
7. L2011: "all moved positions agree with each other" (section-view counterfactual); mechanism given only for the sign: "it explains the SIGN, not the size" (L2016-2017).
8. L2060-2062: "`n_ab = 0` for 96.4% of the gear-index-1 columns at 29->31".
9. L2101-2105: "the extremal covering leaves NO gear idle"; "average multiplicity matches `2 sum 1/q` almost exactly".
10. L2152-2154: covering-count bound "verified with zero violations for every gear set containing 3 ... worst ratio exactly 1.000000"; status "[open]".
11. L2187-2188: "gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`" (inside a box of word length 16).
12. L2229-2233: tight starts "the same small absolute values for every gear set, stable from `y = 13` through `y = 401` and FROZEN in order from `y = 199`"; status measured.
13. L2244: "the hazard is NOT monotone -- `h` dips at `k = 3, 6, 8, 9` in every set tested."
14. L2260, L2264-2265: "the MEAN of `psi` is exactly 3"; "the closing inequality `sum psi <= L-1` verified over every block start to L = 5e6 (1.67M cases), minimum 1.6343 at L = 6".
15. L2271-2272: repulsion margin "measured `3 - 104/L` at `L = 5e6` -- a margin of about 30x at large `L`"; "\"the repulsion is measurable but not yet bounded\"" (L2274).
16. L2295: hazard "peak always at L = 1" for `y = 7..19` (the domino is given as mechanism; the limit says "true jointly and false per gear", L2296).
17. L2311-2312: "sub-problem negative correlation measured with zero violations for {7,11,13}, {7,11,13,17}".
18. L2334-2336: "the gaps either side of a maximal gap are minimal -- `(2,2)` at `y=29`; `(2,2), (2,3), (2,5)` at `y=19`;
19. L2341-2342: "`C` measured between 0.808 and 1.354" over thirteen exact values.
20. L2380-2382: "the absolute margin GROWS, the relative margin sits in a flat band `[0.52, 0.92]q'` with no downward trend"; L2376 "margin >= 0.19q' measured".
21. L1956-1957: increment-law violation share "GROWING with the machine" (13.3 -> 22.3 per cent); pinning drops it; mechanism: open beyond "THE NEW GEAR'S TOOTH POSITION carries most of it" (L1959).
22. L2071-2072: "the float solver found a different dual 124 times of 385" (recorded, no account).

## Construction arguments

- D2.g1 A9 (71-77) "the longest run of consecutive openings of a gear set is the long arc of its smallest gear ... because CRT realises every relative phase somewhere."
- D2.g2 A10 (79-80) "gear 5 forbids three consecutive open columns, so the opening set is a disjoint union of isolated points and dominoes".
- D2.g3 A5 (44-45) "d_q = 2u_q = 3^{-1} mod q is never +-1, so a hit's neighbour is g-free".
- D2.g4 A6 (52-53) "gear q strikes +-6^{-1}, never 0; survivors per period are prod(q-2) regardless of phases."
- D2.g5 A7/A8 (58-59, 64-65) "by mirror closure the largest opening is P - x_1"; "(P +- 1)/2 are openings at every machine and the antipodal gap is 1; hence W_1(g) is even for every g >= 2 and the record gap never occurs once."
- D2.g6 A14 (109-111) "gear 3 blocks one of any two adjacent positions (so every admissible gap is a multiple of 3 and F_h = 0 mod 3); gear 5 blocks one of any three positions spaced 3 apart."
- D2.g7 A15 (117-119) "a gear blocks n = 0 and n = -e, two residues collapsing to one exactly when q | e, and at q = 3 that leaves a SINGLE class. No gear above 3 can pin openings to one residue."
- D2.g8 A18 (138-141) "every opening of every machine lies in E_35 ... an empty carrier forbids the configuration at every machine forever."
- D2.g9 A19 (147-148) "a shape with n prescribed openings can be blocked by gear q only if q <= 2n."
- D2.g10 A20 (154-156) "any 33 consecutive columns contain a both-composite column and a prime-carrying run is at most 32 long, at every scale, forever."
- D2.g11 A25 (190-193) "by completeness only gear 5 can block a 3-point shape, so the list is complete."
- D2.g12 A26/A27 (198-200, 205-207) "no four openings in arithmetic progression with common difference q'"; "an AP of L openings has common difference divisible by every gear q < L+2".
- D2.g13 A28 (211-213) "the offset residues cover Z/5 at length 7 (L-first) and 6 (R-first), so gear 5 caps strict alternation at 6 columns."
- D2.g14 B1 (219-222) Two gears give exactly 4 double-kill columns, "the CRT lifts of the four sign choices".
- D2.g15 B3 (235-237) n gears = "one composite gear plus 2^n - 2 mixed lifts".
- D2.g16 B10 (278-281) "m0 = 0 iff g = 2, so b0 = 1 identically and the split pins at x = u' <= K at every scale; every other gap has floor depth ~P/(6g), reached only when the mod-6 alignment i = 0 lands."
- D2.g17 B12 (296-298) "sharing a pair's tooth phase changes expected in-window wasted kills by 1 - 2R/P with R = K mod P; over full periods sharing changes nothing."
- D2.g18 B13 (302-304) "two gears share a column in exactly 4 residue classes mod qq' ...; three gears share only mod qq'q''; hit points coincide only at multiples of qq'".
- D2.g19 B14 (311-313) "zones drift by 30(q'-q) per period and realign at 30qq'; a set stacks at 30 prod q."
- D2.g20 B17 (333-336) "open(A u B) = CRT(open A, open B)".
- D2.g21 B18 (338-344) The polynomial counts columns by number of striking gears.
- D2.g22 B19 (346-348) "adding gear q splits each class into q children and kills exactly two ...; prod(q-2) >= 1 always".
- D2.g23 B20 (354-356) "the sibling's smallest representative can jump by primorial-scale amounts; bounding the sideways distance ... IS Reduction A." Stops there.
- D2.g25 C2 (379-382) "deleting k merges k+1 gaps, so every new gap is a sum of consecutive old gaps ... an identity, not a ceiling."
- D2.g26 C4 (397-398) "consecutive struck openings sit on {+-c} mod q', so every interior gap of a struck run is 0, +2c, -2c mod q', and a positive such gap is >= 2u'."
- D2.g27 C5 (404-406) "nonzero-class spacings strictly alternate ...; two consecutive nonzero letters sum to >= q'."
- D2.g28 C6 (412-416) "a stretch of length G carries at most 1 + G/(q-1) deletions; a chain of k needs span >= (k-1)(q-1)."
- D2.g29 C7 (422-425) "k <= 1 + span/(2u')".
- D2.g30 C8 (427-430) "two consecutive openings are both struck iff their gap is 0 or +-d_g mod g".
- D2.g31 C14 (471-472) "if q - 1 > F(M) then F(M+q) = F_2(M) exactly; above the threshold the increment does not depend on q at all."
- D2.g33 C17 (491-492) The CSP: "the period never appears."
- D2.g34 C18 (499-501) "if FREE_q(X) is empty for some gear q <= y the word has NO occurrence anywhere; |FREE_q(X)| >= q - 2|X|, so only gears q < 2|X| can fire."
- D2.g35 C19 (509-511) "every point of the transfer's WALK ... is an M-opening, so the whole walk must have an admissible phase at every gear".
- D2.g36 C21 (524-528) "each lower opening is hit in exactly two copies ... a run of k >= 2 is hit entirely in 0 copies if illegal, 1 if legal with a literal letter, 2 if legal and all padded."
- D2.g37 C22 (536-538) "across the new period every fuel site fires exactly once, at j = (fire - p) P_old^{-1} mod q'."
- D2.g38 C24 (548-550) "gears strictly below y decide the open interior (y, y^2) exactly".
- D2.g39 C25/C26 (558-559, 565-567) "a gear supplies nothing below q^2"; "every squarefree product of set gears acts unshadowed exactly once per window, at its own value, if it fits".
- D2.g40 C27 (572-575) "no subset covers the whole window (every gear's square is an in-window root kill), but the window is GRADED".
- D2.g41 D1 (589-590) Same tooth one lap apart, "so its interior gap is 0 mod q', hence >= q'."
- D2.g42 D2 (597-598) "(0 < g) -> (q | g) -> (g <= F) -> q <= F".
- D2.g43 D4 (612-617) "two padded links with j literal links between them occupy j+2 consecutive gaps summing to at least 2q' + jL, so they require F_{j+2}(M) >= 2q' + jL".
- D2.g44 D5 (622-626) j = 2 and j = 4 always impossible "by the AP lemma".
- D2.g45 D6 (629-631) "two adjacent equal padded links need a 3-term AP r, r+g, r+2g inside E_35 with g = q' mod 35".
- D2.g46 D7 (637-638) "for 3 | e the three openings occupy all three classes mod 3 and gear 3 blocks one, unconditionally."
- D2.g47 D10 (658-660) "a run of k killed openings merges k+1 gaps whatever its letters, so F_{k+1} >= F(M+q') is padding-blind".
- D2.g48 D12 (673-674) "the enhancement condition g = +-2u_q is 3g = +-1".
- D2.g49 E1 (683-684) "a legal middle-gap word implies x_J - x_0 <= F(M+q'); with the converse, max(F_2, max_J Q*_J) = F(M+q') exactly."
- D2.g50 E2 (692-694) "residues drop out entirely because every site fires once per new period".
- D2.g51 E5 (712-713) "it has ONE tooth, the frame letter set collapses to 3q', chains become plain APs, and F(M+q') = F_2(M) exactly."
- D2.g52 E6 (716-717) "gcd(35,q') = 1, so the tooth condition is CRT-independent of the mod-35 carrier."
- D2.g53 E8 (733-734) The nested formula.
- D2.g54 E10 (749-750) "Q*_J > -inf iff L(M) >= J-2".
- D2.g55 E11 (757-759) "the middle span is 0 mod q' exactly when the number of non-padded middles is even".
- D2.g56 E12 (764-766) "middle sum >= k q' (J even) or >= k q' + a (J odd), hence Phi_J <= F_2 + s_min - m_min(J)".
- D2.g57 E13 (771-773) "Q*_J <= Q*_{J-1} + min(g_L, g_R)".
- D2.g58 E14 (779-782) ""Delta_J = O(1)" is exactly "eps is O(1) per letter AND L is bounded"".
- D2.g59 E16 (796-797) Spectrum-plus-depth.
- D2.g60 E17 (806) Deletion ladder.
- D2.g61 E18 (812-813) Lap-phase transfer.
- D2.g62 E19 (821-823) "between two aligned runs there is exactly ONE surviving opening."
- D2.g63 E20 (831-832) "K nilpotent of index k_max".
- D2.g64 E21 (838-839) "the budget inequality holds IFF a potential h exists".
- D2.g65 E28 (892-893) The bridge identity.
- D2.g66 E34 (939) "F(M+q') >= F_2(M) with no computation".
- D2.g67 F4 (1018-1020) "a literal chain has at most 6 members at every gear forever".
- D2.g68 F5 (1028-1030) "12 is the absolute ceiling over all Polignac configurations, for every gear, forever."
- D2.g69 F7 (1042-1043) "the walk's state space ... is a SINGLE cycle of length 210, so one walk of 260 steps from one start sees every state."
- D2.g70 F11 (1076-1081) "since F/q' grows without bound, no fixed set of small gears can ever cap the order again"; "the bare alphabet stays two letters forever, which is why PSORD <= 5 is uniform."
- D2.g71 F12 (1083-1084) The sub-machine lemma.
- D2.g72 F13 (1092-1093) "the cycles that push N above A_relax are PADDED 2-cycles that die at order 3 because T3-transparency is not T3-legality once the run sees two literal letters."
- D2.g73 F14 (1098-1099) "a k-chain's k-1 interior gaps are consecutive gaps of M all >= 2u', so k_max <= T(M, 2u') + 1".
- D2.g74 F15 (1104-1105) "same-residue openings are >= q apart and alternating distance pairs sum to >= q, so a run of k openings has span >= floor((k-1)/2) q."
- D2.g75 F16 (1110-1112) "the two primitive literal letters sum to the frame period, so k letters span ceil(k/2) periods".
- D2.g76 F21 (1152-1154) "a merge word with k interior kills is side-alternating with spacing alternating sigma, q - sigma, so there are exactly 2 candidates per k".
- D2.g77 F24 (1174-1176) "each position forbids exactly one residue per gear and the per-gear allowed sets combine freely by CRT."
- D2.g78 F26 (1192-1193) "an odd-length word cannot equal its own reverse-complement, so odd-length saturated runs are NEVER self-mirror".
- D2.g79 G2 (1205-1207) "only c = +-1 mod P preserving adjacency; dropping affineness, only the identity and the mirror survive".
- D2.g80 G3 (1213-1216) "a counting argument that caps a configuration at ONE proves there are NONE."
- D2.g81 G5 (1228-1232) "odd J -- the central middle is the antipodal gap, length 1, and 1 is legal only if 3 = +-1 mod q'; even J >= 4 -- the two central middles are both d_0, forbidden by T3 and by 0 < d_0 < q'".
- D2.g82 G6 (1238-1239) "a search that has found one maximiser is provably incomplete."
- D2.g83 G8 (1250) "the two gaps around column 0 are (d_0,d_0)."
- D2.g84 G9 (1260-1261) "the machine-29 mirror does not commute with gear 31's teeth."
- D2.g85 H1 (1264-1265) "every ordered pair of openings at lag g is the endpoint pair of exactly one run."
- D2.g86 H2 (1274-1285) "the three cases of the autocorrelation are the three tooth-relationships."
- D2.g87 H4 (1299-1301) "Generic word survival is q' - 2(j+1) against Holt's one-class q' - j - 1: the paired system contracts twice as fast per unit of word length."
- D2.g88 H5 (1310-1312) "It prunes its own expansion: c_5(S) = 0 whenever the point set occupies 4 or more residues mod 5".
- D2.g89 H6 (1317-1320) "every choice gives a VALID upper bound, and nesting gives a monotone ladder from the exposure bound to the exact count at cost 2^{|Y|}."
- D2.g90 H7 (1326-1328) The exposure bound "dropping only the "no opening strictly between" condition".
- D2.g91 H25 (1482-1484) "CRT-lex order IS the mixed-radix odometer and d_i = 2 at every gear because the teeth are never adjacent."
- D2.g92 H26 (1489-1491) "a phase vector corresponds by CRT to exactly one column per period".
- D2.g93 H28 (1511-1513) "the twin difference has delta_q = 1 for EVERY gear -- twins are the maximally clustered member of the family at every scale at once."
- D2.g94 H33 (1550-1553) "an odd prime blocking BOTH members of a gap-2d column forces q | d".
- D2.g95 H38 (1586) "gear q contributes at most 2(floor(L/q)+1) teeth to a stretch of L".
- D2.g96 H39 (1594-1595) The MEX of the tooth schedules.
- D2.g97 I2 (1620-1627) The window "is the opening stretch of the pattern of gears 7..q and includes every lower section."
- D2.g98 I4 (1637-1640) "F(q) < W(q) - q/6 forces an opening in the window whatever the pattern does at q^2 ...; if the budget inequality holds at every rung then F/W <= 3/ln y < 1 for y > 20."
- D2.g99 I5 (1646-1648) "if F(M+q) - F(M) <= alpha q at every consecutive step with q > 47 ... then F(2,y) <= 354 + alpha(S(y) - 328) < (y^2-y)/2".
- D2.g100 I10 (1687-1690) "every composite below q'^2 has a prime factor <= p, so gears 5..p are exact in the section and q' does nothing in its own section".
- D2.g101 I11 (1695-1697) "a new twin is a column no scaled open word reaches on either side."
- D2.g102 I12 (1705-1707) ""killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and the vectors that land are the generic ones -- the kill would have to remove every class at once, not a pattern.""
- D2.g103 I16 (1732-1733) "the walk lands on an opening of {5..q}, and that opening IS a twin pair".
- D2.g104 I17 (1741-1742) "total hops equal the walk length in every walk (an identity -- each traversed column is counted once, at the layer of its smallest blocking gear)."
- D2.g106 I23 (1778-1780) "inside a window a twin IS a column whose joint umbrella exists over the certifying set".
- D2.g107 I24 (1788-1792) "the distance to the next opening is the least t >= 1 with n+t coprime to the primorial -- by CRT a union of residue classes modulo the primorial, exponential in R." Stops there.
- D2.g108 I26 (1805-1811) "gear q cannot strike column k whenever q | 6k + c for c not +-1 mod q"; "certifying k requires pi(sqrt(6k)) gears forced open while each fixed channel supplies omega(6k+c) ~ log log(6k)".
- D2.g109 I27 (1816-1818) "for any depth z, twin columns and non-twin columns share every residue up to z".
- D2.g110 I28 (1824-1826) "a gear can only matter over the next W columns if d_q <= W ... precisely the gears dividing one of the 2W window numbers."
- D2.g111 I29 (1832-1833) "for a column in the window every opening-ending has cofactor at least the gear".
- D2.g112 I31 (1847-1849) "on the hyperbolic block where c = floor(6m/q) is constant the phase is linear in the gear, but q <= sqrt(6m) forces block length < 1". Stops there.
- D2.g113 I32 (1854-1857) The spectrum is a product over gears.
- D2.g114 I33 (1864-1866) "saturated runs are ABSOLUTE (primality-only), so every window sees the same integers".
- D2.g115 I39 (1905-1908) "the machine's blockers in each band are its own output from lower bands, re-entered as structure; deaths in band h draw root gears only from bands up to the tower-half -- a hard lower-triangular cutoff."
- D2.g116 I40 (1914-1916) "the machine is fully constructed to infinity, the gears return after the primorial, at 0 the machine is completely aligned, and no gear can outpace the 6-cycle -- so the structure near 0 recurs."
- D2.g117 I41 (1923-1925) "the umbrellas provably overlap somewhere in every period (the alignment law); the single open question is WHERE."
- D2.g118 I42 (1931-1934) "each new odd prime p has its first multiple after p at 2p, which is even and therefore already blocked by prime 2".
1. L1948-1952: because the record identity holds at every family member, "the identity that computes `F(M+q')` from the machine below is STRUCTURAL; only the SIZE of `Q*_J` is arithmetic".
2. L1983-1984: "The real machine's alternation is NOT admissible at 13->17 `(6,11,6)`, 17->19 `(6,13,6)`, 23->29 `(10,19,10)` -- so its `L <= 2` there is decided by gears 5 and 7 alone -- and IS admissible at 19->23 `(8,15,8)`."
4. L2012-2015: "Mechanism, parameter-free: among the columns no gear but `s*` touches, the tooth class is richer than every other" so "the real machine removes more survivors than any counterfactual teeth would, in every section."
5. L2044-2047: "Prescribing open positions does not just shrink the obligation, **it DELETES BRANCHES OF THE CASE SPLIT for free**: ... 413 are killed outright because gear 5 has NO phase leaving all three required-open positions open."
6. L2055-2059: lowest-blocker identity, "if some gear strikes column `x`, then `1 + #{(a,b) ...} = #{a : a strikes x}`", giving "the whole recursion row of the covering certificate".
7. L2064-2068: the mirror maps the case at `ws` to the case at `(1-W-ws) mod q` with "reflected position sets, isomorphic relaxations and equal `V*`"; "every level has exactly one self-mirror case."
8. L2074-2079: boundary-blocked translation; "the VALUE CLASSES of a case split are exactly the orbits of {mirror, translation}".
9. L2086-2087: "**Every certificate of `F(19) <= 26` must use THREE-gear information.**"
10. L2110-2113: "shifting every offset by `t` maps coverings to coverings, so `t` can be chosen to put gear 3 at offset 0 (a factor of 3); reversing the run maps `q`'s blocked pair to another adjacent pair, so coverability is reversal invariant".
11. L2127-2129: "`Cov(L)` holds iff there is a covering additionally leaving column `-1` unstruck by every gear; consequently every gear may drop its two offsets `q-2, q-1`."
12. L2160-2164: "the offset vector is exactly a single residue mod `P`, so the uncovered set is a TRANSLATE of the single pattern ... with no design search."
13. L2170-2172: "gear `q` is FORCED to strike one of `S` exactly when `W_q(S) = Z_q`".
14. L2176-2179: "gear `q` can be forced to strike one of `S` only if `|S| >= (q+1)/2` ...; ANY `(q-1)/2` positions can be simultaneously open to gear `q`, whatever their spacing."
15. L2187-2189: "gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`"; "which gears can add new local obstructions -- only the small ones."
16. L2204-2207: gears above `span+1` see "only size and adjacency, never placement. **All placement dependence lives in the gears at or below `span(S)+1`.**"
17. L2220-2223: "the `2^L`-subset sum for `c_j(L)` is zero the moment one gear has `W_q(T) = Z_q`".
18. L2257-2258: "only `delta = 0 mod 3` contributes (the gear-3 law reappearing term by term rather than imposed)".
19. L2276-2279: "the helpers at distance `delta` are exactly the prime divisors of `3delta -+ 1`, at most `2 log_2(3delta+1)` of them ..., NEVER all `pi(y)`."
20. L2284-2288: adjacent positions "forbid only three (factor `1 - 3/q`...) -- but at `q = 3` that factor is exactly 0"; "hence `h(1) = d/(1-d)` exactly."
21. L2292-2294: "the first step of a blocked run is the cheap one, because gear `q` blocks the adjacent pair `{o,o+1}` and no later position can share a domino with position 0."
22. L2299-2303: "a spread of at most 2, whatever `i` and `q` ... so conditioning cannot concentrate."
23. L2307-2311: "gear 3 leaves exactly ONE sub-problem, gear 5 three, gear 7 five"; "the whole bound follows from one correlation statement."
24. L2316-2318: "gear `q` becomes adjacent at level `q_1` iff `q | 3q_1 - 1` ..., at most `log_2(3q_1)` of them."
25. L2324-2328: "in the HOLE problem gear 3 must AVOID the hole, leaving exactly one admissible offset, so the class left to gears `>= 5` is FORCED ... **The hole buys exactly one position of slack**".
26. L2342-2343: "since the odd primes are a subset of the odd numbers, `sum q <= (y^2+2y-3)/4` with NO prime counting, so `C <= 1.8` suffices for every `y >= 29`."
27. L2037-2039: "`W_inc - F(q')` is negative at exactly one corpus step (31->37), where no sound method can certify at any `k`." (stated as a stop, no further line)
---

## The owner's words

none attributed to the human. (B20, 359-360, carries an unattributed quoted sentence: ""Every route in the programme is an attempt to bound the sideways step."")
none attributed to the human. (656 quotes a lane: ""I have mechanism: open for that"".)
- D2.d1 I41 (1923-1929) The entry says of itself: "it is the exact statement of the alignment question in the human's own vocabulary." The statement in that vocabulary: "a twin column is a column standing under every relevant gear's umbrella at once; the umbrellas provably overlap somewhere in every period (the alignment law); the single open question is WHERE."
None. No sentence in lines 1938-2384 is attributed to the human. The range does carry quotation
marks around phrases with no attribution (they read as quotes from the archive documents named under
"Where"); listed for traceability only:

## Open leads

- D2.f1 A19 (149-152) "harvests disagree on the reach -- [La] and [Ar] say the mod-35 test IS the entire corridor for n <= 5 (gear 11 enters at n = 6, gear 13 at n = 7); [S] states n <= 3 and flags n <= 5 as claimed in one place."
- D2.f2 A20 (160-161) "whether lim L0 = 32 is a finite check nobody has run."
- D2.f3 A21 (167) Limits: "through gear 23."
- D2.f6 B1 (225) "PLACEMENT is slip arithmetic -- the open question at pair level."
- D2.f7 B3 (238-239) "verified to n = 3" only.
- D2.f8 B5 (253) "n = 2 and n = 3 only."
- D2.f9 B9 (275-276) "pairwise only; the multi-gear terms need the master formula."
- D2.f10 C13 (468-469) "a hypothesis about the increment anomaly, supported by data, open."
- D2.f11 C15 (481-482) ""bounding k needs the ARITHMETIC of which gaps fall within 1 of a multiple of q"".
- D2.f12 C16 (488-489) "seven steps; k never exceeds 3 in any maximum observed there."
- D2.f13 C11 (454) "at that size."
- D2.f14 C27 (579-580) The closeness of the first twin above y is "an empirical input".
- D2.f15 D8 (646-648) "F_3(37) >= 96 against a measured prefix of 95."
- D2.f16 D9 (655-656) The two one-unit near-misses, mechanism: open.
- D2.f17 D12 (678-679) "the rest is the interior."
- D2.f18 D6 (635) "it marks 41->43 as the first step with no obstruction of any kind."
- D2.f19 E3 (703) "FS_max is the sole open input."
- D2.f20 E9 (747) "D_g bounded is OPEN."
- D2.f21 E14 (785-786) "open in every direction".
- D2.f22 E15 (794) "Phi(12,37) = 39 and Phi(37) = 48 each rest on ONE occurrence."
- D2.f23 E20 (834-836) "the identity itself is not kernel-checked"; "the open part is a closed form for h valid at every machine."
- D2.f24 E21 (844) "the CONVERSE is not formalised; a potential valid at every machine at once is not known."
- D2.f26 E31 (923-924) "NO explanation is on record for why a record-size gap of a CRT word has only small neighbours".
- D2.f27 E39 (972-974) "OPEN"; "at m41 two cells are bounds, not values."
- D2.f28 E33/E41/E27 (937, 987, 890) Sample limits: "three machines"; "four machines"; "seven steps".
- D2.f29 E37 (960-961) "the base cases are kernel facts, the INDUCTION STEP is not".
- D2.f30 E8 (738-739) "no cross-layer cancellation found".
- D2.f31 F3 (1015-1016) "nothing on record bounds L_pad".
- D2.f32 F10 (1071-1072) The "ceiling + 1 ...
- D2.f33 F13 (1096) "the vehicle stops at m43; whether N is bounded is open."
- D2.f35 F19 (1142) "the next prime is usually but not always the maximising gear."
- D2.f36 F20 (1148-1150) "m41..m47 rows labelled PROXY"; dependence "beyond lag 1" at m19.
- D2.f37 F23 (1172) "N5 = 0 everywhere scanned."
- D2.f38 F24/F25 (1181, 1188) "gears <= 13."
- D2.f40 G4 (1225-1226) "the LEVER is kernel-checked over an abstract index involution; the INSTANTIATION exists only at m11."
- D2.f41 G2 (1210-1211) "a finer parity must come from something that is NOT a symmetry of the opening set." Nothing in the section names such a thing.
- D2.f42 H1 (1272) "The kernel GLUE (index range vs residue range) is not built."
- D2.f43 H7 (1331-1332) "THE RENEWAL FACTOR, named as the entire remaining gap and not built."
- D2.f44 H6/H9 (1323-1324, 1351-1352) "the requirement it is checked against still carries a fitted constant lambda";
- D2.f45 H8 (1341) "no closed form".
- D2.f46 H16 (1410) "m41 is ~40x m37 and is not a one-round job."
- D2.f47 H17 (1420) "machine 37's prefix at 4.85% coverage is INCONCLUSIVE, not a hole."
- D2.f48 H18 (1428-1429) "UNEXPLAINED; and it does NOT predict the holes."
- D2.f49 H20 (1448) "the open piece is uniformity of the near-top word grammar."
- D2.f50 H23 (1469-1470) "the tier-C residual GROWS (4 at y=13 to 96 at y=23), so scale needs mod-5005; uniformity in y still open."
- D2.f51 H27 (1507-1509) "open; ... the third factor is unexplained."
- D2.f52 H29/H31 (1525-1526, 1541) "three or four machines"; "one machine."
- D2.f53 H30 (1535) "y = 19 only a lower bound".
- D2.f54 H36 (1579) "n > 3 assessed and deliberately deferred."
- D2.f55 H19 (1439) "the closed form has one modelling step (columns independent given their phases)."
- D2.f56 H10 (1359) "neither half proven".
- D2.f57 I4 (1643-1644) "the budget inequality holds at every computable rung through 59 (203 against 204 at 53->59) ... this is the whole open part."
- D2.f58 I5 (1652-1653) "the open link is "no consecutive step ever exceeds 2.5q"".
- D2.f59 I6 (1660-1661) "the two lemmas measured, open".
- D2.f60 I9 (1680, 1682-1685) "8 of 9 gates; the failure S4 is a bookkeeping error"; "Harvest disagreement on the minimum counts: [S] gives 2, 6, 10, 21, 51 ...; [La] gives 2, 3, 6, 7, 19, 21, 42, 51, 68".
- D2.f61 I12/I14 (1707, 1722-1723) "8/10 gates"; "exploratory, not pre-registered".
- D2.f62 I17 (1743-1744) "no formula collapsing the recursion has been found."
- D2.f63 I26 (1813-1814) "any route to a closed form needs a forcing mechanism that is not divisibility by a product".
- D2.f64 I27 (1820-1821) "it does not rule out a rule consuming gears to sqrt(6k)."
- D2.f66 I39 (1911-1912) "any by-construction argument must control the PLACEMENT of the products qr, a bilinear statement about pairs of machine outputs."
- D2.f67 I40 (1916, 1918) "Four of six steps are theorems" (1916) beside "steps 1-5 proved; step 6 open" (1918).
- D2.f68 I42 (1935-1937) The README's own open question: ""no clear mechanism emerges from the modular arithmetic for simultaneous blocking of adjacent odd positions"".
- D2.f69 I30 (1841-1842) "one window at one scale".
- D2.f70 I36 (1887-1888) "renewability at depth is measured, not forced."
- D2.f71 I3 (1630-1631) The bound "at most 0.663 of the section" is measured "to q = 5000" only.
1. L1953: "whether the record law needs the mirror at all is untested (U18)."
2. L1960-1961: "a 601-member SAMPLE at 23->29" (the only non-exhaustive row of J3).
3. L1999: "the mechanism is OPEN with three candidates dead." (why the twin machine is a low-`F` outlier)
4. L1998: "the BUDGET SLACK is UNDISTINGUISHED (59.0 / 37.2 / 49.3 percentile)".
6. L2051-2053: "nine unrealised cells at m19 spans 28 and 30 are not certified".
8. L2089-2090: "the m19 SDP verdicts are numerical and flagged".
9. L2117: "`y = 53` is out of reach this way."
10. L2151-2156: covering-count conjecture "`[open]`"; "any proof must use that and the SEPARATIONS; the bound actually needed is far weaker (`rho <= exp(-2 log P / y^2)`)."
11. L2191-2192: "the per-length count is still rising" (antidictionary).
12. L2226-2227: "the tight `L` do not terminate".
13. L2235-2236: "the falsification test is whether the tight list keeps growing with `y`; it has not through `y = 29`."
15. L2274: "\"the repulsion is measurable but not yet bounded\"."
16. L2313: "the correlation statement it needs is open".
17. L2346: "its supremum is open ... the constant must be argued in aggregate."
18. L2358: "(A) ... formally partial (the enumeration is computed, not checked)".
19. L2361, L2364-2365: "(D) flank bound: OPEN, the sole gap"; "(D) is open for twins, hence for every even gap -- it is THE SAME open lemma".
20. L2376: "`[open at every step; margin >= 0.19q' measured]`".
21. L2383-2384: "the PADDED tier at 31->37 has its own minimum, `+7 = 0.19q'` -- a different object; neither is shrinking."
