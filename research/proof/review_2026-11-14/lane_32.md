# Lane 32 - reader report (review 2026-11-14)

## Files and line ranges read

| # | path | range listed | range read |
|---|---|---|---|
| 1 | research/alignment/harvest_shared.md | 947-1539 | 947-1539 |
| 2 | research/harvest/r1/jacobsthal_check.md | 1-210 (whole file) | 1-210 |
| 3 | docs/proof-search/agents-shared.md | 1-3056 | 1-3056 |

COVERAGE STATEMENT: every line in the lane 32 list was read, in the order listed, with the Read tool
in contiguous chunks (document 1 in three chunks 947-1146, 1147-1346, 1347-1539; document 2 in one
read; document 3 in fourteen chunks covering 1-3056 with no gaps). Nothing in the list was left
unread. Nothing outside the list was read except the list file itself
(research/proof/review_2026-11-14/lists/lane_32.txt).

Documents: 3. Document 3 is reported in four stretches, so the report has six a-g blocks.

Conventions used in this report: "L947" means source line 947 of the document named in the section
heading. Quotes are verbatim from the document. Closings are classified (i) refuting instance in the
repo's own data, (ii) proved impossible inside the repo, (iii) closed by a label, (iv) closed as "a
count", (v) dropped without a reason. Where the document's own wording fits none of the five cleanly,
the nearest class is given with a "fit note" and the quote.

---

# Document 1: research/alignment/harvest_shared.md, lines 947-1539

The range begins inside a part of the harvest that treats "the section" (entries L947-L1088), then
part G "THE INCREMENT LAW AND THE COUNTERFACTUAL FAMILY" (L1092-L1201), part H "CERTIFICATE-SIDE FACTS
ABOUT ALIGNMENT" (L1205-L1318), "REFUTED ALIGNMENT CLAIMS" (L1322-L1468) and "GAPS: what the record
itself names as unstated about alignment" (L1472-L1539). Every entry has the fields STATEMENT /
CALCULATES / STATUS / WHERE / LIMITS.

## a. OBJECTS

1. The section `p -> q'` (L948-L954): the stretch up to `q'^2` in which "the gears `5..p` are EXACT -
   the periodic word of `m_p` restricted to the section IS the twin-prime indicator there"; "The
   section attributed to machine `q'` is the last stretch where the PREVIOUS machine is still telling
   the truth" (L951-L952). Near edge `p^2` excluded (L953).
2. Death rung (L957-L962): used, not defined in this range; "the 'at most three' is about DEATH RUNGS"
   as opposed to "NUMBER-strikes" (L961-L962).
3. `K_s(p -> q')` (L965-L967): "`s x { m in (p^2/s, q'^2/s) : no prime factor below s }` - the set on
   the right is the OPEN WORD of the sub-machine with gears below `s`, read at NUMBERS".
4. `blocked(p -> q')` (L968): "union over s of `s * open_{<s}((p^2/s, q'^2/s))`".
5. New twin (L968-L969): "a column that no such scaled open word reaches on either side."
6. Feeder table (L971-L972): "naming which lower section each gear eats from".
7. Provenance of a new twin (L1002-L1003): "the twin's residue vector plus the records of its flank
   rungs".
8. Tooth class and cofactor model (L1015-L1018): "among the columns no gear but `s*` touches, the tooth
   class is richer than every other class"; model `ln n / ln(n/s*)`.
9. `F(q)`, `W(q)` and the inequality `F(q) < W(q) - q/6` (L1029-L1032, L1045): worst run of the
   machine's pattern against the window / the section.
10. (D) (L1047, L1051-L1054): used, not defined in this range; "(D) holds at every computable rung
    through 59 (203 against budget 204 at 53->59)".
11. `G_S/|S|` (L1059-L1060): "largest gap between twins in the section, or edge to nearest twin"
    over the section length; `|S| = (4q'-4)/6` at a gap-2 rung (L1059).
12. The blocked run's tree (L1072-L1079): depth = "number of distinct death rungs"; EXTENSION = "the
    strike lands beside an already blocked column"; JOIN; single-kill levels.
13. `s_min(q') = min(2u', q'-2u')` (L1095); "`2u'` is the smallest positive LEGAL letter" (L1096).
14. `F_2(M)` (L1095-L1099): "the old two-gap maximum" / "the old machine's depth-2 record".
15. `W_inc - F(q')` (L1109-L1110): "The quantity that decides certifiability".
16. `Delta_3` (L1116-L1117) and `Delta_J = Q*_J - F_2(M)` (L1125); `J_max = A_kill + 1` (L1127);
    `L3, L4, L5` and `L_J` (L1129-L1130).
17. The counterfactual family (L1150-L1152): "Keep the gears, keep the mirror symmetry, move the teeth:
    `v_q` ranges over `{1..(q-1)/2}`; every member has the SAME period, the SAME `prod(q-2)` openings
    and the same per-gear density - only POSITIONS move."
18. Admissible `(a,b,a)` (L1169-L1170): "if some residue mod 5 (and mod 7) carries `r, r+a, r+a+b,
    r+2a+b` outside the gear's tooth pair".
19. `L`, `L_pad` (L1158, L1171-L1176, L1346, L1476): used, not defined in this range.
20. `RelaxStar(gears, W, held, ws, openpts)` (L1208-L1210): "runs the composed covering LP on `[0,W)`
    minus what the HELD gears strike minus the required-OPEN positions, with `dom(q)` = the phases of
    `q` that strike no required-open position."
21. Lowest-blocker identity (L1228-L1231).
22. `reflect(i) = W - 1 - i` and the BOUNDARY-BLOCKED TRANSLATION (L1241-L1246).
23. The counter chain `A_m >= S_m = S^(0)_m >= S^(2)_m >= S^(4)_m >= D_m` (L1257-L1258): "(abstract
    T3 words; exposure survivors; Bonferroni depth-`s`; realised)"; `E_0(w) = prod_g c_g(X)`, "a
    `P`-scale count of columns with the pattern's points open" (L1262-L1263).
24. The renewal ladder (L1275-L1279): `#{k mod P : X open, Y blocked} = sum over T subseteq Y of
    (-1)^{|T|} prod_q c_q(X u T)`; "Nesting the chosen points gives a monotone ladder from the
    exposure bound (no points) to the exact count (all points), at cost `2^{|Y|}`."
25. COV-SAT / COV-COUNT (L1288-L1291): "the number of models of the CNF projected to phase variables".
26. `L*(y)` (L1307-L1308): "min{L : the level-2 (Sherali-Adams) covering relaxation proves RUN(L)
    impossible}"; vacuity ratio `L*/F` (L1311).
27. The exact legal alphabet (L1326-L1327): "`{v <= F : v = 0 or +-2c mod q', v realised}`".
28. `CORRCAP` (L1352), `S_2 = F + q' - F_2` the depth-2 slack (L1486), `Phi(q')` (L1494), `Ghat`
    (L1500), `d_0` (L1508), `n_0` (L1491), `occ(q'; M)` "the counted padded-gap census" (L1519-L1520,
    L1536-L1537): used, not defined in this range.

## b. EXACT LAWS

1. L948-L959. Every composite below `q'^2` has a prime factor `<= p`; inside the section the gears
   `5..p` are exact and the new gear `q'` is silent. STATUS (L957): "forced (proved) + measured over
   667 sections to `q' = 5003`. Measured: gear `p` is the death rung of at most 3 columns in its
   section, and of NONE at 77% of sections with `q' >= 500`."
2. L965-L973. Section blocked word = union of scaled open words of the smaller machines. STATUS
   (L973): "gated over 666 sections (B1), with the per-gear bands contiguous."
3. L981-L989. Residue classes of new twins uniform over tooth-avoiding classes: 122,546 new twins with
   `q' >= 1000`, total variation 0.0026 (mod 5), 0.0033 (mod 35), 0.0097 (mod 385). STATUS (L989):
   "measured over 667 sections (`twin_provenance_r29.py`, V1), 8/10 gates."
4. L995-L1004. Provenance: two sides independent (TV 0.024); number of gears touching 2.2 -> 3.7,
   "model within 6%"; top gear `> p/2` 46-48% at `q' >= 1000`. STATUS (L1004): "measured, 130,664 new
   twins over 667 sections."
5. L1012-L1023. Real teeth sit on the densest class: moved teeth leave 3.6-3.8% more survivors (gear
   13), 6.4% (gear 7); tooth-class richness 1.160 / 1.202 / 1.273 against model 1.138 / 1.190 / 1.271.
   STATUS (L1022-L1023): "measured, pre-registered PREDICTION REFUTED".
6. L1029-L1039. Positional existence. STATUS (L1038-L1039): "measured to `q' = 5000`; the full-period
   worst-run table (blocked-slot counts `4,6,10,17,24,33` at `q = 7..23`, matching the corpus ladder
   plus one) is exact."
7. L1045-L1052. `F(q) < W(q) - q/6` forces an opening in the window. STATUS (L1051-L1052): "the ratio
   is measured; the implication is arithmetic; (D) holds at every computable rung through 59 (203
   against budget 204 at 53->59)."
8. L1057-L1066. Every one of 667 sections to `q' = 5003` holds a twin; `G_S/|S|` below 1 everywhere,
   max 0.684 at 29->31; Hardy-Littlewood observed/predicted 1.0028. STATUS (L1065-L1066): "measured
   (`section_probe_r29.py`, 8 of 9 gates; the failure S4 is a bookkeeping error, `p^2` is the excluded
   near edge)."
9. L1072-L1084. Blocked-run tree statistics. STATUS (L1083): "measured, exploratory (not
   pre-registered), 667 sections".
10. L1095-L1106. Increment law `F(M+q') - F_2(M) <= s_min(q')`. "Holds at ELEVEN of the twelve testable
    steps, failing only at the padded 31->37 by +8" (L1100-L1101); out of sample at 53->59 (L1101-
    L1102). STATUS (L1103-L1106): "KERNEL-CHECKED at all six literal steps, BOTH halves,
    hypothesis-free (`Increment.increment_law_literal_steps`)"; "Sharpness also kernel-checked:
    `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`."
11. L1114-L1120. Triple inequality `g_L + w + g_R <= F_2(M) + min(g_L, g_R)` "with NO hypothesis".
    STATUS (L1119-L1120): "proved (the reduction) + script-verified (the table)... the literal triple
    inequality holds at EVERY step including 31->37 (70 <= 80)."
12. L1125-L1131. `Delta_J` in `[-3, +4]` at every literal cell m11..m41; `J_max = A_kill + 1` at all
    eight censused machines. STATUS (L1131): "measured, 13 cells, exact per cell, by three independent
    vehicles; NOT proved."
13. L1136-L1144. Palindrome dichotomy of the maximisers. STATUS (L1144): "measured, exhaustive per
    cell." Theorem B "forbids it outright at even `J`" (L1138).
14. L1153-L1163. Record law `max(F_2, max_{J>=3} Q*_J) = F(M+q')` "holds EXACTLY at every one of
    27,570 members, zero exceptions"; (D) fails at 0.0-0.6% of members; increment law fails at
    13.3/13.9/14.5/21.7/22.3%. STATUS (L1162-L1163): "script-verified, exhaustive and exact at 7->11 ..
    19->23 (the full 142,560-member 19->23 family); a 601-member SAMPLE at 23->29."
15. L1169-L1182. Mod-{5,7} admissibility: "0 of 4 / 605 / 19,408 / 1,340 bare-letter `L>=3` words
    inadmissible." STATUS (L1180-L1182): "measured, exhaustive; an OBSERVATION (near-perfect necessary
    condition with one exception class, the shifted letter `a+q'`), not a theorem - and it IS the
    round-31 bare-word lemma seen on the family."
16. L1188-L1197. Twin machine a low-`F` outlier: 20.0 / 18.1 / 26.4 / 17.1 / 11.9 percentile at
    m11..m23. STATUS (L1196-L1197): "script-verified, exhaustive and exact at m7..m23 (pinned at m23).
    Independence caveat stated: the rows are NESTED, so no p-value is claimed."
17. L1208-L1221. RelaxStar: scan-free exact `F_2(19) = 31`, `F_2(23) = 39`. STATUS (L1218-L1221):
    "script-verified, exact rational arithmetic on every verdict... Kernel-checked at the 19->23 rung
    (`CaseCert23.D_19_23_case`) and the 29->31 and 31->37 rungs."
18. L1228-L1234. Lowest-blocker identity. STATUS (L1234): "KERNEL-CHECKED, NO AXIOMS
    (`CaseSplit.lowest6`, `lowest7`)."
19. L1241-L1252. Mirror and boundary-blocked translation are exact LP symmetries. STATUS (L1251-L1252):
    "theorems with scripts and gates; 385/385 mirror transcriptions and 484 translation transcriptions
    re-verified from JSON".
20. L1257-L1268. `S^(2)_m = S^(4)_m = S_m` at all 21 measured cells (m19..m37). STATUS (L1267-L1268):
    "proved for fixed-depth truncations given the measured `EXPCAP` growth; 'no counter of any kind' is
    labelled JUDGMENT, NOT RESULT." Closed form `A_m = sum_k C(m,k) p^k T(m-k)` "proved and asserted vs
    enumeration to `m = 6`" (L1270-L1271).
21. L1275-L1284. Renewal ladder. STATUS (L1283-L1284): "proved (inclusion-exclusion + CRT) +
    script-verified".
22. L1289-L1301. COV-SAT / COV-COUNT exact counts: `(8,15)@19: 31`, `(10,21)@23: 138`,
    `(10,21,10)@29: 4`, `(21,10,21)@29: 0`; "the record gap `F(M)` occurs exactly 4, 2, 4, 2, 4 times
    per period at m23, m29, m31, m37, m41" (L1296-L1297). STATUS (L1299): "script-verified; every
    model CRT'd to its column and machine-verified by assert."
23. L1307-L1315. `L*` equals `F` exactly at m11, m13, m17 (7, 11, 18); at m19 `L* = 27` against
    `F(19) = 25`. STATUS (L1314-L1315): "soundness proved; every claimed bound carries an EXACT
    RATIONAL DUAL CERTIFICATE verified in integer arithmetic; the m19 SDP verdicts are numerical and
    flagged."
24. L1344. "`L = O(F/q')` is a theorem and `F/q'` is measured 0.54..2.64 and growing."
25. L1385-L1386. "`A_4` (three gap values, phase-free, 14,368 states) is EXACT at all seven scannable
    steps."
26. L1389-L1391. "a `k`-run occupies at most 2 copies and exactly 1 unless every letter is padded,
    WHATEVER `k` is" (stated as provable, "PROVABLY NOT, from the count alone").
27. L1396-L1397. "`alpha_1(p)` is ODD at every gear, so the pole phase is unattainable at EVERY gear."
28. L1413-L1414. Eigenvalue-count loss rule "`loss = sum phi(hole+1)`" (stated as exact).

## c. UNEXPLAINED REGULARITIES

1. L1046. "Measured `F/W = 0.25` flat from `q = 5` to 53". No mechanism given in the entry.
2. L1034-L1035. "The worst runs sit deep in the period in MIRROR PAIRS (positions `k` and `P - k`,
   fractions 0.3-0.7 or at the period's ends), never at the window." No mechanism for "never at the
   window".
3. L1039. Blocked-slot counts `4,6,10,17,24,33` at `q = 7..23` "matching the corpus ladder plus one".
4. L1051-L1052. "(D) holds at every computable rung through 59 (203 against budget 204 at 53->59)."
5. L1057-L1062. Zero dead sections in 667; `G_S/|S|` below 1 everywhere. The document's own LIMITS
   (L1068-L1069): "nothing here is provable by the machine".
6. L1073-L1075. "single-kill levels are 58-63% of the depth and the top single-kill chain 46-48% of
   the depth in every band from `q' = 5` to 5003"; "the top five levels are single-kill in 100% of
   trees" (502 sections). No mechanism given.
7. L1076-L1077. "60% of merges are EXTENSIONS ... and 40% are JOINS, in every band". No mechanism.
8. L1079. "the top of the tree is UNBALANCED (last merges join pieces in ratio ~1:3)". No mechanism.
9. L1100-L1101. Increment law holds at eleven of twelve testable steps, one exception (padded 31->37,
   +8). "the INDUCTION STEP is not [a kernel fact]" (L1108).
10. L1116-L1117. "`Delta_3` = `-3, 2, 0, 2, 4, 3, 2, 0` - BOUNDED BY A CONSTANT while `s_min` grows
    linearly."
11. L1125-L1128. "every LITERAL cell lies in `[-3, +4]`"; "the excess SHRINKS with depth (`Delta_5 =
    0` exactly at both machines where `J = 5` exists)"; "`J_max = A_kill + 1` at all eight censused
    machines"; machine 53 "every `Delta_J` is `+2`". "NOT proved" (L1131).
12. L1136-L1140. Maximising word unique up to reversal at every measured cell; at `J = 5` "UNIQUE and
    SELF-REVERSE - a PALINDROME at BOTH machines": `(7,10,21,10,7)` at m29, `(3,25,12,25,3)` at m31.
13. L1153-L1154. Record law exact on all 27,570 counterfactual members, zero exceptions. The entry
    calls the identity "STRUCTURAL" (L1160); an "attainment proof" is referred to at L1505 but not
    given in this range.
14. L1156-L1157. Pinning `v_{q'} = round(q'/6)` drops increment-law violations to
    0/0/1.1/6.5/5.7% - "the new gear's tooth carries most of the law". No mechanism given.
15. L1172-L1173. `P(L>=3 | NOT admissible)` = 0.0000 / 0.0000 / 0.0001 / 0.0000; "an OBSERVATION ...
    not a theorem" (L1180-L1181).
16. L1177-L1179. "all 22 pinned `L = 3` rows have `v_5 = 2`".
17. L1188-L1192. Twin machine sits at the 11.9-26.4 percentile of `F`, "never the minimum"; "the
    placement STRENGTHENS WITH DEPTH". "Mechanism OPEN, three candidates dead" (L1200-L1201).
18. L1194-L1195. Increment-law margin "puts the twin at the 66.8-83.3 percentile".
19. L1236-L1238. "`n_ab = 0` for 96.4% of the gear-index-1 columns at 29->31".
20. L1258-L1259. "`S^(2)_m = S^(4)_m = S_m` at all 21 measured cells".
21. L1296-L1298. "the record gap `F(M)` occurs exactly 4, 2, 4, 2, 4 times per period at m23, m29,
    m31, m37, m41 - `O(1)` per period while the period grows six orders of magnitude." No mechanism.
22. L1308-L1312. Pairwise LP record `L*/F = 1.000, 1.000, 1.000` at m11, m13, m17 then 1.080, 1.647,
    `>= 1.721`.
23. L1385-L1386. `A_4` exact at all seven scannable steps.
24. L1491-L1493. "`spearman(L, n_0) = +0.311` beats both `a_min` and `min(n_a,n_b)`, and `n_0` does
    not depend on `v_{q'}` at all ... UNCLAIMED."
25. L1494. "Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?"
26. L1514-L1515. "The multiplicity residue (`onset/Y_5`, a near-constant factor 1.37-1.41) is the
    only part still unexplained."
27. L1033-L1034. "first twin a MEDIAN 18 columns past `q'^2`, max 264 at `q' = 4637.`" Reported with
    no mechanism.
28. L1058. "the minimum is ALWAYS at a gap-2 rung" - a reason is given in the same line ("whose
    section is the shortest"), listed here because it is stated as exceptionless over 667 sections.

## d. OWNER'S WORDS

No instruction, idea or prediction is quoted from the human in this range. The only attribution to a
voice outside the lanes is L1351: "(Constructor r31, corrected mid-round by the manager.)" - the
correction recorded is that P7's mechanism ("padded letters are invisible mod 35") was refuted while
its conclusion stood (L1348-L1351).

## e. CLOSINGS

Body entries:

1. L975-L976. "the pre-registered '1 to 3 of them' for gear `p`'s own strikes was REFUTED (up to six
   at wide rungs)." Class (i); no specific rung quoted.
2. L976-L978. "No section-specific feature of gear interactions was found: both which vectors survive
   (A) and where the strikes come from (B) reduce to CRT and to the smaller machines' open words."
   Class (iii) (label: CRT).
3. L984-L985. "The enabling alignment is the CRT product, nothing finer - there is no preferred
   combination and no gear whose position in its own word makes a new twin more or less likely."
   Class (iii) (label: CRT), supported by the TV figures of L981-L983; LIMITS L992: "a distributional
   statement, not an existence proof."
4. L1002-L1003. "the provenance is the twin's residue vector plus the records of its flank rungs - the
   first uniform by CRT, the second a Mertens records process." Class (iii) (labels: CRT, Mertens).
5. L1004-L1006. Pre-registered "5-25%" for the top gear `> p/2` refuted: "46-48% at `q' >= 1000`".
   Class (i).
6. L1022-L1023. Pre-registered prediction that the section cannot tell real teeth from moved ones:
   "PREDICTION REFUTED (the section CAN tell real teeth from moved ones)". Class (i).
7. L1063-L1064, L1068-L1069. "the section is a Mertens word at every scale, with sections differing
   from one another only by scale"; "nothing here is provable by the machine: twin gaps are unbounded
   in principle and the `ln^2` scale is heuristic." Class (iii).
8. L1086-L1088. "no section-specific feature from the gear that owns the section; nothing repeats at
   the tuple level (no top 3-tuple pattern reaches 3% of sections) - only the statistics are
   universal." Class (iv) (fit note: the stated ground is a frequency threshold).
9. L1108-L1109. "the INDUCTION STEP is not [a kernel fact], and the LP vehicle cannot supply it (cost
   is a primorial in the number of held gears)." Fit note: reason given is cost; none of (i)-(v)
   exactly; nearest (v) with a stated cost reason.
10. L1141-L1147. Palindrome route "applies at ODD `J` only"; "at even `J` the mirror lever has nothing
    to bite on and the route needs a replacement". Class (ii) (cites Theorem B, L1138).
11. L1161. "`L(M)` bounded does NOT follow from CRT, the mirror, T2/T3, R89/R90 or the record law."
    Class (i): "`L` reaches 5 at 19->23 (`J_max = 7`, `A_kill = 6`) where the real m19 has 2"
    (L1158), an instance in the counterfactual family.
12. L1199-L1201. "the honest negative - the BUDGET SLACK `F(M+q') - F(M) - q'` is UNDISTINGUISHED (59.0
    / 37.2 / 49.3 percentile at the three largest steps). Mechanism OPEN, three candidates dead".
    Class (i).
13. L1262-L1268. Fixed-depth counters: "`E_s < 1` cannot happen at fixed `s` until the exposure half
    has already killed the word." Class (ii) for fixed-depth truncations ("proved for fixed-depth
    truncations given the measured `EXPCAP` growth"); the wider "no counter of any kind" is "labelled
    JUDGMENT, NOT RESULT".
14. L1309-L1311, L1317-L1318. Pairwise convexity: "At m19, `L* = 27` against `F(19) = 25`: `V(25) =
    V(26) = 0`, and PSD does not repair it." "three certificate families (potentials, covering duals,
    moment hierarchies) now fail along the SAME axis - arity, not convexity." Class (i) with exact
    certificates (L1314).

"REFUTED ALIGNMENT CLAIMS" list (L1322-L1468; the header says "Do not re-derive these", L1324):

15. L1326-L1330. M1 "every realised legal spacing value is exactly `a`, `b` or `q'`". (i): "it
    contains `49 = a+q'` at m31, `55, 68` at m37, `57, 72, 86 = 2q'` at m41".
16. L1331-L1334. R49's identity `N = max(2, A_relax)`. (i): "REFUTED at m37 (`A_relax = 2`, `N = 3`,
    bought by the padded cycle `14 -> 41 -> 27 -> 41 -> 14`) and again at m41".
17. L1335-L1336. "`A_kill(M -> q') <= 3` as a universal fuel cap". (i): "FALSE at 47->53, where
    `A_kill = 5` exactly".
18. L1337-L1340. Round-25 alternation predictor. (i): "REFUTED at 53->59: `(20,39)` IS realised ...
    yet `(20,39,20)`, `(39,20,39)` and all longer alternations are ZERO".
19. L1341-L1342. "`L <= 3`". (i): "`L(47) = 4` ... `(18,35,18,35)` realised".
20. L1343-L1345. (B) "`L(M)` bounded by an absolute constant" - "RETIRED as probably false in the
    limit and never needed: `L = O(F/q')` is a theorem and `F/q'` is measured 0.54..2.64 and growing."
    Fit note: no refuting instance and no impossibility proof is given; the stated ground is a
    measured growing ratio plus "never needed". Nearest class (iv).
21. L1346-L1347. "`L_pad <= 2` persists". (i): "`L_pad(47) = 3` MEASURED and `L_pad(53) = 3` follows
    from the bare-word theorem plus the recorded `L(53) = 3`."
22. L1348-L1351. P7's mechanism "padded letters are invisible mod 35". (i): "padded letters are FULLY
    VISIBLE to gears 5 and 7 (they refute 13 of 26 non-bare 2-words at m47)." The conclusion is kept:
    "What makes `L_pad` the cover half is the ALPHABET SIZE `~3F/q'`."
23. L1352-L1354. "The corridor caps alignment length at every machine". (i): "`CORRCAP` is INFINITE
    from 53->59 on, and at every larger `F/q'`. No fixed set of small gears can ever cap the order
    again."
24. L1355-L1358. H1 "`F(M) mod q'` not in `{0, a, b}` is the teeth-sensitive separator" - "KILLED: it
    holds 11/12 against a base rate of `3*sum(1/q') = 1.291`, i.e. one observed against 1.29 expected,
    and it HOLDS at m31 while all three of m31's failing rows FAIL there." Class (iv) for the base-rate
    part, (i) for the m31 part.
25. L1359-L1363. `Pcong` as a characterisation of residual violators. (i): "sensitivity 34.0% / 5.6%
    ... 94.4% of residual violators have `F(M)` NOT congruent to a legal letter".
26. L1364-L1367. Lateral's lemma A0. (i): "41-100% of depth-3 violators have middle exactly `s_min`";
    reason "`g_L` and `g_R` are at LAG 2, not adjacent, so `F_2` does not bound their sum".
27. L1368-L1371. `SPEC_3` and `SPEC_4`. (i): "UNSOUND on the counterfactual family (30 and 5 unsound
    cells)".
28. L1372-L1376. Round-28 framing "closes rungs with no census of the new machine, hence
    independently" - "CORRECTED: the old machine's `F_J` values are exhaustive only because of
    deletion-ladder caps taken from `F` at machines ABOVE the step ... Rungs below m59 are method
    demonstrations, not independent bounds." Class (ii) (argument inside the repo; circularity).
29. L1377-L1379. "Extremal implies palindromic". (i)+(ii): "FALSE at `J = 3` and `J = 4` (maximisers
    are reversal PAIRS, and Theorem B forbids a literal even-`J` palindrome outright); TRUE only at
    `J = 5`."
30. L1380-L1383. "Even `J` gives an inequality on `F_J` or `Q*_J` via the mirror". (ii): "the full
    symmetry group `Z/2` is proved to be the ceiling" (cites mirror-parity-laws 9.4, 7.1 Theorem A2).
31. L1384-L1388. Round-22's "no bounded state certifies at 29->31" - "OVERTURNED by the history
    ladder: `A_3 + phase 385` certifies (72 <= 74)". An earlier closing reopened by a (i) instance.
32. L1389-L1393. "Holt-Rudd's counting bounds `L(M)`" - "PROVABLY NOT, from the count alone". Class
    (ii) (argument given at L1390-L1393); the object closed carries an outside name (Holt-Rudd).
33. L1394-L1397. "Gear 5 is the ONLY parity-obstructed gear for `p <= 37`" - "WRONG AS WORDED".
    Class (ii) (parity argument, L1395-L1397).
34. L1398-L1401. "`arg H_5(1) = 126 deg` as a machine-independent constant". (i)+(ii): "unattainable
    exactly (a parity obstruction) and ... a monotone DOWNWARD ladder `129.776 -> 125.659` at
    m13..m37".
35. L1402-L1404. "`alpha_1/alpha_2 -> -1/phi`". (i): "it is a CROSSING, not a limit (`-0.5778` at m37,
    `+0.0403` past `-1/phi` and still rising)."
36. L1405-L1407. Machine-DFT formula `prod_q hat_q(m mod q)` - "WRONG AS WRITTEN; the correct form is
    `prod_q hat_q(m c_q)`". Correction, class (ii).
37. L1408-L1411. "The 2n-gap reordering as a route to `F`" - "REFUTED BY ITS OWN PROOF: over 60
    admissible re-choices of the teeth the count stays `2n = 8` while `F` ranges over `[10,18]` ...
    Marked a CLOSED LINE." Class (i) with the argument "a permutation records order; `F` needs the
    metric".
38. L1412-L1415. Round-22's "#distinct eigenvalues = |Farey(F+1)| - 2". (i): "HOLES break it (true
    counts 21/41/113/183/363/549/981/1813/2467 at m11..m41 against the published values)".
39. L1416-L1417. "Peak qualifying depth is non-decreasing in `M`". (i): "INTERIOR at m31 (5 of 7) and
    m37 (7 of 8)."
40. L1418-L1420. "The transfer superset is exact at span `<= 80`". (i): "the inflation onset is at span
    68, sharply".
41. L1421-L1423. Three pre-registered closed forms for the onset. (i): "ALL THREE FAIL out of sample;
    each had fitted the single round-27 data point." No values quoted.
42. L1424-L1426. R45's `A_relax(37) = 3` - "WRONG, it is 2; `arity_ladder.py` HARDCODED the `m=1` and
    `m=2` entries". (i) (bug correction).
43. L1427-L1429. R61's `D_2 = 1,254` / `D_3 = 15,020` at m31 - "should read 1,253 / 15,019". (i) (bug
    correction).
44. L1430-L1436. Three "mechanism" candidates for the low-`F` outlier - "ALL REFUTED": angular
    coherence "refuted IN THE SIGN"; reciprocal of a small integer ("argmin at `m = 12` not the twin's
    `m = 6`"); localisation in `(v_5, v_7)` ("no gear explains more than 9%"). (i).
45. L1437-L1439. "The twin machine's advantage shows in the budget slack". (i): "59.0 / 37.2 / 49.3
    percentile at the three largest steps, undistinguished."
46. L1440-L1443. Section pre-registration S4. (i) "REFUTED as stated and EXPLAINED by the boundary".
47. L1444-L1448. Section pre-registration V4. (i): "46-48% at `q' >= 1000`"; also "'the fraction of
    new twins whose word is final by level 13' is 0.7-2%, not 5-25%."
48. L1449-L1452. Section pre-registration C. (i): "REFUTED, and the refutation is the finding".
49. L1453-L1456. Round-27 "second frontier". (i)/(ii): "the lifted LP's limit polytope is EMPTY there
    ... 'I had built a frontier out of a symptom.'"
50. L1457-L1460. E10 "the `k = 3` case split is tight on `F` at m41". (i): "32 of 92 decided cases
    carry EXACT in-polytope refutations."
51. L1461-L1463. "k_max <= 4 at 47->53" and the fuel-cap route - "DEAD, not deferred: `A_kill = 5`
    forces depth `>= 6` and `Q_6(47;18) = 174 > 171`." (i).
52. L1464-L1468. Plain (size-floor) criterion at 43->47 and 47->53 - "FAILS (152 vs 150, 177 vs 171)".
    (i); "Word legality repairs both."

## f. LOOSE ENDS

From the body:

1. L1054. "this is the whole open part - (D) at every rung."
2. L1026. Real-teeth-on-densest-class: "it explains the SIGN, not the size."
3. L1108. Increment law: "the INDUCTION STEP is not [a kernel fact]".
4. L1118. "the shape to aim at is `Delta_3 = O(1)`, not `Delta_3 <= s_min`."
5. L1131. `Delta_J` bounded uniformly: "NOT proved." L1133: "at m41 two cells are bounds (`Q*_3 <=
   116`, `Q*_4 <= 100`), not exact values."
6. L1141-L1143. "since `J = 5` is the deepest non-empty layer at every machine below m47, killing
   self-mirror stretches would close the deepest member of the finite list outright."
7. L1162-L1166. Counterfactual family: 23->29 is "a 601-member SAMPLE"; "the m23 and 23->29 rows are
   pinned/sampled".
8. L1184-L1185. "two channels ... together explain only 36-42% of `L`'s variance."
9. L1223-L1225. RelaxStar: "NOT exact - nine unrealised cells at m19 spans 28 and 30 are not
   certified ... One of the nine is `(15,15)`, the self-mirror split."
10. L1254. Mirror / boundary-blocked translation: "prior-art check not run."
11. L1286. Renewal ladder: "The requirement it is checked against still carries a fitted constant
    `lambda`."
12. L1303-L1304. COV-COUNT: "abundant patterns (counts `>~1e5`) stay out of enumeration reach".

From "GAPS" (L1472-L1539; the header L1474: "Only items the record explicitly flags as open."):

13. L1476-L1477. "Is `L_pad(M)` bounded? This is now the WHOLE of (B). Nothing on record bounds it; the
    row is `0,0,0,1,1,1,2,2,2,2,3,3` at m11..m53 and it grows."
14. L1478-L1481. "Is `L(M) = A_kill - 1 = D_g - 1` bounded at all? Open; `L(47) = 4` is the current
    maximum and the row is non-monotone."
15. L1482-L1485. "(A-pad): the `F_3`-wall event ... does the `F_3`-wall event recur, and when it does,
    does the increment law fail by exactly `F_3 - F_2 - s_min`?"
16. L1486-L1487. "(D2), the depth-2 slack `S_2 = F + q' - F_2`, measured 9..49 and growing roughly
    with `q'` - 'no instrument on record supplies it'. It is R55's 2F wall."
17. L1488-L1490. "Is the spectrum bound on `L` tight infinitely often? ... Cheap test named: the full
    23->29 family."
18. L1491-L1493. `spearman(L, n_0) = +0.311`: "an unstated statement about the OLD machine's gap
    histogram at multiples of `q'`. UNCLAIMED."
19. L1494-L1496. "Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?"
20. L1497-L1499. "Is there a statement 'the padded letter's flank envelope obeys a DIFFERENT law', or
    is the padded letter simply where the literal analysis stops applying? Named, unanswered."
21. L1500-L1503. "Is `Ghat` computable below a scan? The whole walk - and therefore the anchor-235
    floor - reduces to that ONE object".
22. L1504-L1507. "Does the family-wide record law survive the ASYMMETRIC family ... Cheap at m11/m13,
    NOT RUN."
23. L1508-L1509. "Is `d_0` the whole depth-2 story? ... is `F_2 <= max(2 d_0, F + c)` for a small `c`
    on the family?"
24. L1510-L1512. "The `{5,7}` admissibility cap at the corpus rungs - a one-page table ... Named as the
    next step, UNCLAIMED."
25. L1513-L1516. "Prove the onset law, or find its first failure. The natural next test is 41->43".
26. L1517-L1521. "No teeth-arithmetic separator of the three open `Phi` rows was found ... The
    construct that would decide it is named and NOT delivered (the counted padded-gap census ... since
    delivered at m37 in r30, still open above)."
27. L1522-L1524. "The mechanism of the low-`F` outlier is OPEN with three candidates dead; the effect
    is an INTERACTION spread over the whole tooth vector, not a main effect of any gear."
28. L1525-L1528. "Whether the phase-reduction record law can be derived in the kernel from the walk".
29. L1529-L1531. "Does partial level 3 ... certify `L = 25` at m19, and WHICH triple is the
    obstruction? Named construct, not built."
30. L1532-L1535. "the phase-saturation ceiling of the PADDED alternation family ... NAMED, NOT BUILT."
31. L1536-L1539. "The counted occurrence list of every realised legal word by CRT enumeration at
    m41..m47, with the flank sum per column ... NAMED, NOT BUILT; it is what makes `F(M+q')` scan-free
    at the short-word steps."

## g. CONSTRUCTION ARGUMENTS

1. L948-L954. "Every composite below `q'^2` has a prime factor `<= p`. So inside the section `p -> q'`
   the gears `5..p` are EXACT ... and the new gear `q'` does nothing in its own section (its first
   strike is `q'^2`, the far edge)." "The previous gear `p` enters only through `p*m` with `m` prime
   in `(p, q'^2/p)`". Stops at L955-L956: it gives "the section's word from the machine below, with no
   new arithmetic" - no statement that the word has an opening.
2. L965-L969. Strikes of gear `s` in the section are `s` times the open word of the sub-machine below
   `s`; "a new twin is a column that no such scaled open word reaches on either side." Stops at
   L976-L978: "No section-specific feature of gear interactions was found: both ... reduce to CRT and
   to the smaller machines' open words."
3. L986-L988. "killing twins for ever would need a rung from which no tooth-avoiding vector lands in
   the section, and the vectors that land are the generic ones - the kill would have to remove every
   class at once, not a pattern." Stops at L992: "a distributional statement, not an existence proof."
4. L1000-L1001. Top gear `> p/2` about half the time "because a new twin lives at numbers `~p^2` where
   near-twins have density of the same order as twins." Stops at L1008-L1009: "`q'` itself appears in
   NO provenance - the section's own gear strikes nothing in its section, so a new twin's provenance
   ends at gear `p`."
5. L1017-L1021. "A number `s* x m` in the tooth class is clean iff its cofactor `m`, smaller by the
   factor `s*`, is prime - likelier than for a full-size number", so "the real teeth of every gear sit
   exactly on the residue class where the relaxed machine's survivors are densest". Stops at
   L1025-L1026: "it explains the SIGN, not the size."
6. L1029-L1035. "The worst run of the machine's pattern is longer than the current section already at
   `q = 17` ... So existence in the section is POSITIONAL". Stops at L1041-L1042: "a dead section
   would be a twin gap `>= 4 sqrt(x)`; the section framing shows the first obstacle is already a
   `sqrt(x)`-size twin gap."
7. L1045-L1048. "`F(q) < W(q) - q/6` forces an opening in the window whatever the pattern does at
   `q^2`"; "if (D) holds at every rung then `F(y) <= sum_{q<=y} q ~ y^2/(2 ln y)` against `W ~ y^2/6`,
   so `F/W <= 3/ln y < 1` for `y > 20`: an opening in every window, twins infinite." Stops at L1054:
   "this is the whole open part - (D) at every rung."
8. L1058-L1059. The minimum twin count "is ALWAYS at a gap-2 rung (whose section is the shortest, `|S|
   = (4q'-4)/6`)". Stops at L1068-L1069.
9. L1077-L1078. "the median join ratio is exactly 1/2 through the whole middle of the tree (the `5,7`
   comb leaves pieces of lengths 1, 2, 4 only)". Stops at L1086-L1088 ("only the statistics are
   universal").
10. L1095-L1098. Increment law reading, "labelled hypothesis": "one more aligned link buys at most one
    small letter over the old two-gap maximum, unless the link is padded (worth a full `q'`)." Stops at
    L1108-L1111: "the INDUCTION STEP is not [a kernel fact], and the LP vehicle cannot supply it ...
    `W_inc - F(q')`, negative at EXACTLY ONE corpus step (the padded 31->37, where the increment width
    asks for something FALSE since `F(37) = 88 > 80`)."
11. L1114-L1116. "Both `(g_L + w)` and `(w + g_R)` are 2-runs of `M`, so with NO hypothesis `g_L + w +
    g_R <= F_2(M) + min(g_L, g_R)`: the triple inequality is AUTOMATIC whenever the smaller flank is
    `<= s_min`, which discharges 6 of the 8 steps outright." Stops at L1122: "the padded half is the
    tight one (+1 against the literal half's +10 at 41->43)."
12. L1150-L1161. Counterfactual family built with the same gears, period, opening count and density:
    "the identity that computes `F(M+q')` from the machine below is STRUCTURAL; only the SIZE of
    `Q*_J` is arithmetic." Stops at L1161: "`L(M)` bounded does NOT follow from CRT, the mirror,
    T2/T3, R89/R90 or the record law."
13. L1174-L1176. "The REAL machine's alternation is NOT admissible at 13->17 `(6,11,6)`, 17->19
    `(6,13,6)` and 23->29 `(10,19,10)` - so its `L <= 2` there is decided by gears 5 and 7 alone - and
    IS admissible at 19->23 `(8,15,8)`, where `L = 2` is a fact about the higher gears." Stops at
    L1180-L1185 (observation, one exception class; 36-42% of variance).
14. L1210-L1215. "Prescribing open positions does not just shrink the obligation, it DELETES BRANCHES
    OF THE CASE SPLIT for free: ... that phase of gear 5 strikes a required-open position, so the
    configuration is impossible outright"; "gear 5 has NO phase leaving all three required-open
    positions open." Stops at L1223-L1225: "NOT exact - nine unrealised cells at m19 spans 28 and 30
    are not certified".
15. L1228-L1231. Lowest-blocker: "only the LOWEST striking gear can be the `a` of such a pair, and it
    pairs with each of the other strikers exactly once." Stops at L1236-L1238: "the recursion row is
    numerically almost entirely a Kounias row at the smallest free gear."
16. L1244-L1246. Boundary-blocked translation: "if `pos(ws + t) = pos(ws) - t` exactly as subsets of
    `[0,W)` (the held gears strike `[0,t)` at `ws` and `[W-t, W)` at `ws+t`) the same five claims
    hold". Stops at L1254 ("prior-art check not run").
17. L1262-L1266. "`E_0(w) = prod_g c_g(X)` is a `P`-scale count of columns with the pattern's points
    open, and the higher terms are bounded-ratio corrections, so `E_s < 1` cannot happen at fixed `s`
    until the exposure half has already killed the word. A uniform bound on `L` needs the cover half
    at FULL depth (`2^{|Y|}` per word) on a candidate set that is itself unbounded in `M`." Stops at
    L1267-L1268: "'no counter of any kind' is labelled JUDGMENT, NOT RESULT."
18. L1289-L1291. "A phase vector corresponds by CRT to exactly ONE column per period, so `#{k in [0,P)
    : X open, Y blocked at k}` = the number of models of the CNF projected to phase variables. Count 0
    = one UNSAT = a zero certificate with no counting at all." Stops at L1303-L1304.
19. L1309-L1311. "Every certificate of `F(19) <= 26` must use THREE-gear information; no
    pairwise-consistent reasoning, linear or semidefinite, suffices." Stops at L1317-L1318.
20. L1352-L1354. "`CORRCAP` is INFINITE from 53->59 on, and at every larger `F/q'`. No fixed set of
    small gears can ever cap the order again."
21. L1380-L1383. "`R_J` is span-preserving, so the only object it adds is the quotient by an
    involution, the SAME one unit the odd-`J` route gives, and the full symmetry group `Z/2` is proved
    to be the ceiling."
22. L1389-L1393. "a `k`-run occupies at most 2 copies and exactly 1 unless every letter is padded,
    WHATEVER `k` is, so no inequality 'a `k`-run occupies at most `f(k) < 1` copies' exists. The term
    that breaks the one-class argument is the minimal in-copy hit distance `s_min(q') ~ q'/3`, and
    every stretch that matters has span above it."
23. L1395-L1397. "because `W_1(1)` is the only odd histogram entry and `1 = 1 mod p` for every `p`,
    `alpha_1(p)` is ODD at every gear, so the pole phase is unattainable at EVERY gear."
24. L1408-L1411. "`F` is not a statistic of the order permutation at all (a permutation records order;
    `F` needs the metric)."
25. L1440-L1443. "`p^2` is the excluded near edge, so the candidates are 1-3 columns each credited
    with probability `~1.7/ln p`, giving 75-80% zero."
26. L1461-L1463. "`A_kill = 5` forces depth `>= 6` and `Q_6(47;18) = 174 > 171`."
27. L1464-L1468. "the m47 witness's four middles `[22,28,30,67]` all clear the floor `a = 18` but NOT
    ONE is congruent mod 53 to a legal letter, so the stretch can never be merged."
28. L1478-L1481. Quoted from Formalist: "the chain DEPTH `D_g` is not an algebraic consequence - a run
    alternates freely, and `D_g` is a fact about lower gap SIZES." This is where the bound on `L`
    stops.

---

# Document 2: research/harvest/r1/jacobsthal_check.md, lines 1-210 (whole file)

Dated 2026-09-06 (L3). It corrects "verdict 1 of `research/proof/law_register.md`" (L3-L6).

## a. OBJECTS

1. Ziller-Morack's `j_2(n)` / `h_2` (L19-L25): "the least `m` such that every paired progression
   `<a,b>_m = {(a+i, b+i) : i = 1..m}` with `2 | b - a` carries a pair coprime to `n`"; "the
   free-residue two-class covering record: two arbitrary classes per gear."
2. The project's machine as an instance (L25-L28): "the single instance `D = 2` - teeth at `0` and
   `-2`, separation `3^{-1} (mod g)` in the column coordinate - and that instance is one competitor in
   the maximum, not the maximum."
3. `j_k` engine (L31-L32): "`j_k = D (m+1)`, `m` = the longest run coverable by `k` non-zero classes
   per prime; `D = 6` at `k = 2`, giving `A288815 = 6 A072753 + 6`".
4. Real twin-candidate gap at primorials (L41-L42): "Direct sieve of `{k : gcd(k(k+2), p_n#) = 1}`
   over the full period `p_n#`, maximum cyclic difference of consecutive survivors."
5. Unit convention (L61-L64): "a gap of `w` columns carries `w - 1` blocked columns ..., the integer
   gap is `6 w`"; "`A288815(n) = 6 (omega_2 + 1)` with `omega_2 = A072753(n)` the covering length."
6. `F(M)` by column sieve (L68-L69): "full-period sieve of the columns `k = +- 6^{-1} (mod g)` for `g
   in {5..M}`, widest gap between survivors."
7. Free two-residue covering record (L81-L84): "cover the run `[0, L)` of columns, each gear `g in
   {5..M}` contributing two arbitrary residue classes mod `g` ... The largest coverable `L` is
   reported."
8. The project's adversary `A(K)` (L101-L103): "each gear's two classes are forced to separation
   `3^{-1} (mod g)` (free phase), and the primes are free: the pool is every prime in `[5, 3L+2]`".
9. Conjecture 6 (L17): "`h_2(n) < p_n^2 - p_n`"; called "the adversarial window statement" (L168).
10. Doc 20 Theorem A (L176-L177): "no `K` primes at fixed separation cover `W(K) = (p_{K+1}^2 - 1)/6`
    columns, `K = 1..10`".
11. W72 rescaling (L57, L189): "`6 F_col + 5`".

## b. EXACT LAWS

1. L44-L54. Real max twin-candidate gap at `p_n#` equals `6 F(p_n)`: 12, 30, 42, 66, 108, 150, 204 at
   `n = 3..9`. "Seven of seven agree with `6 F(M)`." Status: computed by full-period sieve, "No CRT
   shortcut, no reuse of the project's ladder" (L42); largest instance "a full 223-million-cell sieve"
   (L56).
2. L71-L77. `F(M)` by independent column sieve = 2, 5, 7, 11, 18, 25, 34 at `{5}`..`{5..23}`. "Seven
   of seven." Status: recomputed, matches documents.
3. L86-L97. Free two-residue record = A072753 at `K = 1..5`: 2, 4, 10, 24, 31. "Five of five."
   "`A288815 = 6 A072753 + 6` is exactly the rescaling to integers." Status: exhaustive DFS.
4. L105-L114. `A(K)` = 2, 5, 7, 16, 22 at `K = 1..5`, matching doc 20. "Five of five, by an
   implementation written for this file".
5. L130-L134. `K = 6..10` rows: real `F(M) - 1` = 24, 33, 42, 57, 87; `A(K) - 1` = 27, 36, 44, 67, 87;
   A072753 = 42, 60, 74, 94, 117. Status (L128): "Continuing from the documents (`docs/proofs/20`,
   verified there, not re-run here)".
6. L142-L145. "fixing the gear set to `{5..p_K}` makes the fixed-separation free-phase adversary
   identical to the real machine over its period (every phase vector occurs once per period,
   `the_wall.md` 5a)". Status: cited to the_wall.md 5a.
7. L148-L150. "The domination `F(M) - 1 <= A072753(M)` is a theorem, not a measurement: `D = 2` is one
   admissible even difference among those `h_2` maximises over."
8. L168-L174. "`F(M) <= A072753 + 1 < (p_n^2 - p_n)/6 < (p_{n+1}^2 - 1)/6` = the project's window, so
   Conjecture 6 implies the project's window statement"; "The converse fails"; "Conjecture 6 is
   verified to `p_21 = 73` (A288815 carries exactly 21 terms)."
9. L10. "All 24 checks agree on the first run."
10. L192-L193. `docs/novel/jk-growth-discriminator.md`'s `j_k` engine "reproduces nine published
    A288815 values (`z = 2..31`) exactly".

## c. UNEXPLAINED REGULARITIES

1. L138. "real = project adversary at `K = 1, 2, 3` and again at `K = 10`". A cause is given for the
   first break at `K = 4` (L139-L142); no mechanism is given for the equality returning at `K = 10`
   (87 = 87). The document says "These are equalities of value, not of definition" (L142).
2. L146. "real = free two-class at `K = 2` only (4 = 4)." No mechanism given for the single equality.
3. L147-L148. "the ratio widens: 87 against 117 at `K = 10`". Reported, no mechanism.
4. L153. "the free classes win at every `K` in `1..10` except `K = 2`, where both are 4."

## d. OWNER'S WORDS

none

## e. CLOSINGS

1. L16-L19. The register's verdict 1 - "`F_top + 1` is Ziller-Morack's paired Jacobsthal function
   `h_2`, and their Conjecture 6 ... is the project's window statement, so the project's target is
   already in print" - is itself a closing by label (iii) made in `law_register.md`; this file refutes
   it: "The identification is false from the third primorial onwards." Refuting instances, class (i):
   L46 (`n = 3`: real max gap 12, A288815 18), L48 (42 against 66), L49-L52; "Two of seven agree with
   A288815" (L54).
2. L57-L59, L188-L190. The register's "free external check" (W72) against Ziller-Morack's Table 1:
   "It cannot be run against A288815"; "taken literally, would have reported a machine-wide failure."
   Class (i).
3. L176-L181. Doc 20 Theorem A as a partial result toward Conjecture 6: "is not a partial result
   toward Conjecture 6, and should not be recorded as one ... Neither implies the other". Class (ii)
   (argument inside the file: the two statements free different things, L151-L153, L179-L180).
4. L193-L195. The register's phrase "which the project has not computed beyond small `K`" - "is wrong
   on that point too". Class (i) (cites the `j_k` engine reproducing nine published values).

## f. LOOSE ENDS

1. L128. The `K = 6..10` rows are "verified there, not re-run here".
2. L138. Equality real = project adversary "again at `K = 10`" - stated, nothing later in the file
   takes it up.
3. L183-L186. "What doc 20 should record as prior art is A072753 itself" - picked up at L209-L210
   (doc 20 "Prior art" gains the statement), so not loose; listed for completeness.

## g. CONSTRUCTION ARGUMENTS

1. L22-L28. "For each prime `p | n`, position `i` is blocked iff `i = -a` or `i = -a - D (mod p)`; by
   CRT both `a` and `D` may be chosen to give any pair of residues, independently at every prime. So
   `h_2` is the free-residue two-class covering record ... The project's machine is the single
   instance `D = 2` ... one competitor in the maximum, not the maximum." Runs to completion (L28).
2. L139-L142. "`{5,7,11,17}` covers 15 columns and the initial segment `{5,7,11,13}` covers 10. The
   cause is doc 20's arc mechanism: `3 a_g = g -+ 1`, so twin gears share an arc and the initial
   segment must buy both members of every twin pair (`the_wall.md` 5d)." Stops at L142: "These are
   equalities of value, not of definition".
3. L142-L145. "fixing the gear set to `{5..p_K}` makes the fixed-separation free-phase adversary
   identical to the real machine over its period (every phase vector occurs once per period ...), so
   the two columns can only differ through the choice of primes."
4. L148-L150. "`D = 2` is one admissible even difference among those `h_2` maximises over" - hence
   `F(M) - 1 <= A072753(M)`.
5. L168-L174. Conjecture 6 implies the window statement by the chain of inequalities; "The converse
   fails: the project's statement constrains only one of the even differences `h_2` maximises over."
6. L102-L103. "Lemma 4 of doc 20 makes larger primes single-column types, granted as an unlimited
   wildcard".

---

# Document 3: docs/proof-search/agents-shared.md, lines 1-3056

The document is long, so it is reported in four stretches, each with its own a-g subsections:
stretch 1 = L1-L662, stretch 2 = L663-L1348, stretch 3 = L1349-L2211, stretch 4 = L2212-L3056.

Voices in the document: lane blocks (Mechanic, Lateral, Harvester, Constructor, Formalist, LP-duality
thread), "the manager", "the brief", "the owner" (L13, L71) and "the human" (L137, L2212-L2223,
L2471). Under d only items attributed to "owner" or "human" are listed; items attributed to "the
manager" or "the brief" are noted separately and not treated as the human's words.

# Document 3, stretch 1: lines 1-662

Contents: SUMMARY "Snapshot 2026-09-07 (Harvester cleanup, canonical words)" (L3-L105); Toolbelt
inventory (L107-L115); Established laws (L117-L133); "Round findings (rounds 1-24)" compaction note
(L135-L141); Mechanic round 25 (L143-L342); Lateral round 25 (L344-L452); Harvester round 25
(L454-L567); Constructor round 25 (L570-L661).

## a. OBJECTS

1. ENGINE (L14): "the primes up to q (retired: motor, bottom machine, lower machine)."
2. MANIFOLD (L15-L17): "the primes in (q, q#] as a machine on the raw line with its own laws; regions
   the smooth zone [1, Q] and the quiet zone (Q, Q^2] (retired: wheels, top machine, upper machine;
   the Lean namespace stays TopMachine)."
3. VALVES (L17-L19): "the engine acting inside the manifold's open set; each family (s, s') of smooth
   cofactors in the quiet zone is one valve; valve timing = the placement residue law (retired:
   clutch, interaction layer)."
4. EXHAUST (L19-L20): "every tier above the manifold (retired: third machine, tower)."
5. Engine terms (L20-L25): "combustion = a strike; byproducts = the engine's q-smooth compounds; fuel
   = a manifold prime P; air = a smooth cofactor s; charge = s x P, burning when a valve strikes the
   air; the pure charge = family (1, 1), the twin primes, never burns; back pressure = the manifold's
   strikes (the exhaust's non-echo strikes are a separate object, first at p_1^2); knocking = an
   unexplained symptom, the standing knock the gluability anomaly (2.4x at matched cells)."
6. Fixed older words (L25-L27): "window (y, y^2], section, stretch, record F(M), anchor 2, 3, 5,
   budget inequality (a target, never a law), the ladder, d_0, stack / tier / cut, home strike / echo,
   span."
7. Smooth zone and quiet zone (L52-L54): "smooth zone [1, Q] (open iff both members q-smooth) and
   quiet zone (Q, Q^2] (open iff q-smooth times at most one prime above Q)".
8. Family decomposition (s, s') (L54-L55): "with counts independent of q".
9. Stack (L60-L61): "tier k + 1 = the primes in (cut_{k-1}, cut_k]."
10. Interface objects (L71-L79): to be defined "on both coordinates"; "the 36 interaction facts are
    named in objects_ledger.md 'Interface objects'" (L34).
11. Toolbelt objects (L108-L114): umbrella membership/edges; state_walk "(per-slot gear states + kill
    attribution)"; mex_jump; chain_prediction "(stride growth from gap word, correct k-frame window
    {phi, phi+s})"; slip-chain -> Bezout alignment; chain-length census; fuel words.
12. Pseudo-twin (L122): "root kill beside a prime".
13. Square gate (L123): "q^2-2 primality".
14. The all-umbrella slot (L132-L133): "the all-umbrella slot recurs inside every window (Reduction
    A...)".
15. `A_kill(M->q')`, levels `N_k`, `k_max` (L159-L161, L181): chain/fuel arity of the kill words;
    used with counts "N_3 = 11 realised of 19, N_4 = 8 of 27, N_5 = 2 of 12, N_6 = 0 of 2".
16. The alternating chain (L174-L176): "the pure alternation (18,35,18,35) = (s, q'-s, s, q'-s) or
    its reverse, span 106 = 2q' exactly."
17. `Q_J` and the word-legal criterion `Q*_J` (L192-L201): "Q_J asks only that each middle gap clear
    a = 2u'; the merge law needs the J-1 interiors deleted by ONE phase of q', i.e. exactly
    a_kill.py's WORD LEGALITY (each middle gap in V mod q', and the induced letter word's prefix sums
    of range <= 1)"; legal kill letters `V = {0,18,35}` at 47->53 (L194).
18. `F_2(M)` (L231): two-gap record; deletion-ladder cap `F_2(47) <= F(53)` (L233).
19. Exact 4-tuple dictionary and transfer superset (L245-L271): "291,675 realised 4-tuples" at m37;
    "inflation 8.35x"; the m41 superset "the FIRST dictionary at a machine no scan reaches".
20. Wrap gap (L280-L284): "wrap gap = P - x_{N-1} = x_1 = d_0, THE FIRST GAP".
21. The involution `k -> -k` and depth-j window census `W_j(g)` (L346-L364); exceptional index `t_j =
    -j/2 (mod N)`.
22. The gear-p cell matrix (L384-L389): "The (p-2)x(p-2) integer CELL MATRIX therefore carries the
    whole frequency-1/p transform of the gap histogram"; "(p-2)(p-3)/2 FREE INTEGERS".
23. `H_5(1)`, `alpha_1`, `alpha_2` (L391-L403): the gear-5 transform and "the two bracket
    asymmetries".
24. Corridor-renewal ladder (L421-L422): "exact first-passage on the m-cycle".
25. Depth spiral (L429-L435): `W_1`, `W_2` arms.
26. Theorem 2G object (L481-L486) and the k-class Jacobsthal family `j_k` (L505-L511).
27. The scan-free dictionary (L574-L580): "by CRT a slot IS a phase vector, so the question is the
    feasibility of a set-cover CSP with one variable per gear - 'the prefix-sum points open, every
    interior point covered by some gear'."
28. The chain (R62/R63) and `A_4`, `A_m`, `A_relax(M)` (L586-L606): the CSP oracle "where round 24 had
    the dumped tuple set".
29. First-moment model increment (L614-L618).

## b. EXACT LAWS

1. L36-L37. "Theorem (E): a column above q is blocked under {5..q} iff under
   {5..floor(sqrt(6k+1))}." Status: stated as a theorem.
2. L37-L39. "From q = 1427 the longest blocked run of the prefix is the initial run (q/6 against a
   window q^2/6), so the window statement is exactly d_0 <= W; d_0 inside the window by 10-58x to
   level 33,317." Status: measured (range to level 33,317).
3. L39-L42. Ladder: "records exact to q = 59 (5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145,
   161), eleven budget rungs certified, 31 -> 37 in the kernel; the spectrum recursion reproduces
   F(37) = 88 and F(41) = 91 from m23's period alone, slack 14, 20, 16, 7, 38."
4. L42-L44. "A(K) = 2, 5, 7, 16, 22, 28 at K <= 6 by reasoning, exact to K = 12."
5. L47-L56. Manifold: "Domino machine (partner law, no hypothesis); no gap of 4; parity law F_top = 2m
   - (m mod 2) as an equality; loaded record rule proved both ways (0 mismatches on 6,659 gear sets)
   and in the kernel with coprimality alone; gap census law W22 in the kernel with gears positive and
   coprime only; cover polynomial (W86-W93...); next open pair = x + mex{(-x), (-x-2) mod g} (kernel
   for gears > 2m; exact iff F_top < q'); smooth zone ... and quiet zone ..., both in the kernel";
   "the record is a twin gap at scale: 924 after 187,907 for q = 5, 7, 11, 13 at Q = 10^5, family (1,
   1) = 27,411,455 for every q".
6. L60-L67. Exhaust: "Kernel: stride containment two tiers down; the cap (home strike or echo on (C,
   C^2], so open iff twin prime on every window); CutMono unconditional for prime q >= 5 (cut_{k+1} >
   4 cut_k). Measured (exhaust_1.md): self-similarity on 18,095,756 residues, 0 exceptions; 57,344
   window incidences all home or echo, exactly 2.000 home strikes per open pair; first non-redundant
   strike exactly p_1^2; exhaust share 0.0% on the window then 36.9, 62.8, 75.0, 82.0, 86.6% by
   decade; regime law F_range = max(F_smooth, F_quiet); its own record is ROOT (family (1, 1))."
7. L90-L94. Kernel: "310 declarations across seven files ..., zero sorries, no native_decide, standard
   axioms, build green at 2,248 jobs."
8. L117-L133. "Established laws (session-proven unless marked measured)": Horizon theorem "gears < y
   decide the open interior (y, y^2) exactly; top gear's unique acts are boundary only"; Layer law
   "one layer's novelty = {y^2} + {y*c : c prime in (y, y'^2/y)}"; Composite root law; Root ordering
   "shadow < q^2, square, then coprimes"; Necessity law "gear q needed iff it owns a pseudo-twin";
   Square gate "prime at 5,7,13,19,29,37,43,47"; "h(L) >= d proven for L = 1,2,3 at every y
   (k-frame); kappa(2) limit = 2 - (11/3)C = 0.5448"; "Deletion spacing (q+-1)/3; span law >=
   floor((k-1)/2)*q; chain condition verified (predictions 18/25/34 exact)"; "Measured at scale:
   in-window max stride ~ 0.47*log^3(member)/6 slots; stride/window collapses 2.1e-2 (y=101) ->
   6.0e-7 (y=100003, members to 1e10). 27.4M twins generated+verified"; "Every gear/composite: 2 teeth
   summing to modulus, shield centred in short umbrella, umbrellas 1/3+2/3, self-blocks own pair (u' =
   round(q/6))"; "Reduction A, kernel-checked equivalent to the conjecture"; `proofs/BlockedSlots.lean`
   "kernel-checked reduction (iff)" (L115).
9. L159-L172. "A_kill(47->53) = 5 EXACT". Status: gate `research/akill_verify_r25.py` "re-derives ALL
   FIVE PARTS from the definition in plain integer arithmetic".
10. L182-L186. "Q_6(47; 18) = 174 > 171 = F(47) + 53, with that witness MACHINE-VERIFIED".
11. L202-L204. "max_J Q*_J(31; legal for 37) = 88 = F(37) EXACTLY at J = 4 (193 s), and max_J Q*_J(29;
    legal for 31) = 58 = F(31) EXACTLY at J = 3". Status: scans; "CONJECTURE on 2 exact points: Q*_max
    IS the merge-law value F(M+q')" (L208-L209).
12. L215-L228. Word-legal certification table at 29->31, 31->37, 43->47, 47->53; "those two runs are
    seeded at budget-1 ... the certification is what is established, and ... a certification, never a
    failure, is conditional on the span cap 200".
13. L231-L235. "F_2(47) = 134 EXACT - a first computation"; witness `k = 97,575,004,641,096,768, gaps
    [54,80]`.
14. L245-L254. m37 exact dictionary: "openings 217,929,355,875 = prod(q-2) EXACTLY and max gap 88 =
    F(37). Induced levels 75 / 2,053 / 30,325."
15. L256-L260. "0 of 291,675 realised tuples missing, inflation 8.35x"; "Inflation ladder: 4.15x
    (23->29), 6.21x (29->31), 8.35x (31->37)."
16. L264-L268. m41 superset "IS EXACT AT DEPTH 1: its induced 1-tuple dictionary is exactly {1..91}
    minus {84,87,89}".
17. L280-L284. Wrap gap "= 3, 3, 5, 5, 5, 7, 7, 7, 10 at m11, 13, 17, 19, 23, 29, 31, 37, 41
    (asserted)."
18. L355-L374. "THE MIRROR PARITY LAWS (proved, elementary; script-verified exact, m11..m29)": WINDOW
    PARITY; WORD REVERSAL "the depth-j gap-word census is EXACTLY reverse-symmetric, with exactly one
    odd palindrome per depth"; the adjacent-gap corollary.
19. L384-L393. "THE GEAR-p CELL DECOMPOSITION (proved + exact)": "N_2 and N_3 are always EVEN; 2 (N_1
    - N_4) = N_2 - N_3 exactly".
20. L395-L400. "THE POLE PHASE 126 DEG IS UNATTAINABLE - A THEOREM": "D := (N_0+N_1)-(N_2+N_4) is ODD
    at every machine ... asserted at m11..m31".
21. L415-L417. Mean arm "exactly ((2-phi)n_side^2 - N)/(N-1) -> (2-phi)N/9 = 0.042440 N" ("verified
    here over ALL N-1 depths exactly and real at m11/m13").
22. L481-L486. "THEOREM 2G ... `j_2(p_n#) <= C p_n^8.04162 (8.04162 log p_n + 1)(log p_n)^2 + 1`, p_n
    >= 285, log10 C = 57.5."
23. L491-L496. "THE TWO ROUND-24 LEADS ARE ONE EQUATION - PROVED."
24. L505-L519. Rankin layering lower bound for `j_k`: "STATUS: ASYMPTOTIC BOOKKEEPING, NOT A
    WRITTEN-OUT PROOF".
25. L581-L584. Scan-free dictionary gates: "decision == R43's independent pruned-IE count on 2,013
    tuples at m11/13/17; nine published anchors; the corpus ladder recovered scan-free (F =
    7,11,18,25,34,43,58,88 and F_2 = 11,16,25,31,39,55,68 at m11..31 ...); and the scan-free D_4(23)
    is SET-EQUAL to Mechanic's full-period scan census, 15,696 tuples".
26. L587-L592. Chain rungs: 19->23 "bound 48 <= 48", 23->29 "63 <= 63", 29->31 "74 <= 74", 31->37 "95
    <= 95"; "37->41 NOT CERTIFIED".
27. L596-L598. "`research/chain_a4.py` closes R49's A_4 over the scan-free dictionary to return F(M+q')
    EXACTLY - 34, 43, 58 at 19->23, 23->29, 29->31".
28. L623-L627. Equal adjacent pairs counted by CRT at m11..29: "the odd-count value is unique and
    equals g = 3, 3, 5, 5, 5, 7 (counts 1, 13, 649, 10,965, 219,553, 1,739,485), always < F"; "(F,F)
    has count ZERO at all six machines".
29. L635-L637. "the scan-free level-2 dictionary is SET-EQUAL BOTH WAYS to the repaired lag-1 census -
    221 pairs at m19, 429 at m23".

## c. UNEXPLAINED REGULARITIES

1. L24-L25, L87-L88. "knocking = an unexplained symptom, the standing knock the gluability anomaly
   (2.4x at matched cells)"; "the real teeth are typical in every symmetry, spacing and squareness
   measure (C), with the gluability knock the one exception."
2. L37-L39. From q = 1427 the longest blocked run of the prefix is the initial run; "d_0 inside the
   window by 10-58x to level 33,317."
3. L42. Spectrum-recursion "slack 14, 20, 16, 7, 38."
4. L55-L56. "924 after 187,907 for q = 5, 7, 11, 13 at Q = 10^5, family (1, 1) = 27,411,455 for every
   q".
5. L63-L65. "self-similarity on 18,095,756 residues, 0 exceptions"; "exactly 2.000 home strikes per
   open pair".
6. L84. "real, locally-square and random vectors fail the island witness at the same rate, 0.9984 +-
   0.0033".
7. L86. Interaction order "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12", "grows like K - 3".
8. L123. Square gate: "q^2-2 primality (prime at 5,7,13,19,29,37,43,47)".
9. L126-L127. "fuel words rare (k=4 first at y=29, word (10,21,10)); measured: fuel abundance may
   explain gear-37 increment anomaly."
10. L128-L129. "in-window max stride ~ 0.47*log^3(member)/6 slots".
11. L131. "u'-column doubling = the twin sequence itself."
12. L174-L176. "Every realised 5-word is the pure alternation".
13. L207-L208. "the attaining depths reproduce C13's independently measured k_win (3 and 2...)".
14. L236-L237. "the maximiser contains NEITHER a maximal gap, so both neighbours of every maximal gap
    of m47 are <= 16."
15. L250-L251. "the 75 distinct gap values are exactly 88 minus C14's 13-value m37 hole list" (the
    hole list itself has no law given).
16. L260. Inflation ladder 4.15x, 6.21x, 8.35x.
17. L268-L270. "Emission profile by deleted interiors 7.6/26.0/34.1/22.9/8.8/0.6/0.01% shows the
    predicted geometric decay with depth."
18. L401-L403. "alpha_1/alpha_2 ... converges on the GOLDEN DIRECTION -1/phi (-0.864, -0.839, -0.731,
    -0.640, -0.645, -0.623, -0.594 at m11..31), crossing it between m29 and m31 exactly where arg
    B(5,1) crosses 0."
19. L411-L412. "gear 7's asymmetries are an order of magnitude larger and decay far more slowly".
20. L418-L424. "lam = 23.92 is the machine size at which DEPTH 1 BECOMES A TYPICAL ARM"; "the measured
    constancy is the cancellation of those two drifts as the machine's own corridor depth grows."
21. L431-L434. W_2 arm ladder "-9.20, +33.90, +66.47, +87.71, +113.15, +118.78 deg at m11..29 - STILL
    CLIMBING toward the pole phase but the increment collapsed from +25.4 to +5.6."
22. L604-L606. "A_relax is non-monotone"; query count "181, 90, 955, 3,399 - growing, bounded by
    nothing proven"; "a one-gap refutation grows ~x15 per gear".
23. L614-L616. "THE FIRST MOMENT gets the law RIGHT at every machine (model increment
    5,6,9,11,12,14,16,18,19 vs q' = 13..43)".
24. L626-L629. "the LARGEST equal adjacent pair is far under budget - 2g = 10, 14, 16, 16, 30, 40
    against budgets 20, 28, 37, 48, 63, 74, slack GROWING"; "F_2's maximisers are asymmetric ((20,35)
    at m29, (5,34) at m23, (2,88) at m37)."

## d. OWNER'S WORDS

1. L13-L27. "THE OBJECTS, ONE WORD EACH (owner, 2026-09-06; the line engine -> valves -> manifold ->
   exhaust)." Followed through in this document: the SUMMARY is rewritten in these words ("Harvester
   cleanup, canonical words", L5), with the retired words listed beside each; "the Lean namespace
   stays TopMachine" (L17). The rule at L96-L97: "One word per object (the canonical list above; older
   words only in sentences about the past, with a note)." Note: the round blocks below L143 still use
   the older vocabulary (they predate 2026-09-06).
2. L26. Inside the owner's word list: "budget inequality (a target, never a law)".
3. L71-L76. "First step when opened, the owner's hybrid: a scratch lane with clean context (the three
   definitions, the glossary, the proved laws; no interaction facts, no wall) defines interface
   objects on both coordinates; a review lane sorts the 36 refiled facts, the wall, theorem (E), the
   conjugacy and the family decomposition into interface objects, flagging every fact measured in the
   engine's coordinate; then reconcile (both = solid; scratch-only = new; review-only = suspect;
   disagreements = predictions on record)." Followed through: not in this document - "THE VALVES
   (closed until the ledger clears)" (L71), and the gate "no valve work while any part has an open
   structural item" (L102).
4. L137. "Compacted 2026-08-23 (rounds 1-19) and 2026-08-29 (rounds 20-24) by human directive."
   Followed: "Full verbatim round-by-round appends are preserved in `docs/proof-search/archive/`"
   (L137-L140).

Not attributed to the human (listed for traceability only): "THE RULES" (L96-L105) carry no
attribution; "THE ADJACENT-GAP COROLLARY - THE ITEM FOR THE MANAGER" (L368); "the brief's named
dependency" (L315); "The brief's descent chain" (L648).

## e. CLOSINGS

1. L71, L102-L104. Valves: "closed until the ledger clears"; "The gate: no valve work while any part
   has an open structural item; the conjecture in disguise (d_0 <= W, the pair statement, the
   quiet-zone record's upper bound) is never a gate item." The valve closing is a gate rule; the
   phrase "the conjecture in disguise" is class (iii).
2. L81-L83. Wall (A): "counting cannot reach the window (dimension-2 sieve limit 4.27 against s = 2;
   the distortion method collapses on an interval; the one-block form is trivial)". Class (iii)
   (outside name: sieve limit), combined with (iv).
3. L83-L85. Wall (D): "rare-among-all-phase-vectors does not transfer to real q (real, locally-square
   and random vectors fail the island witness at the same rate, 0.9984 +- 0.0033; 10^54 covers
   against a class density of 10^-30)". Class (i) (a measured rate in the repo's data) with a count
   comparison (iv).
4. L85-L87. Wall (O): "the interaction order needed to cut coverage below the window grows like K - 3
   (1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12), so no bounded-order law reaches all K." Class (i)
   (measured sequence K = 3..12; the "all K" is an extrapolation).
5. L87-L88. "Position facts never see length (B); the real teeth are typical in every symmetry,
   spacing and squareness measure (C)". No instance quoted in this document; fit note: summary line,
   nearest (v) as written here.
6. L132-L133. "The one open quantity (all equivalent forms): the all-umbrella slot recurs inside every
   window (Reduction A, kernel-checked equivalent to the conjecture)." Class (iii) ("equivalent to
   the conjecture").
7. L154-L159, L309-L313. Round-24 closing sentence "nothing seen contradicts k_max = 3" - "FALSE".
   Class (i): "A_kill(47->53) = 5 EXACT - THE FIRST 5-CHAIN ANYWHERE IN THE PROJECT."
8. L180-L190, L314-L316. "THE CRITERION REPAIR FAILS AT 47->53"; "The fuel-cap route to repairing the
   criterion at 47->53 is DEAD, not deferred." Class (i): "Q_6(47; 18) = 174 > 171 = F(47) + 53 ...
   m47 address 92,241,409,917,573,978, gaps [20,22,28,30,67,7]".
9. L395-L405. Round-21 pin `arg H_5(1) = 126 deg`: "THE SECOND INDEPENDENT KILL". Class (ii) (parity
   theorem); scope note "it kills the pin as an EXACT statement, not the empirical closeness."
10. L407-L412. "BACKLOG U3 ANSWERED". Later corrected at L1119-L1131 (stretch 2).
11. L414. "BACKLOG U2 CLOSED - THE 1.015 AMPLITUDE IS A CROSSING SCALE, NOT AN INVARIANT." Class (i)
    on the lane's own ladder (L421-L424), with "HONEST OPEN PART: the break DIRECTION is unsettled"
    (L425).
12. L437-L442. Three Lateral predictions refuted "by this lane's own scripts". Class (i).
13. L462-L470. "BLIGHT'S THESIS OBTAINED - CLOSED NEGATIVELY ... her kappa = 2 value is beta_2 <
    4.45, WORSE than the DHR 4.266450 we already cite ... it is not explicit." Fit note: closed on
    the content of an outside document read first-hand; nearest class (iii).
14. L521-L525. "The 'best model ~2.56 z (log z)^2' is DEMOTED from 'truth' to random-choice
    heuristic: it is the largest gap in a random set of density prod(1-k/p), while j_k is a MAXIMUM
    over choices." Class (ii) by the lane's own construction (whose status at L515 is "ASYMPTOTIC
    BOOKKEEPING, NOT A WRITTEN-OUT PROOF").
15. L539-L541. "'the 7.937 -> 4.266 gap is not reachable by more pre-sieving' is a RESULT for this
    sieve (the K -> 1 limit IS 7.93727) and a JUDGMENT, NOT RESULT for the problem".
16. L553-L556. "Chapter 11's lower-bound constant B is identically zero at kappa >= 1/2, so Chapter
    11 is NOT the route". Fit note: closed on an outside book's content; nearest (iii).
17. L589-L594. "37->41 NOT CERTIFIED - cancelled at bound 235 (budget 129) after 94 queries / 132 s";
    "a cost failure, not a soundness one". Fit note: stopped on cost (reopened and certified in round
    26, L1898).
18. L598-L599. "The per-rung scan vehicle (declared dead at ~170 h) is replaced." Stopped on cost.
19. L612-L616. Capacity instrument: "CAPACITY kills 5 of 15 over-budget pairs at m23 and 0 of
    3/78/231/1128/1176 at m19/29/31/37/41 ... not a supplier"; "the histogram (X35) and the corridor
    (X34) ... saturate at 2F". Class (i).
20. L626-L629. "the F_2 = 2F endpoint that both machine-free instruments point at is not attainable".
    Class (i): "(F,F) has count ZERO at all six machines".
21. L645-L647. "R59's 'every query has span <= F_2' was never measured and is WRONG: max query span
    90/105/127 against F_2 = 31/39/55." Class (i).
22. L648-L650. "The brief's descent chain (A_5(23) -> F_2(29) -> ...) is superseded by its own
    success ... The descent remains the right structure for a UNIFORM argument, not for a computed
    rung." Dropped with a stated reason.
23. L652-L656. Constructor predictions P2 "REFUTED (spans, both halves)", P7 "REFUTED (the m41 wall is
    the oracle, not the state space ...)". Class (i).
24. L529-L531. Harvester PR4 "CONFIRMED IN CONCLUSION BUT WRONG IN MECHANISM ... it does not EXIST
    below log z ~ 300". Class (ii).

## f. LOOSE ENDS

1. L44-L45. "Open structural items: L(M) bounded (O-M1); the chain statement at J = 3, 4 on the band
   [15, 36] (O-M2); a monotone functional of the merge closure (O-M3, one lane running)."
2. L56-L58. "Remaining, non-structural: the moment vanishing L73/L74 into the kernel; W-numbers for
   L67-L75; prior art for W86-W93."
3. L67-L69. "Remaining: prior art for X10, X13; the crossover height (O-X6, needs an upper bound on a
   prime gap, a known theorem); the range-form redundancy lemma into the kernel."
4. L71-L79. The valves' first step (the owner's hybrid) is described and not begun; "Already visible:
   family (1, 1) is untouched by the split; a valve law must say why it is never empty in (Q, Q^2]."
5. L93. "The engine's corpus is separate (no single total on record)."
6. L126-L127. "measured: fuel abundance may explain gear-37 increment anomaly." Nothing in L1-L3056
   picks this up under that name.
7. L304-L306. "Price the paired-Holt recursion first - it gives n_g(37) from machine 31's word-level
   census with no m37 scan at all." The m37 histogram itself is delivered in round 26 (L2137) by a
   different tool; the paired-Holt pricing is not picked up in L1-L3056.
8. L371-L374. Parity lever: "a counting/covering argument that caps such configurations at ONE thereby
   proves there are NONE ... Reported, not developed (mandate)." Later mentions: "Lateral's lever ...
   is live" (L629-L631); "a first-moment argument on the family only has to reach FEWER THAN TWO ...
   Reported for the route, not developed" (L1068-L1070); kernel half `self_mirror_unique` (L1445-
   L1446) with the counting half "NOT DONE" (L1447-L1449).
9. L451-L452. "New novel-register docs ... (both 'not yet checked' - prior-art terms listed)."
10. L551-L556. "THE UPPER LADDER'S NAMED OPENING CHANGES: ... 'close 7.937 (explicit) to 4.266 (DHR,
    not explicit)'"; "an explicit form of the DHR differential-delay system is [the route]". Not taken
    up in L1-L3056 (round 27 adds a floor 7.22859, L2447-L2451).
11. L549-L551. "7c#4 (h_2 at p_n = 151..251) RISES". Still listed as "the lane's top RESEARCH item by
    default" at L2566-L2568; not computed in L1-L3056.
12. L618-L620. "the missing step is not a sharper inequality but an unconditional TRANSFER of a first
    moment that already has a polylog-versus-linear margin."
13. L658-L660. "NEEDS: (a) a y-uniform bound on the refinement order - equivalently, prove A_relax(M)
    <= 4 or find where A_4 first fails; (b) a bound on the query count; (c) THE FIRST-MOMENT TRANSFER
    - derivation-grade, escalation valve applies, NOT attempted in lane." (b) is taken up at
    L1911-L1919; (a) "is untouched" at L2032-L2033; (c) "stays with the manager" at L2033-L2036.
14. L208-L210. "CONJECTURE on 2 exact points: Q*_max IS the merge-law value F(M+q')" - picked up
    (Constructor round 26, L1844); listed for completeness, not loose.

## g. CONSTRUCTION ARGUMENTS

1. L36-L39. Theorem (E), then: "From q = 1427 the longest blocked run of the prefix is the initial run
   (q/6 against a window q^2/6), so the window statement is exactly d_0 <= W". Stops at L102-L104:
   `d_0 <= W` is named "the conjecture in disguise" and "is never a gate item".
2. L62. "the cap (home strike or echo on (C, C^2], so open iff twin prime on every window)".
3. L118-L119. "Horizon theorem: gears < y decide the open interior (y, y^2) exactly; top gear's unique
   acts are boundary only."
4. L120-L122. "Composite root law: every squarefree product of set gears acts unshadowed exactly once
   per window (its own value), if it fits." "Necessity law: gear q needed iff it owns a pseudo-twin
   (root kill beside a prime) in window."
5. L130-L133. "Every gear/composite: 2 teeth summing to modulus, shield centred in short umbrella,
   umbrellas 1/3+2/3, self-blocks own pair (u' = round(q/6)); u'-column doubling = the twin sequence
   itself." Stops at L132-L133: "The one open quantity (all equivalent forms): the all-umbrella slot
   recurs inside every window".
6. L85-L87. "the interaction order needed to cut coverage below the window grows like K - 3 ..., so
   no bounded-order law reaches all K."
7. L170-L172. "with exposed set {0,18,53,71,106,124} every residue mod 5 is forbidden for gear 5, so
   gear 5 must block an exposed slot" - a k=6 word is zero with "NO SAT CALL".
8. L176-L178. "That is why 43->47 has k_max = 3 and 47->53 has 5: at q'=47 the alternating pair
   (16,31) is not realised, at q'=53 the pair (18,35) is." (The inference "pair realised => chain
   extends" is refuted at L2091-L2093.)
9. L193-L199. "the merge law needs the J-1 interiors deleted by ONE phase of q', i.e. exactly ... WORD
   LEGALITY ... '>= a' is its shadow - the smallest positive legal value IS a." Stops at L208-L210:
   "the only relaxation left is that Q* does not require the phase to also spare the two endpoints."
10. L205-L206. "Each value MUST be >= the F it hits (the true maximal gap is such a window)".
11. L237-L239. "134 < 141 zeroes BY THEOREM every 47->53 kill word with a 2-block of span 141".
12. L280-L284. "slot 0 is an opening at every machine (gear q blocks +-6^{-1} mod q, never 0) and the
    opening set is mirror-symmetric (C18), so the largest opening is P - x_1 and wrap gap = P -
    x_{N-1} = x_1 = d_0, THE FIRST GAP".
13. L356-L364. "Slot k is blocked iff a gear divides 6k-+1 - invariant under k -> -k - so the opening
    set is exactly closed under negation, 0 is its ONLY fixed slot (P odd)"; "N = prod(q-2) is ODD,
    so 2t = -j (mod N) has exactly one solution. Hence for EVERY depth j, W_j(g) is EVEN for every g
    except the single length of the window at t_j".
14. L368-L374. "Since k_1 < F, the unique self-mirror adjacent pair is never (F,F), so ANY ADJACENT
    CONFIGURATION WITH g_1 = g_2 ... OCCURS AN EVEN NUMBER OF TIMES ... a counting/covering argument
    that caps such configurations at ONE thereby proves there are NONE". Stops at L373-L374:
    "Reported, not developed (mandate)."
15. L384-L389. "Openings live on the exposed set A_p (|A_p| = p-2), and p-2 consecutive exposed phases
    span exactly p slots, so zeta_p^{gap} depends ONLY on (start phase, exposed-step count mod p-2)
    ... CRT fixes its row sums and mirror pairs its cells, leaving (p-2)(p-3)/2 FREE INTEGERS - THREE
    at p = 5, for every machine, for ever."
16. L396-L398. "arg H_5(1) = 126 requires N_0+N_1 = N_2+N_4, which in cell variables is 2(b+c-e) =
    N/3 with N/3 ODD. Therefore D := (N_0+N_1)-(N_2+N_4) is ODD at every machine". Stops at
    L403-L405.
17. L512-L514. "class 0 on a SPLIT range buys a full log where its Mertens entitlement is O(1), and
    the paired problem's second class buys it AGAIN on n+2, so the joint survivor set is the TWIN
    primes; only an UPPER bound on twins is needed, so the construction is parity-free."
18. L574-L580. "by CRT a slot IS a phase vector, so the question is the feasibility of a set-cover CSP
    with one variable per gear ... THE PERIOD NEVER APPEARS - only the list of primes up to y." Stops
    at L601-L608: "What it cannot generate are the three quantities that decide whether the finite
    computation SUCCEEDS ... Every INSTANCE of the two-gap statement is a covering refutation the
    chain generates itself; the STATEMENT - one bound at every y - is not."
19. L610-L620. "In covering form the two-gap law is: every pair with g1+g2 > F+q' has an infeasible
    cover CSP"; "INDEPENDENCE DOES NOT SATURATE"; "the model increment is O(log^3 y) against a budget
    q' ~ y". Stops at L618-L620 (the unconditional transfer of the first moment is missing).

# Document 3, stretch 2: lines 663-1348

Contents: Formalist round 25 (L663-L829); LP-duality thread round 25 (L831-L1035); Lateral round 26
(L1037-L1164); Harvester round 26 (L1166-L1347).

## a. OBJECTS

1. `Census29` (L708-L711): "says those six lists CONTAIN every realised qualifying window of machine
   29 and that no six consecutive gaps reach 10. It is a full-period claim; no kernel has seen machine
   29's period and none is asked to".
2. The stratified qualifying dictionary `D_j` (L684-L689): "`D_j` = the realised j-windows with
   qualifying interiors, one list per depth - and the family TERMINATES at `j = K + 2` where `K` is
   the longest qualifying run".
3. Qualifying-tail potential on the `A_4` state graph (L677-L682).
4. The generator `gen` (L736-L746): "Machine 11's cyclic gap word is 135 letters over 385 slots and
   gear 13 kills slot residues 2 and 11, so Constructor's generator is a bounded walk over 135 bases x
   13 free phases"; `gw11`.
5. The row margin (L843-L851): "E_u[f] = (6W/5)(7/10 - s1) + N_+ ... = W * Pi(y) - Delta(y, W), Pi(y)
   = prod_{5<=q<=y}(1 - 2/q)", with "s1 = sum_{5<=q<=y} 1/q and pi_i = prod_{k<i}(1 - 2/q_k)".
6. `A(y)` (L857-L858): "the second-order lowest-blocker coefficient A(y) = 1 - 2 s1 + 4 sum_{i<j}
   pi_i/(q_i q_j)".
7. `Delta` (L867-L868): "a pure extreme-value quantity (the summed excess of the phase MAXIMUM over
   the phase MEAN inside n_ij)"; `W_u(y)` the row's threshold width (L870-L875).
8. STAR-k (L901-L902): "Holding the k smallest gears' phases explicit".
9. Block-independent and consistent degree-2 relaxations (L924-L929): `W*_indep(19) = 36`,
   `W*_cons(19) <= 33`.
10. GLOBAL POINT, DOUBLE-CENTRED POINT, MARGIN-REPAIR POINT (L981-L1000): three constructions of exact
    feasible witnesses.
11. `g_j*` (L1049-L1055): the self-mirror depth-j window in slot space, "j even: g_j* = 2 o_{j/2}; j
    odd: g_j* = 2 b_{(j+1)/2} - P from the openings just above 0 and just above (P-1)/2".
12. The antipodal slot `(P+1)/2` (L1059-L1061).
13. Fixed-point criterion (L1079-L1081): "For a PALINDROMIC tuple of span s the occurrence set is
    mirror-invariant with exactly one candidate fixed address k_w = -s/2 (mod P), so #occ(w) is ODD
    iff w occurs there".
14. `Sigma(b) = #{gaps = -1 mod b}` (L1100); the loss rule `loss = sum phi(hole+1)` (L1109).
15. THEOREM (P2') objects (L1180-L1190): `j_2(P(x))`, the k-class Jacobsthal function `j_k`, `A = log
    x, B = log A, C = log B`.
16. Unit 1 submission candidate (L1256-L1267); the citation-numbering gate `j2_citesweep.py`
    (L1280-L1292); "(P6) the k-family j_k as a published object" (L1333).

## b. EXACT LAWS

1. L669-L670. `theorem D_29_31 (h : Machine29.Census29) (n : N) : Machine31.g31 n <= 43 + 31`;
   `g31_le_of_census (h : Census29) (n : N) : Machine31.g31 n <= 71`. Status: kernel, "exactly ONE
   named hypothesis" (L666); "BUILD GREEN AT 1410 JOBS ..., zero sorries, zero `axiom` declarations,
   no native_decide" (L673-L674).
2. L677-L682. "the qualifying sub-digraph of the A_4 state graph has CYCLES at m23, m29 AND m31".
   Status: "New verdict 19, measured (`research/a4_potential.py`), exact".
3. L688-L698. `K` = 3, 4, 5 at m19, m23, m29; at m29 `|D_j|` = 730, 3,692, 6,688, 3,915, 789, 46, 0
   and `Q_j` = 55, 65, 68, 71, 71, 71, "max 71 <= 74, margin 3"; "The six `decide +kernel` dictionary
   checks depend on NO AXIOMS AT ALL."
4. L700-L706. Criterion `max(F2, max_j Q_j)` against budget `F+q'`: 20/20 (11->13, "0 TIGHT"), 26/28,
   35/37, 47/48, 60/63, 71/74.
5. L725-L731. "F_2(29) = 55 EXACTLY ... Three independent routes, one integer"; "Q_J(29; 10) = 55,
   65, 68, 71, 71, 71 for J = 2..7".
6. L741-L746. `gen_zero : gen 0 = 11` (= F(13)), `gen_one : gen 1 = 16` (= F_2(13)), `no_truncation`.
   Status: kernel, "`[propext]` ALONE"; scope L747-L750: "the generator COMPUTES these integers, not
   that it MUST".
7. L772-L788. `theorem D_31_37 (h : Machine31.Census31) (n : N) : Machine37.g37 n <= 58 + 37`; m31
   `|D_j|` = 1,253, 8,155, 18,566, 13,049, 2,120, 42, 0; `Q_j` = 68, 85, 90, 91, 90, 88; "gap count =
   prod(q-2) = 6,226,553,025".
8. L800-L808. Dictionary sizes 990 / 2,911 / 15,860 / 43,185; `K` = 3, 4, 5, 5.
9. L846-L855. Decay law: "LAW == DIRECT as exact rationals at all ten machines m11..m43"; "s1(23) =
   0.665623 < 0.7 < 0.700105 = s1(29)".
10. L857-L860. "THE IDENTITY, PROVED: ... A(y) ... equals Pi(y) EXACTLY ... Asserted as exact
    rationals at all 60 machines up to 300."
11. L870-L875. `W_u(y)` = 10, 48, 83, 135, 211, 362, 558 at y = 29..53 against budgets 63, 74, 95,
    129, 134, 150, 156 ("exact").
12. L889-L897. Per-rung verdicts of the level-2 vehicle; "37->41 IS AN EXACT REFUTATION" (of that
    vehicle).
13. L904-L909. STAR-k table ("Exact, at the ladder's own budget widths").
14. L923-L929. "exact certificate at width 33 with NO recursive row, 57481/2048 < 114989/4096, 20,919
    ops, 573 rows".
15. L947-L958. Exact rational feasible points at 19->23 (W=48, slack +0.5309) and 23->29 (W=63, slack
    +0.8384); "saved and re-verified from disk".
16. L1055-L1058. "g_j* = j (mod 2): W_j(g) is EVEN for every g of the wrong parity with NO
    computation. Verified against the exact full-period W_j census at m11..m29 for every j <= 12 - the
    odd column is exactly {g_j*}, no exceptions."
17. L1059-L1063. "g_1* = 1 ALWAYS"; "THE ANTIPODAL SLOTS ARE OPEN AT EVERY MACHINE, so W_1(g) IS EVEN
    FOR EVERY g >= 2, UNCONDITIONALLY ... the maximal gap never occurs once." Status: proved by
    residue argument.
18. L1066-L1067. Exceptional window never qualifying: "checked at all 11 rungs x 6 depths, 66/66
    negative."
19. L1071-L1077. "THE FULL SYMMETRY GROUP IS Z/2, EXACTLY (brute-forced over all 92,400 affine maps at
    m11 and all 2P rotations+reflections at m11/m13)."
20. L1085-L1091. "#occ(w) = #occ(reverse w) EXACTLY"; "the realised 4-tuple dictionaries at
    m23/29/31/37 are exactly reverse-closed (15,696 / 45,854 / 115,193 / 291,675 tuples ...)".
21. L1100-L1104. "THEOREM mult(2 cos(pi a/b)) = Sigma(b) = #{gaps = -1 mod b}, independent of a";
    "W_1(b-1) = sum_t mu(t) Sigma(tb), with F+1 = max{b : Sigma(b) > 0}"; "EVERY multiplicity is EVEN
    except the eigenvalue 0's."
22. L1107-L1110. True distinct-level counts 21 / 41 / 113 / 183 / 363 / 549 / 981 / 1,813 / 2,467;
    "LOSS RULE, exact at all nine: loss = sum phi(hole+1) - e.g. phi(85)+phi(88)+phi(90) = 128 at m41,
    PRE-REGISTERED AND MATCHED."
23. L1115-L1116. "P(s < 0.1 mean) = 0 exactly - now PROVED, since deleting levels only lengthens
    spacings".
24. L1120-L1124. "N_1^(p) = #{gaps = 1 mod p} is ODD and every other N_r^(p) is EVEN, at every machine
    and every modulus"; "THE POLE PHASE IS UNATTAINABLE AT EVERY GEAR, not only at gear 5."
25. L1177-L1190. "THE VERDICT IS PROOF": "THEOREM (P2') ... j_2(P(x)) >= ( 1/(18 c_1) + o(1) ) x A^3
    C^2 / B^4"; general k form; "Headline constant 0.0127524 ...; 0.0052597 with Selberg's
    fully-explicit 8 x 2C_2."
26. L1195-L1197. "THE GREEDY LEMMA IS EXACT. Two distinct classes mod p always capture >= 2N/p of any
    finite set ... (one-line proof; asserted at every prime <= 200 and over 40,000 random
    distributions)."
27. L1244. "a >= 3 is now FORCED (a >= 2k-1 in general)".
28. L1257-L1261. Upper ladder: "3E quasi-polynomial with exact asymptotic constant 2 lambda_* =
    7.182242; 2E exponent 19; 2E' 17; 2E'' 15; 2G 8.04162; 2G-inf floor 7.93727; 2 at 4.266 by
    citation".

## c. UNEXPLAINED REGULARITIES

1. L688-L689, L806-L809. `K` (longest qualifying run) = 3, 4, 5, 5 at m19, m23, m29, m31: "it does NOT
   grow like the period"; "did NOT grow from 29 to 31"; "THE DICTIONARY GROWS ~3-5x PER GEAR WHILE THE
   PERIOD GROWS ~30x". No mechanism given.
2. L700-L706, L800-L804. Criterion margins 0, 2, 2, 1, 3, 3, 4 against the budget at seven steps
   (always inside, by small amounts).
3. L790-L792. "THE QUALIFYING SPECTRUM TURNS OVER AT MACHINE 31 ... Q_j(31; 12) rises 68, 85, 90, 91
   and then FALLS to 90, 88, where at m19/m23/m29 it was non-decreasing and then saturated." No
   mechanism given.
4. L868-L869. Delta's "measured doubling factor in [1.455, 1.682] over ten doublings against a gain
   that doubles exactly."
5. L875. Ratio `W_u`/budget "falls monotonically through 1 between m37 and m41".
6. L912-L913. Holding gear 5 "eats 42% of Delta at m41 and 71% for two gears."
7. L1108-L1112. "Only m11 (the one holeless machine) was right"; "THE HOLE LIST IS A SPECTRAL
   OBSERVABLE: the arithmetic-selection object nobody can predict is exactly the defect between the
   true level count and the Farey count."
8. L1114-L1116. `s_min/s_mean` "not monotone and dips to 0.2422 at m37"; "<r~> stays above GUE
   (0.63-0.72 at m11..m41)".
9. L1130-L1131. Gear-7 asymmetries "an order of magnitude larger and slower to decay" (the "MEASURED
   half").

## d. OWNER'S WORDS

none attributed to the owner or the human in L663-L1348. (Attributed to the manager or the brief:
"FOR THE MANAGER/CONSTRUCTOR" L1068; "MANAGER: Unit 1 is handable as a submission candidate" L1345;
"the brief's item (1)" etc.)

## e. CLOSINGS

1. L677-L682. The `A_4` qualifying-tail potential ("THE VEHICLE IS NOT THE ONE THE BRIEF POINTED AT"):
   "the qualifying-tail potential is INFINITE ... CYCLES at m23, m29 AND m31 ... A_5 would not fix m29
   either." Class (i) (measured, exact).
2. L793-L798. "Any argument that treats the two-gap statement as the whole obligation, or assumes the
   binding depth is the last one, is FALSE from machine 31 on." Class (i): `Q_j(31; 12)` = 68, 85, 90,
   91, 90, 88.
3. L843-L846, L877-L878, L922. Round 24's "the row's own vacuity frontier is machine 41" - "THE
   NUMBERS ARE RIGHT AND THE READING IS WRONG"; "budget(41) = 129 < 135 = W_u(41), MISSING BY SIX".
   Class (ii) (closed form).
4. L895-L897. "37->41 IS AN EXACT REFUTATION ... no certificate of this vehicle exists there however
   many cuts are generated." Class (i) (exhibited exact feasible point). Reopened at L1571-L1576
   (stretch 3): the witness "is not a witness for the stronger species".
5. L916-L918. "(JUDGMENT, NOT RESULT: I expect it does not ...)" about STAR-3 becoming a certificate.
   A judgment, overturned at L1490-L1498.
6. L923-L929. C2 - "REFUTED. That conflated two relaxations." Class (i).
7. L930-L937. C3 "Certificates 2-3x smaller - TRUE AT BUDGET WIDTHS ONLY". Class (i).
8. L939-L961. "23->29 IS DECIDED - REFUTED. AND SO IS 19->23 ... the composition's rung ladder is
   CLOSED at exactly the four rungs it already had". Class (i) for the level-2 composed vehicle.
   Reopened at L1496-L1511: "Round 25's refutations are correct as written - they refute the LEVEL-2
   MEMBER - but they do not bound the family".
9. L1023-L1027. Global-point refutation "found NOTHING. A pool-limited failure proves nothing, and is
   recorded as such".
10. L1071-L1078. The lever's ceiling: "there is no mod-4 version to hope for from any symmetry of the
    machine." Class (ii) ("THE CEILING, PROVED"; the brute force quoted is at m11 and m13).
11. L1105-L1110. Round 22's "#distinct = |Farey(F+1)| - 2". Class (i): "HOLES break it".
12. L1113-L1117. Round 22's "s_min/s_mean descends to Hall's 3/pi^2". Class (i): "dips to 0.2422 at
    m37".
13. L1125-L1131. Round 25's P3 "gear 5 is the ONLY parity-obstructed gear" - "IT IS WRONG AS WORDED".
    Class (ii).
14. L1212-L1216. "its k = 2 analogue needs many TWINS in one residue class - a LOWER bound for twins,
    i.e. the parity barrier. THE CONSTRUCTION IS PARITY-FREE EXACTLY BECAUSE IT STOPS AT RANKIN LEVEL.
    That is structural, not a gap someone will close." Class (iii) (label: parity barrier).
15. L1226-L1227. Round 25's "nobody appears to have asked what happens with two classes per prime" -
    "WITHDRAWN" on FKMPT Remark 7. Closed on an outside source; nearest (iii).
16. L1237-L1241. "NO TWIN-PRIME-GAP COROLLARY MAY BE CLAIMED - their pigeonhole bound (log X)^2 = x^2
    beats anything (P2') implies about actual twin primes." Closed on an outside result; nearest
    (iii).
17. L1243-L1254, L1331-L1332. "(P3), THE PAIRED-IWANIEC PROBLEM: PRICED, NOT REACHABLE ... (i) the k
    = 1 case is a known open Erdos problem ... (iii) our own upper ladder sits AT a sifting limit ...
    THE JUDGMENT PART, LABELLED: that no other route exists - JUDGMENT, NOT RESULT"; "(P3) PRICED AND
    CLOSED as unreachable - it should appear in future briefs as the frontier, not as a target."
    Class (iii).
18. L1269-L1278. Round 25's "discrepancy in the book" - "WITHDRAWN" (the printed value is "ONE
    first-order Taylor/Newton step"). Class (ii) (derivation shown).
19. L1301-L1305. Round 25's novelty sentence withdrawn; "ROUND 25's GENERAL-k CLOSED FORM IS WRONG FOR
    k >= 4". Class (ii).
20. L1306-L1309. "(P2') has NO finite-z content and NO kernel check: the construction does not exist
    below log z ~ 300".

## f. LOOSE ENDS

1. L754-L760. "brief item (4), the m13 covering dual, was NOT ATTEMPTED because THE DUAL VECTOR IS NOT
   ON DISK ... save (z, D, the row generator) and the Lean side is an afternoon." Not picked up in
   L1-L3056 under this name.
2. L760-L764. "The transfer remains the right way to DISCHARGE Census29 from Census23, which is my top
   round-26 target." Round 26 instead reduces the census to one period (L1419-L1434); "VERDICT 21
   STANDS: the census is still not kernel-checked" (L1431-L1432).
3. L806-L809. Whether `K` grows: "the first evidence on the question this vehicle's lifetime depends
   on."
4. L897-L899. "41->43 and 43->53 were left unrun deliberately ... scoped out, not stuck."
5. L1028-L1030. "W*_comp(23) is therefore NOT bounded above; deliberately scoped out."
6. L1032-L1033. "W*_cons(19) is bounded (<= 33) but NOT pinned".
7. L1035. "The prior-art check for the closed form and the identity is NOT RUN (no web access)."
8. L1068-L1070. "a first-moment argument on the family only has to reach FEWER THAN TWO, not fewer
   than one. (Reported for the route, not developed - mandate.)"
9. L1145-L1147. "U7 (gear-7 cells) - RE-POSED rather than run ... the live question is now which cell
   orbit carries the measured drift". Still "NOT WORKED, unclaimed: U7, U10, U11" at L2597.
10. L1155-L1159. Kernel targets offered to Formalist: `g_1* = 1` (done, L1441); "the fixed-point
    criterion (a decidable membership test at ONE address); and round 25's parity theorem" - not
    reported done in L1-L3056 as read so far (see stretch 4 for round 27).
11. L1160-L1163. "LP THREAD (UNTESTED, offered not claimed): the covering CSP is invariant under
    negating every gear offset together with reflecting the window ... Not built or measured here."
12. L1253-L1254. "What IS reachable is a referee tool: any claimed j_k << x A^f(k) with f(k) < 2k-1 is
    contradicted outright."
13. L1337-L1338. "7c#4 (h_2 at p_n = 151..251) RISES AGAIN: it now separates z(log z)^2 from z(log
    z)^3." Not computed in L1-L3056.
14. L1345-L1347. "What remains is LaTeX, one library visit for the ODC pages, and a scope decision on
    whether the per-difference family F_d travels with Unit 1 or splits off." (The ODC pages are
    closed at L2428; the scope decision is left to the human at L2578-L2582.)

## g. CONSTRUCTION ARGUMENTS

1. L678-L681. "the qualifying sub-digraph of the A_4 state graph has CYCLES ..., because a 4-tuple
   cannot express 'no six consecutive gaps reach the floor' (that is a 7-tuple fact)."
2. L684-L689. "`MergeLaw.newgap_le_step` consumes only `F_2(M)` and `Q_j(M; a)`, and `Q_j` quantifies
   ONLY over windows whose interiors reach the next gear's tooth floor `a`. So the whole input is
   `D_j` ... and the family TERMINATES at `j = K + 2`". Stops at L708-L711 (the `Census29` hypothesis)
   and L806-L809 (whether `K` grows).
3. L737-L739. "gear 13 kills slot residues 2 and 11, so Constructor's generator is a bounded walk
   over 135 bases x 13 free phases". Stops at L747-L750: "what is kernel-checked is that the generator
   COMPUTES these integers, not that it MUST".
4. L857-L864. "every blocker but the lowest is a blocker above the lowest, so E[#blockers] = P(>=1
   blocker) + E[#above the lowest]"; "f <= open pointwise and E_u[open] = W*Pi(y) exactly - the row's
   margin can never exceed the expected open count." Then L866-L867: "Pi(y) > 0 at every finite
   machine, so THE ROW IS NEVER UNIFORMLY VACUOUS - only ever TOO NARROW." Stops at L877-L878:
   "budget(41) = 129 < 135 = W_u(41), MISSING BY SIX."
5. L885-L887. "Under uniform phases every position carries the SAME degree-<=2 moment vector ..., so
   ONE exact rational completion decides the whole degree-2 side of a rung."
6. L895-L897. "the uniform product measure is an exhibited exact feasible point of the FULL
   composition at width 129, so no certificate of this vehicle exists there".
7. L901-L902, L913-L914. "Holding the k smallest gears' phases explicit gives n^K >= n pointwise, so
   E_u[f] can only rise." Stops at: "It does NOT change the slope (still bounded by W*Pi(y)); it buys
   frontier."
8. L981-L983. Global point: "its degree-2 marginals come from one distribution, so every consistency
   link holds at EVERY level, which refutes the whole Sherali-Adams/Lasserre hierarchy at once".
9. L1051-L1055. "In slot space a depth-j window is self-mirror iff its endpoints sum to 0 (mod P),
   i.e. iff it is CENTRED ON SLOT 0 (g even) or ON THE ANTIPODE (g odd) ... SO g_j* IS SCAN-FREE AT
   EVERY MACHINE".
10. L1059-L1063. "P = 0 (mod q), so the antipodal slot (P+1)/2 is inverse(2) = (q+1)/2 mod every
    gear; multiply by 6 and it is 3, while 6(+-u) = +-1. So it is a tooth only if 3 = +-1 (mod q) -
    impossible for q >= 5. THE ANTIPODAL SLOTS ARE OPEN AT EVERY MACHINE, so W_1(g) IS EVEN FOR EVERY g
    >= 2, UNCONDITIONALLY."
11. L1064-L1070. "The merge law quantifies only over QUALIFYING windows ..., and the exceptional
    window sits where the machine's gaps are SHORTEST, so it is never qualifying ... SO: an exact
    bound 'at most ONE qualifying depth-j window exceeds the budget' proves there are NONE." Stops at
    L1070 ("Reported for the route, not developed - mandate") and at the ceiling L1077-L1078: "the
    lever is worth EXACTLY ONE UNIT - a factor of two".
12. L1071-L1076. "The affine maps preserving the opening set are exactly the 2^m multiplications by c
    = +-1 mod every gear (b = 0 forced), of which only c = +-1 mod P preserves adjacency; ... the only
    rotations/reflections of the circle Z_P preserving the openings are the identity and the mirror."
13. L1085-L1088. "The mirror sends an occurrence of a word w at k to one of reverse(w) at -(k + span
    w), bijectively, so #occ(w) = #occ(reverse w) EXACTLY and realisability is reverse-invariant -
    kill words included, since both the old machine's openings and the new gear's teeth are
    negation-symmetric."
14. L1098-L1104. "b | g+1 and for FIXED b every a coprime to b comes from exactly the gaps g = -1
    (mod b)" - so "the eigenvalue multiplicities of A ARE the gap histogram's residue-class counts".
15. L1119-L1124. "Because W_1(1) is the only odd histogram entry and 1 = 1 (mod p) for every p, N_1^(p)
    ... is ODD and every other N_r^(p) is EVEN ... Hence alpha_1(p) ... is ODD, so the gear-p bracket
    is never exactly real".
16. L1212-L1216. "the FGKT/Maynard upgrade of the ordinary construction needs MANY PRIMES in one
    residue class; its k = 2 analogue needs many TWINS in one residue class ... THE CONSTRUCTION IS
    PARITY-FREE EXACTLY BECAUSE IT STOPS AT RANKIN LEVEL." Stops there ("not a gap someone will
    close").

# Document 3, stretch 3: lines 1349-2211

Contents: Formalist round 26 (L1349-L1480); LP-duality thread round 26 (L1482-L1774); Formalist round
26 addendum (L1776-L1831); Constructor round 26 (L1833-L2036); Mechanic round 26 (L2038-L2209).

## a. OBJECTS

1. The periodic-enumeration lemma (L1361-L1370): "`next_shift : E periodic mod P -> next (k + P) =
   next k + P`; `op_shift : op N = op 0 + P -> op (n + N) = op n + P for every n`".
2. `generator_sound` and `SpectrumBound g13 j v` (L1385-L1394); `walk_sound` "(the walk SIMULATES the
   machine ...)".
3. `DepAudit.lean` (L1396-L1399): "walks the transitive CONSTANT CLOSURE of the proof term".
4. `Census29P` / `Census31P` and `Periodic.index_reduce` (L1419-L1434): "every index's forward gap
   word is the forward gap word of an index whose opening lies in [1, P]".
5. `mirror_gear`, `antipode_open`, `self_mirror_unique` (L1436-L1446).
6. The case split (L1492-L1494): "CASE w IS THE COMPOSED VEHICLE ITSELF on the position set [0,W)
   minus what gear 5 blocks, over the gears above 5 - and a certificate in EVERY case is a certificate
   of the rung"; "a ladder parameter (the number of held gears)" (L1510-L1511).
7. `RelaxStar(gears, W, held, ws, openpts)` (L1526-L1531) with instances "(A) CASE SPLIT", "(B)
   WINDOWED (held = (), openpts = {0, a, W} in ambient W+1). A certificate says MACHINE M HAS NO
   ADJACENT GAP PAIR (a, W-a)", "(C) THEY COMPOSE" (L1540-L1548).
8. Spectrum hole certificate (L1637-L1638): "With openpts = {0,W} a certificate says 'no gap of size
   exactly W'."
9. Integrality-gap cells (L1622-L1626): unrealised cells carrying "EXACT in-polytope witnesses".
10. `NODUAL` (L1706): "a failure to produce a certificate is an undecided cell, never a certificate."
11. `Q*_J` as "LAYER J-2 OF THE KLEENE STAR" and `F(M+q') = L (x) K* (x) R` (L1845-L1851); the
    ATTAINMENT THEOREM (L1853-L1860).
12. `J*` (attaining depth) and `k_win` (L1876).
13. The proved query cap `T_4(F,q') + T_2(F,q')` (L1913-L1916) and the IRREDUNDANT certificate
    (L1927-L1939).
14. The size-floor qualifying spectrum `Q_j(37; 14)` (L1969-L1982).
15. The increment-law candidate (L1984): "F(M+q') - F_2(M) <= min(2u',q'-2u')" ("THE MANAGER'S").
16. Phase saturation (L2094-L2099): "FREE_q(X) = Z_q \ ( (X mod q) u ((X - s_q) mod q) )", `s_q =
    -2*6^{-1} mod q`; the closed-form arity ceiling per step.
17. The screened superset (L2114-L2126).
18. `ghist_transfer.py` (L2132-L2136): "K2's lap-phase bijection used for COUNTING".

## b. EXACT LAWS

1. L1364-L1379. `next_shift`, `op_shift`; `Machine11.opSeq_shift : opSeq (n + 135) = opSeq n + 385`;
   `Machine13.opSeq_shift : opSeq (n + 1485) = opSeq n + 5005`; `ow_135 : ow 135 = 385`, `ow13_1485 :
   ow13 1485 = 5005` "both `decide +kernel`, both with EMPTY axiom footprints". Build "1426 jobs"
   (L1352).
2. L1385-L1399. `theorem generator_sound : SpectrumBound g13 1 11 /\ SpectrumBound g13 2 16 /\
   SpectrumBound g13 3 23 /\ SpectrumBound g13 4 26` - kernel; "DEP AUDIT GREEN: Gen11.generator_sound
   closes over 3858 constants; all 11 positive controls reached; none of the 15 machine-13-period
   constants is among them."
3. L1422-L1434. `index_reduce`; `census29_of_period (h : Census29P) : Census29`;
   `LadderPeriod.D_29_31_period (h : Census29P) (n) : g31 n <= 43 + 31`; `D_31_37_period`. Status:
   kernel with a one-period hypothesis; "VERDICT 21 STANDS: the census is still not kernel-checked."
4. L1436-L1446. `mirror_gear`, `antipode_open` ("`antipode_exposed29 : Exposed29 539141103` is an
   opening of machine 29 exhibited BY ARITHMETIC"), `self_mirror_unique`. Kernel, "footprint [propext,
   Quot.sound]".
5. L1500-L1508. Case-split certificates: 19->23 (held (5), 5 cases, 38,677 ops, 202/7 < 607/21);
   23->29 ((5,7), 35, 362,049, 25 < 26); 29->31 ((5,7), 35, 576,472, 92/3 < 94/3); 31->37 ((5,7,11),
   385, 8,388,426, 32 < 34); 37->41 ((5,7,11), 385, 12,778,058, 95/2 < 97/2). Status: "certified by
   LP duality with no census hypothesis anywhere"; L1730-L1732: "EVERY CERTIFICATE HERE IS
   SCRIPT-VERIFIED, NOT KERNEL-CHECKED."
6. L1533-L1538. "SOUNDNESS (proved, elementary)" of `RelaxStar`; "GATED: with held = () and openpts =
   () the class is IDENTICAL to round 25's `RelaxCF` at m11/13/17/19".
7. L1558-L1569. Conditional-product pre-test table at m41..m53: "NOT ONE case anywhere has E_u[f_w]
   <= 0."
8. L1588-L1590. "it certifies F(M) <= F(M) - the exact value - at three machines: F(19) <= 25
   (107,188 ops, 2 s), F(23) <= 34 ..., F(29) <= 43".
9. L1594-L1597. Below-F soundness control: "m29 (F=43) at W=42 with 35 cases: 33 certify, 2 do not -
   sound, and sharp."
10. L1606-L1615. "F_2(19) <= 31, LP-PROVED, SCAN-FREE, TIGHT ... 1,680 cells, 413 killed outright ...,
    1,267 exact dual certificates, ZERO refuted, ZERO undecided"; "F_2(23) <= 39, LP-PROVED,
    SCAN-FREE, TIGHT."
11. L1616-L1618. "At span 31 = F_2(19) the vehicle fails on EXACTLY two splits, (10,21) and (21,10)
    ...; a full-period scan says the realised pairs of sum 31 are exactly those two."
12. L1619-L1626. Against the m19 dictionary: "109 CERTIFIED ..., 94 correctly REFUTED, 72 DEAD ...,
    ZERO UNSOUND. NOT EXACT, though: nine unrealised cells are not certified".
13. L1637-L1640. "Machine 19's exact gap-value set is {1..18,20,21,22,23,25}; the vehicle certifies
    24, 27 and 29 - all genuine holes, two BELOW F(19) = 25".
14. L1657-L1668. Cost law: "holding gear q multiplies the TOTAL work by very nearly q and shrinks each
    case by only ~5%"; measured multipliers x4.76, x6.53, x9.81 at m41.
15. L1853-L1860. "ATTAINMENT THEOREM. If consecutive openings x_0 < ... < x_J of M have a legal
    middle-gap word then x_J - x_0 <= F(M + q')." With proof. Also "R46's identity F(M+q') = L (x) K*
    (x) R - PROVED BOTH WAYS in round 22" (L1849).
16. L1866-L1876. `max_J Q*_J = F(M+q')` "EXACT" at eight steps 11->13 .. 37->41 (11, 18, 25, 34, 43,
    58, 88, 91); "J* = k_win + 1 at every step."
17. L1893-L1895. "Equality holds 7 of 7, as the theorem requires."
18. L1898-L1909. Eighth rung 37->41: "CERTIFIED, bound 129 <= budget 129, 12,695 queries"; "12,587 OF
    12,587 CONFIRMED, ZERO contradictions, ZERO undecided"; "A_4 over the same census gives F(41) = 91
    exactly".
19. L1913-L1919. "A PROVED CAP ... queries <= T_4(F,q') + T_2(F,q') <= F^4 + F^2"; measured usage
    0.00 / 1.40 / 0.69 / 1.19 / 0.33 / 1.36 / 1.45 / 0.25 percent.
20. L1931-L1939. Irredundant certificate sizes 0, 2, 11, 76, 58, 712, 2,189, 2,077.
21. L1947-L1957. "F_2(41) = 103 EXACT, SCAN-FREE AND NON-CIRCULAR"; "witness (75,28)".
22. L1962-L1964. "A SUPERSET DICTIONARY IS A SOUND ORACLE".
23. L1971-L1973. `Q_2 = 88 (2,88)`, `Q_3 = 90 (2,62,28)`, `Q_4 = 97 (2,37,23,37)`, `Q_5 = 103
    (4,26,14,35,28)`, `Q_6 = 110 (2,30,32,15,20,13)` at m37 floor 14, "all EXACT".
24. L1984-L1987. Increment-law candidate: "differences 0, 2, 0, 3, 4, 3, 20, 1, 0 against caps 4, 6,
    6, 8, 10, 10, 12, 14, 14 at 11->13 .. 41->43. Holds 8 of 9, fails by +8 at the padded 31->37."
25. L2057-L2070. `Q*_max` at 43->47 = 118 = F(47) and at 47->53 = 145 = F(53), "MATCH"; four witnesses
    "re-verified AT THE TARGET MACHINE from the definition".
26. L2085-L2093. At 53->59: pair (20,39) realised (two witnesses); "(20,39,20), (39,20,39),
    (20,39,20,39), (39,20,39,20) and (20,39,20,39,20) are ALL ZERO, every one with ZERO SAT CALLS."
27. L2094-L2112. Phase-saturation theorem ("empty for some q means ZERO BY THEOREM"); ceiling table 6,
    2, 2, 2, 5, 3, 3, 4 at 31->37 .. 61->67; "GATED: sound against the project's ENTIRE realised-word
    record (37 words at five steps, none wrongly zeroed)"; "N_6 = 0 at 41->43, N_7 = 0 at 43->47".
28. L2116-L2121. Screen: "468,418 exact 4-tuples at machines 23/29/31/37, ZERO removed"; m41 superset
    "4,239,676 tuples -> 2,814,574 (66.39%)".
29. L2137-L2149. m37 exact full-period histogram: "217,929,355,875 gaps over 1,236,789,689,135
    slots"; "hist[59] = 28 and hist[61] = 108"; "arg H_5(1) = 129.776, 127.808, 126.334, 126.352,
    126.059, 125.768, 125.659 at m13..m37".
30. L2157-L2163. "F_2(53) = 159 EXACT - a first computation"; witness gaps [77, 82]; "the deletion
    ladder gives F(59) >= 159, i.e. F(2,59) >= 477 - a NEW UNCONDITIONAL LOWER BOUND".

## c. UNEXPLAINED REGULARITIES

1. L1569. "NOT ONE case anywhere has E_u[f_w] <= 0."
2. L1582-L1583. "Each held gear roughly halves the residual and multiplies the case count by that
   gear."
3. L1588-L1591. The vehicle is tight on F at k = 2 at m19, m23, m29 and "m31 is not tight at k = 2
   (19/35 cases at W = 58)".
4. L1622-L1629, L1744-L1746. The windowed vehicle's integrality-gap cells sit just below `F_2` (spans
   28 and 30 against 31 at m19; 40 and 42 against 39 at m23), and "(15,15) among them - the
   self-mirror split".
5. L1661-L1663. "~33,000 exact operations per case, nearly flat in the machine".
6. L1876. "J* = k_win + 1 at every step."
7. L1917-L1918. Query usage within "a 5.8x band" of the cap.
8. L1926, L1941-L1944. Query ladder "0, 6, 18, 181, 90, 955, 3399, 2879 - non-monotone TWICE"; "THE
   NON-MONOTONICITY SURVIVES MINIMISATION ... the certificate cost tracks the added gear's arithmetic,
   like A_kill, A_relax and litcap."
9. L1958-L1960. "F(M+q') - F_2(M) is now 3 at 29->31, 1 at 37->41 and 0 at 41->43 - the deletion
   ladder's slack is exhausted exactly where the budget slack grows".
10. L1986-L1987. Increment law holds 8 of 9, the one failure at "the padded 31->37".
11. L2071-L2073. "THE 47->53 MAXIMISER'S MIDDLE WORD IS (35,18) = (q'-s, s) - THE ALTERNATION".
12. L2106-L2107. "A_kill(47->53) = 5 sat EXACTLY at its ceiling; at 53->59 the ceiling falls back to
    3 and for the first time the binding gear is 7."
13. L2141-L2142. "hist[59] = 28 and hist[61] = 108, non-monotone in q' as ever."
14. L2146-L2149. `arg H_5(1)` "a monotone DOWNWARD ladder that has crossed below 126 and stayed there
    (increments -1.97, -1.47, +0.02, -0.29, -0.29, -0.11)."

## d. OWNER'S WORDS

none attributed to the owner or the human in L1349-L2211. (Attributed to the manager: "ON THE
MANAGER'S INCREMENT-LAW CANDIDATE" L1984; "Routed in by the manager" L1778; "The first-moment transfer
stays with the manager" L2033-L2034.)

## e. CLOSINGS

1. L1451-L1463. "BRIEF ITEM (3), THE EIGHTH RUNG - NOT ATTEMPTED, and the reason is not a judgment":
   it "needs MACHINE 37's qualifying family D_2..D_7 at floor 14 ..., i.e. a full-period scan of
   1.24e12 slots - which the brief forbids"; "Mechanic's m41 superset is the wrong object twice over".
   Stopped on a missing input (stated).
2. L1492, L1496-L1511. "STAR-k WAS THE WRONG OBJECT"; round 25's refuted rungs 19->23, 23->29 and the
   "EXACT REFUTATION" at 37->41 are "certified this round". A reopening of stretch-2 closings 4 and 8.
3. L1665-L1668. "k = 4 is 5,005 cases and affordable, k = 5 is 85,085 and marginal, k = 6 is
   1,616,615 and not. THAT IS THE REAL LIMIT OF THIS VEHICLE ...: not a degree ceiling and not a width
   frontier, but a primorial in the number of held gears." Fit note: closed on cost.
4. L1711-L1718. "41->43 AT k = 3 WAS NOT COMPLETED ... BUDGET-LIMITED rather than blocked" (completed
   in round 27, L2260).
5. L1723-L1726. "The windowed vehicle is NOT exact: nine unrealised cells ... four with exact feasible
   witnesses (genuine integrality gaps) ... Whether the residual gap has a structural description is
   not resolved." Class (i) for non-exactness.
6. L1886-L1889, L2034-L2036. "because Q*_max EQUALS F(M+q'), 'the word-legal criterion certifies (D)'
   is NOT weaker than '(D) holds' - it is the same statement in another representation. The
   criterion's margins are (D)'s TRUE margins, not slack to exploit"; "there is NO slack anywhere in
   the criterion family to trade against, so the transfer has to prove the record itself." Class (ii)
   (by the attainment theorem).
7. L1893-L1895. R39's "slack 2 at 23->29" - "is wrong - the exact value is 43 = F(29) at J = 3,
   window (10,10,23)." Class (i).
8. L1977-L1982. "THE SIZE-FLOOR FAMILY DOES NOT TERMINATE IN THE ABSTRACTION - the floor-14 layer
   bounds keep growing to 380 at layer 16 - so no free depth cap". Class (i).
9. L1993-L1997. R61 table wrong at m31 (phantom (1,1), (1,1,1)). Class (i).
10. L1998-L2000. "R67's 'the query count is bounded by nothing proven' was too strong ..., and I asked
    for a law about a quantity that is a property of my search strategy, not of the problem."
11. L2001-L2019. "THE NINTH RUNG 41->43 IS NOT CERTIFIED ... Recorded as a CANCELLATION, not a result:
    nothing is unsound and nothing is stuck, it is a multi-hour job mis-sized for the round." Fit
    note: stopped on cost / a memory event.
12. L2081-L2093. "THE ROUND-25 ALTERNATION PREDICTOR: PRE-REGISTERED, TESTED, REFUTED ... THE 5-CHAIN
    SHAPE DOES NOT RECUR. Pair realisability is NECESSARY (overlap lemma) and NOT SUFFICIENT". Class
    (i): the 53->59 zeros.
13. L2129-L2132. "the brief's premise 'your tiling runs cover the period, only the close was missing'
    is wrong". Class (i).
14. L2147-L2149. "C17.5's '+126 deg at all seven machines, machine-independent' is on exact data a
    monotone DOWNWARD ladder". Class (i).
15. L2190-L2194. "THE DELTA OPTIMISATION IS A WASH ... 1.09x". Class (i).

## f. LOOSE ENDS

1. L1461-L1463. "the eighth rung's ONLY missing input is machine 37's qualifying windows at depths
   2..7, floor 14 - a CSP job ... Emit them in `qual_dict.py`'s format and the rung is a
   transcription." Still absent at L3011-L3016 and L3052-L3053.
2. L1478-L1479. `depth-sum-identity.md`: "the periodicity bridge is built; only the Finset re-indexing
   remains".
3. L1583-L1586, L1719-L1722. "43->47 and 47->53 were SAMPLED at k = 4 ... Full k = 4 sweeps (5,005
   cases) were not run"; "47->53 is plausibly a k = 5 problem". At L2363: "The 43->47 and 47->53
   clauses were NOT tested this round."
4. L1725-L1726. "Whether the residual gap has a structural description is not resolved."
5. L1727-L1729. "The F_2 ladder was run in full only at machines 19 and 23"; "Depth >= 3 windowed
   statements ... were NOT run: the split count is W^(J-1)."
6. L1733-L1734. "The prior-art check for the case-split certificate species and for the integrality
   of the punctured-window relaxation is NOT RUN (no web access)."
7. L1768-L1771. "if it scales it is the way to test Q*_max = F(M+q') at the steps your period scans
   cannot reach."
8. L1772-L1774. "(15,15) is among the windowed vehicle's integrality-gap cells at machine 19 - the
   palindromic case your parity law singles out. One machine, so possibly a coincidence; worth one
   look." Not taken up in L1-L3056.
9. L1944-L1945. "FOR FORMALIST: the eighth rung is 2,077 finite CRT refutations plus one closure."
   Not transcribed in L1-L3056.
10. L2020-L2023. "Q_7(37;14) was lost in the same memory event ... Q_7 <= 174 by the layer bound."
11. L2029-L2036. "NEEDS: (1) FROM MECHANIC - an EXACT m41 4-tuple census ... (2) The UNIFORM ORDER (R67
    item i) is untouched and is the sharpest single open question the chain has. (3) The first-moment
    transfer stays with the manager". (1) is not delivered (L2181; L2848-L2849); (2) is taken up at
    L2733-L2781; (3) has no entry in L1-L3056.
12. L2076-L2079. "this PRE-REGISTERS k_win(43->47) = 2 and k_win(47->53) = 3 - one kwin_census run
    each, and C13's census has never gone past 37->41." Not run in L1-L3056.
13. L2162-L2163. "(D) at 53->59 needs F(59) <= 204, so at most 45 of room remains there."
14. L2178-L2180. "A_kill(53->59) IS NOT DECIDED. Established: >= 3, and the alternation family
    supplies at most 3. The full campaign is priced (27 solver calls) and deferred."
15. L2181-L2189. "THE m41 HISTOGRAM AND THE EXACT m41 4-TUPLE CENSUS ARE NOT DELIVERED ... At a
    memory-safe 6-8 workers it is a 3-5 hour job. Not restarted".

## g. CONSTRUCTION ARGUMENTS

1. L1367-L1370. "periodicity makes `next k + P` an E-point above `k+P`, and pulling `next (k+P)` back
   by P makes one above `k`, so the two minimality facts pin the values to each other".
2. L1389-L1394. "F_1..F_4(13) <= 11, 16, 23, 26 - THE EXACT VALUES - derived from MACHINE 11's
   135-LETTER WORD, with machine 13's 5,005-slot period nowhere in the derivation" via `walk_sound`
   "(... by induction on the fuel against the invariant 'x+d is the k-th machine-11 opening after x,
   and exactly `surv` machine-13 openings lie in (x, x+d]')". Carried out at 11->13 only.
3. L1429-L1434. "`index_reduce` needs NO walk and NO base case - only that the opening PREDICATE is
   periodic (one `omega` per gear) plus surjectivity of the enumeration". Stops at: "VERDICT 21
   STANDS: the census is still not kernel-checked ... the unverified part is now FINITE".
4. L1438-L1439. "the mirror k -> P-k EXCHANGES the slot's two members, and blocking is symmetric in
   them."
5. L1441-L1444. "6*((P+1)/2) = 3P+3, so the antipodal slot's members are 3P+2 and 3P+4 and a gear
   would have to divide 2 or 4."
6. L1445-L1449. "at most ONE self-mirror window per depth (N odd) ...: 'fewer than two' proves
   'none'." Stops at L1447-L1449: "'every count is EVEN except the exceptional one' needs a
   fixed-point-free-involution counting lemma" (closed abstractly at L2994-L3004; machine instance
   not built, L3005-L3009).
7. L1492-L1494. "Holding gear 5's phase at w needs no triple blocks at all: CASE w IS THE COMPOSED
   VEHICLE ITSELF ... and a certificate in EVERY case is a certificate of the rung." Stops at
   L1665-L1668 (cost "a PRODUCT OF PRIMES").
8. L1533-L1536. "a real configuration with those held phases and those open positions induces a 0/1
   point of the polytope; restricting the lower gears' phases only RAISES n_ij, and n_ij <= N_ij
   still holds at the actual tuple because that tuple is in the domains."
9. L1540-L1544. "a family of case points always MIXES into a STAR-3 point ..., but a STAR-3 point
   does NOT condition into a family of case points, because its conditionals need not be pairwise
   consistent."
10. L1594-L1595. "at a width BELOW F a fully blocked window exists, so the case split must NOT
    certify."
11. L1609-L1611. "Every adjacent pair has both gaps <= F(19), and the case split now certifies F(19)
    <= 25, so F_2 <= 50 <= 66 and the sweep covers the whole obligation."
12. L1633-L1636. "THREE OF THE FIVE CASES ARE VACUOUS - that phase of gear 5 blocks a required-open
    position, so the configuration is impossible outright".
13. L1657-L1658. "holding gear q multiplies the TOTAL work by very nearly q ..., because the column
    count is dominated by the LARGE gears, which stay."
14. L1853-L1859. Attainment proof: "Legality = existence of a tooth assignment; fix it, read off the
    residue r mod q' that puts every interior on a tooth; the joint period is P(M) q' with gcd(P(M),
    q') = 1, so SOME translate of the window sits at that residue and has all its interiors killed;
    the containing gap of M + q' is then at least the span." Stops at L1886-L1889: the criterion "is
    the same statement in another representation."
15. L1913-L1916. "The loop asks only about value 4-tuples carried by live MF_4 edges and (flank,base)
    pairs of live MF_4 states, and memoises, so for ANY strategy queries <= T_4(F,q') + T_2(F,q')".
16. L1950-L1953. The deletion-ladder cap `F_2(41) <= F(43)` is "legitimate as a computation, circular
    as an induction step (X36)".
17. L1962-L1964. "the loop only ever ACTS on a NO, and absence from a superset of the realised set
    proves absence from the realised set."
18. L2094-L2098. "Gear q blocks {a, a + s_q} mod q for a free phase a ..., so a pattern with exposed
    offsets X occurs only if FREE_q(X) ... is NON-EMPTY; empty for some q means ZERO BY THEOREM.
    |FREE_q| >= q - 2|X|, so only gears q < 2|X| can fire - all the content is at gears 5, 7, 11."
    Stops at L2178-L2180: "A_kill(53->59) IS NOT DECIDED."
19. L2133-L2136. "the new machine's laps are the phase-filtered copies of the old machine's opening
    set and the T lap-boundary gaps taken in lap order ARE the cyclic close - by build, not by patch."
20. L2151-L2153. "class 2, because the m31 wrap gap is 7 and 7 = 2 (mod 5). Size and location both
    predicted by 'wrap gap = first gap'."

# Document 3, stretch 4: lines 2212-3056

Contents: Manager note 2026-08-31 "the human's sort-step idea - first probe" (L2212-L2223);
LP-duality thread round 27 (L2226-L2414); Harvester round 27 (L2418-L2582); Lateral round 27
(L2584-L2716); Constructor round 27 (L2717-L2902); Formalist round 27 (L2904-L3055). L3056 is a blank
line, the last line of this lane's range.

## a. OBJECTS

1. CRT-lex order (L2215-L2216): "sort openings by phase vector"; "the distinct adjacent-difference
   count".
2. The increment width (L2286-L2291): "W_inc = F_2(M) + s_min(q') in place of the ladder's budget
   width F(M) + q'"; `s_min(q') = min(2u' mod q', (-2u') mod q')`.
3. `witness_f2` (L2310-L2313): "builds an explicit phase vector by an exact-cover BACKTRACK over the
   gears - NO PERIOD SCAN".
4. The base cut (L2240-L2246): "`sum_i x_i >= 1`".
5. WIDTH frontier and CONVERGENCE frontier (L2351-L2353): "the WIDTH frontier (where the vehicle can
   work at all) and a CONVERGENCE frontier (where it does so affordably)".
6. `j_k(m)` (L2489-L2495): "max over ADMISSIBLE k-tuples E of the largest gap between consecutive n
   with all n+E_i coprime to m"; covering restatement "choosing at each prime p <= z a set S_p of
   classes mod p with |S_p| <= min(k, p-1)"; `beta_k = 1 + 2(e^{1/(2k)}-1)^{-1}` (L2505).
7. The odometer difference (L2600-L2602): "D(i,delta) = CRT(0 below i ; delta at i ; the wrap w above
   i)"; the bijection "Phi: [0,N) -> O (a generalised van der Corput point set), so F is literally P
   times a digital sequence's dispersion" (L2610-L2612); the dual count "distinct lex-index
   displacements between natural-order neighbours" (L2626-L2627).
8. The circulant's factor sets (L2632-L2633): "S_q = {q-2} u {-2cos(2 pi r/q)}"; degeneracy group
   "(Z/2)^{#gears}" (L2638).
9. The counterfactual family (L2668-L2673): "Keep the gears, keep the mirror symmetry, and move the
   teeth: v_q ranges over {1..(q-1)/2}, every member has the SAME period, the SAME survivor count
   prod(q-2) and the same per-gear density - only positions move."
10. `A_relax(M)` and `N(M)` (L2739-L2766): "N(M) = smallest m at which A_m is acyclic"; "padded letters
    (= 0 mod q') are T3-transparent".
11. `CORRCAP(q',F)` (L2772-L2774): "longest T3-legal word with values <= F whose prefix-sum walk stays
    in E mod 35 - the strongest cap gears 5 and 7 can EVER give".
12. Literal and padded middles (L2795): "LITERAL middles (w = +-s mod q') from PADDED ones (w = 0 mod
    q')"; `Delta_3 = max over legal triples of (span - F_2)` (L2820).
13. `CaseCert23.D_19_23_case`, `CaseCert31.D_29_31_case` (L2925-L2926); THE LOWEST-BLOCKER IDENTITY
    (L2959-L2964); `even_card_involution`, `window_count_even`, `adjacent_equal_even` /
    `none_of_at_most_one` (L2998-L3004).

## b. EXACT LAWS

1. L2215-L2218. "in CRT-LEX ORDER ... the distinct adjacent-difference count is EXACTLY 2n at n gears
   - 6, 8, 10, 12, 14 at machines [5,7,11] .. [5..23], verified exact. Natural order: 7, 10, 17,
   irregular." Status at L2218: "MEASURED, prior art not yet checked"; proved at L2599-L2610: "#distinct
   differences = sum_i d_i ... d_i = 2 at every gear ... Hence 2n. Closed-form multiplicities
   mult(D(i,delta)) = s_i(delta) prod_{i'<i}(q_{i'}-2) ... the count holds for EVERY gear ordering."
2. L2260-L2277. 41->43 case split "CERTIFIED AT k = 3, 385/385", 18,649,193 exact ops; "the SMALLEST
   margin over all 385 cases is 19/100000"; "371 cases certify at ITERATION ZERO". Script-verified
   and gated (`gate_rung_41_43_r27.py`).
3. L2293-L2301. Increment-width certificates at 11->13 .. 29->31 (k = 1, 1, 1, 2, 2, 2).
4. L2315-L2323. `F_2` witnesses by explicit phase vectors at m11..m29 (11, 16, 25, 31, 39, 55); "the
   increment law holds at every literal step through 29 -> 31 by CERTIFICATE + WITNESS with NO PERIOD
   SCAN ANYWHERE IN THE CHAIN."
5. L2365-L2377. "29->31 ... re-run at k = 3: 385/385 CERTIFIED"; "F(31) <= 58 ... 385/385 cases
   certified"; "the vehicle is now TIGHT ON F at FOUR machines".
6. L2435-L2451. ODC pages read first-hand: (5.38); (6.69) "c IS our own Theorem 3E constant lambda_* =
   3.591121"; "an ABSOLUTE FLOOR of 7.22859 under ODC Ch. 6 at kappa = 2".
7. L2493-L2508. "PROPOSITION (covering restatement ...)"; brute-forced at k = 1,2,3 x z = 3,5,7:
   "j_3(P(3)) = 6, j_3(P(5)) = 24, j_3(P(7)) = 78 - a first evaluation"; "j_k <<_{k,eps}
   z^{beta_k+eps}"; "CONJECTURE: j_k(P(x)) = x (log x)^{2k-1+o(1)}."
8. L2530-L2532. Greedy lemma at general k: "the p class counts average N/p, so the k largest average
   at least N/p and sum to at least kN/p".
9. L2631-L2647. Degeneracy theorem: "#distinct = prod (q+1)/2, ties = P - prod (q+1)/2, EVERYWHERE,
   and NO accidental exact collision exists at any machine"; m29 test: "exactly those 6 found, each
   recomputed at 60 digits - ALL SIX SEPARATE, smallest 8.635e-14."
10. L2650-L2665. Exact m37: "alpha_1 = 4,107,707,379, alpha_2 = -7,109,650,222, ratio -0.577765";
    amplitude "1.125953, 1.036230, 1.015003, 1.013946, 1.019315, 1.016081, 1.009970, 1.014085"; cross
    gates "gap 1 the only odd entry at all eight; alpha_1 odd at all eight".
11. L2675-L2679. Counterfactual table: twin's F percentile 20.0% / 18.1% / 26.4% / 17.1% at y = 11,
    13, 17, 19 (exhaustive, 30 / 180 / 1440 / 12960 members).
12. L2739-L2749. "THEOREM (uniform alternation order). For every machine M = {5..y}, y >= 7, A_relax(M)
    <= 5, and <= 4 unless q' = 37, 53, 83, 127, 157, 173 (mod 210). Proved by phase saturation at
    GEARS 5 AND 7 ALONE ... All 48 invertible classes enumerated: orders 2 / 3 / 4 / 5 at 24 / 16 / 2
    / 6 classes ... Cross-checked by a direct sweep of every prime q' < 20000 with all gears up to
    100".
13. L2751-L2757. "THE SIX EXCEPTIONAL CLASSES ARE EXACTLY R20's LITCAP-6 CLASSES."
14. L2764-L2766. `A_relax` = 1, 2, 2, 3, 2, 3, 4, 2 and `N` = 2, 2, 2, 3, 2, 3, 4, 3 at m11..m37.
15. L2774-L2775. `CORRCAP` "is 4, 2, 3, 5, 25, 25, 11, 5 at 19->23 .. 47->53 and INFINITE FROM 53 ->
    59 ON (F/q' = 2.5), and at every larger ratio tested."
16. L2783-L2791. Increment law at 41->43 (0 <= 14), 43->47 (<= 15 <= 16), 47->53 (11 <= 18); "F_2 is
    non-decreasing in the machine (proof in the append)"; "the increment law now holds at ELEVEN of
    the twelve testable steps, failing only at the padded 31->37 by +8."
17. L2799-L2813. Triple-inequality table at eight steps; "THE LITERAL TRIPLE INEQUALITY HOLDS AT EVERY
    STEP INCLUDING THE PADDED 31->37 (70 <= 80)"; padded column fails at 31->37 (85 against 80, -5);
    "Q*_J - F_2 <= s_min holds 7 of 8 and every failing cell contains the padded letter 37."
18. L2815-L2822. Free flank reduction "with no hypothesis at all g_L + w + g_R <= F_2(M) + min(g_L,
    g_R)"; `Delta_3` = -3, 2, 0, 2, 4, 3, 2, 0.
19. L2829-L2834. At m41: "LITERAL middles: spans 144 down to 108 all REFUTED => max <= 107; PADDED
    middles: spans 130 down to 117 all REFUTED => max <= 116 so Q*_3(41; legal for 43) <= 116 < 117".
20. L2925-L2933. `theorem CaseCert23.D_19_23_case (n : N) : Machine23.g23 n <= 25 + 23`; `theorem
    CaseCert31.D_29_31_case (n : N) : Machine31.g31 n <= 43 + 31`. Status: kernel, "Both
    hypothesis-free: no period, no census, no `native_decide`, standard-three axiom footprint"; build
    "1521 jobs" (L2907).
21. L2947-L2950. "EVERY CUT ROW OF ALL 75 CERTIFIED CASES OF 19->23, 23->29 AND 29->31 IS THE BASE
    CUT".
22. L2959-L2968. "THE LOWEST-BLOCKER IDENTITY (CaseSplit.lowest6 / lowest7, NO AXIOMS)".
23. L2971-L2973. "`n_ab = 0` for 96.4% of the gear-index-1 columns at 29->31 (52,173 of 54,145 over
    the 35 cases)".
24. L2994-L3004. `even_card_involution`; `window_count_even`; `adjacent_equal_even` /
    `none_of_at_most_one`. Kernel, "over an ABSTRACT index involution" (L3005).

## c. UNEXPLAINED REGULARITIES

1. L2218. "Natural order: 7, 10, 17, irregular."
2. L2270-L2271. "the SMALLEST margin over all 385 cases is 19/100000, so width 134 is only just
   enough - the same knife-edge as every other rung."
3. L2272-L2273. 371 of 385 cases certify at iteration zero.
4. L2303-L2308. "THE TIGHTER WIDTH COSTS EXACTLY ONE HELD GEAR, AND ONLY WHERE THERE WAS ROOM FOR IT
   TO."
5. L2343-L2350. The recursion-row maximum falls "about 0.05 per pass and DECELERATING"; "THE VEHICLE'S
   COST IS NOT A SMOOTH FUNCTION OF THE WIDTH: it explodes as W approaches the value being proved".
6. L2626-L2628. "The dual count ... is 5, 25, 95, 368, 1362 at n = 2..6".
7. L2652-L2654. `alpha_1/alpha_2` crosses `-1/phi` "between m29 and m31 and is +0.0403 past it at
   m37, still rising (increments +0.0288, +0.0166 - decaying, not turning)."
8. L2657-L2661. Amplitude "does NOT break, it OSCILLATES in [1.0100, 1.0193] from m17 on."
9. L2681-L2687. "THE REAL MACHINE SITS IN THE BOTTOM FIFTH TO QUARTER OF ITS OWN F DISTRIBUTION at
   every machine tested, ~10-15% below the median, never the minimum ... MECHANISM: OPEN".
10. L2747. "Gears 11 and 13 refute NOTHING further (60 of 60 and 720 of 720 refinements stay at 5)."
11. L2774-L2775. `CORRCAP` values 4, 2, 3, 5, 25, 25, 11, 5.
12. L2812-L2813, L2889-L2890. Every failing cell of the per-depth law "contains the padded letter
    37"; "always via the padded letter."
13. L2820-L2822. `Delta_3` "BOUNDED BY A CONSTANT, no trend, while s_min grows linearly".
14. L2835-L2837. "The PADDED half is the tight one (+1 against the literal half's +10) - the same
    asymmetry that makes 31->37 the family's single failure, seen one gear later without a failure."
15. L2947-L2950. Every cut row is the base cut ("the separation loop never fired at these widths").
16. L2971-L2977. "`n_ab = 0` for 96.4% ... the recursion row is, numerically, almost entirely a
    KOUNIAS ROW AT THE SMALLEST FREE GEAR."

## d. OWNER'S WORDS

1. L2212-L2218. Heading: "Manager note (2026-08-31, post round-26 close): the human's sort-step idea -
   first probe". "The human suggested viewing the sliding windows in a SORTED order (a sort step per
   turn) under which the gap pattern becomes obvious."
   Followed through, as written:
   - Manager probe (L2215-L2218): "confirms on contact: in CRT-LEX ORDER (sort openings by phase
     vector) the distinct adjacent-difference count is EXACTLY 2n at n gears - 6, 8, 10, 12, 14 ...
     Natural order: 7, 10, 17, irregular." Registered as `docs/novel/two-n-gap-reordering.md`
     "(MEASURED, prior art not yet checked - the lex fact may be folklore; the shuffle framing is the
     delta)".
   - Routing (L2220-L2222): "ROUTED TO LATERAL (round 27, optional addition to their own-mandate
     list): prove the 2n law (odometer/carry analysis), check prior art, and ask their question - what
     shuffle statistic is the natural-order record gap?"
   - Outcome (L2599-L2629): "THE ROUTED 2n LAW IS PROVED - AND THEN REFUTED AS A ROUTE, BY ITS OWN
     PROOF"; "PRIOR ART ...: KNOWN IN MECHANISM. Langevin's lex-successor theorem ... Fried-Sos ...
     The finite CRT version is folklore-grade"; "over 60 admissible RE-CHOICES OF THE TEETH the count
     stays 2n = 8 while F ranges over [10,18] ... THE COORDINATES DISCARD EXACTLY THE ARITHMETIC F
     DEPENDS ON. And F is not a statistic of the order permutation at all: a permutation records
     order, F needs the metric"; "marked a CLOSED LINE." L2702: "MANAGER: the routed 2n item is
     proved, prior-art-checked and CLOSED as a route."
   - What the document records as tested: one sorted order (CRT-lex order of the openings) and one
     statistic (the count of distinct adjacent differences), plus the dual count at L2626-L2628. The
     words "a sort step per turn" and "sliding windows" are not otherwise elaborated in L1-L3056.
2. L2222-L2223. "Deliberately NOT added to any route-critical path per the human's 'don't shift
   direction' instruction." Followed: the item went to Lateral as "optional".
3. Decisions referred to the human (not the human's words; no answer is recorded in L1-L3056):
   L2469-L2471 "it deliberately does NOT recommend submitting - THE DECISION IS THE HUMAN'S"; L2478
   "the AI-assistance disclosure question, flagged with the facts and NOT decided"; L2578-L2582 "the
   submission decision, the scope decision (does F_d travel? does j_k travel inside Unit 1 or
   separately?) and the AI-disclosure decision are all the human's".

Attributed to the manager (not the human): "THE MANAGER'S TRIPLE INEQUALITY" (L2793); "your increment
law" (L2395, L2885); "the base-case supply your induction asked for" (L2331).

## e. CLOSINGS

1. L2599-L2629, L2702. The human's sort-step idea, as the routed 2n law: "REFUTED AS A ROUTE, BY ITS
   OWN PROOF ... marked a CLOSED LINE." Grounds given, each classified:
   - (iii) label: "KNOWN IN MECHANISM. Langevin's lex-successor theorem ... Fried-Sos ... The finite
     CRT version is folklore-grade" (L2613-L2617).
   - (i) instance: "over 60 admissible RE-CHOICES OF THE TEETH the count stays 2n = 8 while F ranges
     over [10,18] - a factor 1.8 - and the law even holds for coprime NON-prime moduli" (L2622-L2624).
   - argument: "a permutation records order, F needs the metric" (L2625-L2626).
   - (iv) count: "The dual count ... is 5, 25, 95, 368, 1362 at n = 2..6 - complexity moved, not
     reduced" (L2626-L2628).
2. L2331-L2333, L2397-L2399. "The vehicle gives you base cases, not the induction step - its cost is
   a primorial in k, so it cannot be run 'for all M'". Fit note: closed on cost.
3. L2335-L2353. "41 -> 43 AT THE INCREMENT WIDTH W_inc = 117 ... IS NOT REACHED ... One case did not
   decide in 35 minutes"; "a CONVERGENCE frontier". Stopped on cost; recorded "as a new open
   question". (Document 1, L1453-L1456, records that this object "DOES NOT EXIST at the named cell".)
4. L2357-L2363. E1 "FIRST CLAUSE REFUTED, IN THE OPTIMISTIC DIRECTION ... A stall is a budget verdict,
   never a reach verdict". Class (i).
5. L2449-L2451. "(6.69) is not what stops Chapter 6, POSITIVITY IS, and even discarding both the
   chapter cannot print an exponent under 7.229, still 3.0 above DHR's 4.266." Closed on an outside
   book's arithmetic; nearest (iii).
6. L2455-L2460. ODC's other route "(5.42)/(5.43), enlarging the dimension by eps ... is now priced
   and REJECTED on the book's own arithmetic: eps = 1 costs 3.93 of exponent". Nearest (iii).
7. L2509-L2515. "the upper rungs are standard sieve theory applied to a new object, not new sieve
   theory"; "THE PARITY CEILING IS UNIFORM IN k, not special to twins." Class (iii) (label: parity).
8. L2519-L2520. "`0,2,...,2(k-1)` is the WRONG tuple - from k = 3 it is not even admissible (0,2,4
   covers Z/3)". Class (i).
9. L2631-L2640. "U5 CLOSED AFTER THREE ROUNDS ... NO accidental exact collision exists at any
   machine." Class (ii) (proof by linear disjointness).
10. L2654-L2656. "MY OWN ITEM 48's 'the machine drives the ratio TO the golden direction' IS REFUTED
    as an asymptotic claim". Class (i): ratio -0.577765 at m37.
11. L2659-L2661. P8 (amplitude breaks DOWN) refuted: "The m31 -> m37 move is UP ... The 'which model'
    question was mis-posed." Class (i).
12. L2687-L2692. Two candidate mechanisms for the low-F outlier "already dead - angular coherence
    REFUTED IN THE SIGN ... and 'the teeth are the reciprocal of a small integer' REFUTED". Class (i).
13. L2733-L2737, L2772-L2781. Uniform order: "a PROOF THAT NO SUCH BOUND EXISTS FOR THE OBJECT THE
    CHAIN ACTUALLY NEEDS"; "AND THE METHOD DIES AT A LOCATABLE STEP ... INFINITE FROM 53 -> 59 ON ...
    NO FIXED SET OF SMALL GEARS CAN EVER CAP THE ORDER AGAIN." Class (i) (CORRCAP infinite at 53->59)
    with the argument at L2776-L2778.
14. L2768-L2771. "R49's identity N = max(2, A_relax), which held 7 of 7, is REFUTED at the eighth
    machine". Class (i): "14 -> 41 -> 27 -> 41 -> 14 is legal where the pure alternation (14,27) does
    not even occur".
15. L2847-L2863. "RUNG NINE: NOT CERTIFIED, and the failure is now pinned to the ORACLE'S INFORMATION
    CONTENT ... 222 is the transfer superset's INFORMATION LIMIT." Class (i) (the stall at 222 under
    three settings). (The LP ladder certifies the same step 41->43, L2260-L2282.)
16. L2852-L2858. Phase saturation as an oracle tier: "IT ANSWERS ZERO of the 27,197 superset-YES
    queries ... MF_4 is built MOD 35, so every edge it carries is already corridor-admissible". Class
    (i) with argument.
17. L2866-L2876. "R45's A_relax(37) = 3 IS WRONG (it is 2)"; "P1 (phase saturation caps A_relax at 4)
    is REFUTED - it caps at 5"; "P6 ... REFUTED AS WRITTEN"; "P7 refuted too". Class (i).
18. L2899-L2900. "Do NOT lift it to 'A_m is nilpotent for m >= 6': that is false in general (see the
    padded-cycle refutation above)." Class (i).
19. L3011-L3016. "ITEM 2 - RUNG EIGHT (37->41): NOT ATTEMPTED, PRECONDITION ABSENT, and this is a
    missing input rather than a judgment."

## f. LOOSE ENDS

1. L2610-L2612, L2617-L2618. From the 2n law: "an explicit bijection Phi: [0,N) -> O (a generalised
   van der Corput point set), so F is literally P times a digital sequence's dispersion"; "Surviving
   delta: the multiplicity table, the free wrap, order-independence." Stated; nothing in L1-L3056
   takes either up after the line is "marked a CLOSED LINE".
2. L2351-L2353. The convergence frontier, "Recorded in `product-measure-frontier.md` section 5 as a
   new open question."
3. L2363. "The 43->47 and 47->53 clauses were NOT tested this round."
4. L2369-L2370. E2: "ONE RUNG ONLY - not a proof of monotonicity."
5. L2379-L2385. E4 "NOT TESTED ... the m29 F_2 ladder is a HELD-GEAR job throughout ... Deferred
   deliberately rather than started late."
6. L2400-L2402. "The same backtrack should reach F_2(41) = 103 and F_2(53) = 159 as independent
   scan-free confirmations of your exact values."
7. L2404-L2414. Predictions E5-E8 "FOR ROUND 28 (score them next round)" - scoring lies outside
   L1-L3056.
8. L2484-L2486. "one free suggestion: write to Ziller and Morack".
9. L2508. "CONJECTURE: j_k(P(x)) = x (log x)^{2k-1+o(1)}."
10. L2527-L2529. "What is left is a finite optimisation (which admissible tuple minimises c_1^{(k)}),
    not a gap."
11. L2547-L2549. "j_3 BEYOND z = 7 NOT COMPUTED ... Named, priced, and deliberately not started".
12. L2566-L2568. "7c#4 (h_2 at p_n = 151..251) becomes the lane's top RESEARCH item by default".
13. L2578-L2582. The submission, scope and AI-disclosure decisions "are all the human's"; no decision
    is recorded in L1-L3056.
14. L2597. "NOT WORKED, unclaimed: U7, U10, U11."
15. L2644-L2646. "m31's 613 are covered by the theorem and NOT re-measured".
16. L2687. Low-F outlier: "MECHANISM: OPEN".
17. L2703-L2708. "what is the twin machine's percentile in the counterfactual distribution of the
    budget slack F(M+q') - F(M) - q'? If it is favourably placed there as well, the first-moment
    transfer has a MEASURED amount of room it is not using." Not answered in L1-L3056 of this
    document (Document 1, L1437-L1439, records the later answer).
18. L2710-L2712. Offered to Formalist: "'#distinct eigenvalues = prod (q+1)/2' and the 2n law".
19. L2715-L2716. "An exact m41 histogram would add one rung to both ladders and make 'does the
    overshoot decelerate to a limit' decidable."
20. L2779-L2781. "The correctly-posed uniform-order question is about the COVER half of the
    realisability CSP, which no bounded gear set can supply".
21. L2822. "THE SHAPE TO AIM AT IS 'Delta_3 = O(1)', NOT 'Delta_3 <= s_min'."
22. L2838-L2841. At 41->43 "the exact maximum is NOT delivered ... '<= 107' is exact and '= 107' is
    not claimed".
23. L2862-L2863, L2894-L2895. "Mechanic's exact m41 4-tuple census - remains the cheap route"; "the
    only thing that moves rung nine, measured."
24. L2896-L2900, L3049-L3052. "`A_relax(M) <= 5` as 48 classes mod 210 is ACCEPTED as a round-28
    target".
25. L3005-L3009. "INSTANTIATING it at a machine ... needs `mirror_exposed29` composed with the opening
    ENUMERATION (`Periodic.lean`), and that composition is NOT built. Named as round-28 item 0, not
    claimed."
26. L3011-L3016, L3052-L3053. "The m37 qualifying dictionary remains the only missing input to rung
    eight here."
27. L3043-L3046. "What the kernel needs NEXT, if you want 31->37 kernel-checked, is the SMALLEST k
    that certifies it".
28. L3054-L3055. "29->31 no longer NEEDS `Census29`; the census hypotheses now bind only at 31->37 and
    above."

## g. CONSTRUCTION ARGUMENTS

1. L2240-L2246. "both rungs certify at iteration zero, so no degree-2 separating cut was ever
   generated. So 'cut validity' is not a 2^n subset-sum check at all here - it is `sum_i x_i >= 1`,
   valid by inspection."
2. L2286-L2291. "A DUAL certificate can carry the UPPER half only ... W_inc is strictly smaller at
   every step, so this is a STRICTLY HARDER obligation than the (D) rung and is NOT implied by it."
3. L2310-L2311. "F_2(M) >= its claimed value is a REALISABILITY statement and no dual certificate can
   carry it."
4. L2331-L2333. "every one of these is a finite certificate at one machine, and the vehicle's cost is
   a primorial in k, so it cannot be run 'for all M'." This is where the increment-law base cases
   stop.
5. L2438-L2441. "the book prints `g(p) <= 1 - 1/K`, whose converse `K >= (1-g(p))^{-1}` EXPLAINS OUR
   WHOLE PRE-SIEVED K-LADDER IN ONE LINE (K = 3 at p_0 = 3 because g(3) = 2/3 exactly; 5/3 at 5; 7/5
   at 7)."
6. L2497-L2499. "Both directions are CRT. `min(k, p-1)` gives 1 everywhere at k = 1 and ZM's omega(2)
   = 1, omega(p) = 2 at k = 2 ... and it is what makes THE SIFTING DIMENSION EQUAL TO k."
7. L2513-L2515. "exponent k at dimension k, the level at which a survivor in (y, y^2] IS a prime
   k-tuple, so THE PARITY CEILING IS UNIFORM IN k".
8. L2521-L2526. "a collision needs p | E_j - E_i so p <= M_k, a constant in k, while the greedy layer
   runs over [P, z1] with P = A^{2k-1} -> oo - so for large x EVERY colliding prime is BELOW P ...
   where a collision merely means two layers coincide and the survivor structure is untouched."
9. L2600-L2610. "CRT-lex order IS the mixed-radix odometer, so the lex successor increments the last
   non-maximal digit and wraps the rest ... d_i = 2 at every gear because the teeth are NEVER adjacent
   (adjacency needs 3 = +-1 mod q). Hence 2n." Stops at L2619-L2626: "the count depends on each gear
   ONLY through 'how many distinct interior run-lengths does the removed set have' ... THE COORDINATES
   DISCARD EXACTLY THE ARITHMETIC F DEPENDS ON. And F is not a statistic of the order permutation at
   all".
10. L2632-L2638. "Equality of two such products forces prod (f_q/f'_q) = 1 with the ratios in the
    real cyclotomic fields Q(zeta_q)^+, which have PAIRWISE COPRIME CONDUCTORS and are therefore
    linearly disjoint - so every ratio is rational, and a rational ratio inside S_q forces equality".
11. L2671-L2672. "F is invariant under k -> +-k+b but NOT under k -> ck, so F genuinely varies".
12. L2742-L2745. "X for the m-letter alternation is {0, a, q', q'+a, 2q', ...}, so X mod g depends
    only on (a mod g, q' mod g), and 3a = q' -+ 1 fixes a mod g from q' mod 6g" - "so the whole
    statement is a function of q' mod 210 with no machine in it".
13. L2751-L2757. "By CRT a translate of a point set fits inside the exposed sets of gears 5 and 7
    separately iff it fits inside the corridor E mod 35 - so MECHANIC'S PHASE SATURATION AT {5,7} AND
    THE LITERAL CAP ARE THE SAME ARITHMETIC".
14. L2759-L2761. "A_relax tests ONE candidate cycle; A_m is nilpotent only when EVERY legal cycle is
    broken, and padded letters (= 0 mod q') are T3-transparent."
15. L2776-L2781. "padded letters step by j*q' mod 35 and gcd(q',35) = 1, so once F/q' is large the
    steps fill Z_35 and the corridor stops constraining. F/q' grows without bound along the chain, so
    NO FIXED SET OF SMALL GEARS CAN EVER CAP THE ORDER AGAIN. The correctly-posed uniform-order
    question is about the COVER half of the realisability CSP, which no bounded gear set can supply
    (bigger machines make covering EASIER)." This is the line where the uniform-order argument stops.
16. L2787-L2789. "F_2 is non-decreasing in the machine (proof in the append), so F_2(43) >= F_2(41) =
    103 without ever computing F_2(43)".
17. L2815-L2819. "Both (g_L + w) and (w + g_R) are 2-gap windows of M, so with no hypothesis at all
    g_L + w + g_R <= F_2(M) + min(g_L, g_R), i.e. the triple inequality is AUTOMATIC whenever the
    smaller flank is <= s_min - which discharges 6 of the 8 steps outright." Stops at L2806 (padded
    31->37: 85 against 80) and L2822.
18. L2853-L2855. "MF_4 is built MOD 35, so every edge it carries is already corridor-admissible, and
    phase saturation at gears 5 and 7 IS the corridor condition."
19. L2945-L2946. "domains only shrink when OPEN positions are prescribed, and a case split prescribes
    none."
20. L2959-L2968. "only the LOWEST blocker can be the `a` of such a pair, and it pairs with each of the
    other blockers exactly once. Summed over the position set that is `sum_a |A_a| >= |pos| + sum
    n_ab`".
21. L2971-L2973. "one gear below suffices to cover the whole two-gear overlap - and `n_ab = 0` is
    sound with NO evaluation."
22. L2998-L3004. "a fixed-point-free involution of a `Finset` gives even cardinality ... an adjacent
    EQUAL pair `(F,F)` occurs an even number of times, so a counting bound of 'at most one' proves
    'none'." Stops at L3005-L3009: "what is kernel-checked is the LEVER over an ABSTRACT index
    involution ... that composition is NOT built."

LANE 32 COMPLETE
