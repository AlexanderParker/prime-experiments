# Lane 12 reader report (review 2026-11-14)

## Files and line ranges read

| # | file | lines listed | lines read |
|---|---|---|---|
| 1 | research/proof/loop_algorithms.md | 893-4043 | 893-4043 |
| 2 | research/proof/manager_notes.md | 1-68 (whole file) | 1-68 |
| 3 | research/proof/manifold_census_large.md | 1-90 (whole file) | 1-90 |
| 4 | research/proof/merge_forest.md | 1-523 (whole file) | 1-523 |

Every line in the lane's list was read, with the Read tool, in consecutive chunks with no gaps. Nothing in the list was left unread. No file outside the list was opened (apart from the list file itself, lists/lane_12.txt).

One departure from the listed order: research/proof/manager_notes.md was read in the same call as the first chunk of loop_algorithms.md (lines 893-1092), that is, before the rest of loop_algorithms.md. All other reading followed the listed order.

Item counts in this report:

| letter | loop_algorithms stretch 1 | loop_algorithms stretch 2 | manager_notes | manifold_census_large | merge_forest | total |
|---|---|---|---|---|---|---|
| a. objects | 49 | 49 | 6 | 8 | 14 | 126 |
| b. exact laws | 46 | 44 | 8 | 10 | 18 | 126 |
| c. unexplained regularities | 27 | 25 | 5 | 5 | 12 | 74 |
| d. owner's words | 14 | 17 | 0 | 1 | 0 | 32 |
| e. closings | 44 | 45 | 2 | 4 | 9 | 104 |
| f. loose ends | 13 | 19 | 4 | 2 | 8 | 48 |
| g. construction arguments | 29 | 28 | 5 | 4 | 9 | 80 |

Reader's convention: "L893" means source line 893 of the document in the section heading. Entry numbers ("E44") are the document's own `### N.` headings. Text in double quotes is quoted from the document. The reader reports what is written and does not evaluate.

---

# research/proof/loop_algorithms.md, lines 893-4043

The range is long, so it is reported in stretches. Each stretch has the seven lettered subsections.

## Stretch 1: lines 893-2580 (entries 44 to 94)

### a. OBJECTS

1. Spacing route (E44, L896-898): "a gear h strikes at most 2K/h + 2 of the 2K candidates, so the prefix survives while the sum of 1/h over the visited gears stays below 1".
2. Free regime / proved prefix / first cut (E44 L901-907; E51 L1002-1004, L1014-1016): a keeping move exists "among 2n + 1 candidates when the n visited gears all exceed 2n"; the proved prefix "is then the first cut".
3. Carried primorial base (E45, L917-921): "A flip about {B, g} keeps the phases of every gear dividing B, so a carried primorial base would make the later steps immune to the small gears."
4. Last-stride family (E46, L930-936): "the last stride is tried over the first eight gears above sqrt q"; "a union of eight progressions with K = 4, that is sixty-four candidates".
5. Candidate family as a residue system (E47, L943-948): "family = 8 strides x 4 periods x 2 directions = 64 candidates"; "a family with K periods is a complete system exactly for the gears at most K".
6. Returning mirror (E48, L958-960): "Ending the walk on a column congruent to home modulo the tail primorial T inherits the tail gears' openness from the origin instead of re-earning it."
7. The trade (E48, L966-970): "candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M). Carried gears multiply M; candidates need room; the two divide the same window."
8. Period law (E49 L982-985; E50 L993-996; E51 L1014): first "K about (ln q)^2 / 4", then "the walk's period law is K = (ln q)^2", then "K_n = max((ln q)^2, 2n + 1) at step n".
9. StepOpen (E46 L935-939; E52 L1024-1028; E53 L1044; E60 L1135-1138): the hypothesis that at a step "some candidate is open to every gear of the machine"; named in turn at the last step, "at ONE step, the first of the tail", "at SOME tail step", and again "at the tail's first step".
10. Tail and handover column (E52 L1020-1021; E53 L1032-1034): tail = "the steps after the first cut"; handover column = "a column of the lower window open to every gear the prefix has settled, and to 2, 3, 5".
11. The cut (E54 L1053-1057; E55 L1069-1072): "the visited gears exceed twice their number"; "The cut is where exact pigeonhole stops."
12. Settle by exclusion (E56, L1076-1078): "Keeping an unvisited gear's phase across a move 12 g k needs h | k ... so keeping a whole unvisited set U needs prod(U) | k".
13. Struck-class pair on a candidate line (E57, L1089-1091): on the line c + s k "the gear h strikes at k = -c a and k = -(c + 2) a, with a the inverse of s modulo h, so the two teeth sit a fixed distance -2a apart".
14. Keeping set H (E59, L1117-1119): "the whole keeping set H at its last step" of a prefix run without the lookahead term ("32 columns at q = 691").
15. The construction as a fixed procedure (E60, L1136-1138): "prefix (proved, the first cut) -> handover column -> one step of 2K candidates -> twin."
16. `Handover` (E61, L1147): "the walk's data at the handover (column, stride, period bound, top gear)".
17. One-flip locator (E63 L1186-1188; E64 L1206-1207; E65 L1214-1219): "from home, among the columns -1 + 12 g k d for eight gears g, k = 1..K and both directions, one is open to every gear of the machine"; kernel `oneFlip`, `OneFlipOpen`.
18. Teeth law on the one-flip family, entry 66 form (L1252-1258, later declared wrong at L1308): "k == 7 u (mod h) or k == 5 u (mod h), u = (72 g)^{-1} mod h".
19. Teeth law on the true family (E67, L1309-1312, L1325-1330): landing is a member, pair "(12 g k d - 1, 12 g k d + 1), column m = 2 g k d"; "a gear dividing the stride 12 g never strikes at all"; "every other gear h strikes at exactly two periods, k = v and k = -v modulo h, where v is the inverse of 12 g modulo h"; "the teeth are a SYMMETRIC pair about k = 0, and k = 0 is home."
20. Family with mirror {2,3,5} from the window's start (E67, L1358-1363): "the columns 2 g k d with the mirror {2, 3, 5}, periods from the window's start", start "k = q / 60".
21. Killer census by field ids (E68a, L1371-1380): "every composite member named by its field" (higher1:g, products:j, lower:g).
22. Primorial mirror (E68b, L1388-1389): "Mirror = every gear up to B".
23. The chain (E68c, L1401-1405): "A landing t = 2 B# k that is a twin pair lies in the window of every machine with sqrt(t) <= q < t - 1"; overlap condition "t(next) + 1 < (t - 1)^2".
24. Carry wall (E69, L1429-1435): "A landing at 2 M k inside (q, q^2] forces 2 M <= q^2, and every gear is at least 2, so the carried gears number at most log2(q^2)."
25. The certificate (E70, L1478-1494): chain with "each link as large as the chain condition allows - the largest twin centre below the square of the one before".
26. Multiplicative chain (E71, L1519-1536): flip about "the mirror whose product IS t / 2", candidates "t * j, j = 2, 3, 4, ..."; open statement "for every twin centre t, some j <= t - 3 has t * j a twin centre."
27. Enriching chain, greedy form (E72, L1565-1593): "at each step multiply by the smallest gear the landing does not yet carry, times whatever small factor is needed to land on a twin centre again."
28. Working multipliers (E73, L1618-1626): "every working j, not just the first".
29. Lucas certificate and Pratt tools (E74, L1652-1670): "a witness a of order p - 1 modulo p, checked by one square-and-multiply chain and one check per prime factor of p - 1"; generator gen_pratt.py.
30. Certificate-friendly chain (E75, L1708-1714): search "among the many admissible landings for one whose t - 2 breaks up under trial division into small factors and a certifiable cofactor".
31. Chen pair in the window (E77, L1749-1751): "a prime p in (q, q^2] whose partner p + 2 has at most two prime factors."
32. The bridge (E77, L1770-1777): "if fewer good numbers lie below q than below q^2, then a good number lies inside (q, q^2] - for any decidable property."
33. The four stops, the single lever, the four requirements (E78, L1799-1834): stops = silence costs the primorial; composition intersects; the trade; pigeonhole ends at the free-regime cut. Lever: "the machine's only lever on a gear is divisibility."
34. Structured landings (E78, L1816-1818): "landings of the form 2^a 3^b - maximal algebraic structure, two gears carried".
35. Naming open by divisibility and by congruence (E79, L1857-1867).
36. Run bound, paired Jacobsthal j2 (E80, L1881-1885): "the longest run of columns in which none escapes every gear of a primorial".
37. Class statement (E81, L1922-1925): "Every mechanism the machine has names a column by a residue class."
38. Alignment at infinity, `WindowStatement` (E82, L1957-1978): "for every machine q, some column in (q, q^2] is open to the gears up to q."
39. Number systems with an infinite or top element (E83 L1995-2015; E84 L2032-2044; E85 L2066-2086): extended reals, profinite integers, hyperintegers, projective line, ordinals, surreals, wheel algebras.
40. One against two (E86, L2110): "a gear strikes ONE class of a single number, and TWO classes of a pair."
41. Free configuration against rigid configuration (E87, L2138-2141, L2158-2164): free = "each gear's classes are chosen independently of the rest"; rigid = "the one the integers actually take".
42. D(q) (E88, L2222-2223, L2241-2242): "the distance from q to the first twin above it".
43. Exact cover search (E89, L2263-2266): "can two classes per gear, chosen freely, cover every column of (q, q^2]?"
44. Poison machines (E89, L2282-2284): "q just below a multiple of a primorial, where the numbers k P# - j for small j carry small factors".
45. The machine's worst stretches (E89, L2293-2296): "a longest run of struck columns - the paired Jacobsthal length of that gear set, in the machine's units".
46. Failure condition at a cut (E90, L2324-2335): "a failure needs the gears in (P, q] to strike EVERY survivor"; required property "a strong positive correlation between where the big gears strike and where the small gears leave gaps".
47. The reduction to higher:g (E91, L2385-2388): "a block is exactly the union over g of the kills of higher:g (composites whose smallest gear is g) covering every column."
48. Pair interaction and lone killer (E92, L2440-2446, L2470-2473): both-struck columns against "the product of each gear's own measured kill rate on those survivors"; a square is a lone killer "exactly when g^2 - 2 is composite".
49. Triple and quadruple baselines (E93 L2492-2499; E94 L2535-2539): "the pairwise-consistent baseline, built from the three measured pair overlaps (Kirkwood's superposition)"; "the triple-consistent baseline (fourth-order superposition ...)".

### b. EXACT LAWS

Kernel (all stated "0 sorries" where the document says so):
1. `MirrorWalkInWindow`, `mirror_times_candidates` (L966-968; cited as round 56 at L1743).
2. `in_range_move`, `window_move`, `base_fits`, `stays_in_range` (round 56) and `keeping_move_free` (round 57) (L1239-1240).
3. proofs/MirrorWalkTheorem.lean round 59: `Handover`, `construction_twin`, `window_statement_of_stepOpen` (L1146-1151).
4. proofs/OneFlipLocator.lean round 60: `oneFlip`, `OneFlipOpen`, `oneflip_twin`, `window_statement_of_oneflip` (L1211-1224).
5. OneFlipLocator.lean round 61 (entry 66 form, replaced): `strike_iff_scaled`, `oneflip_teeth`, `oneflip_members` (L1260-1262).
6. OneFlipLocator.lean round 62: "`oneFlip` corrected to 2 g k d, `oneFlip_members`, `strike_iff_scaled`, `oneflip_teeth`, `mirror_gear_never_strikes`" (L1331-1333); measured "0 mismatches against division at q = 1000 and 5000, all gears, k = 1..80" (L1322-1323).
7. proofs/MirrorWalkChain.lean round 63: `chain_covers`, `window_statement_of_chain` (L1401-1405).
8. proofs/MirrorWalkCarry.lean round 64: `two_pow_card_le`, `carried_le_log`, `mirror_in_window_carries_le`, `uncarried_card` (L1431-1435).
9. proofs/MirrorWalkCertificate.lean round 65: `window_statement_below`, "every machine q with 11 <= q <= 128845108 has a twin prime pair inside its window (q, q^2]" (L1496-1500); `chain_covers_upto`, `window_statement_upto` (L1502-1504).
10. `mult_chain_window`, MirrorWalkChain.lean round 66 (L1529-1532).
11. `landing_gear_never_strikes`, `mult_carried_monotone`, round 67 (L1567-1571).
12. proofs/PrattTools.lean round 69: `cast_pow_eq_one_iff`, `sq_of`, `sq_mul_of`, `ne_one_of_mod` (L1657-1661); proofs/PrattCertificates.lean (L1668-1670).
13. `window_statement_below` extended: "11 <= q <= 16601062113221680" (L1676-1678); then six links, "11 <= q <= 275595263287044304869593048464768" (L1695-1702; "round 70" at L1763).
14. `keeping_move_free_sharp`, proofs/MirrorWalkSettleFree.lean round 71, "PROVED by decision procedure" (L1722-1726).
15. `small_gear_uncarried`, `free_regime_unreachable`, MirrorWalkCarry.lean round 71 (L1728-1733).
16. `gcdL_dvd_combo`, round 55 (cited L1742, L1806).
17. proofs/WindowFromCount.lean round 72: `exists_in_window_of_count`, `chen_window_of_count`, `chenPair_of_twin` (L1770-1777).
18. `silence_costs_primorial`, `primorial_le_of_silence`, MirrorWalkCarry.lean round 73 (L1800-1803).
19. proofs/LandingForms.lean round 74: `perfect_power_landing` ("the only landing that is a perfect power is 4, the pair (3, 5)"), `three_dvd_two_pow_add_one`, `not_prime_of_pow` (L1847-1855).
20. `openness_periodic`, MirrorWalkCarry.lean (L1864-1866; "round 74" at L1924).
21. proofs/JacobsthalWindow.lean round 75: `window_of_column_gap`, `window_statement_of_gap_law` (L1887-1892).
22. proofs/ClassIndistinguishable.lean round 76: `class_has_closed_column`, `no_class_of_twins` (L1928-1933).
23. proofs/AlignmentLimit.lean round 77: `open_columns_for_any_gears`, `no_column_open_to_all_gears`, definition `WindowStatement` (L1962-1976); `aligned_neighbour_factor` (L2012-2015); round 78 `gears_above_every_bound` (L2046-2048); round 79 `zero_not_invertible` (L2082-2084); round 80 `window_has_prime` (L2103-2105).
24. `top_gear_cofactor`, proofs/FailureConditions.lean round 84 (L2353-2356).
25. proofs/FieldBlocking.lean round 85: `square_is_upper_member` (L2397-2399), `lower_on_survivor_is_power` (L2402-2404); round 86 `square_lone_killer_iff` (L2470-2472).
26. Cited without being the subject: `mexS_le`, `mexT_le` ("the THREE-residue twin-candidate walk") (L2114-2116, L2186-2188); "no kernel lemma carries that exact single-tooth form".

Stated by argument in the text (no kernel name given at the place stated):
27. Family misses L's own class mod h for every h > K (E47, L944-948); measured mod 5 at 76 of 76 machines 400 to 900.
28. Extra strides: "The factor A cancels" (E54, L1048-1054).
29. Best cut over all orders "is the largest n with the n-th largest gear above 2n" (E55, L1061-1064).
30. Exclusion bound "12 g prod(U) <= q^2" (E56, L1076-1078).
31. Tooth pair "fixed by h and the stride alone, the same for every column" (E57, L1089-1091).
32. Multiplicative chain condition: "t j + 1 < (t - 1)^2 whenever j <= t - 3" (E71, L1525-1527).
33. Total kill impossible: uncovered density "the product of (1 - 2/h) over the gears, which is positive" (E87, L2132-2134).
34. multiples field takes "its share 2/g of that set up to at most 2R strays" (E91, L2390-2395).
35. Project ladder, cited: "j2(p_n#) << p_n^(4.266+eps) by the fundamental lemma" (E80, L1894-1896).

Measured (range and exceptions as stated):
36. Free-regime reach, K = n: q = 1000 "117 of 166 (70.5%)", 10^4 "940 of 1227 (76.6%)", 10^5 "7778 of 9590 (81.1%)", 10^6 "66148 of 78496 (84.3%)" (L903-906).
37. Walk with K = (ln q)^2: "twin landings 145 of 145" machines 29 to 900 (L993-994) and "85 of 85 machines 901 to 1500" (L1004-1005). With K = (ln q)^2 / 4 it "fails at 15 of 145" (L990-992).
38. Every tail step has an open candidate "at all 79 machines" 200 to 700 (L1020-1023).
39. Tail first step is step 0 "at all 108 machines" 200 to 900 and at all 42 machines 901 to 1200: "150 machines in all, no exception" (L1130-1142).
40. Mirror {2,3,5}: "Every machine from 11 to 20011 has an open column"; "the fewest is 1 (at q = 11)" (L1346-1347).
41. Primorial-mirror landings B = 5 to 127: "All 28 consecutive pairs satisfy the chain condition, so these 29 landings cover every machine from 8 to 4.8 x 10^49" (L1407-1413).
42. Multiplicative step: "Over every twin centre from 12 to 20000 (340 landings) the smallest such j is 2 to 96, mean 15.2" (L1538-1540); sampled by size to 1e8 (L1542-1548).
43. Working multipliers, "all 80 twin centres from 12 to 3000": "No landing has none." (L1620-1628).
44. D(q) over "Every machine to 10^7 (664,575 of them)": "largest distance: 1722 at q = 9923987"; "largest against (ln q)^2: 7.79 at q = 850349" (L2222-2227).
45. Exact search: "no free configuration covers" at q = 11, 13, 17, 19, 23 (L2268-2273).
46. Rigid longest runs, gears 5..P: P = 7, 11, 13, 17, 19, 23 give 4, 6, 10, 17, 24, 33 columns (L2298-2304).

### c. UNEXPLAINED REGULARITIES

1. Covered fraction "rises towards 1 like ln q / (ln q + 2)" (L902-907): measured 70.5 / 76.6 / 81.1 / 84.3% against "law" 77.5 / 82.2 / 85.2 / 87.4%; the law is stated, not derived, in this range.
2. Last stride: "Some choice of stride gives StepOpen at all 90 machines; each fixed stride works at 87 to 90 of 90; and the smallest working period over the choices is at most 4 at every machine" (L932-934).
3. Scaled family: "open candidates min 2 to 3 and mean 9.3 to 10.4 at every q, no draw with none" (L980-981); "the margin is flat in q" (L983).
4. K = (ln q)^2: no step lacking a keeping move at 145 + 85 machines (L993-994, L1004-1005).
5. Every tail step carries an open candidate at 79 of 79 machines (L1020-1023).
6. Handover margin "flat in q at about five open candidates" (L1041); 2 of 40 draws with none at q = 5000 (L1038).
7. The walk "can finish at the tail's very first step, every time" - 150 machines, no exception (L1131-1142); the text attributes it to the lookahead ("the lookahead removes the remaining risk", L1134).
8. One-flip margin "follows the number of candidates, not their arrangement" (L1199-1203); "The first open candidate is always at a small period (k = 10 to 19 at these sizes)" (L1204-1205).
9. Mirror {2,3,5}: "the first open period sits 0 to 27 past the window's start, mean 4.7" (L1346-1347); to two million the offset is "measured at 0 to 34 over that whole range" (L1349-1359).
10. Killer census: "the kills are almost all products:2 and products:3, and the smallest gear is nearly always a single power (higher1, not higher) of a gear just above the mirror" (L1382-1383).
11. Chain slack: "at B = 11 the period could have been 38 instead of 2, at B = 17 31796 instead of 4, at B = 23 1.2 x 10^8 instead of 2" (L1413-1415).
12. Certificate links: "Each was found within a few hundred columns of the square - the deepest search was 49508 columns at the last link" (L1493-1494).
13. Multiplicative chain: smallest j "30 or less in 89% of cases. The largest j used is 0.66% of the allowance" (L1539-1540); "The multiplier grows slowly (mean 12 to 92 across five decades)" (L1550).
14. Greedy chain: "The extra factor m stayed under 700 at every step" over 21 steps (L1605-1607).
15. Working multipliers: "the share of the allowance settles near 5 or 6 percent" (L1630-1631); "Between 58 and 100 percent of the working multipliers share a gear with the landing" (L1633; the text says this is "what the carrying rule predicts").
16. Longest struck run in the window "tracks (ln q)^2 rather than any power of q": ratio 1.60, 3.41, 3.95, 5.04, 4.34 at q = 101 to 2003 (L1903-1912).
17. Rigid against free: "the machine's own teeth leave about twice as much room as the best arrangement greedy finds" (L2153-2154); "about half as efficient at killing twins as an independently chosen one, at every size tested" (L2179-2180).
18. Annealed adversary "still never reaches zero, at any size, even though the sum of 2/h exceeds 1 everywhere" (L2215-2217).
19. Record D(q): "The worst distances grow like (ln q)^2 with a constant below 8" (L2230); power fit "D about 0.17 (ln q)^3.4" (L2252).
20. Exact search: for q up to 19 (and 23 in the table) no free configuration covers, "a fact about two classes per prime and the window's length, verified exhaustively" (L2276-2279).
21. Share of survivors struck by large gears: ratio to independence 0.81, 1.11, 1.03, 1.01 at q = 5003, "the same pattern at q = 1009 and 2003" (L2341-2347); "the top-cut ratio is flat at 0.8 from 1009 to 5003" (L2365-2366). The text gives `top_gear_cofactor` as the reason for the direction and says "The count it implies is not tight enough to forbid failure on its own" (L2357-2358).
22. higher:g on survivors: "Below sqrt q the field takes its share to three decimal places" (L2422-2423).
23. "For g above q^(2/3) every kill's cofactor is 1 or a prime (sampled, no exception)" (L2424-2425; attributed to `top_gear_cofactor`).
24. Pairs: with a gear below sqrt q "overlap exactly as independence says, to four decimal places" (L2457-2458); two large gears overlap "11 percent LESS than independence" (0.882 at q = 1009, 0.889 at q = 2003; L2451, L2455), "flat from q = 1009 to 2003" (L2465). The pattern "g2 p' - g1 p = 2 in primes" is named (L2463-2464); the 11 percent figure itself is not derived.
25. Lone-killer squares: "45 of 158 squares at q = 1009 and 75 of 290 at q = 2003" (L2473).
26. Triples: all-small 1.000; "two large gears: 1.02 to 1.03, a slight EXCESS of overlap" (L2515-2516).
27. Quadruples: "four large fields strike a common survivor column about once per machine" (L2565-2567).

### d. OWNER'S WORDS

The document reports the owner's input in paraphrase, not in direct quotation. Each item below quotes the document's sentence.

1. L1686: "Answer to the question of whether the sixth link can be run on this machine: yes, and it is done." Followed through: six links certified, `window_statement_below` to 2.76 x 10^32 (L1688-1704).
2. L1718-1719: "Taking the recommendation of the last exchange - leave the certificate at six links, spend the effort on the step". (The document does not say whose recommendation.) Followed: entry 76 proves `keeping_move_free_sharp`, `free_regime_unreachable`; the certificate is not extended again in this stretch.
3. L1749-1751: "Following the decision to aim at the weakest statement of the window's shape that known methods can support: a Chen pair in every window". (Decision not attributed.) Followed: literature position, WindowFromCount.lean bridge, Chen measurement; outcome "what is missing is not room but an effective bound" (L1792).
4. L1796-1797: "Asked to look at the reasons for failure, name the machine features behind them, and say how to use that." Followed: research/proof/failure_anatomy.md, four stops, single lever, four requirements (L1799-1838).
5. L1957-1960: "The owner's observation: home is open because at 0 every gear sits at residue 0, and the two neighbours are the one place no gear can reach - a gear striking them would divide 1. Carried to the limit: the primorial of all gears would put every gear at 0 at once, so its neighbours would be open to everything, hence a twin." Followed: AlignmentLimit.lean; "Two of the three steps are true" (L1962); "the quantifiers do not commute" (L1973-1974); "the intuition is sound and it is the reason the construction works at all; what it cannot do is close the gap" (L1986-1987).
6. L1992-1993: "The follow-up question: if infinity were treated as a number, would the alignment argument be true?" Followed: entry 83, answer "none of them makes it true for free"; `aligned_neighbour_factor`.
7. L2023-2027: "The owner's thought experiment: zero was accepted as a number and the negatives are the concept on its far side, so by the same standard admit a top number and a mirror side beyond it; then the neighbours of that top number would be open to every gear, with no new gears above it, and a twin would exist there. And the owner's own observation: that would also stop the positive integers, so the mirror-side member would not be a prime at all, and the conjecture would come out false." Followed: entry 84, "Both halves are right" (L2029); `gears_above_every_bound`; "the exercise decides the answer by choosing the axioms" (L2053).
8. L2062-2064: "The owner's point: zero also needed allowances - division by zero is undefined - and was adopted anyway; so infinity could be adopted as a number, with signed elements beyond it, and n/0 would become defined rather than undefined." Followed: entry 85, three systems listed, `zero_not_invertible`; "In no case does the twin statement become easier" (L2091).
9. L2096: "Asked what blocks proving that the machine generates primes infinitely." Followed: entry 86, "nothing does"; `window_has_prime`.
10. L2129-2130: "New exercise: instead of proving the machine works, look for what could stop it - a machine whose window has every twin slot killed." (Not attributed in the text.) Followed: entries 87 to 89.
11. L2158-2164: "(Correction of framing, on the owner's note: the comparison is not structure against arithmetic. The machine's structure IS the arithmetic of the actual residues, looked at a different way - the same object, manipulated differently. ...)" Followed: the entry restates the comparison as "rigidity against independence".
12. L2321-2322: "Asked to stop searching and instead say what properties a failure would need, then test whether those properties can exist in any state of the machine." Followed: entry 90, the failure property named and measured; `top_gear_cofactor`.
13. L2382-2383: "Asked whether any field, by the fields explorer's ids, can gain a member that enters a blocking state." Followed: entry 91, verdict per field.
14. L2439-2440: "The owner's framing: the fields are the many-body property split into distinct parts, so the next part is pairs." Followed: entries 92 (pairs), 93 (triples), 94 (quadruples).

### e. CLOSINGS

Classification key: (i) refuting instance in the repo's data; (ii) proved impossible inside the repo; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the text gives a reason that fits none of these cleanly, that is said.

1. Spacing route (L896-900): "It is also a density bound, not an exact statement, so it would not be admissible here in any case. Dropped." (iv), with data "at q = 503 it ends at step 36 of 94 against the free regime's 65" (i).
2. Collapsing the tail into one flip (L909-913): "would need the mirror to hold the primorial of about q/4, astronomically past q^2 (affordability)" (ii, cites affordability); "the residual is the twin statement on one progression, as entry 43 states" (iii).
3. Small gears carried in the base (L921-926): "'every step in the free regime' holds at 0 of 134 machines" (i); "Verdict: closed by the affordability limit, the same wall as the reach theorem" (ii).
4. Last-stride choice (L938-939): "Its content is unchanged: some column of a finite explicit set inside the window must be open to every gear, which is the window statement on that set." (iii)
5. Complete residue system (L949-954): "missing its own class is a loss, not a gain"; "no count leaves a survivor; the measured survivors ... come from the strikes overlapping, which is the twin statement's own content." (iv) and (iii)
6. Returning mirror (L963-965): "q = 1999 has 3 columns and none. Worse than the walk, and it is the descent of 2026-09-15 re-derived as an endgame." (i)
7. Extra strides (L1055-1057): "that overlap is the twin statement. This is the boundary of what this route proves, stated cleanly." (iii), after an argument in the text.
8. Visiting order (L1069-1072): "neither more strides nor a different order moves it"; "the largest prefix any pigeonhole argument can reach on this construction." Closed by the argument at L1061-1068; kernel form comes later (item 20).
9. Settle by exclusion (L1081-1085): "the trade lemma again"; "each buys the same amount and no more." (ii, cites the trade lemma)
10. Tail's fixed-shape pairs (L1097-1099): "it is not a count, but it is also not a mechanism that forces a gap, because the placements are exactly the column's residues, which the walk does not control." Reason given in words; no refuting instance and no kernel cite. Nearest class (iii).
11. Prefix choosing the handover residues (L1104-1113): "no machine reaches all 180" (i); "past q^2 by the trade lemma. So the placements stay given, not chosen" (ii).
12. The prefix as a route (L1179-1189): "(c) beats the full walk ... The prefix is not decorative, it is worse than the freedom it consumes." (i: 4.92 against 7.31 open candidates)
13. Entry 66's family (L1308-1320): "Entry 66 is wrong and this entry replaces it"; "with g = 5 its member 72 g k - 5 is always divisible by 5"; "All of entry 66's mirror comparison numbers are therefore void." (i)
14. Mirror {2,3} (L1344-1346): "collapses at q = 10007 and beyond ... the family has no candidate in range at all." (i)
15. One-flip family (L1364-1365): "the hypothesis is still that one of them is open, and that is still the window statement on one progression." (iii)
16. lower:g in the killer census (L1383-1384): "The largest-gear ids are scattered one or two each - lower:g carries no structure here." (i, from the census at q = 1009 and 100003)
17. The chain (L1423-1425): "this is still an existence statement about twins, so it is not a proof." (iii)
18. Carrying to reach the free regime (L1464-1468): "no mirror choice can reach the free regime: the mirror buys gears logarithmically and the window pays for them geometrically." (ii: `carried_le_log` and the others of round 64)
19. The certificate as progress on the open statement (L1510-1513): "It is not progress on the open statement ... the certificate's length grows like log log X, so no finite certificate closes it." Reason given in words; nearest class (iii).
20. Multiplicative chain (L1559-1561): "the rule still asserts twins exist, so it is a restatement of the open content in the machine's own terms, not a proof of it." (iii). Enriching chain (L1611-1612): "What each step still asserts is that such a multiplier exists, which is the open content". (iii)
21. Extending the certificate past six links (L1706-1714, L1718-1719): blocked because "that is a hard factorisation, not a slow one"; then "leave the certificate at six links". Dropped on a recommendation; the certificate-friendly search proposed at L1711-1714 is not run in this stretch. Nearest class (v), with the stated reason being the recommendation.
22. Pigeonhole route (L1735-1738): "the pigeonhole route is closed from both sides: its hypothesis is unreachable by any mirror, and where the hypothesis fails its conclusion can fail too." (ii: `free_regime_unreachable`, `keeping_move_free_sharp`; the witness is "the start 370", L1723-1725)
23. Forcing the step (L1740-1745): "has no forcing available from the mechanisms the machine has"; "Every construction of rounds 40 to 70 was a different arrangement of those four facts." (ii, cites four kernel names)
24. Analytic route (L1761-1768): "for the twin half there is no effective threshold to pair with a finite check"; "the gap between our certificate and their thresholds cannot be closed by computation." (iii, outside literature)
25. Fourth stop (L1810-1812): "each gear has exactly two teeth per candidate line - the dimension-2 sieve, which is also where parity stops the analytic route". (iii)
26. Structured landings (L1820-1825): "structured 38.4, control 15.2"; "Shape does not help, divisibility does." (i)
27. Counting strikes (L1828-1830): "not count strikes, since the live gears have divergent reciprocal sum and counting can only win through cancellation, which is the sieve, which is parity". (iv) and (iii)
28. Naming open by congruence (L1863-1877): "Same price, different mechanism"; the gears above the primorial's reach "have no naming mechanism at all in this machine." (ii: `openness_periodic`, `silence_costs_primorial`)
29. Run bound (L1896-1899, L1913-1914): "exponent 2 sits below Selberg's conjectural floor 2 kappa = 4 for dimension-2 sifting, so the missing factor is parity, not technique"; "the sifting limit says no sieve gives one." (iii)
30. Residue-class mechanisms (L1935-1953): "no statement of the form 'the columns of this class are twin columns' is ever true"; "the machine's own form of the parity obstruction"; "the position is complete and closed on every side". (ii: `class_has_closed_column`, `no_class_of_twins`), with the label "parity obstruction" (iii)
31. Alignment in the limit (L1970-1988): `no_column_open_to_all_gears` (ii); "at P = 7 the lower member is 209 = 11 x 19, and at P = 13 the upper is 30031 = 59 x 509" (i).
32. Infinity as a number (L1995-2019): "none of them makes it true for free"; "the nonstandard version is not easier, it is the same statement" (iii, outside systems); `aligned_neighbour_factor` (ii).
33. A top number (L2046-2054): `gears_above_every_bound` (ii); "it cannot be a route to a proof or a disproof." (iii)
34. n/0 as a number (L2081-2092): `zero_not_invertible` (ii); "In no case does the twin statement become easier, and in the only case where primality survives it becomes literally the same statement." (iii)
35. Pairs against single primes (L2122-2125): "What it cannot do is carry two members at once, and that is the same 1-against-2 that stops Chen at almost-primes, stops the Maynard-Tao line at 6 under the strongest hypotheses, and stops our run bound at exponent 4 instead of 2". (iii)
36. Constructing a counterexample (L2166-2178): "Covering a run of consecutive columns with two classes per gear is the extremal problem behind the paired Jacobsthal function"; "no amount of rearranging the gears settles it either way"; "a counterexample is not something one constructs but something one would have to find." (iii)
37. Hunt with prejudice (L2234-2239, L2313-2317): "The hunt has not found a crack, and it has found where the crack would have to be: ... the paired Jacobsthal question, at exponent 2." (iii), on the measured record 1722 at ten million.
38. Poison machines (L2286-2291): "worst: D = 684 at q = 223092827 ... The poison machines are ordinary". (i)
39. The cofactor count (L2357-2359): "The count it implies is not tight enough to forbid failure on its own, and counting is not the route". (iv)
40. The failure property (L2374-2378): "What is not on record is a proof that it is impossible at every q, and that proof would be the window statement." (iii)
41. Single fields (L2394-2435): multiples "cannot enter a blocking state" (argument, L2390-2395); squares (ii: `square_is_upper_member`); lower:g (ii: `lower_on_survivor_is_power`); products:j "answered by higher:g"; higher:g "takes its share of the survivors and no more" (measured ratios L2416-2422). "So no field, taken alone, has a member that can enter a blocking state." (L2430)
42. Pairs (L2483-2488): "No pair of fields can combine into a blocking state." Measured at q = 1009 and 2003 (6000 pairs per machine); squares by `square_lone_killer_iff`.
43. Triples (L2522-2525): "No triple of fields can combine into a blocking state." Measured, 20,000 triples per machine, q = 1009 and 2003.
44. Quadruples (L2569-2572): "No quadruple of fields can combine into a blocking state." Measured, 4000 quadruples per stratum; three- and four-large-gear rows flagged "below measurability" (L2554-2557).

### f. LOOSE ENDS

1. L1139: "Extension to machines 901 to 1600 running." Only 901 to 1200 (42 machines) is reported (L1141-1142); 1201 to 1600 is not reported in this stretch.
2. L1112-1113: "the tail's covering question is entered where the prefix leaves it." The settle walk is then set aside at entry 63.
3. L1245-1248: "the next line of attack is ... the gears that strike the family: which gears can strike how many of the (ln q)^3 columns, and whether their striking classes can be shown to miss one." Entries 66 to 68 take up the teeth law and killer census; the "shown to miss one" part is not reached.
4. L1300-1304 (in the voided entry 66): "The question that decides the open statement is whether the map h -> u_h can be shown to leave a k uncovered". Entry 67 restates the teeth as k = +-v but does not return to this question.
5. L1711-1714: the certificate-friendly chain, "the way to keep the certificate climbing". Not run (L1718-1719).
6. L1836-1838: "Requirement (3) is the one no route has met". Attempted in entries 79 to 81; ends at L1940-1944.
7. L2155-2156: "Both fractions fall slowly with q, which is what a proof would have to control."
8. L2180-2181: "That gap between the rigid configuration and the free one is where a proof would have to live."
9. L2192-2197: window's first column off by one in run_gap_window.py, adversarial_window.py, chen_window.py: "Not rewritten retroactively; recorded here."
10. L2218-2220: "Whether an exact search would find a cover at q = 29 ... is open and would be the next step". Entry 89 runs it to q = 23; at q = 29 (L2274): "still running in the background ... left to finish on its own". No result reported in this stretch.
11. L2377-2378: "What is not on record is a proof that it is impossible at every q".
12. L2424-2425: cofactor "1 or a prime (sampled, no exception)" for g above q^(2/3); sampled only.
13. L2518-2520: the pure three-body term for three large gears "sits on counts of 42 and 31 where the statistical noise is itself about 15 percent"; L2554-2557: quadruple rows "below measurability".

### g. CONSTRUCTION ARGUMENTS

1. Tail collapse (L907-911): the tail "always ends at the gears 5, 7, 11, ..., and those are exactly the gears whose teeth are dense on any candidate line. A single flip carrying the whole tail would need the mirror to hold the primorial of about q/4, astronomically past q^2 (affordability), so the tail cannot be collapsed into one step either." Stopped at L912-913.
2. Carried base (L917-921): "the base must satisfy 4 B q <= q^2, i.e. B <= q / 4, so the largest carried primorial is 30 at q = 503 and 210 at q = 997". Stopped at L925-926.
3. Family and its own class (L944-949): "the stride 12 g k is 2 g k mod 5, so k = 1..4 gives the four nonzero multiples and never returns to 0 mod 5". Stopped at L952-954.
4. Returning mirror (L960-962): "the landing must lie in the window, so 2T <= q^2: the inherited tail reaches only gear 13 ... and gear 17 ... beyond". Stopped at L964-965.
5. The trade (L966-970): "Every variant of the last eight entries has spent the window on one side or the other, and the product is fixed."
6. Extra strides (L1048-1057): "The factor A cancels: it multiplies candidates and strikes alike." Stopped at L1055-1057: "Below it a gear strikes more than one candidate per stride, the strikes must overlap for a survivor to remain, and that overlap is the twin statement."
7. Visiting order (L1061-1068): "a gear left unvisited is not in the memory, so it does not raise the minimum; it only delays its own settling, and every gear must be settled before the landing." Stopped at L1069-1072.
8. Exclusion (L1076-1082): "12 g prod(U) <= q^2 ... The rest cannot be kept at all." Stopped at L1083-1085.
9. Fixed-shape pairs (L1089-1096): "a survivor exists unless the pairs cover every candidate." Stopped at L1097-1099: "the placements are exactly the column's residues, which the walk does not control."
10. One step's arithmetic (L1106-1109): "their residues mod 5, 7, 11 run through at most K values of a single progression in each modulus". Stopped at L1110-1113.
11. Prefix does not carry (L1160-1162): "the candidates are new columns and those gears strike 22.5 of 75.8 - the prefix's work does not carry to the next line, as the trade lemma says it cannot." Stopped at L1166-1168.
12. Bigger mirror is worse (L1285-1290, inside the voided entry 66): "it carries more gear phases ... but its stride spaces the candidates further apart".
13. Symmetric teeth (L1325-1331): "the mirror's own gears are open along the whole family, and every other gear places its two teeth as mirror images about home." Stopped at L1364-1365.
14. Fixed landing serving many machines (L1397-1399, L1417-1421): "once 2 B# exceeds q, the window starts at k = 1 and the first open period no longer depends on the machine at all"; "The mirror switches off every gear up to B by construction". Stopped at L1423-1425.
15. Carry wall (L1429-1430, L1464-1468): "Each gear carried divides the periods by that gear and removes exactly one gear from the dodge list." Stopped at L1473-1474: "The wall says the landing cannot be forced by carrying; the chain says it does not have to be forced often."
16. Multiplicative chain (L1519-1527): "by the teeth law no gear dividing t / 2 can strike any of them"; "the bands overlap by construction". Stopped at L1559-1561.
17. Enriching (L1587-1590): "a gear h that does not divide t forbids the two classes j = +-t^{-1} mod h, and the smaller h is, the larger a share of the multipliers it takes." Stopped at L1611-1614.
18. What the machine cannot do (L1722-1745). Stopped at L1740-1745.
19. Four stops and one lever (L1799-1825): "A gear either divides the landing and is silent forever, or is live and strikes two classes." Stopped at L1836-1838.
20. Naming (L1857-1871): "Both levers are bounded by the primorial against a quadratic window, so both reach only the gears up to about 2 log2 q." Stopped at L1873-1877: "That is the hole".
21. Classes (L1922-1938): "possible because 6M is invertible modulo p". Stopped at L1940-1944: "The twin columns inside a class are picked out by something the residues do not see."
22. Alignment (L1957-1978): "the quantifiers do not commute". Stopped at L1986-1988: "closing it would need the alignment to hold for a gear set that grows with the number it is aligning"; and L2017-2019: "it applies only below B squared. That is the window".
23. Top number (L2050-2054): "If the positives stop at the top number, the successor axiom fails, and the successor axiom is what generates the gears whose alignment the argument was using."
24. One against two (L2099-2125): "Euclid IS the alignment argument." Stopped at L2122-2125.
25. Total kill (L2132-2136): "The uncovered set is never empty; it is a union of classes modulo the primorial. So any counterexample must be LOCAL". Stopped at L2135-2136: "which is exactly the run-length question of entry 80."
26. Poison machines (L2289-2291): "the neighbourhood of a primorial multiple is where small gears are AT zero, which is the opposite of dangerous."
27. Failure at a cut (L2324-2335, L2351-2359, L2370-2372): "a large gear h has about q^2 / (6h) strikes to place and the survivor set is spread evenly over its h classes, so its best class beats its average class by a vanishing margin as q grows." Stopped at L2374-2378.
28. Field by field (L2385-2432). Stopped at L2433-2435: "What a block would need is not a field with a special member but the fields' shares failing to overlap ... and that is not a property any single field can carry."
29. Large-pair avoidance (L2461-2468): "the coincidence is a solution of g2 p' - g1 p = 2 in primes." Stopped at L2466-2468: "it acts on the overlap term ... negligible against the survivors themselves."

## Stretch 2: lines 2581-4043 (entries 95 to 138, end of file)

### a. OBJECTS

1. The five many-body interactions (E95, L2587-2616): "A body is a gear; an interaction among gears is a relation between where their teeth fall". Listed: member coprimality; stacking bounded by size; joint strikes are one class; truncation ("a joint class appears in it a whole number of times, one more or one fewer than its share"); the cofactor recursion.
2. Adversarial residue vector (E95 L2628-2630; E96 L2642-2649): "For each gear h it fixes ONE number: the offset of the window's start from the gear's first tooth"; "the vector has one free entry per gear, the shift, with the tooth pair rigid".
3. Killing condition (E96, L2651-2652): "every offset t in the window's length is congruent to c_h or to c_h + inv(3) modulo some gear h."
4. The identity open = main + signed strays (E96, L2659-2664): "Legendre's identity over the tuples, exact, not an estimate", main = "W times the product of (1 - 2/h)".
5. Exact shift search (E96, L2670-2673): "moves only the shift, with the pair rigid".
6. Pure powers as members (E97, L2700-2715): a higher power "sits in three of the explorer's fields at once - `higher:g` ... `lower:g` ... and `products:k`".
7. The owner's five-step argument (E98, L2736-2757), ending "no finite set of gears above 3 kills every twin slot."
8. The stretch and the stretch rule (E99, L2776-2787): "the new stretch (p^2, q^2] is the only place the new gear could matter"; "a gear to come can do exactly one thing in the stretch it opens: close the column of its own square."
9. The conjecture in stretch form (E99, L2811-2814): "for every consecutive pair of gears p < q, the gears up to p leave an open column in (p^2, q^2] other than the square's."
10. Square-residue adversary (E100, L2822-2825): "the start column is (r^2 + 5) inv(6) modulo h ... The adversary at a stretch therefore chooses a SQUARE residue per gear, one of (h-1)/2 values, not one of h."
11. p's own vector and the killer set K_p (E100 L2848-2851; E101 L2898-2903): "it is (p mod h) for h up to p, one point of the space, fixed by p"; "p is a killer exactly when its own class lies in K_p."
12. Prime-compatible killer (E101, L2883-2885): a killer vector with no zero residue below p.
13. The rule set 1 to 6 and the location law (E102, L2939-2959): "a gear h strikes the member p^2 + a only if -a is a square modulo h".
14. The seventh rule (E102, L2978-2980): "a relation among the residues of one prime, p, against its own gears, holding for every p, strong enough to exclude the killer classes of its stretch."
15. Dead stretch, dead run, chain of handovers (E103, L2993-3031).
16. Rough member form and plugs (E104, L3038-3070): a member above p^2 and below p^3 that no gear up to p strikes "is a prime, the square of a prime above p, or the product of two primes above p"; plugs = "the products of two primes above the base".
17. The four killer concepts and the plan (E105, L3085-3088): "killer residue vectors, two-prime products, multiplicative interleave, truncation strays"; research/proof/killer_attack_plan.md.
18. Plug law (E105, L3090-3097): in (p_2^2, p_3^2] a member the gears up to p_1 leave open and p_2 strikes "is p_2 k with k a prime at least p_3".
19. Killer lift scan (E105, L3099-3102): "the squares x^2 that start a run of L columns fully struck by the gears up to P".
20. Plug position from the gaps (E106, L3128-3134): offset "p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2)".
21. R(p) (E107, L3173-3175): "columns above p^2 to the first twin".
22. The owner's argument in four lines and the Survival lemma (E108, L3214-3231): "Survival: for every gear p with next gear q, some column strictly inside (p^2, q^2) escapes every gear up to p."
23. Straddling product and its square law (E108, L3241-3248): "(p - a)(p + b) = p^2 + (b - a) p - a b"; reaches offset o "only if (b - a)^2 - 4 o is a quadratic residue modulo p".
24. Program (a) base layer, (b) top layer, (c) the join (E108, L3250-3258).
25. The primorial family and the one fixed pattern (E109, L3264-3273): "the gears 7..p lay ONE fixed pattern on the t-line, and the machine p only selects the range [p^2/30, q^2/30] of it."
26. Exponent map (E110, L3322-3325): "a bound F(q) < C q^2 with C < 1/6 IS the twin prime conjecture and more; C >= 1/6 or any exponent in (2, 4.27) implies nothing parity-sensitive."
27. Upper ladder for j_2 (E110, L3326-3334) and the rigid tools: record rule, loaded record rule, position frontier, record frame (L3337-3342).
28. Window form and stretch form (E110, L3362-3367).
29. `SurvivalInf` (E111, L3390-3393): the weak form, "stretches above every bound survive".
30. Counter-machine M_G (E112, L3437-3438): "G = P_+ u (P_- \ W): every prime = +1 mod 6, and every prime = -1 mod 6 EXCEPT the lower members of twin prime pairs."
31. Admissibility test (E112, L3461-3465): "delete the open columns from the line and rerun the argument; if it still goes through, it is wrong".
32. Abstract machine (E113, L3481-3485): "A LINE is a multiplicative set of fold survivors (numbers = +-1 mod 6) containing 1. Its GEARS are its irreducibles ... its COLUMNS are the pairs (6j-1, 6j+1) with both members on the line."
33. The seven angles (E114, L3524-3529): "free-phase cover / run bound, rigid record tools, mechanics alone, analytic, chain, the pins' arithmetic, bilinear switching".
34. Two layers of a stretch, plug run, K(p) (E115, L3540-3549): B = q^(2/3); base layer "gears 5..B"; top layer "gears in (B, p]"; "A dead stretch is a plug run"; "K(p) = the longest plug run."
35. Single-gear killer (E117, L3621-3624).
36. Kill distance d(p) (E117 L3633-3636; E119 L3755-3757): "the least number of gears whose rigid pairs must be re-phased away from the real phase to strike every column of the stretch"; "the Hamming distance, in gears, from the window at p^2 to the nearest window of the same pattern that is fully struck."
37. F_shift(p) (E119, L3721-3723): "the longest run [0, L) that SOME assignment of shifts to the rigid tooth pairs of the gears 5..p strikes completely".
38. Record certificate (E121, L3782-3787): ILP shift vector turned "into a window position x by CRT".
39. Square class S_g (E122, L3832-3834): "S_g = {-(a^2 - 1) 6^-1 mod g}".
40. Twin ladder, rung, centre coordinates, canonical path (E126, L3898-3906): "its own stretch is the columns 6c^2 + j, |j| <= 2c-1, centred on P(P+2) = (P+1)^2 - 1".
41. Rung tree and DepthHyp (E128, L3930-3936): "children of a twin centre s are the twin centres strictly between (s-1)^2 and (s+1)^2"; "the tree has a node at every depth".
42. Leaf (E129, L3950-3953): "a twin-free interval of length 4 sqrt N on a square".
43. Conditional map: cube ladder, chain form, AlmostAll (E130 L3958-3966; E131 L3971-3975; E132 L3980-3982).
44. Product forest (E133, L3987-3989): "windows ((s-1)(t-1), (s+1)(t+1)) for twin centres s <= t".
45. Regions between consecutive prime squares (E134, L4000-4003).
46. Parity-twisted companion sets (E135, L4007-4009): "both members even Omega and composite; both odd Omega and composite".
47. The exact ledger and the dichotomy (E136, L4017-4021): "r = |R_61| - T_61 + X_61".
48. Free covering route, CoveringHyp (E137, L4027-4032).
49. Field proof draft (E138, L4038-4043): lemma chain "the square-root rule, the widening rule (later gears never reach back), the exact shapes of the five fields, the no-permanent-covering rule with its reach, and the one lemma to establish - the window is never painted over".

### b. EXACT LAWS

Kernel (stated "0 sorries"):
1. proofs/ManyBody.lean round 89: `no_gear_both_members`, `no_three_large_on_member`, `joint_strike_class` (L2590-2602); round 90: `teeth_separation`, "three times it is -1 modulo h" (L2645-2647).
2. proofs/FieldBlocking.lean round 91: `power_member_side` (L2710-2713).
3. proofs/AlignmentLimit.lean round 92: `open_run_lt_gear`, `open_run_after_alignment` (L2743-2749).
4. proofs/StretchRule.lean: round 93 `new_gear_only_square` (L2778-2781); round 97 `open_at_multiple_of_product` (L2997-2999); round 98 `rough_member_form` (L3038-3040); round 99 `plug_law` (L3090-3093); round 101 `kill_needs_run` (L3167-3169).
5. proofs/KillPositions.lean round 96: `strike_after_square_isSquare`, `square_neighbour_killers` ("only gears congruent to 1 or 7 modulo 8"), `next_lower_killers` ("only gears congruent to 1 modulo 4") (L2950-2957).
6. proofs/OwnerArgument.lean: round 102 `twins_unbounded_of_survival`, `product_kill_square_law` (L3220-3248); round 103 `survival_of_family` (L3267-3269); round 104 `SurvivalInf`, `survivalInf_iff_twins_unbounded`, `twin_of_surviving_stretch` (L3390-3395).
7. proofs/CounterMachine.lean round 106: `Line.SurvivalInf`, `Line.exists_gear_dvd`, `Line.gear_of_rough`, `Line.twin_of_surviving`, `real`, `real_gear_iff`, `real_column`, `real_survivalInf_iff`, `counter`, `counter_gear_iff`, `counter_never_survives`, `counter_not_survivalInf` (L3479-3503).
8. proofs/RigidShift.lean round 112: `window_realises_shift`, `shifted_pattern_is_window` (L3767-3773).
9. Twin ladder kernel (L3912-3919): TwinLadder.lean (`stretch_normal_form`, `members_of_column`, `twin_gear_strikes_centre_only`); LadderBase.lean (`open_in_every_block`, `card_open_ge`); TwinLadderTheorem.lean (`TwinCentre`, `Rung`, `LadderHyp`, `rung_gt`, `twinCentre_unbounded`, `twins_unbounded_of_ladder`, "NearTwinHyp -> LadderHyp"); LadderCertificate.lean + LadderPratt.lean (`canonical_ladder_six_rungs`, `twins_unbounded_of_ladder_above`, "the ladder hypothesis needed only for twin centres >= 10^47").
10. LadderDepth.lean `DepthHyp`; UniversalClearance.lean (L3934-3939); `two_strike_classes`, `parent_unique`, `leaf_is_sieve_data` (L3948-3951); "two composite-forcing identity families (kernel, TwinLadder.lean)" (L3939).
11. `RungPow`, `ChainHyp` (L3959-3962); proofs/LadderAlmostAll.lean "AlmostAll c delta eta -> ChainHyp -> twins unbounded" (L3970-3973); proofs/LadderShortInterval.lean (L3979-3981).
12. proofs/LadderProduct.lean: "LadderHyp -> ProductHyp -> twins unbounded with SixHyp -> ProductHyp" (L3990-3991).
13. proofs/LadderDichotomy.lean (L4019-4021).
14. proofs/LadderCovering.lean: "CoveringHyp -> window statement -> twins unbounded" (L4031-4032).
15. Cited from the record: kernel `loaded_record_rule`, "an iff" (L3338-3339); the record rule "kernel-checked at 17" (L3337-3338).

Stated by argument or cited as proved elsewhere:
16. Truncation "is the ONLY source of deviation between coincidence and share" (E95, L2606-2609), a "named mechanism".
17. F_shift(p) = F({5..p}) "by the Chinese remainder theorem" (E119, L3725-3728); kernel-backed "at its mechanism" (L3774).
18. Adjacent-stretch phase shift, "Exact": "-(q - p)(q + p) 6^-1 mod g" (E125, L3881-3883).
19. Fold-mechanic Lemma 2.1 (E112, L3450-3451): "step 8 holds on a section of M_G iff the removed set keeps a twin lower inside it; 0 mismatches over 7,309 sections to 10^7."
20. Cited (E110): "F(M) - 1 <= A072753, equal at {5,7} only and strictly below from {5,7,11} on" (L3335-3336); "h_2(P(z)) >= (1.349 + o(1)) z log z"; the layered Erdos-Rankin bound, "so any h_2 = O(z (log z)^a) forces a >= 3" (L3343-3345); position frontier "R_min >= 3L at 8375 cells, the mirror law at 88 of 88" (L3340).
21. Plug-law size condition "p_3^2 < p_2^3 holds for every consecutive pair from 5 on" (L3093).
22. Bilinear switching "an exact identity E = 2D + Q, not an inequality" (period_scale.md 3.10, cited L3528-3529).

Exact computations:
23. Rigid shift search, q = 11 to 37: "no residue vector kills" at all eight (L2675-2683).
24. Square-residue stretch search (L2828-2842): "some residue vector covers the stretch?" no at (5,7), (11,13), (13,17), (19,23), (23,29), (31,37); YES at (17,19), (29,31), (37,41), (41,43), (43,47), (47,53), (53,59), (59,61). Killer fractions (L2854-2859): 376 of 85,085 at 17; 0 at 19, 23, 31; 1,708,372 of 1,078,282,205 at 29; "p's own vector kills? no" in all five.
25. Prime-compatible killers: 0 at 17..19; 48,896 at 29..31 (L2888-2889).
26. Kill distance by ILP, "Every stretch 7 <= p <= 109, exact" (L3665-3695); "UNKILLABLE STRETCHES. At p = 7, 11, 13, 19, 23 and 31" (L3698-3700).
27. Single-gear killers, every p <= 3,000: "exactly two stretches have one - p = 17 ... and p = 41 ... and none from 43 to 3,000" (L3624-3626).
28. Rigid record ladder, struck runs: "1, 4, 6, 10, 17, 24, 33, 42, 57, 87, 90, 102, 117, 144, 160, 179 at p = 5..61; F(67) >= 209" (L3895-3896). F({5..53}) = 144 "NEW, certified" (L3803, L3807-3810); F({5..59}) = 160, "HiGHS proved 162 uncoverable ... and 161 uncoverable", certified in the addendum (L3845-3848, L3866-3869); F({5..61}) = 179, "180 and 181 proved uncoverable" (L3894-3895).
29. Square-class ILP against unrestricted, "every p from 7 to 83: the two answers agree at every p" (L3835-3837).

Measured:
30. Stretches: "all 666 consecutive-gear stretches below q = 5000. None is twin-free." (L2805-2806); "2260 consecutive-gear stretches ... none is twin-free" to 20000 (L2864-2865).
31. Sampled killer fraction at twin-gear stretches, 200,000 vectors each (L2905-2915).
32. Location law on machines: "every actual killer lies in its eligible class" above 29^2, 101^2, 1009^2 (L2961-2966).
33. Killer lift scan, x up to 2,000,000 (L3104-3109).
34. Plug shares over 2260 triples: 0.124 / 0.166 / 0.155 / 0.197 (L3136-3142).
35. R(p), "every prime to 200,000" (L3173-3190).
36. Run at the square against random positions, p = 1009 to 19997 (L3282-3290).
37. Two-layer census, 2,259 stretches: top layer plugs 0.645 (L3552-3553); independence law over 4,266,465 base-open columns, "every bucket within 1.5 sigma" and "within 1.0 sigma" (L3596-3601).
38. Pure powers in the window at q = 1009 and 5003 (L2719-2721).
39. Record windows in the square class: "4/12, 10/13, 4/14, 11/15, 8/16 gears (overall 0.529)" (L3876-3877).
40. Adjacent stretches to p = 20,000: detrended "r = -0.020 for p > 2,000" (L3885-3889).
41. Twin ladder rung "holds at all 8,168 twin lowers to 10^6" (L3900-3901).
42. Rung tree: "1, 2, 5, 182 and 2,619,059 nodes at depths 0 to 4" (L3931).
43. Region census: "among 3,398 regions between consecutive prime squares to 10^9 none is empty" (L4000-4001).
44. Index law to 10^7: "maximum 0.6885 (ln s)^2, geometric tail" (L4011-4012).

### c. UNEXPLAINED REGULARITIES

1. Rigid shift search: "The fewest uncovered columns any vector reaches GROWS with the machine - 6, 3, 7, 6, 8, 14, 14, 21" (L2686-2688).
2. No stretch is twin-free: 666 below 5000, 2260 to 20000; "The fewest twins in a stretch is 2"; "among the stretches with p above 10000 the fewest is 147, at p = 10427"; smallest ratio "0.0185, at p = 19139" (L2805-2809, L2864-2869).
3. "p's own vector is never among them" (L2861-2862); "the machine's own vector is never a killer" (L3702).
4. "From p = 37 on, every stretch tested has a killer in the residue space" (L2844).
5. Killer fraction "falls like exp(-c p / ln^2 p) with c between 2.1 and 2.5" (L2917); the text says this is "what covering about 2p/3 columns at an open density near 1/ln^2 p predicts" and records it "as a HEURISTIC".
6. Location law: "about half the gears are eligible (4 of 8, 11 to 15 of 24, 77 to 87 of 167)" (L2962-2963).
7. "the CONSECUTIVE product falls short of the non-consecutive ones by a further quarter: 0.124 against 0.155 to 0.166" (L3147-3148); named by the text as "the bias in the residues of consecutive primes (Lemke Oliver and Soundararajan, 2016)" (L3152-3153).
8. R(p): "The records R(p) sit between 2 and 5 times (ln p)^2 across the whole range" (L3188); "The largest share of a stretch ever covered from its square is 0.32, at p = 19" (L3186).
9. "The run at the square is an ordinary run of the pattern" (L3292-3294).
10. Rigid record below the free one: "87 against 117 at {5..37}" (L3335-3336).
11. Top layer "plugs 0.645 of the base-open columns from p ~ 1,000 on (0.629 at 10^2, 0.643 at 10^3, 0.647 at 10^4), stable" (L3552-3553); the text matches it to "the sieve's value (log B / log q^2)^2 e^(2 gamma) = 0.35" (L3554).
12. Independence of the layers "to within sampling error over four million columns" (L3602-3603).
13. Kill distance: "d = 0.33 to 0.67 of the twin count, 0.50 on average over the 20 killable stretches, with no drift from 37 to 109" (L3703-3705); a mechanism sentence is given, "about two twins per moved gear" (L3708-3711). Gears moved "always including the top gear or one near it in about half the cases" (L3705-3706).
14. Unkillable stretches at p = 7, 11, 13, 19, 23, 31 "by the pair shape and the lengths alone" (L3698-3700); entry 122 adds "(stretch longer than the record, entry 121)" (L3836-3837).
15. "F / (p ln p) rises from 0.3 at p = 13 to 0.69 at 53" (L3814); "the record grows by 15 to 27 per gear from 43 on" (L3858).
16. Twin ladder: rung holds at all 8,168 twin lowers; "the nearest twin at 6|j| < 20 (ln P)^2 and at least three twins per rung from P = 41" (L3900-3902); rough offsets "hold the rung's twin at index 4 on average (the lane's 1/delta^2 law), never beyond 23 to 10^5" (L3903-3904).
17. At fixed depth 61: "index 0.064 (ln s)^2 on average, max 0.598 (ln s)^2" (L3921-3922); to 10^7 "maximum 0.6885 (ln s)^2, geometric tail, cube envelope intact" (L4011-4012).
18. Rung-tree child counts "matching the generic 1.32 s/(ln s)^2 to 0.1% at depth 3 (mean 14,390 against 14,378)" (L3932-3933).
19. Canonical path "reaches a 417-digit twin lower in nine rungs", offsets "1, 4, 6, 77, 44, -829, 3605, 28145, -6965" (L3904-3906); tenth rung "j = -321,634" (L3947).
20. Product forest "has exactly three roots to 10^6" (L3989).
21. "The sub-Poisson spread of rung counts (0.82) is an interval property (control windows 0.79), falling with the window exponent (0.93 at x^0.3 to 0.74 at x^0.7)" (L3999-4000).
22. Region census: none empty of 3,398; "the gap-2 regions - the twin stretches - have the smallest counts and ratios" (L4000-4002).
23. A072753 "about 1.4 q ln q" is "below the q^2/6 columns of the window of q at every known q" (L4027-4029).
24. Adjacent stretches share "0 to 5 of them (2 at 1,207 of 2,259 stretches)" gears (L3883-3884).
25. Double plugs by one gear at both teeth ("509 x 12239 and 509 x 12241, 263 x 23687 and 263 x 23689 at p = 2477"); the text assigns them to "the self-feeding correspondence of research/proof/self_feeding.md, known" (L3592-3594).

### d. OWNER'S WORDS

The document reports the owner in paraphrase. Each item quotes the document's sentence.

1. L2584-2585: "Asked, with the reminder to use logic rather than counting: what many-body interactions exist that can kill the machine's ability to generate twins?" Followed: entry 95, five interactions, ManyBody.lean; ends at "can a small integer have an adversarial residue vector?" (L2628-2629).
2. L2639-2640: "Asked what the window's residue vector would need to contain, or how it would need to behave, to kill the machine." Followed: entry 96, `teeth_separation`, exact shift search to q = 37, "no such vector exists for any gear set up to 37" (L2694).
3. L2698: "Asked whether the field analysis (entries 91 to 94) forgot the perfect powers." Followed: entry 97, "Counted, yes; named, only the squares"; `power_member_side`.
4. L2732-2757: "The owner's argument that no gear set kills forever", five steps, each marked TRUE. Outcome: "the argument proves the infinite statement" (L2759); "What it does not reach is the window." (L2763)
5. L2773-2774: "Asked to name the properties a future gear would need to kill a twin slot, specifically, so the requirement can be checked against the machine's rules." Followed: entry 99, `new_gear_only_square`, the stretch form of the conjecture.
6. L2921-2922: "the owner's standing rule against counting proofs applies to it." (Applied to the Cramer-style heuristic of entry 101.)
7. L2935-2936: "The owner's redirection: not counts, structure - what set of rules could kill the machine's ability to continue, and are those rules achievable." Followed: entry 102, six rules, KillPositions.lean; answer "Do these rules forbid a dead stretch? No" (L2968).
8. L2982-2984: "If the owner's claim that a permanent kill is impossible given the mechanics is to be a theorem, that seventh rule is the theorem, and it is not among the six." Later: entries 112-113 state the claim's line 3 "does not follow from the mechanics of striking" (L3509-3510).
9. L3035-3036: "Asked how the gears up to subsequent primes would kill adjacent stretches, given that their kill zones are predictable and interleave with the lower gears' slip and congruence." Followed: entry 104 (`rough_member_form`; "the interleave points the owner describes", L3050); entry 106 (closed on a conjectural distribution law); entries 115-116 ("The owner's interleave ... has no visible structure at the stretch", L3607-3608); entry 125 ("the owner's adjacent-stretch interaction is exactly the shared gears, and it carries no twin information", L3889-3890).
10. L3212-3218: "The owner's argument as the spine of the proof", four lines: "1. the machine always generates twin gaps; 2. sometimes a gap is blocked; 3. no mechanic of the machine blocks the gaps permanently; 4. therefore the machine generates twins without end." Followed: OwnerArgument.lean; lines 1, 2 proved, 4 proved from 3; line 3 named Survival (L3228-3235); entry 111 "it IS the conjecture" (L3401); entries 112-113 "TRUE of the mechanics and FALSE as a conclusion on M_G" (L3454-3455).
11. L3318: "The owner is right that most of the ground under the survival lemma was covered earlier." Followed: entry 110 gathers the record; its program is withdrawn in entry 111.
12. L3369-3370: "The owner's thesis that the mechanism is everything therefore has an exact statement: the survival lemma is provable, if at all, only from the rigid configuration".
13. L3433-3434: "the record's own test of the owner's claim, made on 2026-09-11 and not cited in the rounds since".
14. L3536-3537: "Branch opened from the owner's interleave claim (the kill zones of the primes are predictable and interleave with the lower gears)". Followed: entries 115 and 116.
15. L3566: "That is the owner's 'each kills once' made exact for a plug run".
16. L4030: "the owner's window statement from a covering bound alone".
17. L4038-4039: "At the owner's direction the argument 'the machine always produces twin slots and no larger machine can kill them' is written as a lemma chain (research/proof/field_proof_draft.md)". Outcome inside this range: the chain is listed and "Next: an exact statement for two rows (E2)" (L4043); the file ends there.

### e. CLOSINGS

1. Many-body interactions (L2618-2635): "None can coordinate gears across a window"; "There is no such relation." (ii for the kernel interactions), residual "open in general as the exponent-2 question of entry 80" (iii).
2. Rigid shift search at q = 41 (L2688-2690): "would need about a day in Python and was stopped". Dropped for cost.
3. Pure powers (L2726-2730): "Nothing about them changes any verdict" (ii: `power_member_side`, `lower_on_survivor_is_power`).
4. The owner's five-step argument at the window (L2763-2769): "that multiple is the product of all its gears, far beyond q^2 (the carry wall, `silence_costs_primorial`)" (ii).
5. Shape of the constraint (L2844-2846): "So the protection of a stretch is NOT in the shape of the constraint." (i: YES rows at 17-19, 29-31, 37-41 on)
6. Structural exclusion of killers (L2891-2896, L2929-2931): holds at 17..19 ("prime-compatible killers: 0"); "it does not persist at 29..31" (i: 48,896 prime-compatible killers).
7. Rarity of killers (L2919-2925): "it is not a proof and the owner's standing rule against counting proofs applies to it"; "Not that killers are rare - they are, and that is a count" (iv).
8. The six rules as a ban on a dead stretch (L2968-2976): "No ... they obey rules 1 to 6 in full, and they cover the stretch." (i)
9. Infinite dead run (L3027-3031): "the infinite chain of them is exactly the negation of the twin prime conjecture." (iii)
10. Concept 2 (L3096-3097, L3120): "Concept 2 is closed into 3 by the plug law." (ii)
11. Concept 3 (L3152-3163): "its origin is not a rule of the machine: it is a conjectural distribution law about primes, the same family of statements as the twin conjecture itself"; "Concept 3 closed, per the plan's stop criterion." (iii, outside names Lemke Oliver and Soundararajan, Hardy-Littlewood)
12. Concept 1 (L3192-3198): "A bound R(p) < stretch(p) is the window statement for that stretch; proving it is the conjecture. Concept 1 is closed per the plan" (iii), on measured R(p).
13. Concept 4 (L3200): "was the accounting of the other three and is closed with them." No further reason given; nearest class (v).
14. The plan (L3202-3210): "No machine rule forces a kill, no machine rule forbids one".
15. Location law as protection (L3292-3296): "the location law ... is not what protects the stretch" (i: table L3282-3290).
16. Runs of the fixed pattern (L3311-3314): "which is the paired Jacobsthal question, in the machine's own units" (iii).
17. Free-phase arguments for the stretch (L3350-3360): "in the free model the stretch-level survival is FALSE asymptotically"; "no argument that treats the gears' phases as free can prove the survival lemma at the stretch" (ii, cites the project's layered Erdos-Rankin theorem).
18. Window form (L3362-3366): "where parity stops them at 4.266 against 2"; "blocked by parity for sieves" (iii).
19. Record frame, cited (L3340-3342): "DEAD as a route: one corridor, one word, size-two frame set and any nameable break decider all refuted"; "No location rule for the gap exists on the record".
20. Loaded record rule's corollary (L3379): "F_top(G) <= Lcap(G) is the counting bound and too weak." (iv)
21. Entry 110's program (L3408-3417): "WITHDRAWN ... every gear up to p is core and the tail is empty; the rule reduces to 'the core's uncovered set is nonempty', which is the survival statement itself"; "No route there." Closed by an argument in the text.
22. Line 3 of the owner's argument (L3400-3401): "it IS the conjecture" (ii: `survivalInf_iff_twins_unbounded`; and iii).
23. Further reformulations (L3421-3429): "no further reformulation of the conjecture into a survival, run, record, or covering statement can lower its weight"; "The chain reproduces the problem at every twin; it does not lower its weight." (iii)
24. Mechanics alone (L3453-3459, L3505-3514): "does not follow from the mechanics of striking; on the counter line the same mechanics block every stretch forever." (ii: CounterMachine.lean; i: "[49, 2809): 85 columns, 0 twin gear pairs")
25. Rediscovering mechanics (L3471-3472): "Rounds that rediscover a mechanic of striking cannot progress; the record has closed that direction twice".
26. Seven angles (L3524-3532): "each closed on record"; "nothing on record is such a use."
27. Two pre-registered predictions (L3552-3560): killed fraction 5/9 "REFUTED: the top layer plugs 0.645"; K(p) bound "REFUTED at p = 433 (21 against 13.8)" (i).
28. Clustering of plugs (L3587-3591): "The measured 32 is BELOW it. There is no clustering; the claim is withdrawn." (i)
29. The interleave at the stretch (L3607-3615): "has no visible structure at the stretch" (i: buckets within 1.5 and 1.0 sigma); "it is the picture the parity barrier says cannot be turned into a proof by counting" (iii and iv).
30. One-gear pin protection (L3626-3631): "never one gear's from p = 43 on, for the plain reason that the twins of a stretch ... do not fit in two residue classes of any gear." (i: none from 43 to 3,000)
31. Capacity bound (L3654-3655): "gives only d >= 1 here and is not the mechanism." (iv)
32. Lower bound on d as a route (L3658-3660): "Its base case d(p) >= 1 is the survival of the stretch itself, so a lower bound on d is not a route to the conjecture" (iii).
33. Run length as protection (L3820-3821): "The survival of the stretch is never a matter of the pattern lacking a run long enough; from 37 on it has them" (i).
34. Location law in shift form (L3837-3841): "Closed: the location law is not where the stretch's survival lives." (i)
35. Node R5.d.i.b (L3876-3877): "DEAD in one line, as pre-registered." (i: 0.529, "no gear avoided by every record window")
36. Node R5.e (L3885-3890): "adjacent residuals are uncorrelated"; "it carries no twin information." (i)
37. Ladder audit (L3922-3924): "fitted constants and two wrong models withdrawn; min-gap and eligibility load nothing." No instance quoted in this document.
38. Offset selection (L3940-3942): "the conservation law ... shows offset selection cannot raise the expected rung count" (ii: `two_strike_classes`).
39. Contradiction route (L3950-3953): a leaf "violates no exact law, is untouched by every proved theorem".
40. Conditional map (L3964-3965): "nothing about primes alone reaches any form; almost-prime rungs exist unconditionally for large windows but do not iterate." (iii)
41. Route 3, near-gear confinement (L3991-3992): "refuted as stated and its corrected law is the difference-of-squares families again, so it is closed as a rediscovery." The refuting instance is not quoted here.
42. Inheritance (L3996-3998): "never how many - the local factor is identically 1, no slope on the smoothness of the offset" (i, measured by the lane).
43. Parity (L4005-4011): "Every exact law is parity-blind" (i, measured on the twisted sets; label parity).
44. Six-window attempt (L4022-4023): closes "under a per-gear discrepancy bound that provably cannot be summed in the square window." No cite given.
45. Free covering route (L4032-4034): "The open lemma is an Iwaniec-type bound with constant below 1/6; Iwaniec's constant is ineffective and nothing o(P^2) is known for any class count." (iii, outside literature)

### f. LOOSE ENDS

1. L2688-2690: "the exact frontier of the rigid search stands at 37 until the search is compiled."
2. L2928-2931: "nothing on record turns that into an exclusion. The 17..19 exclusion shows the shape such an argument would have".
3. L2978-2984: the seventh rule, "not among the six".
4. L3250-3258: program (a), (b), (c). Entry 109 says the steps were "run on the primorial family"; no result is reported for "(b) ... the residues d^2 - 4 o that occur for the differences d the stretch admits" or for "(c) ... a structural question about square residues modulo p and modulo the base gears".
5. L3373-3375: "one exact h_2(p_n#) beyond p_n = 73". (The other half, an exact rigid record at and beyond 59, is met in entries 123 and 126.)
6. L3467-3469, L3519-3520: "The pin at p = 29 ... the record found no general form of it." Entry 117 takes up "structure at the pins of single gears" and ends at L3657-3661.
7. L3761-3763: "the square's window is short enough to be killable in principle; and it is not killed".
8. L3827-3828: "No relation between the two sets is on record, and entries 105 and 109 measured none."
9. L3896: "F(67) >= 209", no exact value.
10. L3900-3901: "holds at all 8,168 twin lowers to 10^6 (run to 10^6 pending; to 200,000 done)"; L3920 then says "Measured: the rung at every twin lower to 10^6".
11. L3922-3923: "the depth-sqrt(s) supply is conditional on F(x) < 2x^2/3 (open)".
12. L3924-3926: "The open node in both vocabularies: every twin centre s has a twin among its first C (ln s)^2 61-rough offsets ...; weakest: a twin pair between P^2 and (P+2)^2."
13. L4003: "A formalist lane is putting RegionHyp -> LadderHyp -> WindowHyp into the kernel." No completion reported in this range.
14. L4017-4019: the covering attempt "locates the gap as an integer statement about the gears above s/3 (... 256 against 100 at s = 10,008)".
15. L4020-4021: the dichotomy's two hypotheses, "consecutive twin centres are never both leaves" and "no twin centre has exactly one rung"; their status is not stated here.
16. L4032-4034: "This is the one route on the tree whose obstruction is not parity."
17. L4043: "Next: an exact statement for two rows (E2)." The file ends here.
18. From stretch 1, still not reported by the end of the file: the free exact cover search at q = 29 (L2274) and the tail-step extension 1201 to 1600 (L1139).
19. Figures that differ between entries with no note: kill distance at p = 11 is "2" in entry 117 (L3640) and "none" in entry 118 (L3671); at p = 37 it is "5" (L3647) and "4" (L3678), while L3667 says "the search of entry 117 confirmed where it finished". Stretch 17..19 has "12" columns at L2832 and L2995, "11" at L3642 and L3673. The window of q = 23 has 87 columns at L2273 and 84 at L2680. Entry 118 cites "entry 105's threshold" for killability from p = 37 (L3701) and "killable from p = 17 (entry 105)" (L3714); the tables are in entry 100.

### g. CONSTRUCTION ARGUMENTS

1. Five interactions (L2587-2626): "A block would need a sixth kind of interaction: a relation between the residues of ONE integer ... There is no such relation. The residues of an integer below the joint period are free". Stopped at L2628-2635: "the machine's five interactions are silent on it because none of them looks at q itself."
2. The residue vector (L2642-2668): "the window's start can slide the pair but never open or close it"; "the truncation strays of every tuple ... would have to cancel a positive number that none of them sees." Stopped at L2665-2668, handed to exact search (L2692-2694).
3. The owner's five steps (L2736-2761): "after every common multiple the machine returns to the home configuration and the next smallest-gear-less-one steps are open." Stopped at L2763-2767: "What it does not reach is the window. The open run guaranteed by step 3 sits at the common multiple of the set ... far beyond q^2".
4. A gear to come (L2776-2787): "The 'gears to come' cannot kill a slot near N; the slot is decided by the gears up to sqrt N, all of which are present when the window reaches N. Nothing later touches it." Stopped at L2798-2803: "Does the machine forbid it? Not outright by the rules on record".
5. One realisable vector (L2848-2851): "p is the only prime with that gear set. So the residue vector at the stretch is not chosen". Stopped at L2873-2877.
6. A prime's own vector (L2883-2885, L2898-2903): "a killer vector that uses a zero residue below p can never be a prime's"; "Nothing links them except size". Stopped at L2926-2931: "The machine's rules supply exactly one property of that class - its lift is below every product of two gears - and nothing on record turns that into an exclusion."
7. The six rules (L2939-2959). Stopped at L2973-2976: "The rules constrain WHICH gears can act at each location; they do not constrain whether the one realisable configuration lands on a killer."; and L2986-2989.
8. Dead runs (L2997-3021): "no run of struck columns can span a full period"; "length is not what protects the stretch; POSITION is." Stopped at L3027-3031: "the machine's rules bound each link without forbidding the sequence."
9. Later gears kill only in pairs (L3038-3070): "across the stretches above p^2 the gears above p never kill singly." Stopped at L3077-3081: "exactly what no rule on record forces or forbids."
10. Plug law and lifts (L3090-3097, L3111-3117): "position permits".
11. Plug position (L3128-3134): "the plug is not free: it sits where the two gaps put it." Stopped at L3156-3158: "The machine's rules give the plug's position from the gaps and nothing about the partner's residues beyond CRT."
12. Dead stretch as a run from the square (L3167-3171). Stopped at L3192-3198.
13. The owner's four lines (L3214-3248). Stopped at L3233-3235: "every stretch measured satisfies it ...; no rule on record proves it for every p."
14. One fixed pattern (L3264-3276): "positions fixed by h alone, the same for every machine." Stopped at L3307-3314.
15. Free against rigid (L3350-3360). Stopped at L3370-3373: "What they give today are exact characterisations of F(M) and no bound of exponent below 2".
16. Core/tail split at the stretch (L3408-3417): "only the tail gears' ACTUAL positions matter, and those are the question."
17. Counter-machine and the admissibility test (L3437-3469): "The column (t, t + 2) of a twin lower t is not a column of M_G at all." Stopped at L3467-3469.
18. Independence in the kernel (L3505-3520): "The difference between the two lines is a single fact, `real_column`". Stopped at L3518-3520: "The record's only exhibited non-count use is the pin at p = 29 (which multiples exist), with no general form found."
19. Plug runs (L3566-3571): "every top gear above 1309 has its two teeth at least (g - 1)/3 > 436 columns apart (teeth_separation), so it can plug at most once inside the run". Stopped at L3581-3583, then L3609-3615.
20. Single gears and the distance (L3626-3631, L3650-3655): "the cheap gears are the expensive ones, and the distance grows with the twins." Stopped at L3657-3661.
21. Every shift vector is a window (L3725-3731): "The re-phasing adversary ... never leaves the machine: every rigid killer it finds is a real position of the real pattern, at some other window." Stopped at L3759-3763.
22. Record against stretch (L3814-3821). Stopped at L3824-3828: "the squares' positions are square residues. No relation between the two sets is on record".
23. Adjacent phases (L3881-3884): "adjacent stretches see identical phases at exactly the gears >= 5 dividing (q - p)(q + p)". Stopped at L3889-3890.
24. Conservation law (L3940-3942): "each gear strikes exactly two of every g consecutive offsets".
25. Inheritance (L3996-3998): "a rung inherits from its parent only which offset classes are struck (phase lock, universal clearance), never how many".
26. Parity (L4009-4011): "the only fact that separates the twins is that the members of a twin centre are prime (they strike only the centre)."
27. Free covering (L4029-4031): "Whenever that holds, the actual gears cannot strike every column of the window and the unstruck column is a twin by the square-root rule". Stopped at L4032-4034.
28. Field proof draft (L4038-4043): "the widening rule (later gears never reach back)"; "the one lemma to establish - the window is never painted over". Stopped at L4043.

---

# research/proof/manager_notes.md, lines 1-68 (whole file)

Title: "Manager notes toward the proof (2026-09-04)". L3: "Exact computations by the manager while the prover lanes run."

### a. OBJECTS

1. The budget inequality per step, decomposed on the top gear's two arcs (L6-12): "With a = 2 round(q'/6) (the short arc) and b = q' - a (the long arc), a + b = q'"; "F(M+q') - F(M) = [F_2(M) - F(M)] + [F(M+q') - F_2(M)]", labelled "join cost" and "extra-kill cost".
2. Budget slack per step (L14): "b - join cost".
3. One-class world (L18-20): "Ordinary Jacobsthal on primorials P_k (one killed residue per prime), full periods to P_9", with the columns j, one-hole, two-hole.
4. Sole-coverer profile (L43-47): for each gear, the columns of a record stretch that it alone covers.
5. Hole costs (L56-57): "F_{J+1} - F_J at a fixed machine".
6. Phase-shift translate (L61-63): "For a prime q0 | P choose t = 0 mod P/q0, t = -x mod q0. The translate by t covers x and uncovers exactly the columns that q0 alone covered."

### b. EXACT LAWS

1. The decomposition (L10-12): join cost "(measured 2..16)"; extra-kill cost "(<= a at literal steps, kernel at six; 20 vs 12 once, padded)".
2. Budget slack "measured 5, 6, 6, 9, 14, 9, 15, 25, 17, 18, 19, 25 at 11->13 .. 53->59" (L14-15); window growth "(q'^2 - p^2)/6 = 8, 20, 12, 28, 52, 20, 68, 52, 28, 60, 100, 112 at the same steps" (L15-16); "Typical gap (period / openings) 2.85 .. 6.8" (L16).
3. "one-hole(P_k) = j(P_{k+1}) and two-hole(P_k) = j(P_{k+2}) at every k shown" (L33), k = 1 to 9, full periods; reason given at L33-36.
4. "through k = 18, the pair statement is exactly the increment statement j(P_{k+1}) <= j(P_k) + p_{k+1}, which Hagedorn's values satisfy" (L36-38); the condition j(P_k) < 2 p_{k+1} holds "through k = 18 (first failure k = 19: 152 >= 2 x 71)" (L35-36).
5. Sole coverers (L45-48), "exact, full periods": "In every record stretch and every one-hole record stretch, one-class P_5..P_8 and two-class m11..m19, EVERY gear is the sole coverer of at least one column ... and the top gear is the sole coverer of exactly 1 or 2 columns."
6. Overlap (L48-49): "columns struck by two or more gears are 3/13, 5/21, 7/25, 12/33 (one-class P_5..P_8) and 1/6, 1/10, 3/17, 6/24 (two-class m11..m19)".
7. Removing the top gear (L53-55): "F(M) <= F_2(M^-)" (when the top gear is sole at one column) and "F_2(M) <= F_3(M^-) or F_4(M^-)".
8. Phase-shift lemma (L59-66), "one-class, elementary": "in a one-hole RECORD stretch every prime is the sole coverer of at least one column"; "The q0-only columns are multiples of q0, so at most (g1 + g2)/q0 + 1 of them, spaced >= q0 apart."

### c. UNEXPLAINED REGULARITIES

1. The budget slack is "widening" over 11->13 to 53->59 (L14-15).
2. "the top gear is the sole coverer of exactly 1 or 2 columns" (L47-48); the "no idle gear" half has a reason (L46-47), the "1 or 2" does not.
3. "a record stretch is a near-perfect tiling" (L49-50): overlaps 3/13 to 12/33 and 1/6 to 6/24.
4. Hagedorn's increments "2,2,4,4,8,4,8,6,6,12,8,8,16,10,6,12,14,20,22,... against primes 3,5,7,..." (L38).
5. Hole costs "not monotone in J (m29: 12, 10, 5, 15, 5)" (L57).

### d. OWNER'S WORDS

none

### e. CLOSINGS

1. Descent through the top gear (L53-57): "Consequence tried, not closed"; "the hole costs F_{J+1} - F_J at a fixed machine are not monotone in J (m29: 12, 10, 5, 15, 5), so no descent closes from this alone." (i)
2. Phase-shift lemma as a bound (L65-67): "This bounds nothing by itself (after the shift the pieces between new holes are each <= j, which gives only (holes + 1)(j + 1))". Reason given in words; no instance.

### f. LOOSE ENDS

1. L12: the extra-kill cost "20 vs 12 once, padded".
2. L40-41: "The two-class machine has chains from the start (letters a ~ q'/3 < F), which is why its ladder is harder than the one-class ladder at the same size."
3. L53: "Consequence tried, not closed".
4. L67-68: "it is the only mechanism found so far that moves a hole, and it says the hole cost is governed by how few columns the top primes cover alone."

### g. CONSTRUCTION ARGUMENTS

1. One-hole equals next record (L33-36): "gaps between coprimes are even, so two kills by one new prime p in a stretch need a gap that is a positive multiple of p, hence >= 2p, impossible while j(P_k) < 2 p_{k+1}". Stopped at L36: "first failure k = 19: 152 >= 2 x 71".
2. Two-class chains (L40-41): "The two-class machine has chains from the start (letters a ~ q'/3 < F)".
3. No idle gear (L46-47): "a phase shift of an idle gear would cover the hole and lengthen the record".
4. Removing the top gear (L53-56): "removing the top gear turns the record stretch of M into a one-hole stretch of M-minus-top". Stopped at L56-57.
5. Phase shift (L61-65): "else the translate is a full cover longer than j, contradiction". Stopped at L65-67.

---

# research/proof/manifold_census_large.md, lines 1-90 (whole file)

Title: "The manifold census at large Q (overnight run, 2026-09-07)". L3: "Manager's precomputation for the valves work, run while the owner slept".

### a. OBJECTS

1. The manifold (L5-7): "the primes in (q, Q] acting on [1, Q^2] by a segmented sieve on those primes only, so an integer is open iff it has no prime factor in (q, Q] (the quiet-zone rule: open = q-smooth times at most one prime above Q)."
2. Quiet-zone record (L9, table L14): the longest gap between open pairs in the quiet zone, given with the position it starts after.
3. Families, and family (1, 1) (L8, L34-36): "It is the twin primes in (Q, Q^2]".
4. Bottom stratum (L30-31): "(Q, 2Q], where the only open numbers are primes and q-smooth numbers".
5. Air / pure-byproduct pair (L38-45): "850,500 = 2^2 3^5 5^3 7 is 7-smooth (pure air, open under the manifold) and 850,502 = 2 x 425,251 with 425,251 prime above Q, so (850,500, 850,502) is an open pair of the family (850500, 2)".
6. Smooth-zone gap (L52-55): "Q - 160 - 2 at q = 5".
7. Engine against manifold (L61-63): "the engine vents every family but (1, 1)".
8. Charge (L71): "a charge s x P with s >= 2 already exceeds 2Q".

### b. EXACT LAWS

1. Validation at (q, Q) = (5, 10^4) (L7-10): "family (1, 1) = 440,107 = pi_2(10^8) - pi_2(10^4) exactly; quiet-zone record 420 after 26,261 (the branch's 419 at 26,262 in the blocked-count convention); no gap of 4."
2. The results table (L14-21): six runs, q = 5, 7, 11, 13 at Q = 10^5 and q = 5, 7 at Q = 3 x 10^5.
3. Record identical at Q = 10^5 (L27-29): "924, starting after 187,907, for q = 5, 7, 11, 13. Checked by factoring: 187,907 and 187,909 are twin primes, and the next twin pair is 188,831 and 188,833".
4. Family (1, 1) identical across engines (L34-35): "27,411,455 at Q = 10^5 and 203,707,420 at Q = 3 x 10^5, for every q."
5. Record at Q = 3 x 10^5 (L38-43): twin gap "850,349 -> 851,801 is 1,452 long"; for q = 7 split "into 151 + 1,301".
6. Forbidden gap 4 (L46-47): "0 gaps of 4 among 2.4 to 3.4 billion open pairs per run", measured at 10^10 and 9 x 10^10.
7. Gap-3 = gap-5 (L48-51): "survives on ranges as an approximate equality whenever 7 is not a manifold gear (q >= 7: 12,419,495 against 12,436,555; ...) and fails by 29% when 7 is a gear (q = 5), as W24 says."
8. Largest gaps (L52-55): "the smooth-zone gap ..., the Stormer-Lehmer constants of W64, and then the quiet-zone record two to three Q above the cut."
9. Identical record "at 14 of 19 values of Q" (L77-78), exact scan of (Q, 4Q] for Q = 20,000 to 200,000 step 10,000; "The five non-identical cases are all splits by a smooth number with a prime neighbour" (L80-81).
10. Law W103 (L86-90), "measured, mechanism stated": "the manifold's quiet-zone record at Q is the largest gap between consecutive twin primes in its low strata, shortened only where a q-smooth number with a prime neighbour lands inside the gap; the engine's size enters through the smooth numbers alone, and the twin primes themselves are the same for every engine."

### c. UNEXPLAINED REGULARITIES

1. "The forbidden gap 4 holds at 10^10 and 9 x 10^10: 0 gaps of 4" (L46-47); no mechanism is given in this document.
2. Gap-3 against gap-5 counts nearly equal for q >= 7 and 29% apart at q = 5 (L48-51); the document points to "W24" and gives no mechanism here.
3. Stickiness (L79-80): "the twin gap 187,907 -> 188,831 is the record for every Q from 100,000 to 180,000 (and already for q = 5 from 70,000), then 251,969 -> 252,827 (858) takes over at 190,000."
4. Record position "two to three Q above the cut" (L55); position / Q = 1.879 and 2.834 to 2.835 in the table (L16-21).
5. "Above 10^9 the largest gaps are 600 to 651 at q = 5, i.e. the mixture of families keeps the high strata far below the bottom stratum's twin gap." (L56-57)

### d. OWNER'S WORDS

1. L69: "Owner's question: four engines with the identical gap, more than a coincidence?" Followed: "Yes, a mechanism." (L69-70); the bottom-stratum argument (L70-75); the exact scan, identical "at 14 of 19 values of Q" (L77-84); Law W103 (L86-90).

### e. CLOSINGS

1. L31-33: "the gap is a twin-prime gap and the engine cannot touch it. This is the ROOT verdict of `top_machine_6.md` (L65) made concrete at scale: the manifold's own record is a twin-prime gap." (iii)
2. L36-37: "The obstruction lives in the one family no valve can touch." (iii)
3. L63-65: "the table says that count is the twin-prime count, unchanged by the split. Not a new statement; a measured location for the old one." (iii)
4. L89-90: "(ROOT: bounding it is bounding twin gaps.)" (iii)

### f. LOOSE ENDS

1. L63-64: "Any valve law must explain why (1, 1) is never empty in (Q, Q^2]".
2. L48-51: the gap-3 = gap-5 approximate equality on ranges; nothing in this document takes it further.

### g. CONSTRUCTION ARGUMENTS

1. Bottom stratum (L30-32): "the position lies in the bottom stratum (Q, 2Q], where the only open numbers are primes and q-smooth numbers, so the gap is a twin-prime gap and the engine cannot touch it." Stopped at L32-33.
2. The one air pair (L40-45): "For q = 5 the factor 7 is a manifold gear and strikes it, so the gap stays 1,452. A smooth number reaching into the second stratum is exactly the air of the valves picture: it shortens the manifold's gap and is burnt by the engine."
3. Vents (L61-63): "the engine vents every family but (1, 1); the record is made by (1, 1) alone in the bottom stratum and is shortened above it by air pairs." Stopped at L63-65.
4. Identical record (L70-75): "every open number is a prime or a q-smooth number (a charge s x P with s >= 2 already exceeds 2Q). ... The smooth numbers are so sparse that the record twin gap contains none with a prime neighbour ... Hence the same gap for all four engines." Stopped at L89-90.

---

# research/proof/merge_forest.md, lines 1-523 (whole file)

Title: "Node 4.i - THE MERGE FOREST: the ladder's gaps as a rooted forest". Parent "node 4, Genealogy (records recruit runner-ups), WEAK on the tree since 2026-09-04" (L3).

### a. OBJECTS

1. Machines and counts (L22-23): "`M_0 = {5}`, `M_1 = {5,7}`, ..., `M_8 = {5..31}`, periods `P_n`, openings `O_n`, `N_n = |O_n| = prod (q - 2)`."
2. Gap of rung n (L23-25): "an ordered pair of consecutive openings of `M_n`".
3. The merge forest (L27-31): "the family of all gaps of all rungs, as intervals of the line, is a laminar family, and its Hasse diagram is a rooted forest whose roots are the rung-`n` gaps and whose leaves are the gaps of the base machine `{5}`."
4. Parents (L35-36): "the gaps of `M_{n-1}` it is the union of".
5. Order J(G) (L37-38): "the number of parents: `J = 1` is a survival, `J >= 2` a merge".
6. Birth rung b(G) and depth D(G) (L39-41): "`D(G) = n - b(G)`, the number of rungs it has survived unchanged".
7. Lineage and order profile (L42-44; L320-321): "the layer word at every rung"; "the vector `(k_5, ..., k_{q-}, J)` of ancestor counts".
8. Position identity (L46-48): "a gap of `M_n` whose left end is the column `x` has as parents the gaps of `M_{n-1}` starting at `x mod P_{n-1}` and running to `x + |G|`."
9. The construction by tiled indices (L147-158): `newpos`, order "`newpos[s+1] - newpos[s]`", tiled prefix sum.
10. Mass rank (L225): "the fraction of gaps of `M_{n-1}` strictly smaller".
11. Counterfactual family (L333-334): "teeth at `+-v_g`, `v_g` uniform in `1..(g-1)/2`".
12. Chain counts (L357, L366-367, L377): "`C_r` for the number of (copy, `r`-chain) pairs"; "`A_0` = the number of gaps of `M` divisible by `q'`, `A_d` = the number congruent to `+- d_{q'}`"; chain depth D "the largest `r` with `C_r > 0`".
13. rest and Rest(a), the frontier (L393, L413-414): "rest = the sum of the others"; "`Rest(a)` be the largest rest over gaps whose largest piece is `a`. Then `F(M + q') = max_a (a + Rest(a))`, exactly."
14. The two letters (L382): "`a = 2u_{q'}`, `b = q' - a`".

### b. EXACT LAWS

1. Count and length conservation (L64-68, L183-197, L514): "`N_new = (q'-2) N_old`, `sum J = q' N_old`, `sum (J-1) = 2 N_old`, `sum size = P`", "8 of 8 rungs", "proved (docs/proofs/05 (A)) + verified".
2. The branching identity (L359-360, L515): "`n_J = C_{J-1} - 2 C_J + C_{J+1}`", "8 of 8 rungs", "proved here + verified independently".
3. "`C_0 = q' N`" and "`C_1 = 2 N`" (L362).
4. "`C_2 = 2 A_0 + A_d`" (L366-371, L516): "8 of 8 rungs", "proved here + verified"; values "2, 0, 6, 72, 1,088, 11,870, 243,822, 8,025,014".
5. "max order `= 1 + D_{q'}`" (L377-378, L517): "8 of 8 rungs", "proved (chain law) + verified".
6. "mean order `= q'/(q'-2)` exactly" (L336-338, L518): "8 real rungs + 21 of 21 family members at 2 rungs", "identity".
7. Laminarity (L325-329, L519): "ancestors at every layer are a contiguous run", "proved (merge law)".
8. "the record has order `>= 2` and depth 0" (L245-247, L520): "8 of 8 rungs", "corollary of `F` strictly increasing"; F = "2, 5, 7, 11, 18, 25, 34, 43, 58".
9. "`sum_{J>=2} (J-1) n_J = 2 N_old` at all 8 rungs, 0 exceptions" (L220).
10. Record decomposition (L391-396): "F(M + q') = max over gaps G of ( largest piece of G + rest of G )", order bounded by "`1 + D_{q'}` and hence, by the bare-word cap, by 6 forever".
11. "`rest(G) <= q'` for every gap would imply the budget inequality `F(M+q') <= F(M) + q'` in one line." (L398-399)
12. "`Rest(F_old) <= 7`: a gap containing the old record gains at most 7" (L425-426, L521): "8 of 8 rungs; 3, 2, 3, 7, 7, 5, 5, 2", "measured".
13. "the record's largest piece has depth 0" (L276, L522): "7 of 8 (fails at m29)", "measured".
14. "`rest <= q'`" (L402-404, L523): "7 of 8 (fails at 29 -> 31, 34 > 31)", "measured, refuted".
15. Agreement with the recursion (L448-449): "`n_1 = (q'-4) N + 2 A_0 + A_d`".
16. Forest size (L199-203): "Per period of `{5..23}` the forest has 88,710,327 nodes in seven layers"; "Layer `k` contributes `P_n N_k / P_k` nodes".
17. The real teeth: "`3a = q' -+ 1`" (L382-383).
18. Scorecard F1 to F10 (L119-130): F1, F2, F3, F6, F7, F9, F10 CONFIRMED; F4 "REFUTED as stated"; F5 "REFUTED in the letter ... CONFIRMED in substance"; F8 "CONFIRMED in the first half ... REFUTED in the second".

### c. UNEXPLAINED REGULARITIES

1. The record's max piece fraction "stays in a band, 0.60-0.70 from rung 23 and 0.86-1.00 below it" (L267-269); it rises 0.600, 0.676, 0.698.
2. "The record's largest piece is not a record of its own rung from rung 23 on ... but IS one at rungs 7, 11, 17 and 19" (L264-266); the text says "The changeover is exactly where the record set collapses (node 5d)".
3. "The largest piece has depth 0 at 7 of 8 rungs" (L276).
4. Mass rank of the largest piece "0.333, 0.867, 0.941, 0.992, 0.9991, 0.991, 0.9990, 0.99992" (L281); "ordinary in size, extreme in rarity, and only for the largest piece" (L286).
5. "The fraction of big gaps built entirely from the old top third falls monotonically 0.89, 0.56, 0.69, 0.54, 0.47, 0.44, 0.33" (L302-303; the sequence as written).
6. The record's smallest piece "0.182, 0.389, 0.160, 0.294, 0.233 of `F_old` at rungs 17, 19, 23, 29, 31" (L304-305).
7. Real machine on the low side of its family: "`n_3` at m13: real 6, family min 0, median 20, max 56, real percentile 0.20. At m17: real 72, family min 19, median 238, max 576, real percentile 0.20." (L339-341). Section 3.1 gives a mechanism through `A_d` and the letters (L381-387).
8. "`F` itself: real 11 against family 10-18 (percentile 0.15) at m13; real 18 against 15-25 (percentile 0.325) at m17." (L342-343)
9. "`Rest(F_old)` = 3, 2, 3, 7, 7, 5, 5, 2 ... the value falls at the top three (5, 5, 2)" (L425-426).
10. The frontier peaks at "`a / F_old`" = 0.600, 0.676, 0.581 and 0.698 (L416-420); "The curve rises to the record at `a = 25` and `a = 30` and then collapses" (L434); "Why it collapses is not shown here" (L439).
11. "`rest <= q'`" holds "at rungs 7..29 with 0 exceptions and dies at 31" (L503-504).
12. "The record's own lineage is unique among the 59,940 big gaps at m23." (L322-323)

### d. OWNER'S WORDS

none. (Section headings carry "(item 2)" to "(item 7)" labels, L178 to L510; the items' source text is not quoted in the document.)

### e. CLOSINGS

1. Node 4's theory "bounded branching bounds growth" (L56-60, L380, L475-478, L505-506): "true in its premise and empty in its conclusion"; "`J_max x (max piece fraction)` is 2.40, 2.03 and 3.49 at the three top rungs -- above 1, hence vacuous as a growth bound"; "Refuted as an inequality with content". (i)
2. F4, "The record's pieces are recently made" (L124, L273-276, L498-499): "Refuted at rung 17: mean piece depth 1.67 (pieces `5, 11, 2` of depths 2, 0, 3)." (i)
3. F5 in the 0.999 form (L125, L507-508): "Refuted at m23 (0.991011)". (i)
4. F8 second half, "The record's max piece fraction decreases" (L128, L500-501): "Refuted: it rises 0.600 -> 0.676 -> 0.698". (i)
5. "`rest <= q'`, hence the budget inequality" (L402-405, L502-504): "FALSE at 29 -> 31, where rests of 32, 33 and 34 occur (on 6, 4 and 2 gaps). So the strengthening is dead as a route". (i)
6. "The record's ancestors are never records of their own rung." (L495-497): "False: at rungs 7, 11, 17 and 19 the record's largest piece is exactly `F(M_{n-1})`". (i)
7. The branch as a route (L407-409, L475): "the forest reduces the record to node R1.2's chain statement with one extra coordinate, and adds nothing that bounds it. That is the honest verdict on the branch as a route."; "FACT, exact, with one new identity and one new object; not a route." Closed by reduction to another node of the tree; no refuting instance and no outside name.
8. Stop rules (L113-115): any sub-question reducing to the merge law, chain law, record law, exact recursion or R3.h "is stopped in one line and cited." Applied at L284-285: "which is R3.h's result and is cited, not re-derived".
9. F10 (L107-111, L130): "Predicted: the forest closes on nothing new; stated so that the branch cannot claim a route it does not have." CONFIRMED.

### f. LOOSE ENDS

1. L439-440: "Why it collapses is not shown here: that is the child this branch names."
2. L485-491: "Child named ...: why does `Rest(a)` collapse as `a` approaches `F(M)`? ... This is 5b's adjacency repulsion (the suppression law) asked at the top of the spectrum and with the chain law attached, which is a combination no branch on the tree has taken."
3. L405: "the live residual is not a bound on `rest` alone but on the pair (largest piece, rest)."
4. L450: "Prior art outside: not checked (no web access)."
5. L481-483: "Node 4 should move from WEAK to FACT with its theory marked refuted; the live residual is the frontier".
6. L173-174: "(The m29 start 278,620,515 is also the run that node 2g.i.a recorded as the one no local certificate could reach.)"
7. L299-300, L317-318: table cells left "--" at rungs 29 and 31 (pieces in the old top third; distinct full lineages; distinct parent words; the record's lineage multiplicity).
8. L277-279: "Over ALL big gaps the same statistic is 0.5940 at m29 and 0.6086 at m31, so on this the record sits at the top of an ordinary tendency rather than outside it."

### g. CONSTRUCTION ARGUMENTS

1. Fixed branching budget (L52-60): "Each old opening is struck by `q'` in exactly two of the `q'` copies ..., so exactly `2 N_{n-1}` junctions are made per period of `M_n` ...: the total branching of a rung is fixed at `2 N_{n-1}` before any tooth is chosen. What the teeth decide is only how that fixed budget is distributed". Stopped at L58-60: "the growth of `F` is carried entirely by the sizes of the pieces, which the forest does not bound."
2. Forest from the merge law (L27-31): "every gap of `M_n` is a union of consecutive gaps of `M_{n-1}`, so the rung-`n` partition is coarser than the rung-`(n-1)` partition".
3. Shape fixed by ratios (L202-203): "Layer `k` contributes `P_n N_k / P_k` nodes, so the forest's whole shape is fixed by the `N/P` ratios."
4. Record born fresh (L245-247): "`F` is strictly increasing ..., so a record can never be a survival".
5. Laminarity (L325-329): "Because the merge law merges consecutive gaps, the ancestors of a gap at any layer are a CONTIGUOUS run of that layer's gaps."
6. Branching identity (L354-360): "A gap of `M + q'` of order `J` has exactly `J - 1` struck interior openings, and they are consecutive openings of `M`. So it contains exactly `max(J - r, 0)` chains of `r` consecutive struck openings".
7. The family's tail (L380-387): "The real teeth have `3a = q' -+ 1`, so `a` is about `q'/3` and the letters are never small sizes; a family member with `v_g` near `(g-1)/2` has `a = 1`, so `A_d` picks up `m(1)` and the triple fusions multiply."
8. Largest piece plus rest (L391-399): "The largest piece is a gap of `M`, so it is at most `F(M)`". Stopped at L401-405: "nothing on the tree bounds `rest`. ... true at 7 of 8 rungs and FALSE at 29 -> 31".
9. The frontier (L434-440): "the reason a bigger `a` cannot be used is that `Rest(a)` collapses there. Why it collapses is not shown here".

LANE 12 COMPLETE
