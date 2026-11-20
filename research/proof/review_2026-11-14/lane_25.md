# Lane 25 reader report

## Files and line ranges read

List source: research/proof/review_2026-11-14/lists/lane_25.txt (read first, lines 1-10).

1. docs/twin-prime-program.md : lines 1203-3169 (read in order with offset/limit; line 3169 is the last line of the file)
2. docs/umbrellas-and-shields.md : lines 1-126 (whole file)
3. research/stack/r8/results_anchors_blind.md : lines 1-13 (whole file)
4. research/stack/r8/results_anchors_caustic.md : lines 1-27 (whole file)
5. research/stack/r8/results_anchors_squares.md : lines 1-9 (whole file)
6. docs/novel/README.md : lines 1-1509 (whole file)
7. docs/novel/anchor-235-layer-laws.md : lines 1-172 (whole file)

READ STATUS: every line in the list was read, in the order listed. Nothing in the list was left unread. No file outside the list was opened.

Item counts over the whole lane (bulleted items under each letter, 7 documents): a 201, b 231, c 79, d 13, e 133, f 64, g 143. Of the 13 items under (d), exactly one is attributed by its document to the owner (docs/novel/README.md 1408-1411, the ENGINE / MANIFOLD / VALVES / EXHAUST vocabulary); the other twelve are unattributed framings or items the documents attribute to "the manager" or "the human" as a role, and each is marked as such where it is listed.

Conventions used below: the report states what the documents say. Under (d), a sentence is counted as the owner's only where the document attributes it to the owner; items the documents attribute to "the manager" or leave unattributed are listed and marked as such. Under (e), the class letters (i)-(v) are the brief's; where a closing fits none of them cleanly, the written reason is quoted instead. Documents 3, 4 and 5 are bare results tables and define almost nothing themselves.

---

# Document 1: docs/twin-prime-program.md, lines 1203-3169

Line numbers below are line numbers of docs/twin-prime-program.md. The document is long, so it is reported in stretches; each stretch carries the seven letters a to g.

## Stretch 1: lines 1203-2129 (sections 14a, 14c, 14d, 14e, 14b, 14f, 14g, 14h, 14i, 15a, 16, 17, 18, 19, 20, 21, 22, 23)

### a. OBJECTS

- `F(2, y)` (1205, 1313): the longest coverable run; "the offsets achieving the longest coverable run" are printed by `maxgap.exe Y 1 witness` (1313).
- Offset-0 lower-bound construction (1221-1224): "Pin every prime up to some `z` at offset 0, so it blocks positions `0` and `1` mod `q`; the positions still uncovered in `[0, L)` are exactly the survivors of `S(2, z)` ... Then spend one prime from `(z, y]` on each remaining position."
- Two-scale bound quantities (1257-1258): `delta(z) = prod (1 - 2/q) over 3 <= q <= z`, `u = sum 1/q over z < q <= y`.
- Self-referential recursion (1290): `F(2,y) <= 1 + [2 (pi(y) - pi(z)) + 1] / (1 / F(2,z) - 2u)`, "valid when u < 1 / (2 F(2,z))".
- Extremal covering witness, canonically normalised (1320-1326): "3 at offset 0, 5 in its canonical half"; listed for y = 23 and y = 29 as (prime, offset) pairs.
- Two candidate fitted laws (1340-1341): `F ~ 1.564 y ln y` and `F ~ 0.1805 y^2`, fitted "on the exact points y >= 17".
- Ratios `F2/F1` and `F2/F1^2` (1355-1362): twin max gap against "the ordinary max gap `F(1,y)`".
- Constructed witnesses (1373-1374): "`centreSurvivor_factorial` puts a survivor at `y !`, and the alternative construction '`m = 1` modulo every prime up to `z`, and `m = 2` mod 3' lands at the primorial."
- General even gap `h = 2d` (1399-1402): "From an odd base the two blocked residues in halved coordinates are `{o, o - d}` - separated by `d` rather than adjacent"; "When `q` divides `d` the pair collapses to one residue."
- Minimal admissible diameters `w(k)` (1449-1454): "computed from our own admissibility rule (the offsets must not cover every residue class modulo any prime)".
- Conditional density of `m+2` given `m` survives (1480-1486): `prod over 3 <= q <= y of (1 - 1/(q-1))`.
- `omega_y(m)` (1520-1522): "count cursor landings instead of collapsing them to a flag, giving `omega_y(m)`, the number of distinct primes up to `y` dividing `m`."
- `lambda(m) = (-1)^Omega(m)` (1534).
- Descent `c -> (c -+ 1)/q` (1566-1569) and least-witness partition (1571-1573).
- The diagonal (1591-1592): "the diagonal `m -> (m mod P(sqrt(m)))` lands in the survivor set of `P(sqrt(m))` infinitely often."
- Turn of a sub-machine (1611-1612): "For a sub-machine `S` of gears with period `P_S = prod S`, one *turn* of `S` is `P_S` steps of the pair index `k`."
- Cycle slip (1614-1616): "`|P_S - P_T|`, how far one cycle falls behind another in a single turn, realigning at `P_S P_T`. This is the quantity in `2 s 3 = 1`, `2 s 5 = 3`, `2*3 s 5*7 = 29`".
- Machine slip (1617-1618): "`P_S mod q`, how far gear `q`'s tooth advances *measured inside S's frame* between consecutive turns of `S`."
- Frame note on "two teeth" (1623-1626): "in `n`-space a gear blocks **once per rotation**, and of every six rotations exactly two land on a twin member. Read 'two teeth' as 'two threatening rotations in every six' throughout."
- Lower tooth `u_q` (1649-1652): "`q = 5 mod 6 => q = 6 u_q - 1`, so index `u_q` is the pair `(q, q + 2)`; `q = 1 mod 6 => q = 6 u_q + 1`, so index `u_q` is the pair `(q - 2, q)`"; `u_q = 6^{-1} mod q` (1942).
- Validity window (1667-1668): "`6K + 1 <= y^2`, so no member below `6K + 1` can have a prime factor above `y` without being prime".
- `T(x)` (1670-1671): "the number of twin pairs with lower member at most `x`".
- Square-root tower (1676-1678): "`T(y^2) = survivors(y, (y^2 - 1)/6) + T(y)`, which unrolls along the square-root tower `y, y^2, y^4, ...` into a finite exact sum".
- Feedback loop (1681-1685): "The machine that resolves the band `(y, y^2]` is built out of the primes up to `y`, and the twin pairs among those gears are exactly the indices it self-blocks."
- Odometer bank (1710-1712): "the machine is a bank of odometer wheels of circumference `q`, all turning at the same rate, each carrying two teeth at `+/- 6^{-1}` and a shield mark at `0`."
- Tooth budget over `6q` (1722-1728): slot 0 SHIELD (1), slots 1 and 5 KILL (2), slots 2, 3, 4 MISS (3).
- Roles of gear q at twin slot k (1739-1744): killer `k = +/- 6^{-1} mod q`; shield `k = 0 mod q`; miss "everything else"; class counts 2, 1, q - 3.
- Short arc and long arc (1751-1753): "a short arc of length `2u - 1` and a long arc of length `q - 2u - 1`, and the short arc is centred exactly on the shield".
- `F_k` (1767-1768): "the maximum gap in `k`-space (the tabulated halved-coordinate `F` is exactly `3 F_k`...)".
- Capacity (1765-1767): "capacity is the sum over gears of the most that gear can kill in a window of `L`."
- Group / remainder overlap bound (1799-1803): `f(L) = maxgroupkills(group, L) + sum over remainder of maxkills(q, L)`.
- Constructor (1855-1859, 1863-1876): combines the smallest gears by the turn law "working from *surviving* turns rather than struck ones", walks the open phases, classifies each remaining gear as shield / short arc / long arc; "the first candidate every gear leaves open is the next twin".
- Per-gear bite distance (1938-1940): `d = min( (u_q - k0) mod q , (-u_q - k0) mod q )`.
- Bulk gear generation (1958-1960): "a known gear places a cursor and advances it, whatever is never blocked is a gear, storing only the `1` and `5` slots of the 6-cycle".
- Forcing channel (2017-2020): "gear `q` cannot bite whenever `q | 6k + c` for any `c` not congruent to `+/-1 mod q`".
- Self-certifying family (2022-2026): positions where forced openings cover every gear; `c = 0 only: k = 1, 2, 3, 5`; `c in {0, +/-2, +/-3}: k = 1, 2, 3, 5, 7, 10, 12, 17, 18, 33`.
- Forcing budget, demand and supply (2034-2050).
- `N(S)` (2061-2063): "the least `J > 0` open for every gear in `S`, so `N(full)` is the step count to the next twin."
- Same-residue family `k1 + m P` (2094-2098).

### b. EXACT LAWS

- Counting inequality (1208-1216): `L <= sum over 3 <= q <= y of 2 ceil(L/q) <= 2L (sum 1/q) + 2 pi(y)`; "`sum 1/q` over `3 <= q <= y` exceeds `1/2` already at `y = 11`". Status: stated argument, no kernel name.
- Lower bound (1227): `F(2, y) >= max { L : |S(2, z) cap [0, L)| <= pi(y) - pi(z) }`. Status: "provable by finite check" (1240); table for y = 29, 31, 37, 41, 43 with bounds 53, 59, 74, 83, 107 against actual 129, 174, 264, 273, 309 (1232-1238).
- Two-scale bound (1257): `L * delta(z) * (1 - 2u) <= 2 pi(y)`. Status: "It is not valid" (1276); table y = 29..47, ratio bound/actual 2.34 down to 1.55-1.70 (1263-1270).
- Rigorous recursion (1290). Status: "the mechanism is rigorous, applies nowhere" (1304); side condition fails at z = 3, 13, 29, 43 (1296-1301).
- "Every divisor is used" (1316-1318). Status: observed at y = 17, 19, 23, 29.
- Claim 14b (1377-1380): "If `q` is prime and no member of the progression `a, a + M, a + 2M, ...` is divisible by `q`, then `q | M`." Status: proof given in text; "stated but not machine-checked" (1393).
- Gap-h class count (1404-1416): class counts per period at y = 23 "each matching `prod (q - r_q)` with `r_q = 1` when `q | d`"; density ratio "`prod over q | h of (q-1)/(q-2)`, the Hardy-Littlewood factor, with no analytic input". Status: computed at y = 23 for d = 1..6.
- Dilation (1427-1429): "The `d = 1` and `d = 2` patterns are images of one another under the dilation `m -> 2m` modulo the odd primorial, which preserves counts but not order". Status: stated.
- `w(k)` table, k = 2..12 (1452-1454). Status: computed, "all matching the known values".
- 8-tuple check (1464-1467): over `(43, 1849]` prime density 0.1489, "666 such `m`, the best at `m = 1601` carrying 7 primes among the 8 offsets". Status: "Verified directly".
- Conditioning ratio (1483-1490): `ratio = 2 prod (1 - 1/(q-1)^2) = 2 C_2 = 1.3203`; measured 1.3303, 1.3257, 1.3354 at N = 10^5, 10^6, 10^7.
- Multiplicity (1524-1530): "Over `(1000, 10^6]` the slots with `omega_y(m) = 0` are *identical* to the primes - 78,330 each, exact match."
- `lambda` not residue-determined (1534-1541): three example pairs (5, 35), (7, 49), (11, 77), same residue mod 6, opposite lambda.
- Framework statement (1547-1551): "Any rule that reads only residues modulo the primes up to `y` ... cannot access the parity of the number of prime factors." Status: called "a theorem about the framework"; no kernel name.
- Crux equivalence (1586-1589): "membership of `m` in the survivor set of `P(y)` is *equivalent* to `(m, m+2)` being a twin pair (Lemmas 1 and 2). The survivor set of `P(y)` has exactly `prod (q - 2)` classes per period".
- Machine slip visits every residue (1620-1621): "Because `gcd(P_S, q) = 1`, gear `q`'s tooth visits all `q` residues in exactly `q` turns of `S`, each once."
- Turn law (1630-1638): gear `q` strikes exactly the two turns `t = (u_q - k0) P_S^{-1}` and `t = (-u_q - k0) P_S^{-1} (mod q)`. Status: "Verified against brute force over all sub-machines of up to three gears drawn from `5 .. 29`, all their open classes: zero mismatches."
- Set algebra (1640-1645): `open(A union B) = CRT(open(A), open(B))` "verified identical as sets, with `|open(5,7)| * |open(11,13)| = 15 * 99 = 1485 = |open(5,7,11,13)|`".
- Self-blocking law (1647-1657): "Zero failures over all gears to 2000. Every gear strikes its own pair."
- Tooth sharing (1659-1663): "If `(p, p + 2)` are both gears then `u_p = u_{p+2}`". Status: "Verified for all nine twin gear pairs below 120."
- Window identity (1673): `survivors(y, K) = T(6K + 1) - T(y) whenever 6K + 1 <= y^2`. Status: "Verified exactly at `y = 11, 17, 29, 53, 101, 211, 503, 1009`" (1675); tower "Checked to agree with `T(x)` computed directly at `x = 10^4` and `x = 10^6`" (1679).
- Prune soundness (1692-1695): "the level-`i` ancestor of a final `k` is `k mod P_i <= k`". Status: argument.
- 6-cycle walk (1716-1720): "every gear and every combination of gears walks the 6-cycle at speed exactly +/-1". Status: argument ("the units mod 6 are closed under multiplication").
- Tooth budget (1722-1730): 1 shield, 2 kill, 3 miss per `6q`. Status: "Identical for every gear, verified."
- Shield law (1746-1747): "gear q shields twin slot k exactly when q divides k". Status: "Zero failures over gears to 200 and slots to 500."
- Tooth distance (1755-1757): `2 u_q = (q + 1)/3 for q = 5 mod 6, (q - 1)/3 for q = 1 mod 6`. Status: "zero failures to 20000".
- One-kill lemma (1759-1761): "In any window of `L` consecutive twin slots with `L <= 2u_q`, gear `q` kills at most one slot. So every gear `q >= 3L - 1` kills at most one." Status: "Verified by brute force at `L = 5, 10, 20, 40` over all gears to 400: maximum kills is 1 in every case."
- `F = 3 F_k` (1767-1768). Status: "confirmed at every `y` checked".
- Capacity bound table (1770-1775): y = 5: F_k 2, bound 2 (exact); y = 7: 5, 5 (exact); y = 11: 7, 14 (valid, loose); y = 13: 11, none (vacuous).
- `sum 2/q` values (1781-1784): 2/5, 24/35, 334/385, 5112/5005 = 1.0214 "crosses here".
- Pairwise overlap (1792): "gears `q, q'` both kill precisely 4 residues mod `q q'`".
- Overlap certificate (1805-1807): "any single `L` with `f(L) < L` certifies `F_k <= L`".
- Overlap table (1813-1819): y 5-19 bound equals F_k (2, 5, 7, 11, 18, 25); y = 23: 34 vs 50; y = 29: 43 vs 135; y = 31: 58 vs 1043; y = 37, 41, 43 (88, 91, 103): none.
- Biting condition (1828-1835): `2 * sum over excluded gears of 1/q < prod over group of (1 - 2/q)`; group 5..19 density 0.23424; 2*tail 0.22044 at y = 31, 0.27449 at y = 37.
- Constructor verification (1886-1896): "the first 300 constructed twin slots are identical to truth, and in a window past `k = 10^6` the constructor lands on every twin with none skipped"; five sample jumps from 10^6 to 10^12.
- Phase density (1900-1908): one candidate in 2.33 for (5, 7), 3.37 for (5, 7, 11, 13), 4.27 for (5, 7, 11, 13, 17, 19).
- Inverse identity (1963-1965): "for `q = 5 mod 6` the inverse **is** `tooth(q)`; ... for `q = 1 mod 6` it is `q - tooth(q)`".
- Bulk gear list (1960-1961): "Verified identical to the trial-division gear list up to 200000."
- Measured jumps (1972-1978): jump 8 at 10^9, 87 at 10^12, 73 at 10^14, 398 at 10^15, 248 at 10^16; "Every pair independently confirmed prime by trial division."
- Biting gears (2004-2009): at W = 128, 221 of 7606, 299 of 179643, 343 of 1536272, 399 of 13417995.
- Self-certifying family (2025-2028): 4 positions for c = 0, 10 positions for c in {0, +/-2, +/-3}; "every one a genuine twin ... and nothing further to `k = 300000`."
- Forcing budget numbers (2034-2050): demand 4 at k = 33, 361 at 10^6, 7606 at 10^9; supply "measured at roughly 1.3 per channel: 4 factors at `k = 33`, 6 at `k = 100`, 12 at `k = 10^5` across nine channels"; "The deficit becomes permanent at `k = 50`"; one channel protects "at most `log_5 (6k + c)` gears - 14 at `k = 10^9` against 7606 demanded".
- Step count table at `k0 = 10^12 + 1` (2072-2077): N = 1 (gears to 20, 50, 100), 2 (200), 19 (500 to 10^5), 86 (full, 2449489).
- Bounded-depth claim (2094-2098): "every `k1 + m P` has the *same residue at every gear at most z*, for every `m`, while not all of them are twin slots." Status: "Verified by explicit construction" for z = 13, 29, 97, 199, 997 (2102-2108).

### c. UNEXPLAINED REGULARITIES

- 1316-1318: "At `y = 17, 19, 23, 29` the extremal covering leaves no prime idle - it exhausts all divisors up to `y`." No mechanism given beyond "the maximum gap is set by exact resource exhaustion".
- 1330-1331: "the irregular step sizes in `F` itself (9, then 36, then 45 between consecutive divisors)". No mechanism.
- 1359-1364: `F2/F1` = 3.00, 3.00, 4.15, 4.41, 5.10, 5.61 for y = 11..29, "climbs steadily with no ceiling in sight - plausibly like `log y`"; `F2/F1^2` between 0.24 and 0.43. Only "the density heuristic suggests" is given.
- 1420-1429: gaps d = 1, 2, 4 have "identical densities and maximum gaps 102, 93, 105" at y = 23; the dilation is given for d = 1 vs d = 2 only; the max-gap table for d = 3 (16, 28, 39, 57, 65) and d = 4 (27, 39, 57, 99, 105) has no mechanism.
- 1772-1773: the capacity bound is exactly `F_k` at y = 5 and y = 7. No mechanism stated for the equality.
- 2038-2040: prime-factor supply "measured at roughly 1.3 per channel".
- 2082-2083: at `k0 = 10^12 + 1`, "83 steps are killed by gears at most 1229"; 2 steps killed only by large gears (150697 and 62273).

### d. OWNER'S WORDS

The stretch is written in the document's own voice and does not attribute sentences to the owner. Items that appear as a quoted idea or instruction-like framing:

- 1431: "Consequence for the 'compare the gap formulas' idea." The idea is named in quotes without attribution. Followed through: 14f ran `research/general_gap.py` for `h = 2d`; result stated at 1431-1433: "There is no differential leverage between individual gaps: each `d` is a separate conjecture of identical structure".
- 1328-1330: "The hope was that a closed-form pattern would generalise into a construction giving a lower bound for all `y`". Not attributed. Result: "It does not appear to exist" (1330).
- 2132-2135 (start of section 24, read in the next stretch): "Sections 18 to 23 kept sliding back into asking which gear kills a slot. This section states the machine the other way up". Not attributed.

### e. CLOSINGS

- 1208-1219, counting for an upper bound on `F(2, y)`. "No counting argument can ever give an upper bound." Class (ii): closed by the inequality at 1212-1216 ("the coefficient `1 - 2 sum 1/q` is negative and the inequality is vacuous for every larger `y`"); also carries a label: "it demands cancellation, which is exactly the obstruction of section 15" (1219).
- 1244-1247, the framework for upper bounds. "this is where the framework runs out, and it runs out for a reason that can be written in one line." Class (ii) by the same inequality.
- 1276-1283, two-scale bound. "It is not valid, and the reason is decisive rather than merely unproven." Reason written: equidistribution of survivors in classes mod q inside the run; "there are fewer survivors than residue classes. Equidistribution is not just unproven at that scale, it is not a meaningful statement - which kills the repair rather than deferring it." No instance of the bound being violated is quoted (the table at 1263-1270 has the bound above actual `F` at every y). Class (iv)/(ii): closed by an argument about counts of survivors against residue classes.
- 1285-1305, rigorous recursion. "the side condition never holds"; class (i): table 1296-1301, "z = 3 ... fails; 13 ... fails; 29 ... fails; 43 ... fails".
- 1307-1309: "an upper bound needs control of the sieved set in a window far shorter than its period, and no elementary route supplies it." Class (iii): points to "sections 14a and 15 already put the barrier".
- 1320-1331, closed-form pattern in the extremal coverings. "The offsets have no visible pattern ... Nothing systematic carries across `y` ... It does not appear to exist". Based on the two listings y = 23 and y = 29. Nearest class (v): no refuting instance of a stated pattern, no proof; the reason given is inspection.
- 1338-1353, the constant `F / y^2`. "The behaviour of the constant is not a question computation can answer here - which also means no amount of further grinding of the table will decide the reduction." Closed on compute cost ("more than 560 seconds at `y = 47`"). None of (i)-(iv); a stated reason exists.
- 1355-1366, constant-factor transfer `F(2,y) <= K F(1,y)`. "So no constant-factor transfer is available." Class (i): ratio row 3.00, 3.00, 4.15, 4.41, 5.10, 5.61 (1361).
- 1366-1369, quadratic transfer `F(2,y) <= F(1,y)^2`. "does hold comfortably in range and is the wrong shape". Closed by an order-of-growth argument.
- 1382-1391, CRT-built witnesses. "it rules out the whole family of CRT-built witnesses." Class (ii) by Claim 14b (1377-1380, not machine-checked), plus label "That is the same barrier as section 15" (1390).
- 1431-1433, comparing gap formulas. "There is no differential leverage between individual gaps". Class (i): table 1420-1425, "`d = 1, 2, 4` have identical densities and maximum gaps 102, 93, 105".
- 1435-1441 and 1469-1473, twins via the disjunction. "`k = 2` is the extreme point of the family where no averaging is available at all - which is precisely why twins fall outside what these mechanics reach". Class (iii): closed by "the shape of the bounded-gap theorems", "sieve dimension".
- 1498-1515, conditioning on `m` prime. "Why it still fails ... The linear sieve's lower-bound function satisfies `f(2) = 0`"; "what is needed is a **parity-breaking** input"; "That last point is the honest terminus of the mechanics analysis." Class (iii): outside names (linear sieve, Elliott-Halberstam, parity); no refuting instance.
- 1517-1551, multiplicity extension. "The extension is free and useless here" (1532); "the terminus is a theorem about the framework, not a failed attempt ... The mechanics analysis is therefore complete" (1547-1551). Class (i) for the two data items (78,330 exact match at 1524-1526; lambda table 1537-1541) with the label "parity" carrying the conclusion.
- 1553-1580, self-reference. "it does not yield leverage ... so the lead is closed rather than left dangling" (1557-1558). Sub-closings: trivial statements (1560-1564, argument); descent "nothing constrains the image, so the chain carries no invariant" (1566-1569, argument, no instance); "Counting the witnesses reproduces the union bound ... not new information" (1571-1574, class (iv)). Summary: "the last four are established to be inert" (1579) - reflection symmetry, the order/subgroup description, the `q = 3` pinning, and self-reference.
- 1697-1700, slip algebra and tower as a route. "Not settled: nothing here forces a band to be non-empty. The tower makes twin infinitude equivalent to infinitely many non-empty bands, which is the section 16 crux restated". Class (iii)/(iv): "the guaranteed overlaps from tooth sharing number `T(y)` where closing the Legendre deficit would need on the order of `K log log y` of them".
- 1777-1788, capacity counting. "It dies at `y = 13`, and the reason is exact rather than approximate." Class (i): "gears to 13: 5112/5005 = 1.0214 <- crosses here" (1784).
- 1826-1847, overlap counting. "**Overlap counting done this way is the period scan wearing a disguise.** ... it carries no asymptotic gain." Class (i) for the range (table dies at y = 37, 1819 and 1834-1835) and class (iv) for the asymptotic part (density `1 / log^2 y` against tail sum, 1837-1844).
- 1898-1921, enlarging the combined sub-machine in the constructor. "Combining more gears does not pay, and the reason is structural". Class (i): timing table 1904-1908.
- 1923-1928 and 1984-1989, generator vs construction. "It is not a construction in the stronger sense of section 14b - it does not place a twin at a chosen location." "It is an efficiency result, not a structural one."
- 2030-2057, widening the forcing channels. "Why widening cannot rescue it, as a counting law rather than a barrier"; "**`sqrt k` against `log log k`**"; "**z forced, `e^{z/2}` demanded.**" Class (iv), stated in the text as "a counting law"; also (i) for the family itself: "nothing further to `k = 300000`" (2028).
- 2115-2122, bounded-depth navigation. "**no navigation using only the gears up to a fixed depth can compute the step count**". Class (ii) by the Claim at 2094-2098, with class (i) instances in the table 2102-2108 (e.g. "13 | 4 | 3, (17,19) | 5008, (30047,30049) | 151").

### f. LOOSE ENDS

- 1393-1395: Claim 14b "stated but not machine-checked. It wants `ZMod q` as a field; an attempt in raw `Nat.mod` arithmetic did not go through and was removed". Nothing later in the lines read picks this up.
- 1364: `F2/F1` "plausibly like `log y`" - not tested further in the lines read.
- 1600-1601: "That is the object to attack: not a sieve estimate, but a diagonal against a family of moduli whose survivor pattern the algorithm describes exactly." The diagonal as such is not attacked again under that name in the lines read.
- 1700-1703: "The live question the feedback loop poses, and the one worth attacking next, is whether the self-blocked set at a level - which is *precisely* the previous level's twins - constrains that level's survivor set, rather than merely being subtracted from it." Sections 18 onward move to openings; this question is not answered in the lines read.
- 1790-1793: "the next mechanical target is a forced-overlap count rather than a capacity count." Picked up by section 19 (1797) and closed there.
- 1849-1851: "any future route has to get the overlap information for a tail of gears reaching to `y (1 - C / log y)` without paying for their joint period." Not picked up.
- 2053-2057: "Any route to a closed form has to supply a forcing mechanism that is not divisibility by a product, or divisibility whose cost is not the product itself." Not picked up as such.
- 2124-2128: "What survives is any rule that consumes the gear set all the way to `sqrt(6k)` ... or a rule expressed directly in `k` rather than in gear state. ... any candidate navigation must be shown to depend on gears arbitrarily close to `sqrt(6k)`".
- 1997: "What a closed form needs is a family whose openings are *forced by construction*." Followed within section 22 (forcing channels) and closed at 2030-2057.

### g. CONSTRUCTION ARGUMENTS

- 1208-1216: a covered run of length L, "each odd prime `q <= y` contributes at most `2 ceil(L/q)` positions". Stops at 1215-1216: "the coefficient `1 - 2 sum 1/q` is negative and the inequality is vacuous for every larger `y`."
- 1221-1228: lower bound by pinning primes at offset 0 and spending one large prime per remaining position. Stops at 1240-1242: "still a factor of 3 below the truth - the real coverings use the small primes far more cleverly than 'offset 0 for all of them'."
- 1276-1283: two-scale. "The survivor pattern is periodic mod `P(z)`, astronomically longer than the run, so nothing forces that." Stops at 1281-1283: "fewer survivors than residue classes".
- 1285-1305: "a run of length `L` contains at least `L / F(2,z) - 1` survivors." Stops at 1293: "the side condition never holds"; 1303: "it fails *worse* as `z` grows".
- 1382-1391: "a congruence condition can only guarantee that `q` misses a number by carrying `q` in its modulus, and guaranteeing survivorship against every prime up to `z` forces a modulus divisible by `prod (q <= z) q`". Stops at 1388-1390: "Each round of construction makes the certification requirement grow exponentially faster than the control obtained."
- 1435-1438: "a position survives the disjunction unless *every* `d` fails there - a conjunction the blocking must arrange simultaneously." Stops at 1439-1441: "No sieve-depth number is attached to it".
- 1480-1482: "Given that `m` survives, `q` leaves `m` in `q - 1` classes, exactly one of which forces `q | m + 2`." Stops at 1498-1501: "the sieve depth is `u = log N / log z = 2` *exactly*. The linear sieve's lower-bound function satisfies `f(2) = 0`".
- 1508-1515: "No accounting built from the blocking rule can supply it, because the rule is blind to that distinction by construction: it records only whether a slot is hit, never how many times." Stops there ("the honest terminus of the mechanics analysis").
- 1543-1551: "`omega` over the small primes is periodic mod `P(y)` and fully visible to the algorithm; `Omega` over *all* prime factors is not periodic modulo anything, because it depends on the large factors the rule never examines. Twins need the second." Stops at 1550-1551: "the missing ingredient provably is not in there."
- 1566-1569: descent under "finitely many twins": every large c has a witness q with `q^2 <= c + 1`, `c = -+1 (mod q)`. Stops at 1568-1569: "nothing constrains the image, so the chain carries no invariant and terminates in no contradiction."
- 1594-1598: "the modulus `P(sqrt(m))` grows like `e^sqrt(m)` while `m` itself grows polynomially - the diagonal only ever sees the first `m` positions of a period of length `e^sqrt(m)`." Stops there (the crux).
- 1620-1621 and 1630-1638: because `gcd(P_S, q) = 1`, the tooth visits every residue once in q turns; "`q - 2` of every `q` turns survive ... it is why no class can ever be closed out - every gear is at least 5, and `q - 2 >= 3 > 0`." Runs to completion for a finite gear set; stops at 1697: "nothing here forces a band to be non-empty."
- 1654-1657: "Every gear strikes its own pair. The strike is correct arithmetic, since `q` does divide a member, but it removes a genuine twin whenever that pair is a twin pair".
- 1659-1663: tooth sharing. "Twin gears spend an overlap early, where the window can see it." Stops at 1699-1700: "the guaranteed overlaps from tooth sharing number `T(y)` where closing the Legendre deficit would need on the order of `K log log y` of them."
- 1681-1685: "**Each level's output becomes structure inside the machine at the next level.**" Stops at 1700-1703 (the live question, not answered).
- 1716-1720 and 1730-1731: every gear walks the 6-cycle at speed +/-1; "A gear wastes half its teeth, spends one protecting a twin, and only two do work. That is the `q - 2` survivor count, derived from the walk."
- 1733-1735: "`q = 1 mod 6` sits in slot 1 itself, so its *first* tooth, at `n = q`, kills slot 1 ... Every gear's first tooth kills its own pair."
- 1759-1761: one-kill lemma from the tooth distance `2u_q`. Stops at 1777-1779: "It dies at `y = 13` ... the bound says nothing once `sum 2/q` passes 1".
- 1790-1793: "The single quantity the capacity count throws away is overlap: it charges every gear its full capacity as if no two gears ever killed the same slot."
- 1826-1847: overlap bound bites only when the excluded tail sum is below the group's survivor density. Stops at 1844-1845: "the group must contain all but a `1 / log y` fraction of the gears, and its period is still exponential in `y`."
- 1878-1882: the phase walk "is only legitimate once all of them are at or below the certifying bound, that is `6k + 1 >= max(S)^2`. Below that the small gears would self-block slots they have no authority over".
- 1910-1921: "**The combined sub-machine filters out precisely the candidates that were cheapest to reject.**" Stops at 1918-1921: "confirming a genuine twin requires consulting every gear to `sqrt(6k + 1)` ... no rearrangement of the openings avoids it."
- 1947-1952: "The jump must dodge two arithmetic progressions per gear, so solving for the first legal jump over all gears at once is the CRT of the whole gear set, whose period is the primorial. The distance for one gear is free; the distance for the whole set is the problem itself."
- 1994-1997: "**a closed form proved correct once needs no per-instance certification**, so the `pi(sqrt(6k))` gear scan is a cost of brute computation, not an obstruction to the goal."
- 2017-2020: "gear `q` cannot bite whenever `q | 6k + c` for any `c` not congruent to `+/-1 mod q`, because then `6k +/- 1 = -c +/- 1`, neither zero." Stops at 2042-2050: "**`sqrt k` against `log log k`**"; "`M <= 6k + c`, so that channel protects at most `log_5 (6k + c)` gears"; "**z forced, `e^{z/2}` demanded.**"
- 2094-2098 and 2117-2122: every `k1 + m P` has the same residue at every gear at most z; "The validity window of section 2 is therefore forced rather than an artefact of the method: the gear set must reach `sqrt(6k)`." Stops at 2124-2128 (what it leaves).

## Stretch 2: lines 2130-2911 (sections 24 to 34)

### a. OBJECTS

- Exposure frame (2132-2135): "every gear is a schedule of open intervals, and a twin is a point covered by an open interval of every gear at once. Nothing here counts kills."
- Exposure schedule (2139-2142, 2153-2154): long arc `q - 2 u_q - 1` "about 2q/3", short arc `2 u_q - 1` "about q/3, centred on the shield"; "From slot `k` the gear stays exposed for `d_q = min((u_q - k) mod q, (-u_q - k) mod q)` more steps, then shuts for exactly one step, then reopens on the far arc."
- Constraining gear (2160-2161): "A gear can only matter over the next `W` steps if its current opening *ends* inside the window, `d_q <= W`."
- The sweep (2176-2179): "The sweep asks each group where its next joint exposure is at or after the candidate, takes the furthest answer, and repeats until all agree."
- Exposure-ending event with cofactor (2211-2213): "gear `q`'s opening ends at slot `k` because `6k +/- 1 = q j`. That indexes the events by pairs `(q, j)` and splits them by whether `j >= q`."
- Root event and redundant block (2217-2227): redundant = "a gear closing a slot from above its own square root, where a smaller factor was already responsible".
- Fragile slot (2234-2235): a slot with exactly one exposure-ending, "a single gear is all that closes them".
- Streaming exposure generator (2248-2250): "each gear holds one cursor per tooth at its next shut, advances by its own period, and every slot never shut is a twin."
- Rotation index (2272-2279): "Rotation `j` puts the block at `n = jq`, in slot `jq mod 6`"; `j = +/-1 mod 6` threatens, `j = 0 mod 6` shields, otherwise harmless.
- Maximal exposed runs of a gear set over its full period (2304).
- Rotation-frame schedule (2355-2358): `j0 = (6m - 1) // q`; next threatening rotation "least j >= j0 with jq = +/-1 mod 6"; slot threatened `(jq + 1)/6 if jq = 5 mod 6, else (jq - 1)/6`.
- (factor, cofactor) pairs (2379-2381): "Gear `q` threatening on rotation `j` means the blocked number is exactly `q j`."
- Offset (2397-2401): "`e_q = 6m mod q` - the distance from its last block to the midpoint `6m`"; exposed at both members when `e_q not in {1, q - 1}`; shields when `e_q = 0`.
- Crossed threat (2408-2415): `X_crossed = 1 + q ((-2 q^{-1}) mod q')`; four threat positions `m = 6^{-1} X mod q q'` for `X` in `{+1, -1, X_crossed, -X_crossed}`.
- Square roots of unity (2420-2426): `{ X : X = +/-1 mod q for every q in S } = { X : X^2 = 1 mod P }`.
- gcd form (2433, 2438): `gcd(36 m^2 - 1, prod S) = 1`; `gcd(36 m^2 - 1, primorial(sqrt(6m + 1))) = 1`.
- `N = 6m` form (2466-2469).
- Order form (2476-2479): threatens `ord_q(6m) <= 2`; exposed `ord_q(6m) >= 3, or q | m`.
- Two units two apart (2487-2489).
- CRT minimisation (2496-2501): "minimise CRT(v) above a given bound, subject to v_q not in {0, -2} for every gear q <= y".
- Consecutive-unit gap (2509-2510): "Forbidding one residue per coordinate instead of two gives the gaps between consecutive units mod `P`, which is Jacobsthal's function."
- Validator and constructor (2521-2525): the gcd condition "decides membership, it does not produce members".
- Three restriction mechanisms (2527-2580): order restriction `N = a^n`; congruence restriction `N = x^2 + 2`; cyclotomic restriction `q | Phi_k(x)`.
- Tables A, B, C (2607-2648): each window and the slot it attacks; pairwise coincidence; run count.
- Candidate localisation rule (2652-2653): "the first exposed slot is the smallest positive integer that is neither `u_q` nor `q - u_q` for any gear."
- n-wise lattice (2688-2690): "a set of `n` gears has `2^n - 1` sub-machines and the alignment structure lives in all of them."
- Exposed NUMBERS and exposed SLOTS (2694-2695): "single members surviving: count 2 prod (q - 1) per period 6P"; "both members surviving: count prod (q - 2) per period P".
- Threat-multiplicity generating polynomial (2718): `p(x) = prod over q in S of (q - 2 + 2x)`.
- Single-member polynomial (2748): `prod (q - 1 + x)`.
- Phase (2771-2777): `ph(m) = (m mod q) over the gears q`; "the phase walks the diagonal of the product of cyclic groups."
- Small-gear floor (2781-2783): "the least exposed offset is a lower bound on the step count".
- f-vector (2797-2798): "the step count is the **mex of the f-vector**, where `f_q` is gear `q`'s distance to its next threat, and `f_q` is determined by `6m mod q`."
- Hyperbolic block (2803-2809): "where `c = floor(6m/q)` is constant - that is, `q` in `(6m/(c+1), 6m/c]` - the phase is **linear in the gear**: `6m mod q = 6m - c q`"; block length `6m/(c(c+1))`.
- Cofactor coordinates (2852-2859): "cofactor `j` threatens slots `m = +/- 6^{-1} mod j`"; "each cofactor fires **at most once** in a window, since `j > 6W`, and a cofactor only fires at all when its quotient is a gear."

### b. EXACT LAWS

- Arc law (2139-2156): "every gear is exposed for two thirds of its cycle in one run and one third in the other, at every scale". Status: "exact at every scale, since `2 u_q = (q +/- 1)/3`"; table for gears 101, 1009, 100003, 1000003.
- Constraint concentration at `k0 = 10^12 + 1`, 179643 gears (2163-2167): W = 16: 60 constrain; W = 128: 299; W = 512: 940. Status: measured.
- Sweep (2181-2189): J found 7, 14, 132, 86, 22 in 2, 4, 29, 16, 6 sweep rounds. Status: "Verified against independent primality, with eight groups of period at most 2 million".
- Root law (2217-2221): "For a slot in the validity window, every exposure-ending has cofactor at least the gear: `j = m/q >= y^2/y = y >= q`". Status: derived in one line; measured "over a window of 1024 slots at `k0 = 10^12 + 1` with 179643 gears: **4327 events, 4327 root, 0 redundant.**"
- Fragile slots (2234-2240): "9 slots have zero exposure-endings and are twins, and **55 slots have exactly one**"; closing gears "from 5 up to 353057". Status: measured, one window.
- Streaming generator (2252-2260): 1523 twins in span 10^5 at 10^9; 9104 in 10^6 at 10^12; 6882 at 10^14; 5232 at 10^16. "Spot-checked against independent primality at every scale."
- Rotation law (2272-2292): "**Four rotations in every six are harmless to twins.**" Threats spaced `4q` then `2q` in n; "Verified gear by gear" for 5, 7, 11, 29 with runs 2, 1; 4, 1; 6, 3; 18, 9.
- Alignment law (2307-2318): "The longest exposed run of a gear set equals the long arc of its *smallest* gear, `q_min - 2 u_min - 1`, no matter how many other gears are added." Status: "Zero failures over 103 gear sets, including sets of five and six gears"; reason given by CRT (2318-2322).
- 2324: "The shortest run is always 1 - every gear set has isolated exposed slots." Status: stated.
- Corollary (2330-2332): "the pattern of all gears up to `y` always contains two consecutive exposed slots".
- Rotation-frame schedule against tooth form (2360-2362): "over all gears to 5000 at five different slots including `10^12 + 1`: **3335 comparisons, zero disagreements.**"
- Rotation index is cofactor (2379-2388): harmless cofactors `j = 0, 2, 3, 4 mod 6`; root law re-derived.
- Common tick (2403): "as `m` advances by one, **every** `e_q` advances by exactly 6."
- Crossed-threat formula (2412-2416): "Verified against direct computation for all 28 pairs of gears up to 29: zero failures."
- Square roots of unity (2425-2427): "**the slots threatened by every gear at once are the square roots of unity modulo the period, scaled by `6^{-1}`**. Verified for sets of one to four gears: the count is `2^n`".
- gcd law (2433-2440): `m is exposed by every gear in S <=> gcd(36 m^2 - 1, prod S) = 1`, "verified over 11996 checks across five gear sets with zero disagreements"; `m is a twin slot <=> gcd(36 m^2 - 1, primorial(sqrt(6m + 1))) = 1`, "verified for `m = 1 .. 3999` against direct primality, zero mismatches."
- Shield law derived (2448-2450): "`gcd(36 m^2 - 1, m) = 1` identically, since `36 m^2 - 1 = -1 mod m`."
- Order form (2478-2483): "Verified over 8985 checks with zero disagreements"; subgroup `(Z/2)^n` "confirmed for sets up to four gears".
- Units two apart (2489-2492): "Verified at `y = 5, 7, 11, 13, 17, 19, 23, 29`: the count of difference-2 unit pairs below `y^2` equals the twin count below `y^2` exactly - 2, 4, 7, 9, 15, 17, 21, 28."
- Largest consecutive-unit gap (2510-2511): 6, 10, 14, 22, 26, 34 for y = 5, 7, 11, 13, 17, 19. Measured.
- Order restriction (2531-2546): gears that can threaten `N = a^n` "at most `2 n log_2 a`"; table (a = 2, n = 13, 17, 19: 0 gears can threaten; a = 3, n = 11: 2 of 79; a = 10, n = 6: 5 of 166); "**The family yields exactly one twin, `(3, 5)`.**" Status: argument from "the cyclotomic factorisation".
- Congruence restriction (2554-2562): "every odd prime factor of `N - 1` is `1 mod 4` and every prime factor of `N + 1` is `1 mod 3`"; "Verified with zero violations over all factorisations for `x = 2 .. 399`"; "of 25995 gears below 300000 only 6512 are excluded, a **constant 1.33x** reduction."
- Cyclotomic restriction (2566-2568): "`q | Phi_k(x)` forces `q = 1 mod k` for `q` not dividing `k`, verified for `k = 5, 7, 8, 9, 12, 15`".
- Table A (2615-2617): "**u_q = k <=> q is 6k - 1 or 6k + 1**"; "verified for every gear to 60."
- Table B (2623-2626): "the number of slots threatened by both is **exactly 4**"; first coincidences `(5,7) -> 1`, `(11,13) -> 2`, `(17,19) -> 3`, `(5,23) -> 4`.
- Table C (2630-2643): distinct threat slots `2q + 2r - 4`; adjacent threat slots "**exactly 8**"; `runs = 2(q + r - 6)`, "zero failures over all 66 pairs of gears to 45"; family "verified over 67 gear sets with zero failures": exposed slots `prod (q - 2)`; 2 consecutive exposed `prod (q - 4)`; exposed runs `prod (q - 2) - prod (q - 4)`; k consecutive exposed `prod (q - 2k), valid while q >= 6(k - 1)`.
- 2645-2648: "`(7, 11)` has 10 triple-alignments, not `prod (q - 6) = 5`"; "any set containing 5 caps at length 2".
- Exposed-number count (2694-2699): "checked by direct enumeration for `(5), (5,7), (7,11), (5,7,11)` and agrees."
- 2701-2706: "fraction of exposed numbers belonging to an exposed slot = prod (q - 2)/(q - 1)", values 0.750 down to 0.395 for gears up to 5..37.
- 2708: "Every sub-machine has `P mod 6` equal to 1 or 5".
- Generating polynomial (2713-2725): slots threatened by precisely the gears of T number `2^{|T|} prod_{q not in T} (q - 2)`; "Verified over 30 gear sets of sizes 1 to 5 with zero mismatches"; examples (5, 7): [15, 16, 4]; (5, 7, 11): [135, 174, 68, 8]; (5, 7, 11, 13): [1485, 2184, 1096, 224, 16].
- Evaluations (2732-2740): `p(1) = P`; `p(0) = prod (q - 2)`; `p(1 - k) = prod (q - 2k)`; `p(0) - p(-1)` number of exposed runs. "Verified with zero failures." Validity: "`(7, 11, 13)` has `p(-2) = 35` but 70 triple-alignments ... `(11, 13, 17)` gives `p(-2) = 385 =` the true count."
- Phase diagonal (2775-2777): "By CRT that diagonal covers the whole product exactly once per period".
- Floor at `m = 10^12 + 1` (2785-2795): floor 1 from (5,7,11,13) "against a true step of **86**"; 24 proposed candidates each killed by a gear outside the sub-machine.
- Hyperbola blocks (2811-2821): "block length = 6m/(c(c+1)) < 6m/(6m) = 1"; "Measured at `m = 10^12 + 1` over all 179643 gears: **179643 distinct values of c, maximum gears sharing a block = 1, blocks containing two or more gears = 0.**"
- Cofactor blocks (2863-2870): `c = q` when `q j <= 6m`, `q - 1` when `q j > 6m`; "Measured over 438 cases: `q - c` is 0 in 288 and 1 in 150, never anything else."
- Phase slope (2876-2887): "Within a block the phase difference between consecutive cofactors is exactly `c`"; four table rows.
- Duality (2893-2898): "gear 5 has 2 x 10^11 cofactors in its block, gear 10007 has 59910, gear 1000003 has 6, and gear 2449487 has exactly 1 - with `sqrt(6m) = 2449489`."

### c. UNEXPLAINED REGULARITIES

- 2183-2191: sweep rounds 2, 4, 29, 16, 6 against 7, 14, 132, 86, 22 steps, "roughly a quarter to a fifth as many jumps as there are steps". No mechanism for the ratio.
- 2234-2236: in a 1024-slot window, 55 slots have exactly one exposure-ending and 9 have none. No mechanism for the count.
- 2262: "Consecutive-slot gaps in that range run from 1 to 1030."
- 2324: "The shortest run is always 1 - every gear set has isolated exposed slots." Stated without reason.
- 2510-2511: largest consecutive-unit gap 6, 10, 14, 22, 26, 34: "No closed form is known for that either".
- 2654-2655: the mex rule "matches ... at every `y` from 5 to 37" before failing at y = 41; the document gives the reason for the failure (2668-2671) but not for the agreement up to 37.

### d. OWNER'S WORDS

None attributed in this stretch. Framing sentences in the document's own voice that describe a change of direction: 2132-2135 ("Sections 18 to 23 kept sliding back into asking which gear kills a slot. This section states the machine the other way up"); 2392 ("Sections 24 to 27 kept re-expressing the machine."); 2604-2605 ("with the aim of reading the step count out of the relationships rather than stepping").

### e. CLOSINGS

- 2201-2207, bounded-depth navigation in the exposure frame. "It does not change the section 23 conclusion ... The construction of section 23b therefore refutes bounded-depth navigation in the exposure frame exactly as it does in the blocking frame." Class (ii), citing section 23b.
- 2334-2337, alignment law as a route to the window. "What it withholds is location. The law says *somewhere in the period*, and the period is the primorial while the validity window is the first `y^2/6` slots ... the same boundary the whole programme keeps arriving at". Closed by the period-against-window argument; no refuting instance.
- 2507-2517, refining the slip arithmetic. "the closed form will not come from refining the slip arithmetic, because the slip arithmetic is now fully solved and expressed"; the easier sibling carries a label: "which is Jacobsthal's function ... No closed form is known for that either" (2510-2511). Class (iii) for the sibling.
- 2543-2550, order restriction. "It is also empty ... **The family yields exactly one twin, `(3, 5)`.**" Class (ii): argument at 2543-2546 and 2548-2550.
- 2559-2562, congruence restriction. "a **constant 1.33x** reduction. A congruence condition to a fixed modulus can only ever exclude a fixed proportion." Class (i) for the number (6512 of 25995), with class (iv) reasoning.
- 2570-2580, cyclotomic restriction. "The reduction is linear in `phi(k)` while the demand is exponential in `phi(k)`. It never catches up." Class (iv).
- 2588-2592, validator to constructor. "So the validator cannot be turned into a constructor by any of the three restriction mechanisms."
- 2658-2671, the localisation rule. "**It is false.** Tested to `y = 509`"; class (i): "41 | 8 | 10", "509 | 20 | 87"; "slot 20 *is* threatened, by gear 7 at its third threat `6 + 2 * 7`."
- 2680-2684, the table programme for location. "They do not determine **where** ... any rule built from a bounded number of threats per gear must under-block". Class (ii) by argument, after the class (i) refutation above.
- 2761-2766, generating polynomial for location. "Not addressed: location. `p(x)` is invariant under any relabelling of the residues ... the counts are solved exactly and completely; the phase carries all the remaining difficulty." Class (iv): the object is a count and is set aside for that reason.
- 2785-2787, small-gear phase floor. "It is also weak." Class (i): "the floor from `(5,7,11,13)` is **1** against a true step of **86**".
- 2801-2821, divisor-hyperbola relation between gear phases. "The one structure that would relate them dies at the square root". Class (ii) by 2811-2813, with class (i) measurement at 2815-2816.
- 2904-2911, cofactor reindexing. "**The cofactor side supplies no relation between the phases of different gears** ... it survives the duality." Class (i)/(ii): table 2878-2887 and the argument at 2885-2889.

### f. LOOSE ENDS

- 2192-2194: "the fix is a queue keyed on when each gear next shuts, which costs one `d_q` per gear to build." The streaming generator of 25c (2248-2250) is a cursor form; a queue-keyed sweep is not reported in the lines read.
- 2206-2207: "The open question in exposure language is: **which gears have an opening that ends inside the window**, and those are precisely the gears dividing one of the `2W` window numbers."
- 2330-2332: quadruplet corollary ("the admissible pattern structurally supports prime quadruplets at every level") - not followed.
- 2504-2505 and 2516-2517: "Any closed form must solve this minimisation." "It has to come from the structure of that minimisation."
- 2594-2596: "A constructor therefore needs a factor-restriction mechanism that is neither order-type nor congruence-type. None is known to this programme, and identifying one - or showing the two types are exhaustive - is the concrete open problem the gcd formulation leaves behind."
- 2683-2684: "A localisation rule has to consume every gear's whole progression".
- 2830-2831: "a closed form needs the f-vector's joint structure".
- 2837-2840: "Any phase-based rule must relate gears by something other than the divisor hyperbola - which is the sharpest statement of the remaining problem this programme has".

### g. CONSTRUCTION ARGUMENTS

- 2169-2172: "a large gear's open run is about `2q/3`, vastly longer than any window of interest, so it can only constrain when we happen to sit within `W` of one of its two teeth."
- 2176-2178: "Because a single gear's shut phase is one step long, one gear never advances a candidate by more than one. Combined sub-machines do: a group has long shut runs". Stops at 2192-2193: "not in total work, since the gears outside the groups are still consulted each round".
- 2202-2206: "If two slots agree at every gear up to `z`, they agree on *every exposure quantity* too ... since all of those are functions of `k mod q`."
- 2217-2227: "every exposure-ending has cofactor at least the gear ... the redundant-block category ... simply cannot arise inside the validity window. Every gear meeting the window is meeting ground it is the smallest factor of." Followed at 2229-2230 by "this is not a statement about overlap."
- 2242-2244: "The fragile slots closed by a *large* gear are precisely what defeats bounded-depth navigation ... to a gear set stopping below 150697, slot +19 is indistinguishable from slot +86."
- 2272-2292: "In `n`-space a gear blocks **once per rotation** ... over six rotations the block visits all six slots once"; "'two per `q` twin slots' comes from the two threatening rotations, not from two blocks."
- 2318-2322: "by CRT every relative phase of the other gears occurs somewhere in the period, so there is a position at which none of their threats falls inside the smallest gear's long arc, leaving it fully exposed. Adding gears cannot shorten the longest run because it cannot remove that position." Stops at 2334-2336: "The law says *somewhere in the period*, and the period is the primorial while the validity window is the first `y^2/6` slots."
- 2379-2388: "rotation arithmetic is cofactor arithmetic ... which is why only a third of a gear's blocks are ever relevant, and why exactly two of every six are dangerous"; "inside the validity window the cofactor of any threat satisfies `j = n/q >= y^2/y = y >= q`".
- 2403-2404: "All gears tick at the same rate; only the modulus differs, and the danger zone is the two states either side of zero."
- 2448-2450: "if `q | m` then `q` cannot divide `36 m^2 - 1`: **shields and threats are automatically disjoint**".
- 2454-2456: single quadratic form; stops at "evaluating the gcd needs the primorial, which is exponential in `y`".
- 2496-2505: units mod P as CRT vectors with two forbidden residues per coordinate; stops at "Any closed form must solve this minimisation."
- 2531-2550: order restriction: "`q | N^2 - 1 = a^{2n} - 1` requires `ord_q(a) | 2n`". Stops at 2543-2546: "The cyclotomic factorisation gives `a - 1` as an algebraic factor of `a^n - 1`, so `a` must be 2; and for `a = 2`, one of `2^k - 1`, `2^k + 1` is divisible by 3 for every `k > 2`".
- 2554-2562: congruence restriction; stops at "A congruence condition to a fixed modulus can only ever exclude a fixed proportion."
- 2566-2580: cyclotomic restriction; stops at "The reduction is linear in `phi(k)` while the demand is exponential in `phi(k)`."
- 2630-2635: run count from threat slots minus adjacencies.
- 2645-2648: "for `q = 7` the two threats are only `2u = 2` apart so the forbidden residues collide. Runs of length 3 therefore require every gear at least 11, and any set containing 5 caps at length 2".
- 2668-2671 and 2681-2684: "The rule only carries each gear's first two threats and ignores the periodic repeats, so it under-blocks"; "any rule built from a bounded number of threats per gear must under-block, since each gear threatens with full periodicity."
- 2703-2705: "a gear removes members at rate `(q-1)/q` but removes slots at rate `(q-2)/q`, so slots thin faster than members by exactly that product".
- 2713-2716: "each threatening gear contributes 2 residues and each non-threatening gear contributes `q - 2`".
- 2751-2753: "a gear blocks once per rotation, and of six rotations exactly two threaten a twin. The 6-cycle is what converts one polynomial into the other".
- 2761-2764: "`p(x)` is invariant under any relabelling of the residues ... The step count depends on phase, and the generating polynomial has none."
- 2781-2783: "the remaining gears can only remove candidates, never add them." Stops at 2785-2787 (floor 1 against 86).
- 2811-2817: "gears satisfy `q <= sqrt(6m)`, which forces `c >= sqrt(6m)`, and then block length ... < 1 ... Every gear sits alone in its block, so the linear relation never connects two gears."
- 2885-2889: "the linear relation the cofactor side makes available **is** that gear's arithmetic progression of multiples, restated. It relates cofactors sharing a gear; it never relates two different gears."
- 2900-2902: "below `sqrt(6m)` a gear owns many cofactors and no two gears share a block; above it, cofactors are crowded into blocks but their quotients are no longer gears."

## Stretch 3: lines 2913-3169 (sections 35 to 38; line 3169 is the last line of the file)

### a. OBJECTS

- Threat-count signal (2921-2924): "a *sum* of per-gear indicators, so it is supported on the rationals `k/q`; gear `q`'s indicator of `{+/- u_q}` transforms to `(2/q) cos(2 pi k u_q / q)`".
- Exposure signal (2926): "a *product*, `E(m) = prod_q e_q(m mod q)`".
- Factorised transform (2929-2932): `Ehat(k) = prod_q ehat_q(k t_q mod q)`, `t_q = (P/q)^{-1} mod q`; `ehat_q(0) = (q - 2)/q`; `ehat_q(c != 0) = -(2/q) cos(2 pi c u_q / q)`.
- Beat order (2945-2947): "A frequency where only one gear has a nonzero component is that gear's fundamental; where several do, it is a combination tone, and its amplitude is the *product* of the participating factors".
- Order-at-most-1 reconstruction (2971-2973): `E_1(m) = sum_q w_q e_q(m) + const, w_q = prod over other gears of (q' - 2)/q'`.
- Full-spectrum pipeline (3006-3007): "take all gears up to `ceil(sqrt(6 m0))`, evaluate the exposure signal from its full spectrum, and stop at the first slot where it equals 1."
- L1 norm of the spectrum (3023-3026): `||Ehat||_1 = prod over q of [ (q-2)/q + (2/q) sum over c != 0 of |cos(2 pi c u_q / q)| ]`.
- Per-gear efficiency, total incidences, coverage multiplicity of an extremal covering (3099-3100, 3119-3123): "how much of the run each divisor actually covers against the most it could".
- Covering-vector count (3145-3154): "coverings are offset vectors, of which there are only `P = prod q`"; "N(L) counts offset vectors covering a run of length L and d = prod (1 - 2/q)".

### b. EXACT LAWS

- Spectrum factorisation (2929-2935). Status: "Verified against the FFT for gears `(5,7,11,13)`: maximum deviation **1.1e-16 across all 5005 frequencies**, imaginary part 8e-18."
- Twist (2937-2941): the CRT component of a frequency is `k t_q mod q`, not `k mod q`; the first version "happened to agree at `k = 0, 143, 1001`, which is exactly where the twist is trivial."
- Beat table for (5,7,11,13) (2949-2957): order 0: 1 frequency, energy share 0.2967; order 1: 32, 0.4364; order 2: 364, 0.2190; order 3: 1728, 0.0448; order 4: 2880, 0.0032. Measured.
- Low-order truncation (2968-2969): "Keeping only beat order at most 1 - 33 of 5005 frequencies - and reconstructing, the largest 1485 values sit on exactly the 1485 exposed slots. Precision 1.0000."
- `E_1` identity (2971-2976): "verified to 5e-16, with weights `0.4945, 0.4154, 0.3626, 0.3506` for gears `5, 7, 11, 13`. Every exposed slot receives the identical value `0.733067`".
- Pipeline (3010-3018): spectral J equals cursor J at m0 = 50, 100, 200, 400 (2, 3, 5, 25); "exact to 1.9e-15 over the slots tested".
- L1 norm (3028-3039): "Per-gear factors measured: 1.494, 1.713, 1.914, 1.969, 2.040, 2.064, 2.100, 2.136 for gears 5 to 29 - about **2.06 per gear**, approaching `1 + 4/pi`"; L1 norm 9.6, 40.6, 182, 846, 4014 for gears up to 13, 19, 29, 37, 43; "at `m = 10^12`, with `n = 179643`, the L1 norm is around `10^56000`."
- Inclusion-exclusion identity (3045-3048): `E = prod (1 - I_q) = sum over T of (-1)^{|T|} prod_{q in T} I_q`; "exact evaluation costs `2^n` terms".
- Room table (3080-3095): ratio `F_k / (y^2/6)` listed as 0.480, 0.347, 0.374, 0.386, 0.307, 0.362, 0.386, 0.325, 0.334 for y = 5..43; text: "The ratio sits between 0.31 and 0.61 with no upward trend, and `F_k = 0.055 y^2` fits the data well - it predicts 102 at `y = 43` against the true 103." Status: measured on exact values.
- Efficiency table (3102-3111): y = 19: L = 74, efficiency all 1.000, incidences 146; y = 23: 101, 0.800-1.000, 204; y = 29: 128, 0.833-1.000, 266; y = 31: 173, 0.833-1.000, 370. "Every divisor is needed at every `y` - none is redundant".
- Multiplicity (3119-3123): "1.973 against 1.911, 2.020 against 1.998, 2.078 against 2.067, 2.139 against 2.131"; at y = 31 distribution `{1: 56, 2: 63, 3: 37, 4: 10, 5: 5, 6: 2}`.
- Counting form (3128-3130): `L * mult = total incidences <= sum_q 2 ceil(L/q)`, so `L <= 2 pi(y) / (mult - 2 sum_{q <= y} 1/q)`.
- Covering inequality (3153-3161): `N(L) <= P (1 - d)^L`. Status: "Verified with zero violations for every gear set containing 3 up to `P = 4.8` million, recovering `F_h = 6, 15, 21, 33, 54, 75` exactly. It **fails** for sets omitting 3"; "Status: the inequality is a conjecture, not a theorem." (3167). Consequence stated (3156-3158): "`F_h(y) <= ceil(log P / -log(1 - d))`, of order `y log^2 y`, which is below the `y^2/2` the window requires for every `y >= 23`. Since the exact values settle `y <= 43`, the two ranges overlap and the union is complete."

### c. UNEXPLAINED REGULARITIES

- 3028-3029: per-gear L1 factor "about **2.06 per gear**, approaching `1 + 4/pi`". No derivation of the limit is given.
- 3092-3095: "`F_k = 0.055 y^2` fits the data well - it predicts 102 at `y = 43` against the true 103"; ratio "with no upward trend". No mechanism.
- 3104-3111: per-gear efficiency "0.83 to 1.00, mostly exactly 1.00"; at y = 19 "all 1.000"; "Every divisor is needed at every `y`". No mechanism.
- 3119-3121: "Average coverage multiplicity in the extremal run matches `2 sum_{q <= y} 1/q` almost exactly". Stated as "what perfect efficiency forces"; the efficiency itself has no mechanism.
- 3132-3134: "Measured overlap in the extremal configurations is about 1 per position, so `mult ~ 2` - exactly the value perfect efficiency gives, and never more."
- 3160-3161: `N(L) <= P (1 - d)^L` holds "with zero violations for every gear set containing 3 up to `P = 4.8` million". A mechanism is given only for why it fails without 3 (3161-3165); the inequality itself is "a conjecture".

### d. OWNER'S WORDS

None attributed. Unattributed items: the word "beats" in quotes at 2916 ("the 'beats' where cycles reinforce"); the correction at 2959-2964 and 2999-3001 ("that grouping is wrong for this machine. A single low-amplitude combination tone landing on a slot is a gear blocking a prime, and discarding it loses the answer outright"), which the document follows through in section 36 (L1 norm, "**no beat can be dropped**", 3040).

### e. CLOSINGS

- 2959-2964 and 2999-3002, the energy-share reading of the beats. "Grouping beats by energy share and treating the small shares as minor is the wrong reading of this machine ... Nothing here may be discarded". Closed by the L1 measurement (class (i): table 3031-3037) and the argument at 3022-3023.
- 2977-2980, low-order truncation as a shortcut. "the quantity being thresholded is just 'do all gears expose' ... The spectrum contains no compression of the localisation information." Class (ii) by the `E_1` identity (2971-2975).
- 2989-2995, the interval count. "the beats are the error term ... which is the same statement as the sieve barrier, now in spectral form rather than combinatorial form." Class (iii).
- 3039-3041, truncating the spectrum. "that is the exact statement that **no beat can be dropped**". Class (i): L1 table.
- 3069-3071, the spectral programme. "That is a definite answer to the spectral programme rather than a partial one: the beats are real, they are known in closed form, none of them may be discarded, and keeping them all costs `2^n` where the machine costs `n`." Class (ii) by 3045-3060.
- 3113-3117 and 3132-3139, tightening the capacity accounting. "the coverage is almost perfectly efficient, so the capacity bound is close to achievable and its failure is not slack"; "no counting argument of this shape can close it ... the price is not negotiable by tightening the accounting." Class (i) (tables 3102-3107 and the multiplicities at 3119-3123) leading to class (iv).
- Section 38 (3141-3169) is not closed: "Status: the inequality is a conjecture, not a theorem."

### f. LOOSE ENDS

- 2989-2992: "it locates where an analytic attack would have to work ... the entire difficulty is the sum over nonzero `k`." Not followed.
- 3064-3067: "the spectrum is usable for statements about the whole signal - its density, its correlations, its interval counts as a series". Not followed.
- 3127: "Any bound of the form `L <= something` from counting requires a lower bound on *forced* overlap."
- 3167-3169: "the inequality is a conjecture, not a theorem. It is the single missing step, and any proof of it must use the `q = 3` adjacency annihilation rather than a generic correlation inequality - precisely because it is false without 3." The document ends on this line; the write-up it points to (`docs/covering-bound-route.md`, 3143) is not in this lane's list.

### g. CONSTRUCTION ARGUMENTS

- 2926-2929: "The exposure signal is a *product* ... so by CRT its transform factorises".
- 2945-2947: a combination tone's "amplitude is the *product* of the participating factors, hence exponentially small in the number of gears taking part."
- 2960-2963: "A single low-amplitude combination tone landing on a slot is a gear blocking a prime; discarding it loses the answer outright."
- 2976-2980: "Every exposed slot receives the identical value `0.733067` because all its bits are set, and every threatened slot receives less ... computing it at one slot costs one evaluation per gear."
- 3022-3023: "`E(m)` is 0 or 1, so a truncated spectrum still decides it exactly provided the discarded tail is bounded by less than 1/2." Stops at 3039-3040: "the L1 norm is around `10^56000`."
- 3056-3060: "The exposure signal is a **product** of `n` per-gear factors; the spectrum is that product **expanded**. Expanding a product of `n` factors into its Fourier series produces `2^n` terms, and the gears are the factored form."
- 3113-3117: "Section 18d's bound charges each gear its maximum coverage ... The witnesses say otherwise: the coverage is almost perfectly efficient, so the capacity bound is close to achievable and its failure is not slack."
- 3127-3135: the bound "needs `mult` to exceed `2 sum 1/q ~ 2 log log y`". Stops at 3134-3135: "the required forced overlap is a factor `log log y` above what actually occurs".
- 3145-3149: "The constructor finds a twin in the window unless the whole window is threatened; that means a covering exists; and coverings are offset vectors, of which there are only `P = prod q`. If the number of covering vectors is provably below 1 there are none, and the failure is impossible. The count is an integer, so nothing probabilistic enters." Stops at 3167: "the inequality is a conjecture, not a theorem."
- 3161-3165: "adjacent positions are the only positively-correlated pairs, and their per-gear factor at `q = 3` is `1 - 3/3 = 0` exactly - gear 3 blocks `{o, o+1}` of three residues, so of any two adjacent positions at least one is always blocked by it. The 6-cycle annihilates the one term that would break the count."

---

# Document 2: docs/umbrellas-and-shields.md, lines 1-126 (whole file)

### a. OBJECTS

- Slot (3): "Slot k is the candidate pair `(6k-1, 6k+1)`."
- Teeth (6-8): "(2 residues) - the kills. The *left-kill tooth* at `k = u` (where `u = 6^{-1} mod q`) kills the left member: `q | 6k-1`. The *right-kill tooth* at `k = q-u` kills the right member: `q | 6k+1`."
- Shield (9-10): "(1 residue) - `k = 0 mod q`: the gear divides the midpoint `6k`, so it provably cannot divide either member."
- Umbrellas (11-14): "(q-3 residues in two runs) - the open runs between the teeth. The *short umbrella* (length `2u'-1`, with `u' = min(u, q-u)`) has the shield at its exact centre; the *long umbrella* (length `q-2u'-1`) is pure misses."
- The table (18-25): per gear 5..19, left-kill tooth, right-kill tooth, shield, short umbrella, long umbrella, short/long.
- Lap (41-44): "of every six rotations exactly two land on candidate members (one left, one right), one lands on a midpoint (shield), three land on ground gears 2 and 3 own (misses)."
- Low tooth (55): "`u' = round(q/6)` = the slot of the gear's own pair".
- Extended table (72-86): gears 5..47 with family, left tooth, right tooth, low u', diff.
- The u' column as a sequence (91): "1,1,2,2,3,3,4,5,5,6,7,7,8".
- Machine statement (121-122): "A twin slot is a slot standing under every relevant gear's umbrella at once (shield-centre or plain miss)."
- Reduction A in umbrella language (125-126): "whether an all-umbrella slot always occurs inside the certification window `6k+1 <= y^2`".

### b. EXACT LAWS

No kernel names are given in this document; laws are stated as identities with table checks.

- 3-4: "Per gear q >= 5, every residue of k mod q has exactly one role". Stated.
- 13-14: umbrella "Lengths tend to q/3 and 2q/3, since the tooth separation is `3^{-1} mod q`." Stated.
- 32-33: teeth sum to q: "The teeth are `+-u` ... negating one solution gives the other. So right tooth `= q - u` and the sum is q". Derived in text.
- 34-37: mirror: "`6(-k) + 1 = -(6k - 1)` ... The same single symmetry yields: teeth summing to q, the shield centred in the short umbrella, the whole pattern symmetric about slot 0, and the mirror axis at half of every machine's period." Stated.
- 44-47: "Gears = 1 mod 6 (7, 13, 19) walk the six slots in the opposite direction, so they kill right-then-left; gears = 5 mod 6 kill left-then-right. The kills are spaced 4-then-2 rotations (or 2-then-4)". Stated.
- 55-56: "**the low tooth is u' = round(q/6) = the slot of the gear's own pair** (the self-blocking law, twin-prime-program.md section 17c)". Stated with reference.
- 58-60: (a) "q = 5 mod 6 puts the *left*-kill tooth low, q = 1 mod 6 puts the *right*-kill tooth low."
- 61-62: (b) "difference = (2q -+ 1)/3 ... the long-way tooth separation, = long umbrella length + 1."
- 64-65: (c) "u' and u' - 1 by the mirror".
- 66-68: tooth-sharing law: "twin gears share their low tooth (29 and 31 both have min tooth 5 = their own pair (29,31))".
- 88-89: "The breaks fall exactly at prime gaps of 6 (23->29, 31->37)". Table check, gears to 47.
- 91-94: "**The u' column is the twin sequence.** ... a value appears twice exactly when slot u' is a twin pair (both 6u' +- 1 prime): doubles at 1 (5,7), 2 (11,13), 3 (17,19), 5 (29,31), 7 (41,43); singles at 4 (25 = 5^2), 6 (35 = 5*7), 8 (49 = 7^2)." Table check, gears to 47.
- 100-108: umbrella growth: "Both umbrellas grow linearly, ratio locked at 1:2"; values for gears 5, 11, 17, 23, 29, 41, 101, 1009 (short 1, 3, 5, 7, 9, 13, 33, 335; long 2, 6, 10, 14, 18, 26, 66, 672).
- 110-111: "2 kills per q slots, kill density 2/q -> 0."
- 123-125: "The umbrellas provably overlap somewhere in every period (the alignment law: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do)."

### c. UNEXPLAINED REGULARITIES

- 111-113: "Large gears are almost pure umbrella, and their rare teeth are precisely the fresh semiprime kills that the band-attribution matrix shows doing the deciding work at the twin margin." No mechanism is given here; the band-attribution matrix is not in this document.
- The three tooth patterns (51-53) are each given a mechanism (55-68), so they are not listed as unexplained.

### d. OWNER'S WORDS

No sentence is attributed to the owner by name. The document is headed "Session vocabulary, 2026-08-17" (3), and the words teeth / shield / umbrellas are that vocabulary. The observations at 51-53 are recorded as "Observed from the table: (a) the left/right teeth switch between low and high on successive gears; (b) the absolute tooth difference runs 3, 5, 7, 9, 11, 13; (c) the min tooth runs 1, 1, 2, 2, 3, 3 and the max tooth's distance from the last residue runs 0, 0, 1, 1, 2, 2." Followed through: yes, 55-68 reduce all three to "one identity" and 70-89 extend the table to gear 47 and mark where (a) and (b) break.

### e. CLOSINGS

- 59-60, the low/high alternation (a) as a rule. "The table alternated only because gears 5..19 alternate families - it breaks at 23 -> 29, both = 5 mod 6." Class (i): extended table row 81, "29 | 5 | *5* | 24 | 5 | 19 | breaks: same family twice; diff skips 17".
- 62-63, consecutive odd differences (b) as a rule. "Consecutive odds was an artifact of small prime gaps: at 23 it is 15, at 29 it jumps to 19, skipping 17." Class (i): rows 80-81 and 83 ("breaks again: same family twice; diff skips 23").

### f. LOOSE ENDS

- 94-96: "The machine's own tooth-index list duplicates precisely at the twin slots - the self-reference of section 17d ... visible in one column." Nothing later in the document uses it.
- 111-113: the "fresh semiprime kills ... doing the deciding work at the twin margin". Not followed here.
- 115-117: "a shield-effect whose neighbourhood extends like q/3." Not followed.
- 125-126: "The single open question of the programme is *where*: whether an all-umbrella slot always occurs inside the certification window `6k+1 <= y^2` - Reduction A in umbrella language." The document ends here.

### g. CONSTRUCTION ARGUMENTS

- 9-10: "the gear divides the midpoint `6k`, so it provably cannot divide either member. Structural safety for that pair, from this gear, forever."
- 32-37: "the left tooth solves `6k = +1 mod q`, the right solves `6k = -1`, and negating one solution gives the other ... killing lefts and killing rights are one event seen in a mirror held at the shield."
- 41-47: "In n-space a gear blocks once per rotation ... then the same score forever, advanced by q slots per lap."
- 100-104: "Two teeth cut the gear's circle into exactly two arcs ... the arc holding residue 0 wraps the ends - and it is always the *small* one, because it is the shield-centred arc with teeth at +-u' around it."
- 110-111: "every gear is always exactly one-third-plus-two-thirds umbrella, while its teeth thin out in absolute terms".
- 121-126: "The umbrellas provably overlap somewhere in every period (the alignment law: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do)." Stops at 125-126: "The single open question of the programme is *where*".

---

# Document 3: research/stack/r8/results_anchors_blind.md, lines 1-13 (whole file)

### a. OBJECTS

- "Family B (blind-class) anchors" (1), "Built by `research/stack/r8/anchors_blind.py`" (3). The file gives no definition of the family; it is a results table.
- Table columns (5): "anchors", "verification failures", "coverage of 5", "coverage of 7", "twins certified for 5 and 7 (B alone)", "twins certified (B + base)", "total window twins", "struck columns certified", "walk length min/median/max", "anchors twins / not twins", "anchors machine-open / struck".

### b. EXACT LAWS (all measured; rows q = 31, 101, 211, 401, 1009; lines 7-11)

- Verification failures: 0 at every q.
- Coverage of 5: 3/3 at every q; coverage of 7: 5/5 at every q.
- "twins certified for 5 and 7 (B alone)": 30, 201, 626, 1789, 8278, equal to "total window twins" 30, 201, 626, 1789, 8278 in every row.
- "twins certified (B + base)": 0 in every row (as tabulated).
- "struck columns certified": 0 in every row.
- Walk length: "n/a" in every row.
- Anchor counts: 49, 709, 3161, 11466, 72701. Anchors twins / not twins: 21 / 28, 196 / 513, 627 / 2534, 1796 / 9670, 8299 / 64402. Anchors machine-open / struck: 21 / 28, 196 / 513, 623 / 2538, 1788 / 9678, 8278 / 64423.
- 13: "Window twins fully certified by family B alone (all gears): q=31: 0, q=101: 0, q=211: 0, q=401: 0, q=1009: 0."

### c. UNEXPLAINED REGULARITIES (the file contains no explanatory text)

- "twins certified for 5 and 7 (B alone)" equals total window twins in all five rows (7-11), 0 exceptions.
- "Window twins fully certified by family B alone (all gears)" is 0 at all five q (13).
- "struck columns certified" is 0 at all five q.
- "anchors twins" and "anchors machine-open" agree at q = 31 and 101 (21, 196) and differ at q = 211, 401, 1009 (627 vs 623; 1796 vs 1788; 8299 vs 8278); at q = 1009 the machine-open count 8278 equals the total window twins 8278.

### d. OWNER'S WORDS

none

### e. CLOSINGS

none (the file states no conclusion)

### f. LOOSE ENDS

none stated (no text beyond the table and line 13)

### g. CONSTRUCTION ARGUMENTS

none

---

# Document 4: research/stack/r8/results_anchors_caustic.md, lines 1-27 (whole file)

### a. OBJECTS

- Family C (caustic) anchors (3-5): "for each ordered pair of distinct gears (g, h), the columns g*g - 2 + 6i for 1 <= i < e(g,h), where e(g,h) is the first i >= 1 at which h strikes; K = {h}; deduplicated by column with K sets merged."
- Base anchors (5-7): "(home a = -1, K = all gears; gear pairs a = g with g, g+2 gears, K = all gears but g and g+2) are merged in by column for the 'C + base' figures."
- `e(g,h)` (4): "the first i >= 1 at which h strikes".
- `K(a)` (9, column "mean |K(a)|"): the merged K set of an anchor column.
- Side-check quantities (19-27): "pairs (g, h) with h < g"; tuples "(g, h, r, e(g,h))"; "the smallest s >= 1 with s*h - r*r > 0 and (s*h - r*r) = 0 mod 6". The file does not define r.

### b. EXACT LAWS (all measured; rows q = 31, 101, 211, 401, 1009; lines 11-15)

- Verification failures: 0 at every q.
- Gears fully covered: 3/9, 18/24, 39/45, 71/77, 161/167.
- First uncovered gear: "5 (0/3)" at every q.
- Twins certified (C alone): 0 at every q. Twins certified (C + base): 30, 201, 626, 1789, 8278, equal to total window twins in every row.
- Struck columns certified: 0 at every q.
- Walk length min/median/max: 3 / 5 / 8, 3 / 12 / 16, 3 / 21 / 26, 3 / 33 / 40, 3 / 68 / 79.
- Anchor counts 78, 839, 3655, 12566, 73759; anchors twins / not twins 17 / 61, 103 / 736, 361 / 3294, 904 / 11662, 3913 / 69846; mean |K(a)| 3.40, 7.21, 12.50, 20.46, 41.67.
- Side check, q = 101 only (19-27): 276 pairs with h < g; first ten (g, h, r, e): (7, 5, 2, 1), (11, 5, 1, 1), (11, 7, 4, 2), (13, 5, 3, 1), (13, 7, 6, 1), (13, 11, 2, 3), (17, 5, 2, 1), (17, 7, 3, 2), (17, 11, 6, 5), (17, 13, 4, 2); the s values for the same ten pairs: 2, 5, 4, 3, 6, 2, 2, 3, 6, 4.

### c. UNEXPLAINED REGULARITIES (the file contains no explanatory text)

- The number of gears not fully covered is 6 in every row (3/9, 18/24, 39/45, 71/77, 161/167), and the first uncovered gear is 5 with 0/3 in every row.
- Walk-length minimum is 3 at all five q.
- C alone certifies 0 window twins at every q; C + base certifies every window twin at every q.
- Struck columns certified is 0 at every q.
- In the side check the listed e(g,h) values (1, 1, 2, 1, 1, 3, 1, 2, 5, 2) and s values (2, 5, 4, 3, 6, 2, 2, 3, 6, 4) are printed side by side with no stated relation.

### d. OWNER'S WORDS

none

### e. CLOSINGS

none

### f. LOOSE ENDS

- 17-27: the "Side check (q = 101 only)" prints two lists and stops; no comparison or conclusion is written.

### g. CONSTRUCTION ARGUMENTS

none

---

# Document 5: research/stack/r8/results_anchors_squares.md, lines 1-9 (whole file)

### a. OBJECTS

- "Square anchors (family A)" (1). The file gives no definition; it is a results table with columns (3) "anchors", "verification failures", "gears fully covered", "first uncovered gear", "twins certified (A alone)", "twins certified (A + base)", "total window twins", "struck columns certified", "walk length min/median/max", "anchors that are twins / not twins".

### b. EXACT LAWS (all measured; rows q = 31, 101, 211, 401, 1009; lines 5-9)

- Verification failures: 0 at every q.
- Gears fully covered: "all 9", "all 24", "all 45", "all 77", "all 167"; first uncovered gear: "none" in every row.
- Twins certified (A alone) = twins certified (A + base) = total window twins: 30, 201, 626, 1789, 8278.
- Struck columns certified: 0 at every q.
- Walk length min/median/max: 5/7/9, 14/20/22, 30/36/41, 55/64/72, 132/144/159.
- Anchor counts 273, 2215, 8685, 28257, 153593; anchors that are twins / not twins 65 / 208, 294 / 1921, 787 / 7898, 1971 / 26286, 7719 / 145874.

### c. UNEXPLAINED REGULARITIES (the file contains no explanatory text)

- Family A alone certifies every window twin at all five q, 0 exceptions.
- Struck columns certified is 0 at all five q.
- Every gear is fully covered at all five q.

### d. OWNER'S WORDS

none

### e. CLOSINGS

none

### f. LOOSE ENDS

none stated

### g. CONSTRUCTION ARGUMENTS

none

---

# Document 6: docs/novel/README.md, lines 1-1509 (whole file)

Line numbers below are line numbers of docs/novel/README.md. The file is a register: rules (1-34), an index of findings (36-419), and a "Seeding backlog" list that continues the index (421 onward). Each index entry is reported once under (b) by its slug, with its stated status. Reported in stretches.

## Stretch 1: lines 1-420 (rules; index from merge-law to legal-word-length-mechanism)

### a. OBJECTS

- The register itself (3-5): "Anything the search produces that MIGHT be new to mathematics gets its own document here. 'Potentially novel' is the bar".
- Status vocabulary (15-16): "KERNEL-CHECKED / SCRIPT-VERIFIED (finite) / MEASURED (not proved) / CONJECTURED"; prior-art verdicts (21-22): "NOVEL AS FAR AS SEARCHED / KNOWN (cite) / PARTIAL OVERLAP"; "NOVEL* = novel as far as searched" (38).
- Merge law (40): "F(M+q') from the old machine's gap word alone".
- Literal chains (46): "literal chains <= 6 members forever, function of q' mod 210".
- gcd classes / corridor (48): "12 of 24 gcd classes forbidden, dichotomy".
- Paired Jacobsthal function h_2 / j_2 (57, 112): "exact h_2 values"; "the paired Jacobsthal function j_2".
- Extension-deficit ladder (59-62): "over complete winner sets: 9, 18, 36, and then ZERO at 23->29".
- Per-difference family F_d and fixed-twin ladder F(2,37..53) (66-67).
- Twin percentile (75): "twins at 13.3rd percentile of own family".
- Depth-sum (80): "sum_j W_j(g) = prod_q c_q(g), closed-form sum rule over all window depths".
- Machine DFT and golden mode (89-90): "spectral gap phi/3 machine-independent (gear 5's golden mode); T3 law 3u = (q+1)/2".
- Paired Holt recursion (92-94): "n_g(M+q') = sum coef(w) n_w(M), coef position-free".
- Renewal ladder (97-98): "nested closed-form CRT upper bounds on joint qualifying-gap counts mod primorials (exposure bound -> exact)".
- Matrix formulation (102-105): "F = nilpotency of BS = (x)S - (x)(ES); merge = lift-tensor-delete"; "charpoly(C_5) = (x-3)(x^2-x-1)^2".
- j_2 upper-bound ladder (112-125): rungs "1, 3E quasi-poly, 2E exp-19, 2E' 17, 2E'' 15, 2G 8.04162, 2G-inf floor 7.93727, 2 at 4.266 by citation".
- "Cover only the z-ROUGH numbers" restatement (188-190): "one log thinner than ordinary - the structural separation".
- Layered Erdos-Rankin construction (214-216): "the Erdos-Rankin construction run k times, one layer per available residue class, giving the k-class Jacobsthal function j_k".
- j_k family (246-252): "max over admissible k-tuples E of the largest gap between consecutive n with all n+E_i coprime to m"; covering restatement "j_k(P(z)) - 1 is the longest interval coverable by choosing at each prime p <= z a set S_p of classes with |S_p| <= min(k, p-1)".
- Unit-1 submission memo (273-278): "not a finding, a HANDOVER".
- c_q(g) and the pinch (279-281): "c_q(g) = q - nu_q({0,2,6g,6g+2})"; "pinch theorem N2 - sum N3 <= n_g <= N2"; n_g "the twin-slot gap population" (296).
- Non-tensor sector (299-300): "the part of the machine that does NOT factor over gears, measured as Schmidt rank across gear cuts".
- Farey-Chebyshev spectrum (309-311): "spec(BS + (BS)^T) = union over gaps g of {2cos(pi j/(g+1))}".
- Corridor-phase chain (326-329): spectrum "is the image of the e-th roots of unity ... under the Moebius map mu(w) = rho w/(1 - (1-rho)w)".
- Phase-vector reordering (335-336): "openings sorted by phase vector have exactly 2n distinct gaps (n gears)".
- Tooth counterfactual family (344-345): "keeping the gears and the survivor count and moving only the teeth (+-v_q over all (q-1)/2 half-widths)".
- Increment-law margin (352-353): "s_min - (F(M+q') - F_2(M))".
- Record law (370): "max(F_2, max_J Q*_J) = F(M+q')".
- Peel bound (381-382): "the PEEL BOUND on the FLANKS (min flank > s_min)".
- L(M) (386): "the depth cap, = A_kill - 1"; bare alternation "(a,b,a)"; self-mirror 2-window "(d_0, d_0)".
- Walk transform (388-390): "the distance-to-next-opening function W has What(m)(1 - e(m/P)) = -e(m/P) Ghat(m) at every nonzero frequency, where Ghat is the GAP-WEIGHTED opening transform".
- L_g(M) (411-412): "the length L_g(M) of the longest realised legal word (= A_kill - 1)".

### b. EXACT LAWS (index entries with their stated status)

- merge-law (40-42): "PROVED(paper)+SCRIPT-VERIFIED - PARTIAL OVERLAP".
- deletion-spacing (43-44): "merge deletions >= q-1 apart, tight - PROVED - PARTIAL OVERLAP".
- saturation-theorem (45): "q-1 > F(M) implies F(M+q) = F2(M) - PROVED - NOVEL*".
- literal-cap (46-47): "KERNEL-CHECKED in full since r20 (per-class cap table + census, LiteralCapTable.lean) - NOVEL*".
- corridor-law (48-49): "KERNEL-CHECKED - NOVEL*".
- polignac-cap (50-51): "capOf_le_twelve, all 8 gcd classes, empty axiom footprint - KERNEL-CHECKED".
- suppression-law (52-53): "joint qualifying-gap deficits x26/x6.7/x1400 + rate law - MEASURED".
- tooth-sharing-pinning (54-56): "twin gear pair pins 4 CRT kill classes closed-form - PROVED".
- paired-jacobsthal-values (57-74): "COMPUTED"; "h_2(19) = 258 replicated by exhaustive family scan"; "all 128 complete 23-winners lift to the full y=29 maximum h_2(29)=450, at exactly the four residues r = +-3, +-12 mod 29 the cap law predicts; certified by an independent 74-position witness"; "h_2(23)=366 also replicated exhaustively"; round 23: "delta-profile law (precision AND recall 100%), the 13->17 cap law (272 lifts, extension multiset {81:208, 84:32, 87:32}, the exact 9)"; "h_2 = 6 = p^2-p, so Conjecture 6 fails by EQUALITY at n = 2"; true maximiser counts "8, 16, 64 at y = 11, 13, 17".
- twin-percentile (75-79): "COMPUTED - NOVEL*"; "rank 385/2880, and the 31-class F_max/lambda spread 2.88..7.52 - reproduce exactly".
- depth-sum-identity (80-88): "PROVED+SCRIPT-VERIFIED (machines 11-29 exact) - PRIOR ART FOUND (harvester, 2026-08-24)"; round 26 kernel glue "Machine13.opSeq_shift (opSeq (n+1485) = opSeq n + 5005)".
- golden-spectral-gap (89-91): "PROVED+SCRIPT-VERIFIED - not yet checked".
- paired-holt-recursion (92-96): "SCRIPT-VERIFIED (4 rungs exact) - PARTIAL OVERLAP".
- renewal-ladder (97-101): "PROVED(validity)+SCRIPT-VERIFIED(values) - not yet checked (round 20)".
- matrix-formulation (102-111): "SCRIPT-VERIFIED (research/matrix_machine.py) - checked 2026-08-24 per piece".
- j2-upper-bound (112-187): "PROVED(paper)+SCRIPT-VERIFIED (exact rationals) - NOVEL*". Stated rungs: "j_2(p_n#) < 3^(n+1) log^2 p_n" (114); Theorem 2E "j_2(p_n#) <= 1.0963e10 p_n^19 (log p_n)^10 + 1 for every p_n >= 285" (135); Theorem 3E "j_2(p_n#) < p_n^(9.30 log log p_n) for all n >= 3, asymptotic constant exactly 2 lambda_* = 7.1822" (145-146); Theorems 2E'/2E'' "exponent 19 -> 17 FREE (N_pre = 1) and -> 15 at constant cost 135, with 15 PROVED THE FLOOR of FI 7.7 at kappa = 2" (169-170); Theorem 2G "j_2(p_n#) <= C p_n^8.04162 (8.04 log p_n + 1)(log p_n)^2 + 1 with log10 C = 57.5 at p_0 = 151, floor 7.93727" (179-180); "the UPPER-TAIL NESTED one is valid - 168,400 configurations, zero violations" (142-143); HR and ODC "PROVED TO BE ONE EQUATION ... SCRIPT-VERIFIED (research/j2_odc6.py)" (182-185).
- j2-lower-ladder (188-213): "THEOREM (P1): h_2(P(z)) >= (1.349+o(1)) z log z"; "PROVED(paper)+SCRIPT-VERIFIED (research/j2_lower2.py) - NOVEL*"; certificates "independently sieve-verified at z = 13..10^5 (as run they track ~0.7 z log^2 z)"; round 26: "(P1) is the first PROVED bound with a constant, not the first appearance of the order."
- layered-erdos-rankin (214-245): "j_2(P(x)) >= (1/(18 c_1) + o(1)) x A^3 C^2/B^4" (225); "the constant is 0.0127524" (227); "The greedy lemma is EXACT (two classes always capture 2N/p). theta = k exactly FAILS, so the constant is a supremum" (230-232); status "WRITTEN OUT - IT IS A THEOREM WITH AN EXPLICIT CONSTANT" (224), "NOVELTY QUALIFIED, checked first-hand 2026-08-29" (235).
- jk-family (246-272): "PROVED(paper) + SCRIPT-VERIFIED (research/jk_family.py, research/j2_odcpages.py, both ALL GREEN) - NOVEL*"; "j_3(P(3)) = 6, j_3(P(5)) = 24, j_3(P(7)) = 78 - is a first evaluation"; "beta_k = 1 + 2(e^(1/2k) - 1)^-1 in (4k-1, 4k+1)"; "CONJECTURE j_k(P(x)) = x (log x)^(2k-1+o(1))".
- paired-hlb-cycles (279-297): "PROVED(paper) +SCRIPT-VERIFIED, local-factor identity KERNEL-CHECKED - PARTIAL OVERLAP"; "word-level census transfer verified exact (6714 + 10489 words, two rungs)"; "EFFECTIVE Polignac in the paired sieve, y_0(g) = exp(Theta(sqrt g)) explicit (gap g provably occurs in M_y for every y >= y_0(g), no scan)".
- nontensor-sector (299-308): Schmidt rank "EXACTLY 2 at depth 1 (theorem, every cut every machine); <= 2n+1 across the merge cut (theorem ...)"; "TR_low = 6, 17, 54, 161, 326 at machines 11-23"; "PROVED(depth 1, merge cut, 2^n bound) + SCRIPT-VERIFIED ... - not yet checked (round 22)".
- farey-chebyshev-spectrum (309-325): "PROVED + SCRIPT-VERIFIED (research/nontensor_spec.py) - not yet checked (round 22)"; "<r~> = 0.703, ABOVE GUE"; round 26: "the multiplicity of 2cos(pi a/b) is Sigma(b) = #{gaps = -1 mod b}, INDEPENDENT of a"; true level counts "21/41/113/183/363/549/981/1813/2467 at m11..m41".
- corridor-eigenvalue-closed-form (326-333): "PROVED(model) + SCRIPT-VERIFIED(machine) - not yet checked (round 22)"; "Matches every measured lambda_2 (m11-23, mod 35 and 385) to 1-2% in modulus and < 1.8 deg in argument".
- two-n-gap-reordering (335-342): "PROVED + SCRIPT-VERIFIED (r27 ...) - KNOWN IN MECHANISM / PARTIAL OVERLAP, checked 2026-08-29".
- tooth-counterfactual-percentile (344-386): "SCRIPT-VERIFIED (exhaustive, exact) - not yet checked"; "the TWIN machine's F sits at the 17-26th percentile of the exhaustive counterfactual distribution at m11/13/17/19"; round 28: "the twin uses less of s_min - (F(M+q') - F_2(M)) than 67-82% of its own counterfactuals at every step"; "m19: 17.1 / 12.3 / 6.3 percentile for F/F_2/F_3; m23: F 11.9%, F_2 3.1%"; "THE INCREMENT LAW IS NOT GENERIC (violated by 13-22% of the family ...)"; "pinning v_q' = round(q'/6) drops violations to 0-6.5%"; round 29: "THE RECORD LAW IS FAMILY-WIDE: max(F_2, max_J Q*_J) = F(M+q') at ALL 27,570 counterfactual machines across five steps"; round 30: "max L is 1,3,3,3,5 at 7->11..19->23 against the real 0,1,1,1,2"; "P(L>=3 | not admissible) = 0.0000 at every step"; depth-2 slack "fails at exactly ONE of 14,616 old machines, which is the self-mirror 2-window (d_0, d_0) with d_0 = 25 (F_2 >= 2 d_0 is a theorem)".
- walk-transform-pole-identity (388-409): "PROVED (identities) + SCRIPT-VERIFIED to 5e-16 at m11..m19 - CHECKED 2026-09-03"; "sum_m |Shat|/P = prod_q S_q/q with S_q = (q-2) + sum_k |2cos(2 pi k/q)| is INDEPENDENT OF THE TEETH".
- legal-word-length-mechanism (411-419): "MEASURED - not yet checked"; model against real "3.7/3, 4.0/3, 4.0/2 at m29/31/37 against the naive 8/9/10".

### c. UNEXPLAINED REGULARITIES

- 52-53: suppression-law deficits "x26/x6.7/x1400 + rate law - MEASURED". No mechanism in the index line.
- 59-62: extension-deficit ladder "9, 18, 36, and then ZERO at 23->29". The residues are said to be what "the cap law predicts"; the zero itself has no mechanism stated here.
- 75: "twins at 13.3rd percentile of own family - COMPUTED".
- 193: P1 certificates "as run they track ~0.7 z log^2 z".
- 303-304: "TR_low = 6, 17, 54, 161, 326 at machines 11-23 ... the tensor rank grows ~ sqrt(P)".
- 330-333: corridor closed form matches "to 1-2% in modulus"; "the residual IS the anti-correlation".
- 344-350: twin machine's F "at the 17-26th percentile of the exhaustive counterfactual distribution"; the one pre-registered mechanism was "REFUTED in the sign" (349-350), and 363-367 says the effect is "an interaction, not a main effect".
- 352-357: increment-law margin favourable at "67-82%"; "at the TWO LARGEST machines the effect STRENGTHENS WITH DEPTH".
- 386: "P(L>=3 | not admissible) = 0.0000 at every step"; one failure in 14,616.
- 394-396: "Parseval puts 0.77/0.74/0.71/0.69 of the walk's energy in the closed-form part at m11..m19, DECREASING."
- 411-419: legal-word length within one unit of the independent-letter model; the count "collapses at the top (4 vs 279 at m29, 216 vs 1,610 then 0 vs 2.5 at m31, 27 vs 10,500 at length 2 on m37)".

### d. OWNER'S WORDS

No sentence is quoted from the owner in these lines. References to the human:

- 273-278: unit1-submission-memo "One page for the human ... the AI-assistance disclosure question flagged as the human's decision. THE SUBMISSION DECISION IS THE HUMAN'S; the memo does not recommend." Follow-through: not recorded in the lines read up to 420.
- 27-34: the register's rules (who writes a finding, who runs the prior-art check: "The manager runs or delegates the prior-art check and updates the verdict"; "Nothing here is announced as new until section 6 has a dated check with a verdict"; "Refuted or found-known entries are NOT deleted"). Not attributed to a named person. Follow-through visible in the index: several entries still read "not yet checked" (91, 100-101, 307-308, 316, 333, 349, 386, 419).
- 374: "the brief's question, answered NEGATIVELY" (a brief, author not named).

### e. CLOSINGS

- 62-63, paired-jacobsthal round-21 conclusions. "Both round-21 conclusions - the deficit doubling AND the permanence of clean-extension death - REFUTED". Class (i): "ZERO at 23->29 (all 128 complete 23-winners lift to the full y=29 maximum h_2(29)=450 ...)" (59-61).
- 65-66, project premise. "project premise 'ZM compute none' FALSE - exact independent replication". Closed against an outside table (Ziller-Morack Table 1 "already has 18,30,66,150,192").
- 82-85, novelty of depth-sum-identity. "PRIOR ART FOUND ... the identity and proof are correct, the novelty is not". Class (iii) (outside name: Holt Corollary 1).
- 118-120 and 150-153, the exponent-2 target for j_2. "the gap is parity, not technology"; corrected to "'no sieve attains 2 kappa' is an OPEN problem not a theorem ... the actual blocker is PARITY via ZM Thm 4.1". Class (iii).
- 128-131, "discrepancy in the book". "WITHDRAWN: one Newton step from 1/4 - the book's own stated method - reproduces 0.264904 to seven digits". Class (i).
- 140-141: "Exponent 4.266 remains non-explicit and cannot be made so (DHR delay system + an uncomputed (log y)^{-1/6} error)." Closed on an outside source's limits.
- 142: "the PER-BAND truncation is invalid (36 witnesses)". Class (i).
- 146-147: "round 22's measured band [3.47,4.16] did NOT contain the limit". Closed by Theorem 3E.
- 162: "(7.122)/Cor 7.8 examined and dead for our k". No instance quoted.
- 172-176, Blight thesis opening. "its kappa=2 value 4.45 is WORSE than the DHR 4.266 we already cite ... it is NOT explicit: opening closed NEGATIVELY".
- 193-196, lower-ladder "truth". "the round-23 'truth ~ p^2/2' DOWNGRADED (c z^2 and c z log^2 z fit ZM's table equally, spread 1.87x each ...) and the round-23 capacity argument RETRACTED (capacity is not scale-free)". Class (i) for the downgrade; the retraction carries a four-word reason.
- 203-206: "(P2) SUPERSEDED by the layered construction ... the '~2.56 z (log z)^2' model DEMOTED ... it is not a ceiling and the construction exceeds it." Class (ii) (by the construction).
- 207-211, (P3) the paired-Iwaniec problem. "the answer is NOT REACHABLE (j_2 >= j, and the record for j is still Iwaniec 1978's z^2, open, Erdos problems #687/#970 ...)". Class (iii).
- 228-230: round 25's cut "A^5 ... is INADMISSIBLE for k >= 4 (round-25 self-correction)".
- 239-241: FKMPT's pigeonhole bound "FORBIDS ANY TWIN-PRIME-GAP COROLLARY - none is claimed". Class (iii).
- 290-291, transfer of the pinch to primes. "the honest boundary (the pinch is full-period; primality lives in a share exp(-(1+o(1))y) of it, so nothing transfers to primes)". Class (iv) (a share of the period).
- 304-306, fixed-arity rules. "The growth lives entirely in the NILPOTENT direction, which has no spectrum - so no fixed-arity rule can exist".
- 313-315, Riemann/GUE bridge. "this closes the Riemann/GUE bridge at finite machines from both sides: spectral richness and non-factorisation are mutually exclusive here". Supported by "<r~> = 0.703, ABOVE GUE" and round 21 "tensor sector -> Poisson".
- 321-325: "THE PUBLISHED LEVEL COUNTS WERE THE NAIVE FAREY ONES"; "the NORMALISED gap 3/pi^2 does not [survive] (0.2422 at m37)". Class (i).
- 340-342, phase-vector reordering. "AND DEFLATED: the 2n count is provably BLIND to F - re-choosing every gear's teeth leaves the count at 2n while F moves by a factor 1.8, so the reordering is not a route". Class (i)/(iv) (the object is a count that does not move with F).
- 349-350: "angular-coherence mechanism pre-registered and REFUTED in the sign". No data quoted in the index line.
- 362-363: "HONEST NEGATIVE: the budget slack F(M+q')-F(M)-q' places the twin at 59.0%/37.2% - undistinguished." Class (i).
- 363-367: "a THIRD mechanism is dead: the effect is not a main effect of any gear's tooth (max eta^2 = 0.09, never gear 5)". Class (i).
- 374-378: "the residual set is NOT one congruence on F(M) - 'F(M) = a tooth difference mod q'' has sensitivity 34.0% at 17->19 and 5.6% at 19->23 ... the best predictor of the form 'F mod q' in S' reaches 57.9% balanced accuracy." Class (i).
- 382-385: "the purely spectral certificate max(F_2..F_5) <= F_2 + s_min is sound but certifies only 0.3-1.2% of the family". Class (i).
- 386: "'L bounded' is NOT structural". Class (i): "max L is 1,3,3,3,5 ... against the real 0,1,1,1,2".
- 396-401, character bounds on F. "THE USABLE HALF IS A PROVED NEGATIVE ... no bound built from |Shat| can determine F"; L2 bound "rank correlation with F is -0.038/+0.023/-0.186, and its certifying length is 7.7x/29.4x/161.3x above F". Class (ii) plus (i).
- 402-404: "Verdict on the anchor-235 floor: the character form is THE SCAN IN DISGUISE (scan 2 pi(q)(F+1) tests beats P coefficients and 2^(F+1) inclusion-exclusion terms at every machine) but it NAMES the irreducible object". Closed on operation count.

### f. LOOSE ENDS

- 86-88: depth-sum kernel glue: "only the Finset re-indexing to pairCount13 remains".
- 91, 100-101, 307-308, 316, 333, 349, 386, 419: prior-art status "not yet checked" on golden-spectral-gap, renewal-ladder, nontensor-sector, farey-chebyshev-spectrum, corridor-eigenvalue-closed-form, tooth-counterfactual-percentile, legal-word-length-mechanism.
- 143-144: upper-tail nested truncation: "so the only piece left is an explicit main-term estimate for it".
- 197-199: "open problems restated (P2: Rankin layering, P3: paired-Iwaniec upper, P4: Conj. 6 true-with-room); falsification target: one exact h_2 beyond p_n = 73 (models differ 2.6-3.6x by z = 151-251)". P2 and P3 are picked up (203-210); P4 and the falsification target are not picked up in lines 1-420.
- 260: "CONJECTURE j_k(P(x)) = x (log x)^(2k-1+o(1))."
- 273-278: the submission decision.
- 332-333: corridor residual "is pre-registered for m29" - outcome not given in this entry.
- 357-359: "the full 142,560-member family did not complete" - picked up at 386 ("the FULL 142,560-row 19->23 family for the first time").
- 402-404: the character form "NAMES the irreducible object" - not followed in the entry.

### g. CONSTRUCTION ARGUMENTS

- 138-140: the ODC hypothesis holds "for LITERALLY our density, because sifting n and N-n is the same two-classes-per-prime problem".
- 148-150: "the covering-capacity count explains why the paired problem is quadratic and the ordinary one near-linear". Stops at 196: "the round-23 capacity argument RETRACTED (capacity is not scale-free)".
- 188-190: "the paired covering restated as 'cover only the z-ROUGH numbers' (one log thinner than ordinary - the structural separation)".
- 219-222: "Mechanism: class 0 on a SPLIT range buys a full log where its Mertens entitlement is O(1), and the paired problem's second class buys it again on n+2, so the joint survivor set is the TWIN primes; only an UPPER bound on twins is needed, so it is parity-free". Stops at 234 ("No finite-z content (does not exist below log z ~ 300)") and 239-241 ("FORBIDS ANY TWIN-PRIME-GAP COROLLARY").
- 290-291: "the pinch is full-period; primality lives in a share exp(-(1+o(1))y) of it, so nothing transfers to primes".
- 300-306: Schmidt rank "<= 2n+1 across the merge cut (theorem, and the structural reason the merge law is old-machine-only); but at window depth it SATURATES the cut ... The growth lives entirely in the NILPOTENT direction, which has no spectrum - so no fixed-arity rule can exist".
- 340-342: "re-choosing every gear's teeth leaves the count at 2n while F moves by a factor 1.8".
- 360-362: "most of what it needs is the NEW GEAR'S TOOTH (pinning v_q' = round(q'/6) drops violations to 0-6.5%)".
- 370-373: the record law "survives moving the teeth exactly where (D) and the increment law do not, which localises the arithmetic to the SIZE of Q*_J and not to the identity that computes F(M+q')".
- 386: "the teeth enter through the mod-{5,7} ADMISSIBILITY of the bare alternation (a,b,a)".
- 388-391: "the walk has no Fourier content of its own, only a Dirichlet pole times one hard object".
- 396-399: "S_q ... is INDEPENDENT OF THE TEETH, so the L1 character bound is identical at all 30/180/1440 counterfactual tooth vectors while F spreads 1.83x/2.50x/2.29x".
- 416-419: "every one-letter extension of a longest word at m19..m37 is refuted by the cover half alone (no slot of M blocks the punctured interior) except the pure alternation, killed by gears 5 and 7 jointly".

## Stretch 2: lines 421-960 (seeding backlog; entries from cov-sat-exact-spectra to even-j-mechanism)

### a. OBJECTS

- Seeding backlog (421-436): "COMPLETE 2026-08-23 (all 10 written up and checked; kept for provenance)"; the ten seed lines restate merge-law, literal-cap, corridor-law, polignac-cap, suppression-law ("F_j - qualmax_j ~ lambda*(j-2)*ln(1/p_1)", 427), paired-jacobsthal-values, twin-percentile, tooth-sharing-pinning, deletion-spacing, saturation-theorem.
- Exact spectra by CRT+SAT (437-438): "exact gap/hole/window spectra of unscannable machines by CRT+SAT".
- Corridor resonance (440-441): "extreme gaps phase-locked mod 35: barely damped wave, peaks at slot separations 35/70/105, stable pinned classes {7,12,17,18}".
- Pole phase (442-444): "126 deg = the pole phase 90 + 180k/p of the one-sided lattice (arg(omega/(1-omega)))".
- Mirror-degeneracy count (451): "P - prod(q+1)/2".
- Kill spacings of an added gear (459-460): "lie in the two letter values {2u', q'-2u'} (+ exact q' padding), strictly alternating".
- Covering LP dual certificate, threshold W*, pair visibility (466-469): "scan-free F(M) upper bounds by LP duality over the exact phase-covering IP"; "q_a q_b > 4W kills a pair outright".
- Requirement (D) (469-471): the step statement "F(19) <= 37 = F(17) + 19"; elsewhere "F + q'" as the budget (629).
- Marginal consistency (487-488); integrality gap B(y)/F(y) (517).
- Composed row from the Costello-Watts recursion (524-526): "sum_q S_q - sum_ij n_ij >= W, with n_ij the exact pair minimum over the lower gears' phases".
- Product-measure margin (547-550): "E_u[f] = W*Pi(y) - Delta(y,W), where Pi(y) = prod_{5<=q<=y}(1-2/q) is the machine's OWN survival density"; STAR-k (558-559): "holding gear 5's phase explicit".
- Kleene generator (562-566): "F(M+q') = L^T (x) K* (x) R exactly, where K is the max-plus matrix of qualifying-and-T3-alternating successor steps and K* its Kleene star"; history ladder A_m (569-570): "state = the last m-1 gap VALUES, edge = a REALISED m-tuple".
- Q*_J (582-583, 631-635): "Q*_J is definitionally layer J-2 of K*"; word-legal criterion: "the middle gaps must form a legal KILL WORD (each in V = {0,+s,-s} mod q', induced letter word of prefix-sum range <= 1)".
- Blocked walk N = BS (591-592): "PERMUTATION-similar to the direct sum over the machine's GAPS of nilpotent Jordan blocks (one J_g per gap)".
- Potential certificate (605-606): "F(M) <= 1 + osc(h) for any potential with h(k) >= h(k-1)+1 at every blocked slot".
- Lap-phase transfer (619-623): "a window of the machine r gears ahead is a window of THIS machine plus r free CRT phases"; descending ladder of bands (652-654).
- Survivor generator (670-673): "ONE extra transition: a skip of weight d_i + d_{i+1} through the unique SURVIVING opening".
- Mirror (685): "the opening set's exact symmetry k -> -k"; self-mirror window; antipodal slots "(P+-1)/2" (701); d_0 (715).
- Cell matrix (744-747): "M[i][s] indexed by (start exposed phase, exposed-step count mod p-2)".
- Scan-free dictionary (769-773): "a gap tuple is realised iff a set-cover CSP over the gears is feasible ('the prefix-sum points open, every interior point covered')".
- Qualifying dictionary D_j (785-789): "the stratified family D_j of realised qualifying j-windows"; K "the longest qualifying run".
- Phase saturation (807-809): "a gap word with exposed offsets X cannot occur at all if some gear q has no admissible phase, i.e. if (X mod q) u ((X - s_q) mod q) = Z_q with s_q = -2*6^{-1} mod q"; A_kill; padded alternation "(s, q'+(q'-s), s)" (824).
- A_relax(M) and N(M) (829-831, 839-840): "the order at which the pure alternation stops being realised"; "N(M), the smallest m at which A_m is acyclic, which must break PADDED cycles too".
- Case split and windowed statement (847-851, 861-863): "holding the k smallest gears' phases makes case w the same vehicle on [0,W) minus what they block"; "prescribing open positions decides ADJACENT-GAP-PAIR realisability"; increment width "W_inc = F_2(M) + s_min(q')" (876).
- Delta_J (888): "Delta_J = Q*_J - F_2"; J_max(M); middle-sum lemma; peel bound.
- Spectrum-depth certificate (907): "F(M+q') <= max_{2<=J<=J_max} F_J(M)".
- L(M) (933): "the longest REALISED legal letter word"; par-trading residual (949-951): "eps(v) = Phi(u) - Phi(v) - x, the failure of the flank envelope to pay for one added letter".

### b. EXACT LAWS (index entries with their stated status)

- cov-sat-exact-spectra (437-439): "F(41)=91, adjacency refuted at 31/37/41 - SCRIPT-VERIFIED (witnesses machine-checked) - not yet checked".
- corridor-resonance (440-441): "MEASURED - not yet checked".
- pole-phase-law (442-447): "MEASURED+PROVED(identities) - not yet checked (round 21)"; "the DIFFERENCED histogram's transform is real (+-0.4 deg, m19-37)"; "golden constraint phi^2(N0+N1) = N2+N4+2 phi N3".
- eigenvalue-statistics (448-458): "SCRIPT-VERIFIED on closed-form spectra - not yet checked (round 21)"; "<r~> = 0.3862 at 1.3e8 exact levels, KS->Poisson 0.002"; round 27: "the degeneracy count is now a THEOREM at every machine".
- two-teeth-kill-spacing (459-465): "KERNEL-CHECKED(T1-T5, proofs/TwoTeeth.lean + MergeLaw.lean, r21 formalist)+MEASURED(M1) - not yet checked (round 21)"; "fuel <= 1 + 3*span/(q'-1) closed form".
- covering-lp-certificates (466-485): "W* = 8/21/31/37 at machines 11/13/17/19"; "F(19) <= 37 = F(17) + 19 PROVES THE (D) STEP 17->19 exactly from 37 rationals with no period scan"; round 23 "KERNEL-CHECKED (proofs/CoveringCert.lean, `F19_le_37` / `D_17_19_lp`, standard three axioms)"; round 27 "`CaseCert23.D_19_23_case` and `CaseCert31.D_29_31_case`, hypothesis-free"; otherwise "SCRIPT-VERIFIED ... PARTIAL OVERLAP".
- consistency-over-degree (487-502): "SCRIPT-VERIFIED exact both ways (research/lp_degree_range.py)"; "the CONSISTENT degree-2 LP is infeasible with an exact certificate (660/37 < 664/37, 106 integers over one denominator)"; "the vehicle proves four consecutive rungs 7->11, 11->13, 13->17, 17->19".
- moment-degree-ceiling (503-523): "SCRIPT-VERIFIED exact"; "Sharp ceilings degree 1 -> machine 13, degree 2 -> 29 ..., degree 3 -> >= 151; required degree ~ 2*S1(y) ~ 4 log log y"; integrality gap "measured 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42 at 7->11 .. 37->41".
- recursion-consistency-composition (524-546): "SCRIPT-VERIFIED exact (research/cw_consistent.py) - prior-art for the composition NOT YET CHECKED"; "(6 of 6 pre-registered judgments recorded, one split)".
- product-measure-frontier (547-561): "Proved identity: ... A(y) = 1 - 2*S1 + 4*sum_{i<j} pi_i/(q_i q_j) equals Pi(y) EXACTLY"; "W_u = 10/48/83/135/211/362/558 at y = 29/31/37/41/43/47/53"; "SCRIPT-VERIFIED exact, no float anywhere ... PRIOR ART NOT YET CHECKED."
- kleene-generator (562-590): "SCRIPT-VERIFIED (exact, full period, steps 11->13 .. 29->31 ...) - not yet checked (rounds 22-23)"; "A_m is nilpotent exactly when m > A_relax(M)"; round 26: "max_J Q*_J = F(M+q') is exactly this document's identity and is a THEOREM"; "VERIFIED EXACTLY AT EIGHT STEPS 11->13 .. 37->41 with no depth cap and no span cap ... attaining depth J* = k_win + 1 every time."
- nilpotent-invariants (591-604): "PROVED + SCRIPT-VERIFIED exact integers (... machines 11-19) - not yet checked (round 23)"; "||N^n||_op = 1 for n<F then 0"; "w(N) = cos(pi/(F+1)) EXACTLY"; "r_eps = eps^(1/F)".
- potential-arity-ladder (605-618): "PROVED (T1,T2) + SCRIPT-VERIFIED LP ladder"; "arity 2 gives 1.11x, 1.63x, 2.06x the true F at m11/13/17"; "Conjectured threshold sigma >= r/2".
- old-machine-spectrum (619-656): "PROVED (elementary) + SCRIPT-VERIFIED (anchors exact; the two repairs seeded at budget-1 and span-capped at 200, stated) - not yet checked (rounds 23, 25)"; "(B) asserted at all 32 (M,j) pairs with both sides known, and it PINS F_2(41) = 103"; "max_J Q*_J = 88 = F(37) at 31->37 and 58 = F(31) at 29->31"; round 27: "max_J Q*_J(53; legal for 59) <= 203 < 204 = F(53) + 59, so (D) HOLDS AT 53 -> 59, and 161 <= F(59) <= 178".
- covering-hierarchy-exactness (657-669): "PROVED (soundness, MF-LP) + EXACT RATIONAL DUALS + MEASURED (SDP verdicts numerical, flagged)"; "computes F EXACTLY at machines 11/13/17 ... and BREAKS at machine 19 (L* = 27 vs F = 25)"; "Vacuity ratios 1.00, 1.00, 1.00, 1.08, 1.65, >= 1.72 at m11..29".
- survivor-generator (670-684): "PROVED + SCRIPT-VERIFIED (j = 2)"; "F_2 = 16, 25, 31, 39, 55, 68 against the independent pair census"; round 26 "KERNEL-PROVED SOUND AT 11 -> 13 ... (proofs/Gen11Sound.lean, generator_sound)".
- mirror-parity-laws (685-742): "PROVED (elementary) + SCRIPT-VERIFIED m11..m29"; round 26 kernel: "proofs/Mirror.lean, mirror_gear, antipode_open, self_mirror_unique, footprint [propext, Quot.sound]"; round 27 kernel: "`Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one`"; round 29: "The self-mirror depth-J window is NEVER word-legal for J >= 3"; "Gated at m11..m23, J = 2..7, 185 assertions"; round 30: "gated on all 24 exact record windows on file (150 assertions ...)".
- gear-cell-decomposition (744-768): "PROVED (elementary) + SCRIPT-VERIFIED m11..m31"; "2(N_1-N_4) = N_2-N_3"; "THEOREM: (N_2+N_3) - 2N_0 = 2 (mod 4) at every machine".
- scanfree-certificate (769-784): "SCRIPT-VERIFIED (finite, exact)"; "the scan-free D_4(23) is SET-EQUAL to Mechanic's full-period census (15,696 tuples)"; "certifies the NEW rung 31->37 (95 <= 95, 3,399 queries)"; "measured decay of incr/q' from 0.385 to 0.0145".
- qualifying-dictionary-rung (785-806): "KERNEL-CHECKED (given the census) + SCRIPT-VERIFIED full period, four-gated at both machines"; "(proofs/Machine31.lean, D_29_31, one named census hypothesis; the six dictionary checks have an EMPTY axiom footprint)"; "Q_j(31;12) = 68,85,90,91,90,88".
- phase-saturation-arity (807-827): "SCRIPT-VERIFIED (finite, exact)"; ceilings "6, 2, 2, 2, 5, 3, 3, 4 at 31->37 .. 61->67, ATTAINED at 47->53 where A_kill = 5"; round 27: "A_kill(53->59) MEASURED = 4 EXACTLY"; "A_kill - ceiling is now -2,+1,+1,+1,0,+1 at 31->37..53->59".
- uniform-order-bound (828-845): "A_relax(M) ... is <= 5 AT EVERY MACHINE, by phase saturation at gears 5 and 7 alone"; "<= 4 except on the six classes q' = 37, 53, 83, 127, 157, 173 (mod 210)"; "SCRIPT-VERIFIED (finite, exact) (research/uniform_order.py) - not yet checked (round 27)".
- restricted-covering-certificates (846-883): "SCRIPT-VERIFIED (finite, exact rationals ...)"; "IT CERTIFIES EVERY (D) RUNG THE PROJECT HAS ... HYPOTHESIS-FREE from the list of primes alone"; "F(19) <= 25, F(23) <= 34, F(29) <= 43 all certified at k = 2"; "F_2(19) <= 31 and F_2(23) <= 39"; "zero unsound cells in 277"; round 27: "the NINTH RUNG 41->43 finished (all 385 cases at k = 3, 18,649,193 exact ops ...)"; kernel "`CaseCert23.D_19_23_case` (19->23) and `CaseCert31.D_29_31_case` (29->31, 35 case modules), no census hypothesis anywhere".
- per-j-window-analogues (884-906): "PROVED (Theorems A-D) + SCRIPT-VERIFIED ... CHECKED 2026-09-03"; "Delta_J = Q*_J - F_2 lies in [-3,+4] uniformly in BOTH M and J at m11..m41"; "36 rows over the whole corpus, of which exactly THREE fail, all at machine 31, all containing the padded letter 37"; round 29: "J_max(M) = L(M) + 2 ... is proved rather than measured".
- spectrum-depth-certificate (907-929): "PROVED + SCRIPT-VERIFIED"; "It CERTIFIES (D) AT 41 -> 43 - THE NINTH RUNG, margin +16"; "it certifies 8 of the 9 steps whose spectrum is complete and FAILS at 29 -> 31"; round 29: "THE TENTH RUNG, 43 -> 47, RATIFIED - max_J F_J(43) = 132 <= 150 = F(43) + 47, MARGIN +18".
- even-j-mechanism (930-960): "PROVED (two theorems) + SCRIPT-VERIFIED (21 of 22 recorded Q*_J cells reproduced, 0 mismatches) - CHECKED 2026-09-03"; "Q*_J > -inf iff L(M) >= J-2 ... so J_max = L+2 and A_kill = L+1"; "THE SAME-TOOTH LEMMA (proved, 38/38)"; "L(43) = 2 and L(47) = 4"; "Phi(37) + 37 = F_3(31) exactly"; "MEASURED: |eps| <= s_min at 14 of 14 LITERAL cells and 10 of 16 PADDED cells (all six failures carry the letter q'), and max |eps| = 4 along the maximising chains, against s_min 4..14".

### c. UNEXPLAINED REGULARITIES

- 440-441: corridor resonance "peaks at slot separations 35/70/105, stable pinned classes {7,12,17,18} - MEASURED" (a closed form for the corridor eigenvalue is given at 326-333; the pinned classes are not derived there).
- 474-475: the LP optimum "is supported on a SINGLE distinguished gear (all 37 weights on rows (i,5)), is a PALINDROME, and signs by 17 in 12489."
- 485 and 883: "every cut row is the base cut at all 75 certified cases"; "`n_ab = 0` for 96.4% of the gear-index-1 columns".
- 516-519: integrality gap "never above 1.48 after the first step, dipping to 1.08 at 31->37".
- 530-531: composition "keeps the FLAT gap (1.000/1.273/1.278/1.320, W* = 7/14/23/33)".
- 588: "attaining depth J* = k_win + 1 every time" (eight steps).
- 630-631: the two failures of the word-free criterion are "confined to depths 6-7".
- 795-798: "FIRST NON-MONOTONE qualifying spectrum, Q_j(31;12) = 68,85,90,91,90,88"; "K ... did not grow from 29 to 31."
- 824-826: "at every step whose ceiling is 2 or 3 the answer is ceiling+1 and the lifting word is padded."
- 888-893: "Delta_J = Q*_J - F_2 lies in [-3,+4] uniformly in BOTH M and J at m11..m41 (against s_min growing linearly), Delta_5 = 0 exactly at both machines where J = 5 is non-empty"; three failing rows "all at machine 31, all containing the padded letter 37".
- 946-948: "at no other machine m11..m29 does the F_3 maximiser have a legal middle (gated)."
- 952-954: "|eps| <= s_min at 14 of 14 LITERAL cells ... max |eps| = 4 along the maximising chains, against s_min 4..14".

### d. OWNER'S WORDS

No sentence is quoted from the human in these lines. Items attributed to "the manager" (a role, not identified as the human in this file):

- 877-878: "the manager's increment law has its base cases by CERTIFICATE (upper half) plus scan-free CRT WITNESS (lower half), tight at every one". Follow-through: base cases reached "at all six literal steps 11->13 .. 29->31"; "Not reached: 41->43 at W_inc = 117" (879-880).
- 884: "the per-J family Q*_J of the manager's triple inequality". Follow-through: Theorems A-D and the Delta_J table (884-900).
- 893-895: "The manager's 'extremal implies palindromic' step is TRUE at J = 5 (2 of 2, unique self-reverse maximisers) and FALSE at J = 3, 4 (15 cells, none)".
- 668-669: "web budget exhausted, manager to run" (the prior-art check for covering-hierarchy-exactness); no later record of it in this entry.
- 533-534 and 541: pre-registration noted ("per the pre-registered expectation (6 of 6 pre-registered judgments recorded, one split)"; "round 24's pre-registered E5 is confirmed by proof").

### e. CLOSINGS

- 438: "adjacency refuted at 31/37/41". No instance quoted in the line.
- 451-452: "Riemann/GUE bridge fails at tensor operators, only the non-tensor sector could carry it". Class (i): "<r~> = 0.3862 ... trend TOWARD Poisson, away from GUE".
- 456-458: accidental collisions. "NO accidental exact collision exists anywhere ... Backlog U5 closed". Class (ii) (theorem, 454-456).
- 482-483: Costello-Watts transfer "3.2x-7.5x above the true F, so it cannot prove a (D) rung". Class (i): "F(13)<=35, F(17)<=65, F(19)<=110, F(23)<=230, F(29)<=322".
- 498-499: "round 22's PAIR VISIBILITY ... is an artefact of the missing consistency, not a property of the machine".
- 503-510: fixed-degree covering certificates. "every fixed-degree covering certificate for F(M) goes VACUOUS at a computable machine ... UNBOUNDED, so no fixed-arity covering certificate exists". Class (ii) by the product-measure argument (504-506).
- 506-508: "'Kounias already degree-2-optimal' is REFUTED - the sharp block-independent degree-2 threshold at m17 is W* = 30 < Kounias' 31". Class (i).
- 536-541: "BOTH OPEN RUNGS NOW EXACTLY REFUTED - 19->23 at width 48 and 23->29 at width 63 each carry an EXHIBITED exact rational feasible point ... the rung ladder is CLOSED at the four rungs it had". Class (i). Later line 855-857 reads: "round 25 had REFUTED 19->23, 23->29 and 37->41 for the level-2 member with exhibited exact witnesses, so the refutations bound the member and not the family."
- 542-546: three round-25 corrections: "'uniform frontier is machine 41' reading is WRONG-FRAMED"; "'width 33 at m19 where no degree-2 certificate of any kind exists' is REFUTED - consistency alone certifies 33 (20,919 ops, exhibited)"; "'2-3x smaller certificates' holds at the budget widths only (1.06x at m19 W=33)". Class (i).
- 557-558: "37 -> 41 is REFUTED exactly (the uniform product measure is an exhibited feasible point of the full composition at width 129)". Class (i); followed by "STAR-k restores it".
- 573-575: "The machine-free version ... is SATURATED: mod 35, mod 385 and three gaps of history give identical, failing bounds at all seven steps". Class (i).
- 588-590: "the word-legal criterion is NOT a relaxation of (D) but the same statement in another representation, so there is no slack in it to exploit". Class (ii).
- 593-597: operator invariants. "EVERY UNITARY INVARIANT of N ... is a function of the gap histogram alone: no operator invariant can bound F non-circularly (Wall V in invariant-theoretic form ...)". Class (ii).
- 601-603: "Two checked NON-GAINS: moments/exponential sums reduce to the r_L run ladder, and Weyl across a merge step is vacuous (2.85-2.99 > 2)". Class (i).
- 607-611: "T1: a potential that depends only on k mod m for a proper divisor m certifies NOTHING ... T2 (MERTENS NO-GO ...): ... arity 1 dies at machine 13 and never returns." Class (ii).
- 612-613: "a fixed arity goes asymptotically vacuous while staying feasible". Class (i): "1.11x, 1.63x, 2.06x".
- 626-628: "RETRACTS my own round-22 'the marked spectrum loses the 29->31 rung (85 vs 74)': tool bug, the true value is 71."
- 628-631: word-free criterion. "holds at every step to 41->43 and FAILS at 43->47 (152 vs 150) and 47->53 (177 vs 171)". Class (i); then repaired by Q*_J (631-640).
- 639-640: "the same round proved A_kill(47->53) = 5, killing the arity route there". Class (i).
- 659-662: pairwise LP "BREAKS at machine 19 (L* = 27 vs F = 25) ... every certificate of F(19) <= 26 needs arity >= 3". Class (i).
- 664-666: "NO convex relaxation of it can improve one unit - its gap is 100% edge-set". Class (ii).
- 696-698: "the lever is worth EXACTLY one unit and there is no mod-4 version". Class (ii).
- 720-724: self-corrections: "section 8.4 is a REPLICATION of item 51 ...; a claim to close half of backlog U10 was WITHDRAWN (8.7); and round 25's 'exactly one odd palindrome' is correct only for PALINDROMES and only as 'at most one' (8.5)".
- 737-741: "HONEST NEGATIVE ...: the even-J reversal symmetry yields NO inequality on F_J or Q*_J - being span-preserving, all it adds is the quotient by an involution". Class (ii).
- 749-757: pole phase and golden limit. "round 21's pole phase 126 deg is NEVER attained exactly" (class (ii), theorem); "-1/phi IS NOT A LIMIT, it is a CROSSING - the exact ladder runs ... -0.6231 (m29), -0.5943 (m31), -0.5778 (m37)" (class (i)); "(backlog U6 and U9 closed)".
- 757-762: "'gear 5 is the ONLY parity-obstructed gear' is TRUE OF THAT GF(2) TEST AND FALSE OF THE MACHINE". Class (ii) by the argument at 759-761.
- 763-766: "Backlog U2 closed: the 1.015 amplitude near-law is the crossing scale lam = 23.92 ... no fixed corridor depth reproduces it".
- 813-817: "It refutes round 25's alternation-pair predictor at 53->59 (the pair (20,39) IS realised at machine 53 ... and the 4- and 5-letter alternations are nevertheless ZERO BY THEOREM ...), so the FIRST 5-CHAIN WAS NOT THE START OF A TREND". Class (i)/(ii).
- 837-838: "CORRECTS the published A_relax ladder at m37 (2, not 3 ...; gear 5 refutes it)". Class (i).
- 839-844: "no fixed set of small gears can ever cap the order again; and the folk identity N = max(2, A_relax) (7 of 7 in R49) is REFUTED at the eighth machine, A_relax(37) = 2 but N(37) = 3". Class (i).
- 867-869: windowed statement "NOT exact: nine unrealised cells at m19 spans 28 and 30 are not certified, four with exact feasible witnesses." Class (i).
- 893-895: "The manager's 'extremal implies palindromic' step is ... FALSE at J = 3, 4 (15 cells, none)". Class (i).
- 913-915: spectrum-depth criterion "FAILS at 29 -> 31, where the new exact value F_5(29) = 85 is 11 over budget while Q*_5(29) = 55". Class (i).
- 930-931: "the round-28 palindrome route provably cannot reach [the even-J half] (Theorem B forbids literal even-J palindromes)". Class (ii).
- 944-945: "the pre-registered order-statistic mechanism is REFUTED at every padded failure cell by the COUNTED census". Class (i), no cell quoted in the line.

### f. LOOSE ENDS

- "not yet checked" prior-art status on: cov-sat-exact-spectra (438-439), corridor-resonance (441), pole-phase-law (447), eigenvalue-statistics (453), two-teeth-kill-spacing (464-465), recursion-consistency-composition (535), product-measure-frontier (560-561), kleene-generator (580), nilpotent-invariants (604), potential-arity-ladder (618), old-machine-spectrum (645), covering-hierarchy-exactness (668-669, "web budget exhausted, manager to run"), survivor-generator (679-680), mirror-parity-laws (695, 742), gear-cell-decomposition (768), scanfree-certificate (784), qualifying-dictionary-rung (801), phase-saturation-arity (821), uniform-order-bound (845), restricted-covering-certificates (872).
- 446: pole phase "pin-vs-drift open, decidable at m41/43". The crossing result at 751-757 uses m37; no m41/43 value is given.
- 614-615: "Conjectured threshold sigma >= r/2 (sign condition named as the gap)".
- 670-671: "proved though not yet script-checked, every F_j(M+q')".
- 711: "instantiating it at a machine (mirror-equivariance of the window family through the opening enumeration) is NOT built and is named as the next step."
- 805-806: "The rung is still hypothesis-explicit; the hypothesis is now finite."
- 826-827: "Named next construct: the same pigeonhole applied to the PADDED alternation family".
- 879-880: "Not reached: 41->43 at W_inc = 117, where the pre-test passes but the cut loop does not converge".
- 924-929: rung ten "is a METHOD rung, not a logically independent bound on F(47). The independent version is priced exactly: 38,072 CRT decisions at machine 43 ... only ~25% decided per instance at a 300,000-node budget". Not run in the lines read.
- 951-952: "'Delta_J = O(1) uniformly in J' splits into 'eps = O(1) per letter' and 'L(M) bounded'." Both halves measured only.
- Picked up later in the same file: the 11->13 miss by one (471, closed at 494); the Q*_max conjecture (642-644, theorem at 581-586); the even-count formalisation (704-705, done at 711); 19->23 "stays undecided" (533, refuted for the member at 536, certified by case split at 853).

### g. CONSTRUCTION ARGUMENTS

- 454-457: "real cyclotomic fields of coprime conductor are linearly disjoint, so a product identity forces every per-gear ratio into Q and hence equality - so NO accidental exact collision exists anywhere".
- 459-461: "an added gear's kill spacings lie in the two letter values {2u', q'-2u'} (+ exact q' padding), strictly alternating, min 2u' -> fuel <= 1 + 3*span/(q'-1)".
- 480-481: "their dilation lemma makes the twin machine SELF-SIMILAR under 'restrict to a pair modulus'". Stops at 482-483 (bounds 3.2x-7.5x above F).
- 495-497: "a degree-l cut constrains one position and per-position completability already contains all of them (Frechet included); consistency is a statement ACROSS BLOCKS that no moment inequality can see."
- 504-510: "the uniform product measure's degree-<=l moments extend to a distribution with no empty atom, so every degree-l cut is satisfied at every width." Stops at "required degree ~ 2*S1(y) ~ 4 log log y, UNBOUNDED".
- 520-522: "the uniform product measure is a global distribution, hence feasible for the consistent hierarchy too: consistency buys WIDTH, not MACHINES."
- 550-555: "every blocker but the lowest is a blocker above the lowest"; "the row is never uniformly vacuous at any machine - only ever TOO NARROW". Stops at 555-557: "budget(41) = 129 < 135 = W_u(41), missing by six."
- 562-565: "the merge law's increment IS a longest path, so (D) becomes ONE arity-free dual certificate". Stops at 566-568: "the value-only abstraction is CYCLIC (bound vacuous) exactly where the infinite alternating word survives the 2-point relaxation".
- 591-596: N is a direct sum of Jordan blocks, one per gap, so every unitary invariant "is a function of the gap histogram alone: no operator invariant can bound F non-circularly".
- 607-611: T1 and T2 as quoted under (e).
- 619-623: "a window of the machine r gears ahead is a window of THIS machine plus r free CRT phases ... (r new gears buy r rungs of the F_j ladder, one designated kill each)."
- 632-637: "the merge law needs the J-1 interiors deleted by ONE phase of q', i.e. the middle gaps must form a legal KILL WORD ...; '>= a' is merely its shadow, since the smallest positive legal value IS a."
- 653-656: "a run seeded at lo with cap hi decides exactly 'the maximum in (lo, hi]', so bands compose with no gap ... and an EMPTY band also refutes every OTHER object whose span lands in it".
- 685-692: "the opening set's exact symmetry k -> -k pins the PARITY ... any adjacent pair with g_1 = g_2 ... occurs an EVEN number of times, so a counting argument capping such configurations at ONE proves there are NONE."
- 696-702: "(Z/2)^m ... only c = +-1 mod P preserves adjacency, so the lever is worth EXACTLY one unit"; "the antipodal slots (P+-1)/2 are openings at every machine by the tooth law, so g_1* = 1 ALWAYS and W_1(g) is EVEN for EVERY g >= 2 unconditionally".
- 727-733: "at ODD J its central middle is the antipodal gap, of length 1, and 1 is a legal letter only if 3 = +-1 mod q' (impossible, since 2u' = 3^{-1}); at EVEN J >= 4 its two CENTRAL middles are both d_0, so T3 forbids two equal nonzero classes and 0 < d_0 < q' forbids both being padded. Hence the mirror is FIXED-POINT-FREE on that family". Stops at 737-741 (no inequality; one unit).
- 759-761: "since the antipodal gap has length 1 always, W_1(1) is the only odd histogram entry, so N_1^(p) is odd and alpha_1(p) is odd for EVERY gear p, and the pole phase is unattainable everywhere".
- 769-773: "a gap tuple is realised iff a set-cover CSP over the gears is feasible ..., so the realised-tuple dictionary ... [is] computable from the LIST OF PRIMES ALONE, with no period anywhere."
- 786-789: "the merge law consumes only F_2 and the QUALIFYING spectrum Q_j, whose windows all have interiors above the next gear's tooth floor ... and it TERMINATES at j = K+2".
- 807-811: phase saturation: "Since that union has at most 2|X| elements the whole content sits at gears 5, 7, 11". Stops at 822-827: "what reaches 4 is the PADDED alternation ... Named next construct".
- 829-832: A_relax <= 5 "by phase saturation at gears 5 and 7 alone, hence by a function of q' mod 210 with no machine in it". Stops at 839-842: "the corridor cap on all legal words is finite only while F(M)/q' is small and goes INFINITE from the step 53 -> 59 on, so no fixed set of small gears can ever cap the order again".
- 848-851: "holding the k smallest gears' phases makes case w the same vehicle on [0,W) minus what they block, and a certificate in every case certifies the rung". Stops at 857-860: "the cost is a PRIMORIAL in k - a new kind of limit for this project".
- 885-888: "a literal J-window's middles sum to >= floor((J-2)/2)q', so the flank envelope must collapse at rate q' per two levels of J"; "for J even a literal legal window is NEVER a palindrome; for J odd the class word is forced palindromic".
- 907-909: "(D) at a step follows from the OLD machine's spectrum over a FINITE depth range". Stops at 924-927: "those three values' EXHAUSTIVENESS rests on span caps F(47)/F(53)/F(59), corpus values ABOVE machine 43, so rung ten ... is a METHOD rung".
- 936-937: "the middle span is 0 mod q' exactly when the number of non-padded middles is even, so a literal even-J chain starts and ends on the SAME tooth."
- 950-952: "Delta_J = Delta_{J-1} - eps, so 'Delta_J = O(1) uniformly in J' splits into 'eps = O(1) per letter' and 'L(M) bounded'." Stops there (both measured).

## Stretch 3: lines 961-1509 (dictionary-monotonicity-onset to exhaust-first-pass; line 1509 is the last line of the file)

### a. OBJECTS

- Realised gap m-tuple dictionary (961-962): "D_m(M) subset D_m(M+q') for every q' > 2(m+1)".
- Inflation onset (971-974): "the dictionary transfer M -> q' is exact below a sharp span and over-generates above it, and that span is min span of D_4(q'') \ D_4(q') with q'' the NEXT prime".
- X_5(M) and Y_5 (983-986): "X_5(M) = 9 with the SAME witness (1,2,3,2,1) at every machine"; "Y_5 (the same minimum with the saturated walks removed)".
- Walk screen (991-993): "screen the transfer's walk, not its emission".
- Models (A) and (B) and the ratios R_k, f_k (1009-1019): "the two live growth readings of h_2 differ by (log z)^(k-1)"; reduced lattice "j_k = D(m+1) with D = prod_{p<=k+1} p" (1005).
- Anchor-2,3,5 layer laws (1042-1057): chain law (L1), neighbour-of-hit (L2), phase-reduction record law (L3) with F_bc, and D_g (L4).
- Counter ladder (1063-1066): "A_m (abstract T3-legal words, closed form) >= S_m (the exposure half: words whose prefix-sum set has a slot with all points open ...) >= S_m^(2) >= S_m^(4) >= D_m (the cover half: realised words; D_m > 0 iff L(M) >= m)"; "EXPCAP(M) = max{m : S_m > 0}" (1067-1068).
- Bare letters and PSORD (1078-1083): "a, b the two BARE letters (the smallest positive values in the two nonzero legal classes, a + b = q', 3a = q' -+ 1)"; "PSORD(c) is the longest bare alternation (max over the two phases, counted in letters) admissible at {5,7}"; L_bare, L_pad; requirement (B) "L_pad bounded" (1091-1093).
- T (1106): "T = floor((F(M+q') - 2)/q')".
- Walk from q^2 (1117-1118): "the walk from q^2 under {5..q} STARTS ON A TOOTH of the top gear (6 k_0 = q^2 - 1 = -1 mod q)"; the square gate (1120-1122): "the deepest layer of the walk is the top gear itself IFF q^2 - 2 is prime"; level-free transfer rule (1124-1127).
- Orders of interaction of the path (1132-1151): order 0 "the anchor", order 1 "one gear", order 2; the quadratic-residue bar; the square phase vector; sole-striker tooth; depth profile "dip-plateau-spike (2.42 / 3.27 / 3.77)".
- Island witness (1161-1162): "for every prime 1489..19997 an offset in {5,10,12,17} mod 35 below the top gear's next tooth is struck by no gear"; cover number K(d).
- Junction theorem (1163): "junctions of M+q' are ordinary openings of M, the max flank sum at junctions is F_2(M)".
- Wheels and exhaust (1167-1168): "The wheels are the top machine (the primes in `(q, q#]` on the raw line, teeth at 0 and -2, dominoes {x, x+2}); the exhaust is every tier above them."
- Law register (1168-1171): "W1-W85 and X1-X8, in research/proof/law_register.md"; "Counts: 14 KNOWN, 18 KNOWN VARIANT, 38 NEW, 22 STANDARD TOOL, 1 REFUTED."
- Real-teeth record (1190-1191): "The correct name for `F_top` is the **real-teeth record**, not the paired Jacobsthal function".
- Domino (1193-1194): "every strike has a partner exactly 2 away, so a gear's struck set is a disjoint union of dominoes {x, x+2}".
- Gap census N_d, signature, r(d) (1220-1227): "r(d) = the parity covering number".
- Run spectrum and all-struck count (1239-1244): "A(L) = prod(g-2-L)"; "the all-struck count C"; "T(j,k,e) a path convolution".
- Mex form (1255-1256): "the next open pair after x is x + mex of the 2m residues {(-x) mod g, (-x-2) mod g}".
- Mirror and shield in the wheels (1272): "the mirror n -> -n - 2 with the shield n = -1 its unique fixed point"; origin clump (1274).
- Core / tail and domino cost (1284-1287): "F_top = max{L : min over core phases of the domino cost D(U) <= t}".
- Striker-parity bit (1301-1302): "the XOR of the gears' masks, a Liouville-type bit restricted to G".
- Anchor rescaling (1311-1314): "F(G+{2}) = 2F_2(G)+1, F(G+{3}) = 3F_3(G)+2, and F(G+{2,3}) = 6 F_col(G) + 5".
- Smooth zone (1329-1330): "for n <= Q - 2 the pair n is open iff n and n+2 are both q-smooth".
- Quiet-zone families (1348-1351): "the zone's open pairs are the DISJOINT UNION, over q-smooth pairs (s, s') with gcd(s,s') | 2, of the linear twin-prime problems s'P' - sP = 2 in primes above Q".
- Range record as first hit (1370-1371): "F_range(N) = max{d : W/c(d) <= N} - 1".
- Exhaust stack (1382-1386): tiers, "cut_k = tier k's period = tier k+2's lower edge", "HOME STRIKE or an ECHO".
- The owner's vocabulary (1408-1411): ENGINE, MANIFOLD, VALVES, EXHAUST (quoted under d).
- Loaded record rule (1416-1419): "[0, L) is coverable iff min over core phase vectors of D(U) <= t(L), D the domino cost (sum of ceil(run/2) over the step-2 runs of the uncovered set per parity class), core = gears <= L + 1, t = the tail count".
- Moments M_k(d) (1445); cover polynomial and C_t(d) (1456-1458): "C_t(d) the number of covers of [1, d-1] by t pieces (dominoes {p-2, p} plus the end singletons)".
- Half turn (1475-1478): "multiplying by 2^{-1} mod W_core conjugates teeth {0,-2} to {0,-1}".

### b. EXACT LAWS (index entries with their stated status)

- dictionary-monotonicity-onset (961-999): "(a) PROVED + SCRIPT-VERIFIED, (b) MEASURED 6/6 - CHECKED 2026-09-03"; (a) "Checked at all six exact pairs 13->17 ... 31->37 ... and at output arities 2,3,4,5,6,7"; "THE HYPOTHESIS IS SHARP"; (b) "onset ladder 13, 15, 17, 25, 31, 41, 53, 68 at 11->13 ... 37->41"; "the refined form is 20 of 20 and the simple form 12 of 20"; "onset/Y_5 = 1.389, 1.409, 1.367, 1.395".
- jk-growth-discriminator (1000-1041): "SCRIPT-VERIFIED (values) + MEASURED (statistics)"; "j_3(P(z)) = 180, 306, 612, 972 at z = 11, 13, 17, 19"; "j_4 = 30, 150, 420, 1230 and j_5 = 180, 930, 2070, 5490"; round 29 "j_3(P(23)) = 1398, j_4(P(17)) = 2340, j_4(P(19)) = 3810"; "the answer is 1398 EXACTLY TO THE UNIT (R_3 flat to 0.13% where (B) needs +13.4%)"; "e_k/(k-1) = 0.61, 0.37, 0.48, 0.43".
- anchor-235-layer-laws (1042-1061): (L1) "KERNEL-CHECKED for every g (AnchorChain.chain_law, no_two_up/down)"; (L2) "KERNEL-CHECKED (neighbour_of_hit)"; (L3) "copy_phase + phase_bijective, KERNEL-CHECKED"; "F_bc = 4,6,10,17,24,33,42 (corpus 5..43) at {5..7}..{5..29} and 58, 88, 91 at 31/37/41 SCRIPT-VERIFIED exact, and at machine 17 KERNEL-CHECKED at both ends (AnchorRecord17.record_max, phase_is_machine, F17_eq_18 ...)"; (L4) "D_g = A_kill(M -> g), 7 for 7 (Mechanic C49), so D_g = L(M) + 1 - SCRIPT-VERIFIED; D_g bounded OPEN".
- cover-half-counter-ladder (1062-1076): "THEOREM: exposure at length m is decided by the gears <= 2m+2 alone"; "MEASURED, exact, m11..m53: EXPCAP(M) = ... 1,1,1,4,2,3,5,18,13,10,5,21 against L = 1,1,1,2,1,3,3,2,2,2,4,3"; "SCRIPT-VERIFIED (exact integers) - prior art not yet checked".
- bare-word-uniform-cap (1077-1100): "L_bare(M) <= PSORD(q' mod 210) <= 5 for every machine"; "PSORD takes the values 1 (24 classes), 2 (4), 3 (14), 5 (6 ...); PSORD = 4 is EMPTY"; "PROVED (the cap) + KERNEL-CHECKED (S, PSORD <= 5) + SCRIPT-VERIFIED (the tables)"; kernel "proofs/BareAlternation.lean ... S_card, psord_le_five, psord_ne_four by decide"; "L_pad = 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53".
- spectrum-bound-on-L (1101-1116): "L(M) <= 2T + 1 - p, and unconditionally L(M) <= 2 F(M+q')/q' + 1"; "(D) whenever 8 F <= q'^2 - (F_2 - F + 12) q' + 16 - true at 8 of 13 corpus steps"; "Gated at all 165,584 rows of the tooth-counterfactual family, 0 violations - PROVED (paper) + SCRIPT-VERIFIED".
- walk-tooth-frame (1117-1130): "PROVED (elementary) + SCRIPT-VERIFIED"; top gear "strikes the whole walk exactly once, at the first column - one exception in 667 walks (q = 53)"; square gate "ZERO exceptions in 667 walks (153 open, 514 shut)"; landing pair "0 failures at 667 landings"; transfer rule "832,915 checks, 0 mismatches, and the j = +-1, i = 0 set is exactly {7, 17, 31}".
- walk-path-transforms (1132-1159): "PROVED (elementary) + SCRIPT-VERIFIED"; "NEVER on 11|13 (0 of 2,260)"; gear 5 "exactly 2/5 of the path (0.4025 of 88,677 columns)"; order 1 "0 disagreements in 493,101,490 checks"; "EXACTLY the gears g = +-1 mod 8 at i = 0 (0 of 3,212 first-column strikers outside that class)"; "(iv) ONE TOOTH PER RUN ...: 2 exceptions in 2,260, q = 53 forward and q = 31 backward".
- walk-path-parts (1160): "EXACT to q = 19,997"; "L never 1 mod 5, 15-class law mod 35, top gear inert beyond offset 0".
- reachability-landscape (1161): "EXACT".
- island-witness-integers (1162): "the island witness holds for every integer coprime to 30 above 2849 (multiples of 5 fail by a proved relocation law), 0 exceptions in 17,748 primes to 200,000, one class 12 mod 35 suffices from 5477 ... - EXACT".
- flank-walk (1163): "EXACT"; "the window has at most two junctions (columns of q' and q'^2)".
- Correction block (1175-1191): "`F(M) - 1` = 1, 4, 6, 10, 17 against A072753 = 2, 4, 10, 24, 31 at `{5}, {5,7}, ..., {5..17}`"; "`F(M) - 1 <= A072753` is a theorem"; "Conjecture 6 IMPLIES the project's window statement ..., while the converse fails."
- wheels-domino-form (1193-1201): W3, W4, W54 "KERNEL-CHECKED, no hypothesis (`partner`, `strikes_iff_domino`, `open_of_open_add_four`, `no_start_gap`)".
- wheels-record-parity (1202-1219): "W17 the parity law F_top = 2m - (m mod 2) for gears above 2m+1"; "W44 the triple record F_3 = 3m EXACTLY"; "KERNEL-CHECKED as equalities (`parity_law`, `triple_law`, both `IsGreatest`) + MEASURED (W29 11 of 11, W71 7 boundary pairs, W30 exhaustive over 8,855 sets, 0 exceptions)".
- wheels-gap-census (1220-1238): W22-W26, W85 "PROOF (CRT + inclusion-exclusion; not in the kernel) + MEASURED (15 wheels every gap length and the full 6.7e9 period of an eight-gear wheel to d = 16, 0 mismatches; W25 rests on the UNPROVED vanishing M_k(d) = 0 for k < r(d), open item O-W1)".
- wheels-run-spectrum-duality (1239-1254): W11, W45, W46, W50 "PROOF + MEASURED (12 wheels every L; all five C-identities 10 wheels; T brute-forced to j = 12; spectral minima 3.3e-07 to 3.1e-05, never 0)".
- wheels-mex-walk (1255-1269): W39, W66, W43, W73, W47/W74 "KERNEL-CHECKED as `IsLeast` (`mex_form`, `triple_mex_form`) + MEASURED (1.4M positions nine wheels; 94,774 positions 18 wheels for W66; 890,501 certified column walks; 391,048 hop positions, 0 exceptions throughout)".
- wheels-symmetry-and-census-parity (1270-1283): W8/W70, W7, W35, W67, W6 "KERNEL (W7, W8) + PROOF + MEASURED (23 wheels; brute force over all W^2 affine maps at seven wheels)".
- wheels-core-tail (1284-1300): W16, W31, W62, W61, W63, W18, W33 "PROOF (W16 exact by CRT, validated against the full-period scan 15 of 15; W62 proof sketch being closed in top_machine_7.md, 0 mismatches on 13 known records and 89 sets decided) + MEASURED".
- wheels-xor-parity-bit (1301-1310): W52 "MEASURED, 10 of 10 wheels, both parities of m"; W51 "#even - #odd = prod(g-4) ... KNOWN".
- wheels-anchor-rescaling (1311-1328): W72 "PROOF (mechanism) + MEASURED, 30 of 30 exact, records from 5 to 107"; "6 F(M) against the REAL twin-candidate max cyclic gap at p_n# ..., **7 of 7 exact** at n = 3..9 - 12, 30, 42, 66, 108, 150, 204".
- wheels-smooth-zone (1329-1347): W55-W58, W64 "KERNEL (W55 = `smooth_zone`) + PROOF + MEASURED (36 machines, 0 exceptions; ratio truth/bound exactly 1.000 at 17 of 36)"; "W57 the proved lower bound F_range >= sqrt(N) - s(q) - 2 with no sieve estimate".
- wheels-quiet-zone-families (1348-1369): W79-W84 "PROOF + MEASURED (1,510 families at q = 5, Q = 10^4, 0 forbidden gcds among 5.4 million pairs; 11.5 million walk positions, 0 mismatches; 48 machines for W82, 0 exceptions)".
- wheels-range-record-first-hit (1370-1381): W32 "MEASURED, within one unit at 19 of 21 checkpoints over three eight-gear machines, N = 10^4..10^10"; "the wheel record IS reached, at 0.005% to 10.9% of the period".
- exhaust-stack (1382-1401): X5, X6, X1-X4, cut recursion "KERNEL-CHECKED, 48 declarations, zero sorries, no native_decide (proofs/MachineStack.lean) - **KNOWN**".
- manifold-loaded-record-rule (1416-1437): W88 "KERNEL (`loaded_record_rule`, both directions; `ends_join_iff`; `domCost_run`) + MEASURED 6,659 gear sets, 5,006 loaded, 0 mismatches - **KNOWN VARIANT**"; W102 "exact on every set with core density rho = sum_{g <= F+2} 2/g below 0.376, never above 0.7, vacuous at rho >= 1".
- manifold-parity-law-derived (1438-1444): W90, W91 "KERNEL + PROOF" (`parity_law_of_rule`).
- manifold-moment-vanishing (1445-1455): "W92 M_k(d) = 0 for k < r(d) PROVED"; "W93 r(d) = D(d-1)"; "W95 ... M_{r(d)}(d) = (-1)^r r! C_r(d)"; "PROOF, d = 2..26 exact"; "Closes O-W1 and W25's hypothesis: the degree law is a theorem".
- manifold-cover-polynomial (1456-1474): W96-W100 "PROOF, every coefficient d = 2..26 and 27 universal (d, G) cases, 0 mismatches"; "C_r(d) = d/4 - 1, 1, (d+6)/4, ((d+1)/4)^2 by d mod 4"; record multiplicity "18, 96, 24, 24, 480, 6480, 1440, 720 at d = 6..13, 8 of 8".
- manifold-half-turn (1475-1487): W101 "PROOF (CRT) + MEASURED 19,896 phase vectors, 0 mismatches".
- exhaust-first-pass (1488-1509): X12 "KERNEL `cutMono_of_five_le`, so `stack_open_iff_twin` is unconditional at q >= 5"; X19 "36.9% .. 86.6% over five decades at q = 5 - MEASURED"; X20 "F = max(F_smooth, F_quiet) at 9 of 9"; X24 "twin counts of (Q, 2Q] identical at q = 5 and 7".
- Register counts (1407-1408): "6 KNOWN, 7 KNOWN VARIANT, 14 NEW, 6 STANDARD TOOL; the register's totals are now 20 / 25 / 52 / 28 / 1 REFUTED over 126 rows."

### c. UNEXPLAINED REGULARITIES

- 974-980: inflation-onset law, "MEASURED 6/6", refined form "20 of 20"; "Mechanism half-explained and quantified" (983); "onset/Y_5 = 1.389, 1.409, 1.367, 1.395 at the four largest machines, a band of width 0.042".
- 1014-1030: "R_1 is FLAT to 4% over eighteen values"; "e_k/(k-1) = 0.61, 0.37, 0.48, 0.43, so the truth on the computed range looks like z(log z)^(k + 0.45(k-1)), strictly between the two models AND AT THE SAME PLACE AT EVERY k."
- 1056-1057: "D_g = A_kill(M -> g), 7 for 7".
- 1067-1069: "EXPCAP - L is unbounded along the ladder (16, 11, 8, 18 at m37, m41, m43, m53)".
- 1084-1085: "PSORD = 4 is EMPTY" (kernel-checked by decide; no reason stated).
- 1096-1097: "L_pad = 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53 and GROWS".
- 1114: "F/q'^2 = 0.038..0.052 throughout."
- 1120-1121: the top gear strikes the walk once, "one exception in 667 walks (q = 53)".
- 1127-1128: "the j = +-1, i = 0 set is exactly {7, 17, 31}".
- 1147-1149: one tooth per run, "2 exceptions in 2,260, q = 53 forward and q = 31 backward".
- 1157: "LOWEST-ORDER UNEXPLAINED FEATURE: the length L itself" (the document's own words).
- 1160: "L never 1 mod 5, 15-class law mod 35".
- 1161-1162: the island witness: "for every prime 1489..19997"; "every integer coprime to 30 above 2849"; "0 exceptions in 17,748 primes to 200,000, one class 12 mod 35 suffices from 5477, free island within 0.152 d and absolute offset <= 2,392".
- 1163: "three gear bands with the middle band striking at a constant 0.796".
- 1205-1211: W29 the collision law, "MEASURED (W29 11 of 11 ...)".
- 1301-1304: W52, "MEASURED, 10 of 10 wheels"; reason offered ("a record block struck exactly once at every cell always exists") is not marked proved; "W52 is not independent of W29 and they stand or fall together" (1308).
- 1333: "ratio truth/bound exactly 1.000 at 17 of 36".
- 1371-1379: W32 "within one unit at 19 of 21 checkpoints"; "it cannot be a theorem in general ..., so THE EXACTNESS IS THE FINDING".
- 1432-1434: W102 "exact on every set with core density rho ... below 0.376, never above 0.7".
- 1480-1482: "anchoring at the ends fails on exactly the 210 sets {7} u {four gears > 13} at F = 12 by one mechanism" (the mechanism is not stated in the line).
- 1494 and 1497: X19 share "36.9% .. 86.6%"; X20 "at 9 of 9".

### d. OWNER'S WORDS

- 1408-1411: "Vocabulary from here on is the owner's: ENGINE (the primes up to q), MANIFOLD (the primes in (q, q#] on the raw line, teeth 0 and -2 - what the entries above call the wheels / the top machine), VALVES (the engine acting inside the manifold's open set), EXHAUST (every tier above)." Followed through: yes in naming - the entries after it are manifold-loaded-record-rule, manifold-parity-law-derived, manifold-moment-vanishing, manifold-cover-polynomial, manifold-half-turn, exhaust-first-pass (1416-1509). What happened: the pass's own verdict is "the exhaust's first pass adds no new mathematics and says so; O-X1, O-X2, O-X4 are closed and nothing in it is a lever" (1507-1509).
- No other sentence is attributed to the owner in these lines. Role references: "brief item (a)" (1039); "hypothesis (B) as posed" (1107).

### e. CLOSINGS

- 977-978: simple form of the onset law. "the SIMPLE form is 7 of 8 at arity 4 and only 2 of 6 at ARITY 3 - so the intersection is the law, not a patch." Class (i).
- 982-983: "Three pre-registered closed forms in F, F_2 and ratios were all REFUTED: the onset is a recursion in the ladder, not a letter combination." No instance quoted in the line.
- 1020-1022: scope of the j_k evidence. "(P2') has no finite-z content below log x ~ 300, so this is evidence about the TRUTH's shape on the computed range and NOT a refutation of the theorem."
- 1023-1027: model (B) on the computed range. "at k = 3, 19 -> 23 the prediction was 1398 under (A) and 1590 under (B) and the answer is 1398 EXACTLY TO THE UNIT". Class (i).
- 1027-1028: "Round 28's 'the excess does not grow with k' is WITHDRAWN against itself".
- 1031-1034: "round 28's own j_3(23) split run was INVALID BY ITS OWN PROTOCOL (two of fourteen workers beat the seed ...)".
- 1071-1075: "VERDICT (gated for fixed depth): no fixed-depth truncation of the inclusion-exclusion counter and no exposure-only argument bounds L uniformly; the term that grows is the P-scale depth-0 count". Class (i): "EXPCAP - L is unbounded along the ladder (16, 11, 8, 18 ...)"; the object closed is a counter.
- 1106-1108: hypothesis (B). "L is O(F/q'), NOT O(1), and hypothesis (B) as posed is probably false in the limit and is not needed." No refuting instance; closed by the span bound. (At 1091-1097: "requirement (B) is now exactly 'L_pad bounded'" and L_pad "GROWS".)
- 1154-1157: "NULLS: no spectral or local-density distinction of the position of q^2 (percentiles 0.37-0.50), L typical (percentile 0.5270 ...), nothing crosses chain levels except the frame (49 levels)." Class (i).
- 1175-1191: the name and target. "'ONE NAME TO ADOPT: `F_top + 1` IS Ziller-Morack's paired Jacobsthal function `j_2`, and their Conjecture 6 IS this project's window target'. **Both halves are false.**" Class (i): "`F(M) - 1` = 1, 4, 6, 10, 17 against A072753 = 2, 4, 10, 24, 31 ... equal at `{5,7}` alone, strictly below everywhere else".
- 1267-1269: mex form as a route. "F_top < q' fails badly at the real anchor, so it is a primitive and a base case, not a route to the window". No instance quoted in the line.
- 1281-1283: "**W9 of document 1 ('every gap length has an even count except length 1') is REFUTED** - false as soon as N_1 = 0". Class (i)/(ii).
- 1296-1297 and 1280: novelty closings by outside names: "DO NOT CLAIM THE PRINCIPLE"; "PUBLISH AS A LEMMA, NEVER AS A DISCOVERY." Class (iii).
- 1308-1310: W52. "this pushes on the parity problem from the inside (Selberg 1949; Tao ... 2007), so expect it to bound the SIEVE record, not the primes". Class (iii).
- 1321-1325: the A288815 comparison. "is the WRONG comparison ...; run as written it would have reported a machine-wide failure (A288815 = 18, 66, 150, 192, 258, 366 at n = 3, 5..9 against 6F = 12, 42, 66, 108, 150, 204)". Class (i).
- 1333-1342: "**PRIOR ART FOUND, and one entry DEMOTED** ... W55 is KNOWN ... **W64 IS DEMOTED FROM A PHENOMENON TO A COROLLARY: the measured constant in F_range = Q - 160 - u at q = 5 IS s(5) = 160**". Class (iii) for W55; W64 closed by derivation.
- 1345-1347: "ANY THEORY THAT PREDICTS THE IN-USE RECORD FROM DENSITIES IS MEASURING THE WRONG THING".
- 1354-1355 and 1362-1367: upper bound on the zone record. "W84 the exact reason no upper bound is available"; corrected: "an upper bound needs an open pair from ANY ONE of W79's families, i.e. a FINITE DISJUNCTION of binary prime problems, strictly weaker than the twin problem itself. It is still parity-blocked (Selberg 1949; Tao 2007), so the reading survives and the sharp phrasing does not - and the disjunction IS THE PLACE TO PUSH." Class (iii).
- 1379-1381: "**This REFUTES document 1's W2 and docs/proofs/22's 'the wheel record is a hard ceiling approached slowly from below'**, which was an artefact of stopping at N = 10^7". Class (i).
- 1388-1399: exhaust stack. "**KNOWN** ... X6 is the sieve of Eratosthenes to the square root"; "X5 and the cut recursion are NOVEL* AS STATED BUT MATHEMATICALLY TRIVIAL - do not present them as theorems. **HANDLE X6 WITH CARE**: the cap is exactly the shape of the parity obstruction, so 'the search is capped to the motor plus one machine' restates WHY the classical route stalls". Class (iii).
- 1432-1437: capacity counting. W102 "vacuous at rho >= 1 - and the in-use manifold sits above 1"; "capacity counting stops working BEFORE the window regime". Class (iv).
- 1479 and 1486-1487: half turn. gain "nothing when the tail is empty, the in-use regime"; "What remains of the minimisation is a complexity question, class (b), not a structural one". Closed by a label ("class (b)").
- 1499-1502: "X22 the U-profile is NOT universal ... (holds at q = 5 tier 3, fails at q = 7 tier 3 ...) ... and it CORRECTS W83". Class (i).
- 1505-1507: "X21 the exhaust's own record is ROOT - KNOWN as an obstruction (the parity problem, as W84 ...)". Class (iii).
- 1507-1509: "Verdict of the pass: the exhaust's first pass adds no new mathematics and says so; O-X1, O-X2, O-X4 are closed and nothing in it is a lever". No instance; a verdict on the pass.

### f. LOOSE ENDS

- "prior art not yet checked" on: cover-half-counter-ladder (1076), bare-word-uniform-cap (1100), spectrum-bound-on-L (1116), walk-tooth-frame (1129-1130), walk-path-transforms (1158-1159), walk-path-parts (1160), reachability-landscape (1161), island-witness-integers (1162), flank-walk (1163).
- 1036-1040: "which makes j_3(P(29)) purchasable (~17 core-hours)"; "z = 37 is the next purchasable rung (~15 h at 16 cores), z = 41 is 51 days". No purchase is reported.
- 1057: "D_g bounded OPEN".
- 1091-1097: "requirement (B) is now exactly 'L_pad bounded'"; L_pad measured growing; 1107-1108 says (B) "is not needed".
- 1157: "LOWEST-ORDER UNEXPLAINED FEATURE: the length L itself".
- 1162: "cover number K(d) grows (3..20 at d = 35..1120) while counting stalls".
- 1299-1300: "**THE HIGHEST-LEVERAGE ITEM IN THE WHEELS**: W31/W62 are the only laws that apply with small gears present, i.e. in the actual window regime". The W88 entry (1416-1422) states the loaded record rule as a kernel-checked iff; its use in the window regime is then limited at 1432-1437 and 1479.
- 1366-1367: "the disjunction IS THE PLACE TO PUSH." Not pushed in the remaining lines (1505-1507 only restates the correction).
- 1378-1379: W32 "THE EXACTNESS IS THE FINDING and it is the thing to try to break."
- 1391-1392: Holt arXiv:2603.25915 "read it before writing this up".
- 1399-1401: "docs/proofs/23 should say so".
- 1485-1486: "their paired algorithm sits in an ancillary file not read, so whether they halve is unknown".
- 1236: "CITE HIM."
- Picked up inside the file: "W25 rests on the UNPROVED vanishing M_k(d) = 0 for k < r(d), open item O-W1" (1229-1230) is closed at 1445-1455; "W62 proof sketch being closed in top_machine_7.md" (1289-1290) is followed by W88 (1416-1422).

### g. CONSTRUCTION ARGUMENTS

- 962-965: "a new gear destroys openings and merges gaps, yet every old configuration survives, because the pattern forbids at most 2(m+1) < q' phases and CRT supplies a lap with an admissible one." Stops at 968-970: "at q' = 17 and 19 the first m at which monotonicity fails is EXACTLY the first m the proof does not cover".
- 983-985: "X_5(M) = 9 with the SAME witness (1,2,3,2,1) at every machine, phase-saturated at gear 5, which explains the unscreened onset (9 at every step) exactly". Stops at 985-988 (a remaining near-constant factor).
- 1044-1049: "two slots lie in a common two-class set {r, r+d} iff their difference is 0 or +-d mod g"; "the neighbour of a hit is never a hit for every g >= 5, from 6u = 1 alone (d = 3^{-1} is never +-1)".
- 1050-1053: "the g copies of the lower period realise every deletion phase exactly once ..., so the next record is max over phases of gap-before + run-span + gap-after over two-class runs on ONE lower period". Stops at 1057: "D_g bounded OPEN".
- 1066-1067: "THEOREM: exposure at length m is decided by the gears <= 2m+2 alone." Stops at 1071-1075: "a uniform bound on L needs the cover half at full depth on a candidate set that is itself unbounded."
- 1078-1083: "a bare legal word is forced by T3 to be one of the two alternations abab.. / baba.., and a realised word's prefix-sum offsets must fit inside the exposed sets of EVERY gear of M - in particular gears 5 and 7. Hence L_bare(M) <= PSORD(q' mod 210) <= 5 for every machine". Stops at 1091-1097: "requirement (B) is now exactly 'L_pad bounded' ... GROWS while L_bare is capped forever."
- 1102-1108: "every legal letter is >= a or >= b in its nonzero class and >= q' if padded, T3 makes the nonzero classes strictly alternate, and a + b = q' exactly - so a realised legal word of m letters, p of them padded, has span >= (p + floor((m-p)/2)) q'. R68's attainment theorem (proved) caps that span by F(M+q') - 2. Hence ... L(M) <= 2 F(M+q')/q' + 1". Stops at 1112-1114: "(D) whenever 8 F <= q'^2 - (F_2 - F + 12) q' + 16 - true at 8 of 13 corpus steps".
- 1117-1120: "the walk from q^2 under {5..q} STARTS ON A TOOTH of the top gear (6 k_0 = q^2 - 1 = -1 mod q), so the top gear's next strike is d = 2c mod q columns on ... and it strikes the whole walk exactly once, at the first column".
- 1133-1138: "q^2 = 1 or 19 mod 30, so the walk STARTS ON THE 29|31 SLOT when q = +-1, +-11 mod 30 and on 17|19 when q = +-7, +-13 mod 30, NEVER on 11|13 ...; hence gear 5 never strikes the first column, ALWAYS strikes offset 1 (so L >= 2 at every q > 5), and its whole contribution is fixed in advance".
- 1138-1147: "gear g strikes OFFSET i iff i = (2-q^2)6^-1 or -q^2 6^-1 mod g ... whence (i) THE QUADRATIC-RESIDUE BAR - g can reach offset i only if 2-6i or -6i is a nonzero QR mod g ... (ii) THE SQUARE PHASE VECTOR - the phase vector of the walk is a square in every coordinate, one part in 2^pi(q) of the phase space". Stops at 1157: "LOWEST-ORDER UNEXPLAINED FEATURE: the length L itself".
- 1163: "junctions of M+q' are ordinary openings of M ...; the window has at most two junctions (columns of q' and q'^2) with flanks d_0 and the walk from q'^2".
- 1178-1185: "`j_2` ... quantifies OVER the even difference `D = b - a` of the paired progression, which by CRT is two ARBITRARY residue classes per prime ... The project's `F(M)` is the single instance `D = 2` ... `F(M) - 1 <= A072753` is a theorem, `D = 2` being one competitor in the maximum."
- 1193-1195: "every strike has a partner exactly 2 away, so a gear's struck set is a disjoint union of dominoes {x, x+2}"; "n, n+4 open implies n+2 open".
- 1202-1208: "the record is decided by the PARITY OF THE GEAR COUNT and by nothing else - not by the gears' sizes"; "no three traces pairwise intersect, so the cover is a perfect tiling at even m and wastes exactly one unit at odd m"; "a solid triomino tiles, a gapped domino cannot: the defect is a property of the tooth SEPARATION, not the tooth count".
- 1221-1223: "the counts of gap 3 and gap 5 are EQUAL in every wheel whose gears exceed 7 and unequal exactly when 7 is a gear, because both share the signature prod(g-4) - 2prod(g-5) + prod(g-6) and only gear 7 collapses a class".
- 1244-1247: "'all open' is a per-gear condition giving ONE PRODUCT while 'all struck' is not and gives a SIGNED SUM; W50 the consequence (the spectrum decides the run record and provably CANNOT decide the blocked record)".
- 1255-1257: mex form, "exact whenever every gear exceeds 2m". Stops at 1267-1269: "F_top < q' fails badly at the real anchor".
- 1302-1304: "a record block struck exactly once at every cell always exists - so the parity bit, which HAS a product formula, bounds the record, which does not, and the bound is tight". Stops at 1308-1310.
- 1311-1314: "adding a gear that leaves exactly one slot rescales the record exactly".
- 1343-1347: "ours is confined to [1, Q] where the answer is Diophantine and not probabilistic".
- 1351-1352: "raising q adds families and changes none; family (1,1) contributes pi_2(Q^2) - pi_2(Q) at every q".
- 1362-1366: "an upper bound needs an open pair from ANY ONE of W79's families, i.e. a FINITE DISJUNCTION of binary prime problems". Stops at "It is still parity-blocked".
- 1377-1379: "it cannot be a theorem in general (W/c(d) is a mean spacing and long gaps are not evenly spread)".
- 1382-1386: "a gear never spans its own tier, and spans the tier below only by equalling its period - impossible - so ROOM APPEARS EXACTLY TWO FLOORS UP AND NOT BEFORE"; "on (C, C^2] every strike of a gear above the cut is a HOME STRIKE or an ECHO, no primality used, so a pair the lower tiers leave open IS a twin prime". Stops at 1396-1399: "the cap is exactly the shape of the parity obstruction".
- 1419-1421 and 1427-1431: "a gear joins the two ends of the window iff g <= L + 1, and those are the only parity-crossing pieces"; "the boundary is g > L + 1 not g > L - moving one gear across it breaks the rule at 605 of 6,659 sets, a fact with no one-class analogue because a point has no parity". Stops at 1434-1437: "vacuous at rho >= 1 - and the in-use manifold sits above 1".
- 1440-1442: "the +2 at odd m being one parity bit (the single core gear's ends-joining piece leaves two runs of m-1, even, cost m-1 = t)".
- 1445-1450: "the alternating sum over the Boolean cube is the top multilinear coefficient of f^k, which needs k pieces covering [1, d-1]"; "a minimum cover has one covering subfamily, so every minimum cover carries the sign (-1)^r".
- 1475-1479: "the even cells become [0, ceil(L/2)) and the odd cells [H, H + floor(L/2)) with H = (W_core + 1)/2, half a turn". Stops at 1479: "nothing when the tail is empty, the in-use regime".
- 1490-1491: "the exact cause of the degeneracy at q = 2, 3 (the primes below q must multiply to at least 4)".

---

# Document 7: docs/novel/anchor-235-layer-laws.md, lines 1-172 (whole file)

### a. OBJECTS

- Lower machine and new gear (14-16): "The new gear `g` sits on top of the lower machine `M = {5..g-}` and can only delete lower openings that land on its two teeth."
- Tooth and step (26-27): "tooth `u = 6^{-1} mod g`, `d = 2u mod g` (`d_g` in the anchor doc; `s` / `2u'` in the twin-route documents)".
- Hit (27-28): "A slot `x` is a HIT of `g` iff `x = +-u mod g`".
- Two-class set at phase r (28-29): "`{r, r + d} mod g`, and the teeth ARE the two-class set at phase `-u` (`AnchorChain.teeth_eq_phase`)".
- Admissible gap classes (34-35): "the gap sizes that can carry a second hit are the classes `{d_g, g - d_g, g, g + d_g, 2g - d_g, ...}` cut at `F_M + 1`".
- Chain depth `D_g` (52-53): "longest run of consecutive lower openings with residues in one set {r, r + d_g}".
- `F_bc` (57-60): "the anchor doc's BLOCKED-COUNT record (`F_bc = 17` at machine 17) and `F_bc + 1` is the merged gap = the corpus max-gap record `F(M+g)`".
- `A_kill(M -> g)` and `L(M)` (22-24, 68-69): "the longest run of consecutive lower openings a single phase can delete is exactly the project's kill arity"; "`L` the longest realised legal word".
- Nested formula (71-76): "the enlarged machine's next opening after `x` is `nextM` iterated once past the run of hits, `nextG x = nextM^[k+1] x` when the first `k` lower openings after `x` are hits and the `(k+1)`-st is not."
- Two-class threshold (156): "`s_min(g) = min(d_g, g - d_g)`".

### b. EXACT LAWS

- (L1) chain law (31-35; table row 102): "Two slots lie in a common two-class set `{r, r + d}` iff their difference is `0`, `d` or `-d` mod `g`." Status: "**KERNEL-CHECKED**, `[propext, Quot.sound]` / with `Classical.choice` (manager's audit, round 29)", `proofs/AnchorChain.lean`: `teeth_eq_phase`, `chain_law`.
- (L1) T3 half (36-38): "a run in a two-class set never steps the same way twice". Status: kernel, `no_two_up`, `no_two_down`.
- (L1) admissible-gap list and its realisation (103): "**SCRIPT-VERIFIED**, full periods `{5..23}`, 'holds without exception'".
- (L2) neighbour-of-hit (40-43; 104): "for every `g >= 5`, if `x` is a hit then `x + 1` is not". Status: "**KERNEL-CHECKED** for every `g >= 5` from `6u = 1` alone", `AnchorChain.neighbour_of_hit`.
- (L3) copies realise every phase once (45-49; 105): "**KERNEL-CHECKED**, machine-free", `AnchorChain.copy_phase`, `phase_bijective`.
- (L3) record law at machine 17 (60-63; 106): "phase table 16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18, max 18". Status: "**KERNEL-CHECKED** at both ends (phase table by `decide +kernel` per phase; corpus record by `Machine17.gap_le` + witness `(117, 135)`); NOT derived one from the other (no correctness proof of the walk against `Machine17.nextOp`)".
- (L3) record ladder (107): "`F_bc = 4, 6, 10, 17, 24, 33, 42` (blocked count; corpus max-gap `5, 7, 11, 18, 25, 34, 43`) at `{5..7}`..`{5..29}`; corpus `58, 88, 91` at 31/37/41". Status: "**SCRIPT-VERIFIED, exact** (corpus values reproduced; the 31/37 rows over FULL lower periods, the 41 row a deliberate 36.9% sweep whose two answers are exact because the sample gives the lower half and C14's COV-SAT `F(41) = 91` the upper)".
- Nested formula recursion (108): "**KERNEL-CHECKED**, abstract in the machine", `AnchorChain.hop_zero`, `hop_iter`, `hop_one`.
- Nested formula equals the walk at every slot (109): "**SCRIPT-VERIFIED** on full periods `{5,7}` .. `{5..19}`".
- (L4) `D_g = A_kill(M -> g)` (65-69; 110): "**SCRIPT-VERIFIED**, 7 for 7 (`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`), identity by argument, not proved in the kernel"; "With Constructor's R89, `D_g = A_kill = L(M) + 1`" (68).
- Size of the reduction (88-91): "`F = 42` for `{5..29}` from 7,952,175 lower openings instead of a 6.5e9-slot period (819x smaller)".
- Two-class copy count (155): "each lower generator is removed in exactly one copy; two-class: exactly two (harvester `hr_twoclass_r30.py` A)"; two-class threshold "`s_min(g) = min(d_g, g - d_g)`, sharp (harvester follow-on, round 30)" (156).
- `D_g` bounded (111): "**OPEN**".

### c. UNEXPLAINED REGULARITIES

- 106: the machine-17 phase table "16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18" (the maximum 18 at ten of the seventeen phases). No mechanism for the pattern.
- 110: `D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`.
- 133-134: "`L(47) = 4` is the current maximum and the row `1,1,1,2,1,3,3,2,2,2,4,3` (m11..m53) is non-monotone."

### d. OWNER'S WORDS

No sentence is quoted from the owner. Line 3-4: "Register entry written by the harvester, round 30, on the manager's instruction, for results established by the manager's anchor-235 line". Followed through: the entry exists with all six required sections. A quoted sentence belongs to Formalist, not the owner (111): "the chain DEPTH `D_g` is not an algebraic consequence".

### e. CLOSINGS

- 139-141, (L3) as a Jacobsthal-type computation at scale. "whether it beats covering search at scale is priced in `merge-law-h2-test.md` (it does not, beyond a few rungs)." Closed on cost, by reference to a document outside this lane; no instance quoted here.
- 147-150, novelty of the copies-and-phases picture. "PARTIAL OVERLAP - the copies-and-phases picture is Holt-Rudd's one-class recursion (KNOWN)". Class (iii).
- `D_g` bounded is not closed: "**OPEN**" (111).

### f. LOOSE ENDS

- 111 and 133-135: "Is `D_g` (= `A_kill` = `L(M) + 1`) bounded? Open ... Half of the derivation target (`agents-shared.md` STATE OF THE DERIVATION, round 29)."
- 106 and 136-138: "Whether the phase-reduction record law can be derived in the kernel from the walk (a correctness proof of `chain_depth.py`'s walk against `Machine17.nextOp`), which would make (L3) a single kernel theorem at 17 rather than two verified ends."
- 110: (L4) "identity by argument, not proved in the kernel".
- 107: the machine-41 row is "a deliberate 36.9% sweep".
- 125-127: the one-class analogue "is implicit in Holt-Rudd's recursion but, as far as searched, never used as a computation of Jacobsthal's function."
- 160: Hagedorn 2009 "NOT OBTAINED (HTTP 403 twice)".

### g. CONSTRUCTION ARGUMENTS

- 14-17: "The new gear `g` sits on top of the lower machine `M = {5..g-}` and can only delete lower openings that land on its two teeth. Four facts decide everything the new gear does, and they are about RESIDUES MOD `g` of the lower openings, not about the slots".
- 31-35: chain law: "two consecutive lower openings `x < y` are both deleted by `g` (at some phase) iff `y - x = 0` or `+-d_g mod g`".
- 36-38: "three slots in one two-class set cannot be reached by two `+d` steps or two `-d` steps unless `2d = 0` - a run in a two-class set never steps the same way twice."
- 40-43: "if `x` is a hit then `x + 1` is not, because `d = 2u = 3^{-1}` and `3^{-1} = +-1 mod g` would force `g | 2` or `g | 4`. This is what licenses the nested formula's `x + 1` restart after a hit."
- 46-55: "when `P_M` is a unit mod `g` the map `j -> -u - j P_M` is a bijection of `Z_g`, so the `g` copies realise every deletion phase exactly once. Therefore, on ONE lower period ... `F_bc(M+g) + 1` = max over such runs (all phases r) of (gap before) + (run span) + (gap after)".
- 65-68: "both count co-deletable runs of consecutive `M`-openings, and C10's word legality ('prefix-sum range `<= 1`') is exactly 'all in one two-class set'."
- 117-122: "the whole per-layer behaviour of the machine is decided by residues of the lower gaps mod `g` (L1), so a layer is a finite formula of depth `D_g` (9f), and the record of the next machine is a one-lower-period scan (L3) ... whatever bounds one bounds the other." Stops at 111: "'the chain DEPTH `D_g` is not an algebraic consequence'; a run alternates freely, and `D_g` is a fact about lower gap SIZES".

---

LANE 25 COMPLETE
