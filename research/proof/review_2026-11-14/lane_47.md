# Lane 47 reader report (review 2026-11-14)

Files and line ranges in the lane list (C:/dev/primes/research/proof/review_2026-11-14/lists/lane_47.txt):

1. research/proof/the_wall.md : lines 1-789
2. research/proof/dead_branches_reopened.md : lines 1-621
3. research/proof/dead_branches_reopened_2.md : lines 1-218
4. research/proof/dead_branches_reopened_3.md : lines 1-410
5. research/proof/dead_branches_reopened_4.md : lines 1-447
6. research/proof/tree_review.md : lines 1-591

Read status: see the last lines of this file (the status line is written when the lane finishes).

Conventions: "Lnnn" is the source line number in the document of the section. Quotes are the document's words. Classes under e: (i) refuting instance in the repo's own data, quoted; (ii) proved impossible inside the repo, cited; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the document's closing does not sit cleanly in one class, the nearest class is given and the document's own reason is quoted.

---

# 1. research/proof/the_wall.md (lines 1-789, read in full)

## a. OBJECTS

a1. The root / target (L11-13): "for every machine {5..y} an opening lands in the window (y, y^2]. Kernel-equivalent to twin primes infinite. Three formulations on the tree: per step (the ladder), whole window, structure of the record."
a2. The record F and the window W (L15-17): "the record F is a quarter of the window at every computed machine"; F is "the longest blocked stretch anywhere in the period".
a3. The walk from q^2 (L18-19): "the walk from q^2 lands on a twin within 2..79 columns to q = 100,003 and within 265 to q = 5,000; the section is thousands of columns".
a4. The island witness (L20-22): "for every integer coprime to 30 above 2849 an offset 12 mod 35 past q^2 within 0.152 of the top gear's arc is open".
a5. The faces A-E (L30-126): the blockers grouped as Face A "counting cannot see it (parity)", Face B "position cannot see length (escape distance 1)", Face C "the real machine is typical (no hidden structure)", Face D "transfer (rare is not never)", Face E "every local formulation over-asks".
a6. The hinge (L70-72): "Every window stretch has a column struck by one gear".
a7. A cover as residue classes (L101-102): "A cover is realised by exactly 2^K residue classes of q modulo a product of K gears that exceeds q^2 (proved), so a failure pins q^2 as an integer".
a8. d_0 (L114-116): "d_0 is the column of the first twin above the top gear".
a9. The adversarial covering number K(d) (L140-143): "the least number of gears (any primes above 7, each with any reachable phase, the two classes at the gear's own fixed separation 2 x 6^-1 mod g) whose strikes cover every island of an interval of length d."
a10. K_columns(d) (L202-205): "the minimum number of primes whose fixed-separation pairs can cover d consecutive columns"; "K_columns(d) = the number of gears of the smallest machine with F >= d".
a11. The free-residue adversary h_2 (L234-238): "two ARBITRARY classes per gear instead of the real teeth at separation 3^{-1} (mod g) - is exactly Ziller-Morack's h_2, and its record is OEIS A072753".
a12. Bricks, mortar, flanks (L246-250): "A record is ordinary lower gaps (bricks) glued at junctions by the top gears' teeth (mortar)"; "a flank is a walk: from a column where a top gear's tooth lands on an old opening, walk in the old machine to the next old opening on each side."
a13. Junctions (L257-261): "junctions are ordinary openings (the junction condition is a congruence mod q' and the old machine is periodic mod P coprime to q')"; "the window has at most two junctions, the column of q' and the column of q'^2, and their flanks are d_0 (the twin-Bertrand quantity) and the walk from q'^2 (the square-gate walk)".
a14. The neighbour profile N(v), the glue, the shadow (L276-282): "the neighbour profile gave N(v) <= F_2(M) for every gap size v >= 6"; "the glue's whole content is one column, the shadow"; "the J-run outer law (g_1 + g_J <= F_2 whenever every middle is >= 6 ...)".
a15. Gluability / separability (L283-287): "atypical in how separably its flanks are struck (left flank by one set of gears, right by another)".
a16. Letter gears (L291-292): "the letter gears of a middle gap v are the prime factors of 3v - 1 and 3v + 1".
a17. The arc, umbrella, bare domino, arc multiset (L305-310): "a gear beyond its umbrella contributes only a bare domino of length a_g = 2u_g, its size invisible"; "3 a_g = g -+ 1 makes twin gears share an arc".
a18. A(K) (L313-314): "the longest span any K-gear machine can block".
a19. The distortion method budget and the collapse lemma (L341-344): "a budget sum 4/g^2 < 0.365 that never saturates"; "the collapse lemma (fibres of one column once the modulus exceeds the interval)".
a20. The half-column map (L350-353): "three theorems (fibre, fixed point = twin column, uncoupled distances = twice the twin columns above the machine)".
a21. The one-block inequality (L357-361): "sum over gears of (4/g^2) rho_g^2 < 1, rho_g the strike-rate excess of g on the current survivors"; "each term is alpha_g^2, the square of the fraction of the CURRENT survivors that g strikes".
a22. The order of interaction (L371-373): "the least order of gear interaction whose joint maximum falls below the window".
a23. The period-scale formulation and the second machine (L384-391): "The openings of machine q over one period are exact and every later gear's first moment on them is exact to 3^m out of e^q"; "the second machine (gears above q) acts on the first machine's openings as a union of coherent twisted copies of the first machine, one per later gear g, with separation 2 g^-1 at every gear."
a24. The placement residue law (L396-398): "a top gear's placement on the track is a dimension-1 event, a double placement (a twin) is dimension 2."
a25. The four parts in canonical words (L436-438): "engine = the primes up to q; manifold = the primes in (q, q#] on the raw line; valves = the engine acting inside the manifold's open set; exhaust = every tier above the manifold".
a26. Face (O) (L460-461): "the order obstruction (5h) is the wall's third face, (O), and it is an engine-family statement."
a27. The third shape of existence (L489-492): "an invariant the window carries by construction that forces an opening without naming the column, the way column 0 is open in every machine because nothing strikes 1."
a28. Theorem (E) and the effective machine (L421-422): "a column above q is blocked under {5..q} iff blocked under {5..sqrt(6k + 1)}, so the effective machine at every column is exact".
a29. Step 8 (L508-510): "between every cut and its square there is a twin pair, i.e. the primes below p_{k+1} cannot strike every column between p_k^2 and p_{k+1}^2."
a30. The parity twin (L514-516): "the open columns whose members have Liouville product -1 are empty below q'^2/6 and sieve-indistinguishable from the open set".
a31. The dilation form / the owner's nesting (L521-523): "the struck set is the disjoint union of the dilates g . R_g".
a32. The third counter-machine, the monoid (L524-525): "the monoid generated by 5 and the primes = 1 mod 6, keeps dilation, hand-up and the square-root rule and fails 8 at [25, 961)."
a33. The axiom map (L527-529): "the real machine = dilation + the finite fold 2, 3 + the hand-up; the tooth family breaks dilation, V17 breaks the hand-up, the monoid breaks the fold; each is necessary."
a34. The thinned set and the completeness of the line (L544-551): "Thin the primes by exactly the twin lowers"; "the completeness of the line: every survivor of the fold is a gear or a multiple of a smaller gear."
a35. The carry (L559-566): "A landing at 2 M k inside (q, q^2] forces 2 M <= q^2, so a mirror carries at most log2(q^2) gears".
a36. The chain (L568-571): "A landing serves every machine from its square root up to itself, so the construction needs one landing per primorial rather than one per machine".
a37. The four mechanisms (L586-587): "logarithmic carrying, gcd-only composition, the exact trade of carried gears against candidates, and pigeonhole up to the free-regime cut".
a38. SurvivalInf / Survival, the abstract line, the counter line (L623-632): "`SurvivalInf` (some stretch above every bound holds a column no gear up to `p` strikes)"; "the abstract line (a multiplicative set of fold survivors, gears its irreducibles)"; "the counter line - the twin lowers removed from the generators".
a39. The admissibility test (L633-635): "Delete the open columns from the line and rerun it. If it still goes through, it is wrong."
a40. The ladder, own stretch, rung, rung tree (L658-663): "For a twin (P, P+2), s = P + 1, its own stretch is the columns strictly between P^2 and (P+2)^2, centred on P(P+2) = s^2 - 1 (kernel); a rung is a twin centre in it."
a41. The depth hypothesis (L672-675): "twin primes contain an infinite chain in which each pair lies between the squares of the preceding pair; in bounded form, a twin pair within 0.38 (log N)^3 of N = s^2 at every twin centre s".
a42. Blocks, rows, dead pair, N(k), K(n), k_req (L690-712): "Gear 5 leaves a BLOCK of three open columns per five (columns 5b, 5b+2, 5b+3, called rows 1, 2, 3). Gear 7 is silent exactly at blocks 6 and 0 mod 7, and those are ADJACENT: a DEAD PAIR"; "N(k) = the least number of distinct gears >= 11 covering k consecutive dead pairs"; "K(n) = max{k : N(k) <= n}".
a43. The RANGE statement (L738-739): "for every machine q, some copy (30j - 1, 30j + 1) in (q, q#] has both legs prime."
a44. The keystone K (L762-763): "every twin node s >= 29 has its next twin node t with t + 2 <= s#."
a45. The predecessor mirror class H_t (L784-785): "some lift k*a# - t - 2, k*a# - t of the twin's mirror in its predecessor machine a is a twin inside (t, t#]".

## b. EXACT LAWS (with stated status)

b1. L11-12: root "Kernel-equivalent to twin primes infinite" (kernel).
b2. L15-16: F/W = 0.25, 0.25, 0.25, 0.23, 0.30, 0.28, 0.27, 0.25, 0.31, 0.30, 0.28, 0.25, 0.25 at y = 7..53 (measured).
b3. L18-19: walk from q^2 lands on a twin within 2..79 columns to q = 100,003 and within 265 to q = 5,000 (measured).
b4. L20-22: island witness, "0 exceptions to 200,000, minimum count of open islands rising 2, 4, 12, 21, 57, 107 by band" (measured).
b5. L32-37: class-count bound is a dimension-2 sieve; "its lower function vanishes below s = 4.27 while the window sits at s = 2"; "F(y) <= C y^4.27"; "explicit finite certificates are 1.7x to 35x over budget" (cited: Branch 3a, iwaniec_two_class.md; docs/novel/j2-upper-bound.md).
b6. L42-45: "Large gears strike islands at exactly 2/g"; counting margin "crosses 1 at q = 53"; cover-side first moment "10^19 at q = 1487" (reachability.md N-R5; cover_number.md).
b7. L46-48: "Every rate the machine has is proven exact (2/g per gear; the doubling law, exactly 2 chi classes; full-period equidistribution with error below 3^m)" (stated proven).
b8. L58-61: positional laws "the corridor mod 35, the 12-of-24 forbidden classes mod 210, the slot rule F mod 5, the gear-5 lock, the record's phase pinning, the 15-class law for the walk length mod 35. All forced, all exact, all positional" (stated exact; Dead-ends list; 5e, 5g, 5d, walk_path.md).
b9. L63-64: pattern near zero is "0.79 of it asymptotically" of the period mean (7d).
b10. L66-67: records fused "by exactly three top gears (m29: 10 + 10 + 23; m31: 23 + 10 + 25)" (R3.h).
b11. L70-72: hinge gear "877 -> 409 at length 241" (5g; measured).
b12. L79: "the symmetry group of the opening set is exactly Z/2 (the mirror). (Kernel.)"
b13. L80-81: real one-third spacing gives F "at the 14th-22nd percentile of random symmetric spacings" (Branch 6; measured).
b14. L82-84: island witness failure rate "0.9984 +- 0.0033 over 6.3 million each"; "index parity is worth 1%" (R2.a.i.a.1.b; measured).
b15. L85-86: walk from q^2 "percentile 0.53" (walk_transforms.md; measured).
b16. L87-89: "at s = 2 the real machine has 21% FEWER openings than the model (the classical 4 e^-2gamma)" (measured).
b17. L97-100: cover probability "1.3e-1 at d = 60 falling to 3.3e-7 at d = 1100"; first moment "predicts 16.5 failures against 17 observed, all below q = 2849" (measured).
b18. L101-104: cover = exactly 2^K residue classes "(proved)"; "about 2.7^m covers (10^54 at d = 1120) against a class density of 10^-30" (cover_number.md).
b19. L114-115: "F(M+q') >= F_2(M) >= 2 d_0(M) is a theorem" (Branch 1e, prover A).
b20. L117-118: "2f refuted at 23 -> 29: 62 > 61".
b21. L119-120: "a dead section is a twin gap of order 4 sqrt(x)" (word-tree, anchor-235 section 7).
b22. L158-159: "K(d) is exact at 23 arcs to d = 1330 (3 at d = 35 up to 22 at 1330), ILP-certified; achieved covers give K <= 26, 32, 40, 46 at d = 1750, 2240, 3360, 4480."
b23. L160-164: "10 gears cover any length by count"; "with a free separation the optimal cover is a perfect partition equal to counting (4 arcs, 0 exceptions)" (measured).
b24. L166-167: "K depends on the island count and the cheapest gear the bar leaves, not on the arc"; "Optimal covers contain all of 11..31 from d = 385; every gear covers at least two islands" (measured).
b25. L168-174: "Measured at d = 1330: K = 22 against 21 needed (q = 89). At d = 4480: K <= 46 against 35 needed"; c ~ 7.1 at d = 1330, c <= 11.5 at 4480, c = 6 needed; all-columns c = 24 (measured).
b26. L203-205: K_columns first values "5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at 2..15 gears".
b27. L225-227: "the real separation does not drive K (it is the mode of the random distribution at every arc; coherent separations give the same K)"; on islands the target "is met by one gear at d >= 560 and with equality at 140 and 280" (measured).
b28. L228-230: "for whole columns the adversary with one phase per gear over all primes up to q is exactly the real machine over its period (every phase combination occurs once per period)" (stated; corrected at L301-303: "true only when the gear SET is fixed to {5..q}").
b29. L236-240: OEIS A072753, 19 terms "2, 4, 10, 24, 31, 42, 60, 74, 94, 117, 148, 173, 213, 236, 275, 316, 364, 409, 436"; "A288815 = 6 A072753 + 6"; real machine's F(M) - 1 = 1, 4, 6, 10, 17, 24, 33, 42, 57, 87 (verification: research/harvest/r1/jacobsthal_check.md).
b30. L250-251: "the left tiling is the right tiling negated gear by gear (L6)" (stated proven).
b31. L257-265: W5 "closed by a theorem: junctions are ordinary openings"; "the window has at most two junctions"; middle band of gears "strike at a constant rate 0.796"; "no bound in terms of the buckets at the junction holds (the only exceptionless rule uses the gears the walk misses)".
b32. L276-282: "N(v) <= F_2(M) for every gap size v >= 6, exceptionless to m31, with the glue lemma proved as mechanism"; "the J-run outer law (g_1 + g_J <= F_2 whenever every middle is >= 6, 3.3 million runs) and the shadow and move lemmas" (kept).
b33. L283-284: "the real teeth are atypical in gluability (99.6th percentile of the family)" (measured); L290-291 "the face-C exception shrinks to a factor 2.4 at matched cells".
b34. L291-293: "the letter gears of a middle gap v are the prime factors of 3v - 1 and 3v + 1" ("exact facts kept"); "the run that resists every local certificate at m29 is the m31 record class itself".
b35. L304-309: "the best 4-gear machine blocks a span of 16 ({5, 7, 11, 17}) where {5, 7, 11, 13} blocks 11"; factor "1.45, 1.22, 1.12, ..."; "3 a_g = g -+ 1"; "{5..q} carries only pi(q) - 2 - pi_2(q) distinct arcs".
b36. L311-312: "the proven gear count (forced strikers) saturates at spans of about 2q/3".
b37. L316-318: "the real minimum cover of a window stretch is 1.5-2.1 times the free minimum for the same span" (measured).
b38. L326-328: "A(K) < (p_{K+1}^2 - 1)/6 is exact to K = 12 with margin 2.7-3.8, flat".
b39. L341-349: distortion budget "sum 4/g^2 < 0.365 that never saturates"; "shortest addressable interval exp(theta(q^0.73))"; "the localised inequality fails at {5, 7, 11, 17} (covers 15 columns at eta = 0.693)"; "The lemma for K <= 10 is now PROVED another way (docs/proofs/20): certified infeasibility of an exact 0/1 program, with the span lemma and the head collision".
b40. L350-352: half-column map "three theorems (fibre, fixed point = twin column, uncoupled distances = twice the twin columns above the machine)".
b41. L359-363: one-block inequality "trivially valid"; "the kills total W(1 - delta_q)".
b42. L371-380: order of interaction "grows like K - 3 (1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12)"; "Pairwise laws prove the adversarial lemma at K = 4, four-gear blocks at K = 5 and 6"; proved: "the adversarial lemma to K = 10 by certificate (docs/proofs/20), the shared-arc law (twin gears collide at (g + 4)/3), the arc floor, the linear deficit law with slope 4/(gh)."
b43. L384-386: "every later gear's first moment on them is exact to 3^m out of e^q; every joint moment is exact while the product of the gears involved stays below the period. That is level of distribution 1."
b44. L392-396: period_scale.md, q <= 23: "the Brun main terms alternate and do not converge at s = 2 (the order-2 error equals the order-3 term); the exact pair terms give the same number as the generic Bonferroni bound; switching is an identity" (measured).
b45. L403-410: budget tightness "carried by 3- and 4-runs of ORDINARY old gaps (rank 0.27-0.83 of the spectrum) with a letter in the middle, in the band [15, 36] at 29 -> 31"; "the gate closes at the certified row top (proved scan-free by LP duality at m19, m23, m29; by CRT search one machine beyond every scan); the record is saturated (every gear a sole striker inside it); the top of the spectrum is pinned to F_2"; "F(37) = 88 and F(41) = 91 from m23's period alone, with the budget slack 14, 20, 16, 7, 38"; "the pinned letter is refuted at 37 -> 41".
b46. L421-426: Theorem (E); "no blocked stretch of length L can begin before 1.25 L (unconditional to 59^2, conditional on the ladder beyond); measured 3.25 L with no exception. From q = 1427 the longest blocked run of the whole prefix is the initial run from column 1, of length q/6".
b47. L498-504: Theorem (E) "holds for columns inside the next prime's square (6k + 1 < q'^2) and fails at the square column and beyond: the refuting instance q = 5, k = 8 (47, 49) is in the kernel (`OneStepE.E_needs_prefix`)"; `OneStepE.blocked_iff_sqrt`; `OneStepE.new_iff`; `maxRun_succ` (kernel).
b48. L513-517: "F(q) < q^2/6 would give 8"; parity twin "(0 of 1,326 cells above 3 sd)"; "The real teeth add only the one-third separation (a factor 1.3-1.8 in length, never an exponent)".
b49. L518: "every count is matched by a machine with no open slot" (III.2, III.3).
b50. L519-520: "the first run of a length has no floor (p = 29); the gear set alone cannot give 8e" (first_realisation.md).
b51. L521-525: "the dilation form is exact and is the real teeth; the owner's nesting is TRUE and exact"; "the recursion forces prime quotients below g^3 (a count)"; monoid "fails 8 at [25, 961)" (origin_mechanic.md).
b52. L544-548: thinned set "keeps both classes at every scale, equidistribution, dilation, the square-root rule and the side-swap rule, and its monoid kills every section; every two-class monoid is transparent (8 holds on it iff it keeps a twin lower)".
b53. L560-564: `carried_le_log`, `mirror_in_window_carries_le`, `uncarried_card` [proofs/MirrorWalkCarry.lean] (kernel); "Measured at q = 1000003: 78499 gears, at most 11 carried, and the free regime of `keeping_move_free` would need the uncarried gears to start above 156976 when they start at 37."
b54. L568: `chain_covers`, proofs/MirrorWalkChain.lean (kernel).
b55. L578-584: `small_gear_uncarried`, `free_regime_unreachable` [proofs/MirrorWalkCarry.lean]; "Three gears {5, 7, 11} - one below twice their number - and the start 370 leave every candidate of the run k = 0..6 struck" (`keeping_move_free_sharp`) [proofs/MirrorWalkSettleFree.lean] (kernel).
b56. L602-604: `exists_in_window_of_count`, `chen_window_of_count` (proofs/WindowFromCount.lean) (kernel).
b57. L611-614: `silence_costs_primorial` (kernel); "structured landings 2^a 3^b need mean multiplier 38.4 against 15.2 for shapeless controls carrying twice as many gears" (measured).
b58. L619-632: owner's four-line argument "in the kernel end to end (proofs/OwnerArgument.lean, proofs/CounterMachine.lean, 0 sorries)"; `survivalInf_iff_twins_unbounded`; `counter_never_survives`; `real_column`; strong `Survival` "measured true to 200,000".
b59. L647: "the `g-m` switching is an exact identity `E = 2D + Q`, not an inequality" (period_scale.md 3.10, objects_ledger.md C14).
b60. L660-665: "Kernel, 0 sorries: the ladder theorem (every twin centre has a rung -> twins unbounded), the path form, the depth form ..., the record pigeonhole (a window of L columns holds >= L/(F+1) base-open ones), the universal clearance classes ..., both composite-forcing identity families, and the certified prefix: six rungs from (5, 7) to a 48-digit twin centre with Pratt certificates".
b61. L667-670: "every twin below 10^6 has a rung; the (5, 7) tree has 1, 2, 5, 182, 2,619,059 nodes at depths 0-4 with generic branching 1.32 s/(ln s)^2; the first rung among the sqrt(s)-rough offsets sits at index ~4 (<= 4 ln P); at fixed depth 61 ... at index 0.064 (ln s)^2 on average, never above 0.07 (ln s)^3" (measured).
b62. L676-680: "the conservation law - each gear strikes exactly two of every g consecutive offsets"; "the candidate supply at depth sqrt(s) is conditional on F(x) < 2x^2/3 (open) but at depth 61 is a theorem"; "the top layer's plugging is the phase model to 5%".
b63. L698-702: LEG RULE ON BLOCKS "gear g strikes two blocks D apart iff g divides one of 5D +- 1, 5D +- 2, 5D +- 3, 15D +- 1, ... 15D +- 10, plus gear 7 when 7 divides D. Checked against direct search over every gear to 500 for D = 0..12"; "COROLLARY: a gear above 15m - 5 puts at most one cell into any span of m blocks."
b64. L703-704: "ONLY GEAR 7 doubles inside a block (rows 1 and 2, at b = 4 mod 7); every gear >= 11 puts at most one cell in a block (raw, all gears to 2000). No gear from 29 up reaches a neighbouring block."
b65. L705-708: ORPHAN LAW; "never three cells, never R1. Hence N(1) = 4 by hand."
b66. L710-712: "the window statement at q is EXACTLY K(pi(q) - 4) < k_req(q)".
b67. L714-717: "N(k) = 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 12, 12, 13, 14 for k = 1..14, exhaustive, five independent engines agreeing. N(k) >= 15 for every k >= 18"; "K(n) = 8, 9, 12, 13 at n = 10, 11, 12, 13, against k_req = 10, 13, 16, 17; at n = 14 ... K(14) is known only in [14, 17]."
b68. L719-722: "Phase averaging caps any capacity bound at twelve gears with no k in it. The cut-free linear-programming root of the full model saturates at 9.18 and reaches only 10.63 over k = 13..25".
b69. L726-728: "the exact record F(q) = 34, 88, 91, 103, 118, 145, 160, 179, 213 at q = 23..67".
b70. L741-746: kernel, 21 modules `proofs/Range*.lean`, 0 sorries: range statement at every q gives unbounded twins; chain of twins from 29; good-step reach; strike, leg, centre and acting-pair laws; locator closure; missed copy and reveal rule; mirror-pair algebra and height split; "the wall nextprime(X)^2 < X# for every X >= 7".
b71. L748-749: "proved on paper for every q: the barrier ...; the below-square strike count; the twin-gear striker sets; M(G) >= G'^4 for G >= 19."
b72. L754-756: "counting and linear-programming bounds cap at 6, 11, 11.77 and 12"; "run bounds of the form 2k are refuted at k = 1, 2, 3 (one gear strikes seven consecutive survivors at q = 293)" (measured).
b73. L762-767: K equivalences "by kernel theorems only".
b74. L775-777: "Lemmas 1-28 proved with kernel names"; "RangeStatement q proved for every 7 <= q <= 39,377,242,978."
b75. L785-787: "Refuted with counterexamples: the Stormer-pair witness (s = 41), the missed-family band existence (s = 29, 41), the centre-pair twin s#/2 -+ 2, -+ 4 (s = 29), the universal-column twin (s = 41)."

## c. UNEXPLAINED REGULARITIES

c1. L15-17: F/W near 0.25 at every computed machine y = 7..53 (13 values, 0.23 to 0.31); no mechanism given.
c2. L18-19: walk from q^2 lands on a twin within 2..79 columns to q = 100,003; no mechanism given.
c3. L20-22 and L492-494: the island witness, "0 exceptions to 200,000"; L493 says "no mechanism".
c4. L99-100: "16.5 failures against 17 observed, all below q = 2849"; no mechanism for the cutoff 2849 given.
c5. L162-164: "with a free separation the optimal cover is a perfect partition equal to counting (4 arcs, 0 exceptions)".
c6. L167: "Optimal covers contain all of 11..31 from d = 385; every gear covers at least two islands."
c7. L217-218: "Every measured statement holds by a margin that grows with q (open islands 2 -> 107; F/W flat at 0.25 while W grows as q^2)."
c8. L251-252: "Measured: the flanks sum to less than the budget at every rung; the suppression law."
c9. L264-265: "the only exceptionless rule uses the gears the walk misses".
c10. L271-272: "the tail gears' tooth distance (0.69 of the arc, outside the random range)".
c11. L281-282: "the J-run outer law (g_1 + g_J <= F_2 whenever every middle is >= 6, 3.3 million runs)"; kept, no mechanism given in this document.
c12. L326-327: "A(K) < (p_{K+1}^2 - 1)/6 is exact to K = 12 with margin 2.7-3.8, flat".
c13. L372-373: order of interaction "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12" ("grows like K - 3").
c14. L423-424: "measured 3.25 L with no exception" (1.25 L is the proved part).
c15. L424-425: "From q = 1427 the longest blocked run of the whole prefix is the initial run from column 1".
c16. L409-410: "the budget slack 14, 20, 16, 7, 38 along it".
c17. L626: strong `Survival` "measured true to 200,000".
c18. L667-670: "every twin below 10^6 has a rung"; first rung "at index ~4 (<= 4 ln P)"; "never above 0.07 (ln s)^3".

## d. OWNER'S WORDS

d1. L3-5: "The owner's instruction: the blockers are not dead ends, they are the edges of the wall we are trying to break through; read together they outline the shape of the target and show where it is thin." Followed through: this document (faces A-E, shape, weak points W1-W5, thin places 1-6). What happened: L266-268 "W1 dead (no slack on islands), W2 is the root in covering language, W3 answered (the real teeth are typical), W4 stands ..., W5 closed"; L322 "All thin places tested."
d2. L246: "W5. The unfitted brick (the owner's reading of R3.h)" - a record is bricks glued by mortar; "That is the next brick to pull apart" (L253). Followed through: L257-259 "W5 closed by a theorem: junctions are ordinary openings ... so the flank brick is F_2(M) itself and cannot be fitted by structure at the junction."
d3. L382-392: "The period-scale formulation (the owner, 2026-09-06). Drop the window." Followed through: L392-393 "MEASURED (period_scale.md, q <= 23): it does not, at these sizes." L393-394 "With every other obstruction removed, face A shows its true form".
d4. L412-414: "Per the owner, this is the point to open the manifold (then called the top machine) on its own terms (R4)." Followed through: L463 "5k's closing sentence, 'the top machine is next', opened the manifold"; L464-467 "The MANIFOLD and the EXHAUST have no face of their own on this wall ... nothing in either part bounds a twin-free run."
d5. L418-420: "The owner's last window round asked where in the window the twin slot is, with the engine (then called the lower machine) only." Followed through: "Answer, proved and measured: the window can be emptied only from the bottom." L426 "So the window statement is exactly d_0 <= W".
d6. L431-432: "per the owner, the manifold (then called the top machine) is next." (see d4).
d7. L479-480: The owner: "we don't have to see position, although that would be strong; just knowing there exists any position regardless of where it's located would be proof." Document's response L480-481 "Exactly right, and it sharpens the wall." L489-494: "The third shape, the target in the owner's words, is an invariant the window carries by construction that forces an opening without naming the column ... the search is for a second such object at the window's scale. The island witness (... no mechanism) is the only candidate on record". No follow-through on the island witness mechanism is recorded later in this document.
d8. L522-523: "the owner's nesting is TRUE and exact (the struck set is the disjoint union of the dilates g . R_g) and forbids nothing beyond the teeth". L535 then lists "the nesting as a constraint" under NOT worth another branch.
d9. L619-626: "The owner's four-line argument is in the kernel end to end (proofs/OwnerArgument.lean, proofs/CounterMachine.lean, 0 sorries)". What happened: "Line 3, weak form, IS the conjecture" (`survivalInf_iff_twins_unbounded`).
d10. L738-739: "The owner set the target as the RANGE statement: for every machine q, some copy (30j - 1, 30j + 1) in (q, q#] has both legs prime." Followed through: L741-758 (21 kernel modules); L751 not proved: "the range statement itself"; L762 reduced to the keystone K; L769-770 "0 proofs, 6 partials"; L783 "0 proofs of K, 8 partials".
d11. L758: "the owner decides what is pursued."

## e. CLOSINGS

e1. L32-38 A1, class-count sieve bounds: (iii) + (iv). "its lower function vanishes below s = 4.27 while the window sits at s = 2"; "A class-count bound with constant below 1/6 IS the twin prime conjecture (Ziller-Morack Conjecture 6)."
e2. L39-41 A2, fixed-depth / capacity / overlap counting: (iv). "The strike budget sum of 2/g is always enough to cover the record stretch; ... so no slack."
e3. L42-45 A3, counting through islands: (iv) with data. "the counting margin through the island set equals the unrestricted one and crosses 1 at q = 53."
e4. L46-50 A4, rate-to-maximum step: (iv); no instance quoted. "that step is never available".
e5. L52: "What Face A forbids: any proof whose only input is densities, counts, or class numbers." (iv).
e6. L58-62 B1, bounded-modulus residue arithmetic: no instance quoted here; cites Dead-ends list. "the record escapes any bounded-modulus constraint by one column." Nearest (iii) (label "positional").
e7. L63-65 B2, zero mirror: (i) measured. "The pattern near zero is thinner than the period mean (0.79 of it asymptotically), not richer".
e8. L66-69 B3, records made at the ends: nearest (iii). "with no length in it; F = flank + letters + flank is the merge grammar restated."
e9. L70-72 B4, hinge: (i). "at fixed stretch the hinge gear falls as the machine grows (877 -> 409 at length 241)."
e10. L79 C1, symmetry: (ii). "exactly Z/2 (the mirror). (Kernel.)"
e11. L80-81 C2, coherent spacings: (i). "F at the 14th-22nd percentile of random symmetric spacings; coherence explains nothing."
e12. L82-84 C3, square phase vector: (i). "fail the island witness at the same rate (0.9984 +- 0.0033 over 6.3 million each)".
e13. L85-86 C4, walk from q^2 typical: (i). "percentile 0.53".
e14. L97-106 D1-D3, transfer: (iii) and (iv). "beyond Bombieri-Vinogradov range and beyond any known theorem"; "Counting classes over covers is vacuous by 10^24."
e15. L114-116 E1, per-step ladder: (iii). "contains a twin-Bertrand postulate".
e16. L117-118 E2, chain statement with ingredient sets short of the real machine: (i). "2f refuted at 23 -> 29: 62 > 61".
e17. L119-120 E3, section statement: (iii). "stronger than twin primes".
e18. L121-122 E4, walk-frame L < d and island witness inside the arc: (iii). "twin-Bertrand strength at scale q/3."
e19. L225-226 W3: (i) measured. "the real separation does not drive K (it is the mode of the random distribution at every arc; coherent separations give the same K)."
e20. L226-227 W1: (i). "dead for lack of slack: on islands the target K(d) > pi(sqrt(6d)) - 3 is met by one gear at d >= 560 and with equality at 140 and 280."
e21. L228-232 W2: (iii). "IS F(y) < y^2/6, the root, in covering language. It is not easier; it is the same wall seen as a covering problem".
e22. L240-243 free-residue adversary: (iii). "a named open conjecture (Ziller-Morack Conjecture 6)".
e23. L257-259 W5: (ii). "closed by a theorem: junctions are ordinary openings ... cannot be fitted by structure at the junction."
e24. L276-281 thin place 2 (glue): (i). "the glue as a covering statement is false where it matters (the m29 run (18, 10, 30) resists every construction ...), and the F_2 cap cannot close the chain statement (needs F_2 - F <= a, false at m17 and m29)."
e25. L282-283 thin place 4 (separation compatibility): (i), no instance quoted. "dead; fully compatible members violate the budget, and coherence raises the violation rate."
e26. L289-291 thin place 6: (i) measured, no instance quoted. "dead; gluability is not separability, the shared gears are 5 and 7 ..., the one-third separation maximises sharing".
e27. L311-313 and L322 thin place 1: (ii)/(i). "the proven gear count (forced strikers) saturates at spans of about 2q/3 and is useless against the window, so thin place 1 is dead in its proven form".
e28. L322-323 thin place 3: no instance quoted. "dead in its sharp reading (the record is not at the alignment points)".
e29. L324-325 thin place 5: (iii). "dead by proof (a bound below 1 on the failing fraction is the conjecture)".
e30. L325-326 arc multiset: (i) measured, no instance quoted. "dead and reversed (twin gears are the cheapest small gears; which arcs is worth nothing)."
e31. L326-328 adversarial lemma: (iv)/(iii). "its residual is the capacity statement h_S(L) with a gear count: face A."
e32. L341-346 distortion method: (ii) + (iii). "localised to an interval it dies by the collapse lemma ... the parity barrier reached from the covering side."
e33. L346-348 the claimed positive: (i). "FALSE: the localised inequality fails at {5, 7, 11, 17} (covers 15 columns at eta = 0.693) and the tabulated budget is the union bound."
e34. L350-353 half-column map: one-line reason, no instance or proof cited. "no lever: coupling constrains strikes, a gap's endpoints are openings."
e35. L357-367 one-block inequality: (iii). "trivially valid"; "the induction needs the exact fair share at every gear, which is the root"; "withdrawn".
e36. L371-378 interactions: measured table, no single instance quoted. "no bounded order reaches all K"; "the tree has no such object."
e37. L392-398 period scale / Type II: (i) at small sizes + (iii). "MEASURED (period_scale.md, q <= 23): it does not, at these sizes"; "face A shows its true form".
e38. L400-410 window line: (i). "no local certificate exists for that band"; "the pinned letter is refuted at 37 -> 41."
e39. L426-432 location: (iii). "which is twin-Bertrand at scale q. The engine alone has said everything it can about where"; "the manifold is irrelevant inside the window."
e40. L464-468 manifold and exhaust: "nothing in either part bounds a twin-free run"; no instance quoted in this document.
e41. L470-475 section 6: "NOT worth another branch. Anything that (a) reduces to a count, (b) lives at a fixed modulus, (c) looks for the real machine to be special by symmetry or squareness, (d) needs transfer for real q, or (e) proves a twin in a short interval." (iv) for (a); (iii) for the rest.
e42. L481-484 existence by count: (iv). "Existence by count ... is face A: a two-dimensional sieve that stops at 4.27 windows and never reaches one".
e43. L484-488 existence by construction: pattern of past results, no single instance. "has always produced its position at the scale of the period W ..., never inside (y, y^2]".
e44. L498-500 Theorem (E) beyond the square: (i) + (ii). "the refuting instance q = 5, k = 8 (47, 49) is in the kernel (`OneStepE.E_needs_prefix`)."
e45. L513-517 length face: (iii) + built witness. "is the twin prime conjecture in covering form. The parity twin is built".
e46. L518 count face: (iv). "every count is matched by a machine with no open slot."
e47. L519-520 position face: (i). "the first run of a length has no floor (p = 29); the gear set alone cannot give 8e."
e48. L521-525 origin face: (i) + (iv). "the recursion forces prime quotients below g^3 (a count)"; monoid "fails 8 at [25, 961)."
e49. L534-535: "What is NOT worth another branch (added to section 6): any count; any record bound; any position floor; the nesting as a constraint; the parity of Omega inside runs." (iv) for counts; the rest closed with the witnesses of L513-525.
e50. L544-548 fold lane: (i) built counter-object. "The missing axiom is not a property of the gear set. Thin the primes by exactly the twin lowers ... its monoid kills every section".
e51. L559-566 carry wall: (ii). `carried_le_log`, `mirror_in_window_carries_le`, `uncarried_card`.
e52. L576-588 pigeonhole route to the step: (ii) + (i). "`free_regime_unreachable`"; "Three gears {5, 7, 11} ... and the start 370 leave every candidate of the run k = 0..6 struck".
e53. L593-600 analytic route: (iii). "the parity barrier blocks 2 even under the strongest distribution hypotheses"; "explicit thresholds ... begin at exp(exp(32.7)) while our certificate reaches 2.76 x 10^32."
e54. L611-614 landings carrying more than factorisation: (i) measured. "structured landings 2^a 3^b need mean multiplier 38.4 against 15.2 for shapeless controls".
e55. L623-626 Line 3 weak form: (iii) with kernel equivalence. "IS the conjecture."
e56. L641 free-phase cover / run bound: (iii). "exponent 2 needed, 4.266 proved, parity at 2; stretch form (exponent 1) is FALSE in the free model (layered Erdos-Rankin)".
e57. L642 rigid record tools: (iii). "the stretch is longer than every gear, so the tail is empty and the rule is the survival statement itself".
e58. L643 mechanics of striking alone: (ii). "kernel `counter_never_survives`".
e59. L644 analytic: (iii) (same as e53).
e60. L645 chain / certificate: (iii). "beyond that needs twin gaps `t_{i+1} < t_i^2`, a stronger statement".
e61. L646 the pins' arithmetic: (iii). "one instance at p = 29; no general form; each instance is 'which composites exist', the conjecture locally".
e62. L647 bilinear / Type II switching: (ii). "an exact identity `E = 2D + Q`, not an inequality; no Type II lever".
e63. L675-680 ladder: "offset selection cannot raise the expected rung count (the conservation law ...)" (iv)/(ii); "every polynomial offset family is priced by a finite Chebotarev constant" (iii); "the top layer's plugging is the phase model to 5% with no rigidity" (i) measured.
e64. L719-723 counting on blocks: (iv), measured. "Counting is closed, now measured rather than argued."
e65. L725-729 enumeration route: closed with a reason outside the five classes. "So the per-q verdicts add nothing ... Further rungs are bigger iterations and are not funded."
e66. L754-756 range line: (iv) "counting and linear-programming bounds cap at 6, 11, 11.77 and 12 and cannot reach the window"; (i) "run bounds of the form 2k are refuted at k = 1, 2, 3 (one gear strikes seven consecutive survivors at q = 293)."
e67. L769-773 six strategies on K: partials; (iii) "no published theorem places a twin pair in any interval (x, f(x)] for all x."
e68. L781-789 eight mechanism hypotheses: (i) for four: "the Stormer-pair witness (s = 41), the missed-family band existence (s = 29, 41), the centre-pair twin s#/2 -+ 2, -+ 4 (s = 29), the universal-column twin (s = 41)"; "Seven collapsed to an existence statement of the kind of the six stops".

## f. LOOSE ENDS

f1. L74-75: Face B leaves open "objects whose modulus grows with the machine."
f2. L93: Face C leaves open "the specific teeth as arithmetic (which residues), not as a symmetry."
f3. L109-110: Face D leaves open "statements that hold for ALL phase vectors (adversarial), which need no transfer at all." (Taken up as K(d), L140-154; W1 dead L226.)
f4. L170: "the exact K there is boxed in [22, 46]" (d = 4480); not resolved later in the document.
f5. L217-221 W4: "aim at the weakest true statement, 'some island in the whole window is open'"; L267-268 "W4 stands".
f6. L271-272: tail gears' tooth distance "0.69 of the arc, outside the random range ... too small to move a cover number"; not followed further.
f7. L313-315: "the open lemma A(K) < (p_{K+1}^2 - 1)/6 ... which is stronger than the root and has no upper bound on the tree." Later: proved for K <= 10 (L348-350), exact to K = 12 (L327); general K not picked up.
f8. L350-351: "One crack named: a second moment over arithmetic blocks instead of congruence fibres." Picked up at L357-367 and withdrawn.
f9. L376-378: "Any proof by interactions must therefore be an induction whose order grows with the machine, and the tree has no such object." Nothing later picks it up.
f10. L392-393: Type II structure "MEASURED (period_scale.md, q <= 23): it does not, at these sizes."
f11. L411-413: "The one object still open inside the window: the chain statement at depths 3 and 4 on the band." Nothing later in the document picks it up.
f12. L491-494: "the search is for a second such object at the window's scale. The island witness (... 0 exceptions to 200,000, no mechanism) is the only candidate on record". Nothing later picks it up.
f13. L530-532: "a proof of 8 must use the fold in a way that is not the strike-class law: something the classes +-1 mod 6 and their dilates do that the monoid's irreducibles do not." Revised at L552-554; L650-651 "Nothing on record is such a use."
f14. L535-536: "Named and not excluded: a non-count use of the tail pins g x m (m a small prime) for the finer statement". Later L646: "one instance at p = 29; no general form".
f15. L588: "A proof of the window statement needs something outside that list."
f16. L626: strong `Survival` "strictly stronger, measured true to 200,000"; open.
f17. L649-651: "What a proof must be. A use of the completeness of the line ... that dies when the open columns are deleted, and that is neither a cover of free phases nor a count. Nothing on record is such a use."
f18. L672-675: the depth hypothesis (stated as the wall's edge); open.
f19. L678: "conditional on F(x) < 2x^2/3 (open)".
f20. L717 and L731-734: "K(14) is known only in [14, 17]"; "the one measurement that decides whether enumerating K can keep pace is K(14)". Not picked up later in the document (L729 "not funded").
f21. L726: "needing N(23) >= 16 for q = 67".
f22. L751-752: "What is not proved for every q: the range statement itself; the missed-copy chain; the mirror-pair existence clause at the top gear; strict growth of the hand-off reach at every gear pair (it follows from Legendre's conjecture)."
f23. L762-767: the keystone K, unproved.
f24. L783-785: H_t "is a new statement that implies S1 and K and is open."
f25. L52-53: Face A leaves open "proofs that use which residues, or covering arguments that are not sieve bounds." (Covering taken up at L341-367; "Face A stands with both its sides", L366.)

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L144-154: K(W(q)) > pi(q) - 3 "because then the real machine, which is one adversary with one phase per gear, cannot cover the islands of its own window, so an island is open, so a twin." Stopped at L226-227: "W1 is dead for lack of slack: on islands the target ... is met by one gear at d >= 560 and with equality at 140 and 280."
g2. L160-165: "The growth is bought by two things and only two: one phase per gear (the larger half) and the fixed separation (a factor 1.5) ... they are exactly the real teeth." Stopped at L225-226: "the real separation does not drive K".
g3. L190-196: "a gear used once at a fixed separation wastes a fixed fraction of its strikes on columns already struck, and the waste is forced, not statistical." Stopped at L193-194 "dead for the real record (A2) because the record nearly achieves counting" and L226 (W1 dead).
g4. L207-213: "what the real teeth supply is not a symmetry but an arithmetic coincidence the family lacks: the separation 2 x 6^-1 mod g is the SAME rational one third at every gear, so two gears' separations are compatible modulo each other in a fixed way". Stopped at L225-226 and L282-283 ("fully compatible members violate the budget, and coherence raises the violation rate").
g5. L228-232: "the adversary with one phase per gear over all primes up to q is exactly the real machine over its period (every phase combination occurs once per period), so K_columns(W(q)) > pi(q) - 3 IS F(y) < y^2/6". Stopped at L230-232: "It is not easier; it is the same wall seen as a covering problem".
g6. L257-259: "junctions are ordinary openings (the junction condition is a congruence mod q' and the old machine is periodic mod P coprime to q'), so the flank brick is F_2(M) itself and cannot be fitted by structure at the junction." Stopped there.
g7. L304-310: "the mechanism is the arc, not the size (a gear beyond its umbrella contributes only a bare domino of length a_g = 2u_g, its size invisible)"; "3 a_g = g -+ 1 makes twin gears share an arc, so {5..q} carries only pi(q) - 2 - pi_2(q) distinct arcs and must buy both members of every twin pair." Stopped at L325-326: "the arc multiset dead and reversed (twin gears are the cheapest small gears; which arcs is worth nothing)."
g8. L342-344: distortion method "localised to an interval it dies by the collapse lemma (fibres of one column once the modulus exceeds the interval) and needs a level of distribution at dimension 2 to survive". Stopped at L344: "the parity barrier reached from the covering side."
g9. L352-353: "coupling constrains strikes, a gap's endpoints are openings." Stopped there ("no lever").
g10. L359-364: "each term is alpha_g^2 ... so the inequality is trivially valid (it says no gear strikes all the survivors) ... Per-gear upper bounds with any constant above 1 fail by accumulation: the kills total W(1 - delta_q), essentially the window, so the induction needs the exact fair share at every gear, which is the root." Stopped at L363.
g11. L375-378: "a new gear's net contribution to coverage turns negative once the small gears' strike sum passes one half, which is why the pairwise form is invalid from K = 9. Any proof by interactions must therefore be an induction whose order grows with the machine, and the tree has no such object." Stopped at L378.
g12. L384-398: "every joint moment is exact while the product of the gears involved stays below the period. That is level of distribution 1. Faces B, D and E disappear at this scale". Stopped at L394-398: "the Brun main terms alternate and do not converge at s = 2 ... a top gear's placement on the track is a dimension-1 event, a double placement (a twin) is dimension 2."
g13. L419-426: "the window can be emptied only from the bottom. Theorem (E): a column above q is blocked under {5..q} iff blocked under {5..sqrt(6k + 1)}, so ... no blocked stretch of length L can begin before 1.25 L". Stopped at L426-431: "So the window statement is exactly d_0 <= W ... which is twin-Bertrand at scale q."
g14. L427-429: "every structured family of candidates carries twins at the window's own rate by an identity (a rule written in the engine's residues cancels its own saving)". Stopped there.
g15. L484-488: "Existence by construction (a position the machine cannot strike) has always produced its position at the scale of the period W (CRT, the mirror, the symmetry group, the richest translate), never inside (y, y^2] ...; inside a short interval, 'there is one' without a count means 'here', and position never sees length." Stopped at L487-489.
g16. L489-492: "the way column 0 is open in every machine because nothing strikes 1. Column 0 is the trivial instance at position 0; the search is for a second such object at the window's scale." Stopped at L492-494 (island witness, "no mechanism").
g17. L502-504: "At one step the new gear's only new strikes below its square are the home column d_0(M), iff (q', q' + 2) is twin, and the square column, iff q'^2 - 2 is prime (`OneStepE.new_iff`); every maximal run strictly inside the prefix is inherited (`maxRun_succ`)." Kernel; boundary at the square column (L498-500).
g18. L522-525: "the struck set is the disjoint union of the dilates g . R_g) and forbids nothing beyond the teeth; the recursion forces prime quotients below g^3 (a count)". Stopped at L523-524.
g19. L527-532: "the real machine = dilation + the finite fold 2, 3 + the hand-up ... each is necessary. The fold enters the construction only through the strike-class law (skeleton 2), which is the sieve's input, and the sieve's input is insufficient at the origin." Stopped at L530-532.
g20. L536-537: "for 8 itself the section is longer than every gear, so there is no tail and no pin."
g21. L548-554: "What the thinning breaks is the line: a twin (t, t + 2) with t removed is open and t is not a gear. So the axiom a proof must use is ... the completeness of the line: every survivor of the fold is a gear or a multiple of a smaller gear." Stopped at L552-554: "the line is complete and the sieve's input cannot see completeness at the origin".
g22. L559-566: "The mirror is the only mechanism that switches a gear off, and the window bounds it exactly. A landing at 2 M k inside (q, q^2] forces 2 M <= q^2, so a mirror carries at most log2(q^2) gears ... Each gear carried divides the periods the window affords by that gear and removes exactly one gear from the dodge list - a logarithmic gain at a geometric price." Stopped at L565-566: "the edge that every walk construction of rounds 40 to 63 ran into, in its exact form."
g23. L568-571: "A landing serves every machine from its square root up to itself, so the construction needs one landing per primorial rather than one per machine". Stopped at L645: "covers all machines to 2.76e32; beyond that needs twin gaps `t_{i+1} < t_i^2`, a stronger statement".
g24. L578-588: "a small gear is always left live (`small_gear_uncarried`), and once the live gears number at least half that gear the free-regime hypothesis fails for every choice of mirror"; "the four mechanisms the machine has ... cannot force the step between them." Stopped at L588.
g25. L611-612: "the machine's only lever on a gear is divisibility - priced exactly by `silence_costs_primorial`". Stopped at L612-614 (measured: a landing carries nothing beyond its factorisation).
g26. L627-635: "On the abstract line ... the square-root rule and 'a surviving column is a twin gear pair' are theorems for every line ... the counter line ... never survives any stretch (`counter_never_survives`). Same mechanics, every stretch dead forever. The only difference is `real_column`: every `j` is a column of the real line." Stopped at L633-635 (the admissibility test) and L650-651.
g27. L642: "the stretch is longer than every gear, so the tail is empty and the rule is the survival statement itself".
g28. L675-677: "offset selection cannot raise the expected rung count (the conservation law - each gear strikes exactly two of every g consecutive offsets)".
g29. L690-708: "Gear 7 is silent exactly at blocks 6 and 0 mod 7, and those are ADJACENT: a DEAD PAIR, six cells that the gears from 11 up must take alone"; "a gear above 15m - 5 puts at most one cell into any span of m blocks"; orphan law, "never three cells, never R1. Hence N(1) = 4 by hand." Stopped at L722-723 ("Every rung in the N table is pure branch-and-bound. No bound, linear-programming or combinatorial, contributes anything") and L731-734.
g30. L744-746: "the locator closure (a class silent against the gears up to X has modulus at least X#/30, so it carries at most one copy per period)" (kernel).
g31. L748 and L771-773: "the barrier (with acting dropped the same gears admit a total blame, so any obstruction must use acting)"; "the barrier requires acting; every use of acting is trial division on one copy up to its square root". Stopped at L772-773.
g32. L101-104: "a failure pins q^2 as an integer; but there are about 2.7^m covers ... Counting classes over covers is vacuous by 10^24." Stopped at L104.

---

# 2. research/proof/dead_branches_reopened.md (lines 1-621, read in full)

The document is a list of 23 dead branches plus a four-entry "dead-ends list", each with Object / Vectors / Failure / Untouched / Idea 1 / Idea 2 (two realisations per idea), and a closing "Reading the file as a whole" (five thin places). It reports no new results; the ideas are proposals.

## a. OBJECTS

a1. The unstick protocol (L3-6): "for every branch that died, list the object we were attacking, the attack vectors, the reason for failure, two or more creative ideas to get through it, and for each idea two or more ways to realise it."
a2. Family (L7-8): "the counterfactual family: same gears, symmetric two-tooth shape, teeth moved."
a3. 1a (L19): "The record of M as a one-hole stretch of the machine one gear down."
a4. Keystone tooth (L33-37): "removing one tooth leaves a one-class gear"; "whether some single tooth removal already destroys the record (a 'keystone tooth')".
a5. 1b (L43): "The one-hole record as the first layer of the nested next-opening algebra."
a6. 1c (L63): "The two-class pair statement carried over from the one-class Jacobsthal ladder."
a7. Two interleaved one-class sieves (L69-72): "Column k is blocked iff 6k - 1 or 6k + 1 is struck; each member separately is a one-class sieve on an arithmetic progression. The two-class record is the longest run where the two one-class sieves' openings never coincide."
a8. 1e (L90): "The pair statement at the one junction where every gear's phase is zero."
a9. d_0(M; B) (L111-112): "first opening past zero under the sub-machine {5..B}".
a10. 2a (L119): "Delta_J = Q*_J - F_2(M) bounded uniformly, via the residual eps(v) per letter"; cancellation lemma "eps = d - g_out" (L120-121).
a11. 2c (L141-142): "A padded middle (an old gap that is a multiple of q') as itself a merge one level down."
a12. N_same(q') (L157-159): "the flanks of same-tooth junction pairs at distance exactly q' as their own profile".
a13. 2d (L168): "The depth family as one max-plus algebra whose layers contract."
a14. Layer potential (L179-180): "the number of gears NOT yet forced to strike (long arc above the current span)".
a15. 2e (L188): "F(M + q') <= F_{A_kill + 1}(M)."
a16. The legal spectrum (L193-194): "F_J^leg(M) = the longest J-run all of whose middles are letters".
a17. 2f (L206-207): "The chain statement on every family member without adjacent teeth and with 3a = q' -+ 1."
a18. Separation compatibility (L211, L213-216): "r(S_g + S_h) = c mod gh"; "the sub-family 'all pairs compatible under one rational r'".
a19. The real core (L220-222): "the smallest set of gears that must be real for the chain statement to hold on the sub-family with those gears real and the rest free".
a20. 3a (L229): "F(y) <= C_2 y^2 with C_2 < 1/6 by a sieve bound."
a21. 7b (L253-254): "The openings of a fixed anchor machine inside a window, and what each higher gear removes."
a22. The moving anchor / effective machine (L260-261): "At column k the effective machine is {5..sqrt(6k+1)} (7d), so the natural anchor at k is that machine".
a23. 5b (L280): "Gaps next to a large gap are shorter than independence gives."
a24. Triple mass (L290-293): "the SUM of a gap and its two neighbours over a full run of the corridor".
a25. 5d.i (L300): "Record = frame (5, 7, top) plus a filling by the middle gears."
a26. The pinned class (L305-306): "From m23 the record is one residue class mod P up to mirror; its residue at each gear is a number."
a27. The record class on the torus (L315-317): "a residue class is a point on the torus; the class is in the window iff its CRT representative is below W."
a28. 5d.ii (L325): "The deletion profile F(M) - F(M minus g) and the window's version."
a29. Holder count (L333-334): "the number of gears that strike it (its holder count)".
a30. Zero-drop set (L339-341): "Removing all zero-drop gears at once destroys the window stretch at 157 of 165 rungs."
a31. 5g (L348-349): "A window stretch's length bounded by the teeth of the one gear that alone strikes some column of it."
a32. Birth hinge (L354-355): "A window stretch is born at one rung (the first machine that blocks it fully)".
a33. Reduced machine (L361-365): "the record problem on M is the record problem on M minus 5 restricted to the columns of one gear-5 class, i.e. a machine with a coarser column coordinate (5 columns become one)".
a34. 6 (L373): "The real machine's one-third tooth spacing as the cause of its small record."
a35. Triple overlaps (L379-381): "the columns struck by all three".
a36. 7a (L395): "The anchor-30 cycle's dead-cycle record and its increment."
a37. 7d (L415-416): "The region just past zero, where every gear's tooth has just landed, as a source of openings."
a38. The antipode (L421-426): "(P +- 1)/2, the other always-open column, where every gear's phase is the mirror of zero's".
a39. R2.a (L442): "The recursion gears -> openings -> gears, and the walk from q^2."
a40. Birth stretch (L448-450): "the machine {5..y} in whose window it was an opening and the blocked stretch it terminated there (its birth stretch)".
a41. Admissible carry-over set (L456-457): "{7, 17, 31}. The only gears that can strike both beside a birth column and inside the pair's own walk at the nearest offset."
a42. R2.a.i.a.1.a (L467): "The island witness for real q, from its rarity among all phase vectors."
a43. S_q (L482-485): "the islands i in [1, d) with q^2 + 6i - 2 and q^2 + 6i both composite form a set S_q".
a44. R2.a.i.a.1.b (L496): "The square phase vector as the reason covers are never realised."
a45. Carried witness (L513-514): "whether the open island of q, shifted by (q'^2 - q^2)/6, is ever the open island of q'".
a46. W1/W3 (L518): "K(d) on islands driven by the fixed one-third separation."
a47. Islands relative to a growing bound (L533-535): "islands relative to bound B = sqrt(q) (the offsets no gear up to sqrt(q) can reach ...)".
a48. R3.h.i (L544): "Structure at a junction that bounds the two flanks."
a49. Level-3 gap dictionary (L554-556): "the joint residue system for (L^-, v, L^+) ... (the level-3 gap dictionary by CRT, the way the LP lane did level 2)".
a50. Forced-striker product, escape count, escape distance (L571-581): "the product of the gears with long arc below S + 2 (the forced strikers)"; "the 'escape count'"; "how far past the modulus's bound the record actually goes".
a51. Word LP (L593-595): "an LP over gap words with the merge grammar as constraints".
a52. All-teeth columns (L600-602): "the record class has 2^m 'all-teeth' columns around it"; "solutions of 6k = +-1 mod each gear".

## b. EXACT LAWS (with stated status)

b1. L22: "The top gear makes 2-3 kills in the record" (measured; tested at m17, m23, L21).
b2. L25-26: "The deletion profile (5d.ii) says gear 5 holds up the most and the top gear the least" (measured).
b3. L44: hole costs by depth J "(m29: 12, 10, 5, 15, 5)" (measured).
b4. L47: "The record set collapses to one class from m23 (5d)".
b5. L52: "the spectrum isolation by 3 at m29 and m31".
b6. L64-65: "the one-class identity through k = 18; A072753 ... violates the increment once (10 -> 24 at 13)".
b7. L79-81: "The one-class increment holds because two kills by one new prime need a gap that is a multiple of p, impossible while j < 2p. The two-class analogue is the chain law (kills 0 or +-d apart)."
b8. L82: "j(P_k) >= 2 p_{k+1}, k = 19 in Hagedorn".
b9. L91-92: "Mirror at column 0 (F_2 >= 2 d_0), d_0 measured to 33,317 (d_0 <= q' always, 10-58x inside the window), L2-L6 proved."
b10. L93: "Any per-step bound implies d_0 <= (F + q')/2".
b11. L95-98: junction theorem (R3.h.i): "column 0 is never a junction of M + q', only its CRT translate is"; "the flank pair (d_0, d_0) at 15,107 junctions of m23, all CRT translates of column 0".
b12. L104: "measured slack 8x at m53" for d_0 <= F/2.
b13. L120: "eps measured in [-21, +15] on the family against s_min 8".
b14. L125-126: "Delta_5 = 0 exactly at both machines where J = 5 exists, and the J = 5 maximisers are self-reverse palindromes."
b15. L132-133: "The middle-sum lemma says middles alternate classes a, b, so letters come in pairs summing to q'."
b16. L143: "The base q' > F(M minus top) needed for the descent; fails from m29."
b17. L145-147: "the padded letter 37 as the middle of the F_3 maximiser, Phi(37) + 37 = F_3 exactly, resting on one occurrence"; "Phi(37) at m31 rests on one mirror pair."
b18. L156-157: "A padded middle is a gap of exactly q' (or a multiple); by the chain law its two ends are on the SAME tooth."
b19. L172-173: "The nested formula is exact in any order of the gears".
b20. L178-179: umbrella bound, "a stretch of span S contains a tooth of every gear with long arc below S + 2, proved".
b21. L189: 2e bound "fails at 29 -> 31 and 47 -> 53 where A_kill >= 4".
b22. L198: "A_kill = L + 1 and L <= 2F(M + q')/q' + 1 (proved)".
b23. L208-210: "2,568 exhaustive rows to m19, a 600-row sample at m23, then the 23 -> 29 sweep"; "F(M + 29) >= 62 > 61".
b24. L211: "the real machine's separations are compatible under CRT: r(S_g + S_h) = c mod gh" (W3).
b25. L236-237: "the four struck residues of two gears are a translate of {0, S_g, S_h, S_g + S_h}" (W3).
b26. L249: "the measured 1/24".
b27. L255-256: "the anchor's in-window rigidity proved for {5..13}; each later gear's take follows one curve in ln g / ln Q'" (measured at every prime to 5000).
b28. L281-284: "L6 proved, size consequence not"; "at column 0 the correlation is +1".
b29. L288-289: "L^+ = 1 mod 5 forces L^- in {0, 2, 4}" (R3.h.i).
b30. L303: "the window holds q/210 frame columns".
b31. L308: allocation law "holds at 340 of 348 cells" (5g).
b32. L319-320: "measured fractions 0.3-0.7 or at the period's ends" (R/P of the record class).
b33. L339-340: "Removing all zero-drop gears at once destroys the window stretch at 157 of 165 rungs."
b34. L351: "the nested-decreasing holder law".
b35. L357-358: "the measured 57% above q/2 was over all rungs".
b36. L366 and L396: "the identity F_c = floor((F - 2)/5)".
b37. L376: "the real machine at the 14th-22nd percentile".
b38. L382: "pair mean overlap is 4m/gh for every separation" (W3).
b39. L390: "the tail gears' extreme tooth distance (0.69 of the arc, W3)".
b40. L408-411: "the holes in the column spectrum (24 at m19 and m23; 41, 42 at m29; 56, 57 at m31)"; "9, 19, 24 are all 4 mod 5".
b41. L419: "Thinner than the mean (0.79 asymptotically)".
b42. L469: "2.7^m covers against a 2^K class density, vacuous by 10^24".
b43. L486-487: "the first moment is 16.5 vs 17 with the s = 2 correction".
b44. L499-500: "All fail at the same rate; the square condition is implied by the range condition."
b45. L520-521: "K_real is the mode of the random distribution; the island target has zero to one gear of slack."
b46. L525: tail gears "make 3 + 2 + 2 kills at m29, R3.h".
b47. L549, L560: "the middle band's constant 0.796".
b48. L597-601: "the group is Z/2; letter size does not drive L; potentials certify nothing"; "the STABILISER of the record class is trivial and the record class has 2^m 'all-teeth' columns around it".
b49. L610-612: "the forced strikers of a stretch of span S are exactly the gears with long arc below S + 2, a proven set that grows with S".

## c. UNEXPLAINED REGULARITIES

c1. L91-92: "d_0 <= q' always" to 33,317, "10-58x inside the window".
c2. L47, L302: the record set collapses to one class from m23.
c3. L52: "the spectrum isolation by 3 at m29 and m31".
c4. L125-126: "Delta_5 = 0 exactly at both machines where J = 5 exists, and the J = 5 maximisers are self-reverse palindromes. Something is conserved at full depth."
c5. L145-147: "Phi(37) + 37 = F_3 exactly, resting on one occurrence".
c6. L255-256: "each later gear's take follows one curve in ln g / ln Q'".
c7. L308: the allocation law at "340 of 348 cells" (8 exceptions).
c8. L339-340: joint removal of zero-drop gears destroys the window stretch "at 157 of 165 rungs" (8 exceptions).
c9. L408-411: spectrum holes "24 at m19 and m23; 41, 42 at m29; 56, 57 at m31"; "9, 19, 24 are all 4 mod 5".
c10. L319-320: record-class representative fractions "0.3-0.7 or at the period's ends".
c11. L390, L522: tail gears' tooth distance "0.69 of the arc", "extreme".
c12. L549, L560-564: "the middle band's constant 0.796" ("if it matches, the constant is a rate and the band is understood; if it does not, the deficit is a mechanism").
c13. L447, L456: the admissible set {7, 17, 31}.
c14. L64-65: A072753 "violates the increment once (10 -> 24 at 13)".

## d. OWNER'S WORDS

d1. L3-6: "The owner's rule: for every branch that died, list the object we were attacking, the attack vectors, the reason for failure, two or more creative ideas to get through it, and for each idea two or more ways to realise it. A dead branch is a brick". Followed through: this whole document applies the rule to 23 branches and the dead-ends list; L608-621 collects five recurring ideas as "the wall's thin places". (What happened to the thin places is recorded in the_wall.md L274-326: all tested, reported dead.)
d2. L511-512: "a statement about one section, the section view the owner asked for from the start" (R2.a.i.a.1.b Idea 2, a proposal; no result in this document).

## e. CLOSINGS (each branch's "Failure" line)

e1. 1a, L22-24: (i) measured (m17, m23). "The top gear makes 2-3 kills in the record, so the record of M is a 2-4-hole stretch of M minus top, and the descent is the spectrum-plus-depth bound (2e), which fails as a uniform tool."
e2. 1b, L45: (i). "No base case, and the costs are not monotone in J" (L44: "m29: 12, 10, 5, 15, 5").
e3. 1c, L66-67: (i). "Unasked in print in either class count; the two-class max over assignments violates, so the real teeth are needed" (L65: "10 -> 24 at 13").
e4. 1e, L93-94: (iii). "every route is twin-Bertrand or a Rankin-type lower bound on F."
e5. 2a, L122-123: (i). "eps is a cancellation of two large terms, not a smallness; on the family it is not bounded by s_min" (L120: "[-21, +15] ... against s_min 8").
e6. 2c, L143-144: (i). "No base." (L143: "fails from m29").
e7. 2d, L170: (i), no instance quoted. "Non-monotone in the natural order."
e8. 2e, L189-190: (i). "fails at 29 -> 31 and 47 -> 53 where A_kill >= 4"; "Without legality the spectrum bound is loose exactly when chains are deep."
e9. 2f, L209-210: (i). "A member with gears 5 and 7 real, no adjacent teeth, incoming tooth pinned, gives F(M + 29) >= 62 > 61."
e10. 3a, L231-232: (iii) + (iv). "The engine becomes a dimension-2 sieve, exponent 4.27, not 2; a class-count bound with C_2 < 1/6 is the conjecture."
e11. 7b, L257-258: (iii). "The rigidity is exhausted at the first gear above the anchor; from the second gear on it is a known one-prime identity."
e12. 5b, L283-284: (iv) + (i). "The rigorous side (renewal ladder) stops at the rate-to-maximum step; at column 0 the correlation is +1."
e13. 5d.i, L302-303: (i). "The record set collapses to one class from m23, so there is no frame/filling split; the window holds q/210 frame columns."
e14. 5d.ii, L328: (iii). "Every window-side quantity is contingent on the primes."
e15. 5g, L351-352: (ii)/(i). "By the nested-decreasing holder law the hinge gear falls as q grows at fixed length, so no bound in the hinge gear can hold."
e16. 6, L376: (i). "Same F distribution; the real machine at the 14th-22nd percentile."
e17. 7a, L397: closed as a restatement, nearest (iii). "The cycle frame is the column frame divided by five."
e18. 7d, L419-420: (i) + (iii). "Thinner than the mean (0.79 asymptotically) ...; any statement about (0, W] is a statement about the twins below Q'^2."
e19. R2.a, L444-445: (iii). "The walk is decided by the old gears; L < d is twin-Bertrand at scale q/3; the chain of landings has no rule."
e20. R2.a.i.a.1.a, L469-470: (iv) + (iii). "2.7^m covers against a 2^K class density, vacuous by 10^24; equidistribution beyond any known theorem."
e21. R2.a.i.a.1.b, L499-500: (i). "All fail at the same rate; the square condition is implied by the range condition."
e22. W1/W3, L520-521: (i). "K_real is the mode of the random distribution; the island target has zero to one gear of slack."
e23. R3.h.i, L547: (ii). "Junctions are ordinary openings, so the flank brick is F_2(M) itself."
e24. Dead-ends list, bounded-modulus residue arithmetic, L570-571: no instance quoted. "Failure: the record escapes by one column."
e25. Dead-ends list, fixed-depth counting / capacity / overlap, L582-583: (iv). "Failure: the record nearly achieves counting."
e26. Dead-ends list, pairwise convexity / SDP, L589-590: (i), no instance quoted. "Failure: the relaxation is loose past m19."
e27. Dead-ends list, L597-598: "Symmetry beyond the mirror; letter size; congruence potentials. Closed cleanly (the group is Z/2; letter size does not drive L; potentials certify nothing)." (ii) for the group; the other two with a one-clause reason and no instance.
e28. L283: 5b "Found to be the suppression law" (title L278) - branch closed by identification with another object.

## f. LOOSE ENDS

Every "Untouched" clause and every Idea is a proposal with no result in this document. Listed per branch; pickups known from the other documents of this lane are noted.

f1. 1a Untouched (L24): "the descent by the SMALLEST gear, or by any gear other than the top."
f2. 1a Idea 1 (L25-32): "descend by a middle gear, not the top"; test F(M) <= F_{h+1}(M minus g*) with h bounded; descent chain by least-needed gear.
f3. 1a Idea 2 (L33-39): "descend by removing a tooth, not a gear"; keystone tooth.
f4. 1b Untouched (L45-46): "the recursion run from the TOP down (start at the record, peel), and any base other than 'small machine'."
f5. 1b Idea 1 (L47-53): "a base at the record itself"; runner-up classes from the record class by re-phasings.
f6. 1b Idea 2 (L54-59): "make the costs monotone by changing what is counted" (coverage-deficit units; telescoping).
f7. 1c Untouched (L67-68): "the transfer in the OTHER direction (from the machine to one class), and the transfer at the level of mechanism rather than value."
f8. 1c Idea 1 (L69-78): "the machine as two interleaved one-class sieves"; coincidence gap; Hagedorn's identity per member.
f9. 1c Idea 2 (L79-86): "transfer the mechanism, not the inequality"; compare the rung where the mechanism stops (k = 19) with the machine's (31 -> 37); one-class padded letter.
f10. 1e Untouched (L94-96): "the pair statement with column 0 EXCLUDED ... and the question whether the translate carries the same difficulty."
f11. 1e Idea 1 (L97-108): "quotient out the column-0 orbit"; prove d_0 <= F/2 from the walk laws.
f12. 1e Idea 2 (L109-115): "replace twin-Bertrand by an object the machine owns"; d_0(M; B), test d_0(M) = d_0(M; sqrt q).
f13. 2a Untouched (L123-124): "eps as a function of the letter's POSITION in the word, and the quantity that is conserved along a chain rather than per letter."
f14. 2a Idea 1 (L125-131): "find the conserved quantity"; whether the palindrome structure forces Delta = 0.
f15. 2a Idea 2 (L132-137): "par trading per PAIR of letters"; the last-letter residual.
f16. 2c Untouched (L144-146): "the padded gap as a merge TWO levels down, and the padded middle's own flanks".
f17. 2c Idea 1 (L147-155): "the one-occurrence structure"; whether each padded maximal occurrence is a translate of the record class; "a proof needs only to show that configuration is never in the window."
f18. 2c Idea 2 (L156-164): "pad in the other direction"; N_same(q') profile.
f19. 2d Untouched (L170-171): "a different order of the gears (by coverage deficit, by sole-column count, by arc), and a norm other than length."
f20. 2d Idea 1 (L172-176): "reorder the layers".
f21. 2d Idea 2 (L177-184): "contract a different quantity"; the layer potential; "a length bound from a counting of gears, not of columns". (Thin place 1; the_wall.md L311-312: forced strikers saturate at spans of about 2q/3.)
f22. 2e Untouched (L191-192): "the spectrum of legal-middle runs only (the legal spectrum)".
f23. 2e Idea 1 (L193-197): "the legal spectrum as the object"; test F(M + q') <= F_{A_kill+1}^leg(M).
f24. 2e Idea 2 (L198-202): "bound A_kill by the arcs".
f25. 2f Untouched (L210-211): "WHAT the refuting member has that the real machine lacks".
f26. 2f Idea 1 (L212-218): "classify violators by separation compatibility". (Thin place 4; the_wall.md L282-283: "dead; fully compatible members violate the budget".)
f27. 2f Idea 2 (L219-225): "the violator as a machine with a different anchor"; the real core.
f28. 3a Untouched (L232-233): "sieve weights that see the separation (which residues), and the covering-system literature's non-sieve methods."
f29. 3a Idea 1 (L234-242): "a sieve with separation-aware weights"; whether "the dimension drops below 2 in the main term".
f30. 3a Idea 2 (L243-249): "the distortion method of covering systems". (Picked up: the_wall.md L339-353.)
f31. 7b Untouched (L258-259): "a MOVING anchor ..., and rigidity as a statement about differences rather than counts."
f32. 7b Idea 1 (L260-269): "the moving anchor"; ends at "the root again but now stated with the machine SMALLER than the window by a square root, a different quantifier."
f33. 7b Idea 2 (L270-276): "rigidity of differences"; each gear's action as a morphism on gap words.
f34. 5b Untouched (L284-285): "the repulsion as an EXACT profile (the manager's N(v) <= F + 1 for v >= v_0, running now), and repulsion at distance two".
f35. 5b Idea 1 (L286-287): "the exact profile. Running (research/proof/neighbour_profile.md)." (Result in the_wall.md L276-282.)
f36. 5b Idea 2 (L288-296): "repulsion as a conservation law"; triple mass per class mod 35; N(v) for {5, 7} alone.
f37. 5d.i Untouched (L303-304): "the record as a frame of ALL gears (the pinned class) and what the pinned class's residues are as a function of the gears."
f38. 5d.i Idea 1 (L305-314): "the pinned class as a formula". (Thin place 3; the_wall.md L322-323: "dead in its sharp reading (the record is not at the alignment points)".)
f39. 5d.i Idea 2 (L315-321): "the record class as a point on the torus, and the window as a box"; near-record classes.
f40. 5d.ii Untouched (L328-330): "the holder set as a function of the stretch's LENGTH only ..., and the minimum number of holders a stretch of length S can have."
f41. 5d.ii Idea 1 (L331-338): "the holder count as a function of length".
f42. 5d.ii Idea 2 (L339-344): "the jointly-essential zero-drop set".
f43. 5g Untouched (L352-353): "the hinge at the FIRST machine where the stretch appears (the birth machine)".
f44. 5g Idea 1 (L354-359): "the birth hinge".
f45. 5g Idea 2 (L360-369): "the lock as a coordinate"; F(M) = 5 F_red + c; "does gear 7 lock against maximal stretches of the reduced machine?"
f46. 6 Untouched (L376-378): "coherence as a driver of anything other than F ..., and coherence of TRIPLES".
f47. 6 Idea 1 (L379-385): "triple compatibility".
f48. 6 Idea 2 (L386-391): "coherence at the window, not in the period".
f49. 7a Untouched (L397-399): "cycles of a LARGER anchor for a fixed machine ..., and cycles as the unit for the SPECTRUM, not the record."
f50. 7a Idea 1 (L400-406): "the anchor that grows with the machine"; test F_c210 = floor((F - c)/48).
f51. 7a Idea 2 (L407-411): "cycles for the spectrum"; whether spectrum holes are cycle-aligned.
f52. 7d Untouched (L421-422): "the region just past the ANTIPODE (P +- 1)/2 ..., and the region past the CRT translates of zero."
f53. 7d Idea 1 (L423-429): "the antipode"; "the mechanism of richness is a new brick."
f54. 7d Idea 2 (L430-438): "the walk from a translate of zero"; count the translates of zero inside the window.
f55. R2.a Untouched (L445-447): "the recursion run BACKWARD ..., and the transfer rule W3's admissible set {7, 17, 31} as a structure."
f56. R2.a Idea 1 (L448-455): "the backward recursion"; birth stretches.
f57. R2.a Idea 2 (L456-463): "the admissible carry-over set {7, 17, 31}"; "the chain of landings had none, but the chain of STARTS might".
f58. R2.a.i.a.1.a Untouched (L470-472): "covers as a structured set ..., and the covers realised by REAL q as a set (... the map q -> cover)."
f59. R2.a.i.a.1.a Idea 1 (L473-479): "count covers up to the machine's symmetries".
f60. R2.a.i.a.1.a Idea 2 (L480-492): "replace equidistribution of q by equidistribution of the ISLANDS"; second moment over q; "a theorem-shaped statement that no branch has yet written down". (Thin place 5; the_wall.md L324-325: "dead by proof (a bound below 1 on the failing fraction is the conjecture)".)
f61. R2.a.i.a.1.b Untouched (L500-502): "the SIGN structure ..., and the vectors of q^2 for q in a fixed residue class mod a small modulus."
f62. R2.a.i.a.1.b Idea 1 (L503-507): "the vector as a function of q mod small moduli".
f63. R2.a.i.a.1.b Idea 2 (L508-514): "squares of consecutive primes"; the carried witness.
f64. W1/W3 Untouched (L521-523): "the WHOLE-COLUMN cover with fixed separation (which is the root), and the separation's effect on the tail gears".
f65. W1/W3 Idea 1 (L524-531): "the tail-gear effect on whole columns".
f66. W1/W3 Idea 2 (L532-540): "a different island set"; islands for a bound that grows with q.
f67. R3.h.i Untouched (L547-549): "the two flanks as a PAIR of walks with the negation lemma applied to the pair of END columns rather than the junction, and the middle band's constant 0.796."
f68. R3.h.i Idea 1 (L550-559): "the ends, not the junction"; the level-3 dictionary; "the count can be ZERO for specific triples, and a zero is a bound". (Thin place 2; the_wall.md L276-281.)
f69. R3.h.i Idea 2 (L560-566): "the constant 0.796".
f70. Dead-ends, bounded modulus Idea 1 (L571-577): "a modulus that grows with the length"; the forced-striker product; the escape count.
f71. Dead-ends, bounded modulus Idea 2 (L577-581): "escape distance as the object"; "testing whether the escape is always exactly one column".
f72. Dead-ends, counting Idea 1 (L583-584): "count gears instead of strikes".
f73. Dead-ends, counting Idea 2 (L584-588): "overlap on the ADVERSARY rather than the record (K on whole columns, W2)"; certify K_columns(d) by ILP at d = 35..1330.
f74. Dead-ends, SDP Idea 1 (L590-592): "add the proven structural cuts (gear-5 lock, allocation law, chain law, bare-word cap) as constraints and re-solve".
f75. Dead-ends, SDP Idea 2 (L593-596): "relax the WORD, not the columns".
f76. Dead-ends, symmetry (L598-602): "The one reopening: the mirror composed with the CRT translates of zero ...; realise by counting the all-teeth columns ... inside the record stretch at m11..m31."
f77. Thin place 1 (L610-612): "Count gears, not columns". (the_wall.md L322: "1 dead (forced gears saturate)".)
f78. Thin place 2 (L613-615): "The exact level-3 dictionary". (the_wall.md L322: "2 dead (the glue buys one column)".)
f79. Thin place 3 (L616-617): "The record class as a formula". (the_wall.md L322-323.)
f80. Thin place 4 (L618-619): "Compatibility of separations under CRT". (the_wall.md L323-324: "4 dead and reversed (coherence is a liability)".)
f81. Thin place 5 (L620-621): "Moments over q for the island witness". (the_wall.md L324-325.)

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L22-24 (1a): "The top gear makes 2-3 kills in the record, so the record of M is a 2-4-hole stretch of M minus top". Stopped at L23-24: "the descent is the spectrum-plus-depth bound (2e), which fails as a uniform tool."
g2. L79-83 (1c): "The one-class increment holds because two kills by one new prime need a gap that is a multiple of p, impossible while j < 2p. The two-class analogue is the chain law (kills 0 or +-d apart)." Stopped at L82: the one-class mechanism stops at "j(P_k) >= 2 p_{k+1}, k = 19".
g3. L93-94 (1e): "Any per-step bound implies d_0 <= (F + q')/2, a twin below a bound in q". Stopped there (twin-Bertrand).
g4. L95-96 (1e): "the junction theorem says column 0 is never a junction of M + q', only its CRT translate is". Stopped at L96: "the question whether the translate carries the same difficulty."
g5. L102-108 (1e, proposed): "at a translate of column 0 the phase vector is known exactly (all gears at zero), so the flanks are d_0 on both sides"; "the walk from zero passes the primes' own columns, each struck by its own gear, so d_0 is bounded by the first column past the last gear's column that no gear reaches: a computable object with no twin in it". Proposal; not run in this document.
g6. L129-131 (2a, proposed): "a palindromic word's flanks are mirror images, so by L6 the flank sum is determined by one side". Proposal; not run.
g7. L156-164 (2c): "by the chain law its two ends are on the SAME tooth"; "both ends at the same tooth means the same residue mod q', so the left flank of one end and the right flank of the other are negated tilings of each other only if g divides x". Proposal; not run.
g8. L172-173 (2d): "The nested formula is exact in any order of the gears (the closure does not care)."
g9. L177-184 (2d): "a stretch of span S contains a tooth of every gear with long arc below S + 2, proved"; proposed consequence "the number of hopping layers is bounded by the potential at the start, which is a function of the span alone". Proposal here; the_wall.md L311-312 records where it stopped ("saturates at spans of about 2q/3").
g10. L198-199 (2e): "A_kill = L + 1 and L <= 2F(M + q')/q' + 1 (proved) is circular in F." Stopped there.
g11. L234-240 (3a, proposed): "the machine's two classes are at a fixed offset d_g, so the sifting function has a known second moment across gears ... (the parity barrier is a statement about the generic sieve; a sieve that knows the offsets is a different sieve)". Proposal; not run.
g12. L257-258 (7b): "The rigidity is exhausted at the first gear above the anchor; from the second gear on it is a known one-prime identity."
g13. L260-269 (7b): "At column k the effective machine is {5..sqrt(6k+1)} (7d), so the natural anchor at k is that machine, whose period is far above k"; "the interval discrepancy of a periodic set over an interval shorter than its period is bounded by the number of runs in the pattern". Stopped at L267-269: "then the root becomes F(y) < y^2/6 for the effective machine at the window's top, which is the root again".
g14. L288-290 (5b): "The flanks are coupled by the anchor's residue classes (R3.h.i: L^+ = 1 mod 5 forces L^- in {0, 2, 4}), which is a residue fact and cannot bound sizes".
g15. L302-303 (5d.i): "The record set collapses to one class from m23, so there is no frame/filling split".
g16. L331-332 (5d.ii): "By the umbrella bound every gear with long arc below S + 2 strikes a stretch of span S; those are forced holders."
g17. L351-352 (5g): "By the nested-decreasing holder law the hinge gear falls as q grows at fixed length, so no bound in the hinge gear can hold."
g18. L360-369 (5g, proposed): "The gear-5 lock pins gear 5's phase against any maximal stretch ... so the record problem on M is the record problem on M minus 5 restricted to the columns of one gear-5 class". Proposal; not run.
g19. L419-420 (7d): "Thinner than the mean (0.79 asymptotically) because the effective machine at k is {5..sqrt(6k+1)}; any statement about (0, W] is a statement about the twins below Q'^2."
g20. L425-428 (7d): "the antipode has every gear at phase (g +- 1)/2, so its neighbourhood is the region where every gear's tooth is FARTHEST"; stopped inside the proposal at L428: "(it cannot, the antipode is at P/2)".
g21. L432-438 (7d, proposed): "the walk from a translate is the walk from zero exactly (it should be, by translation of every gear's phase)"; "the translates are the solutions of 6k = +-1 mod every gear, and the window contains none but zero itself for q > some bound". Proposal; not run.
g22. L444-445 (R2.a): "The walk is decided by the old gears; L < d is twin-Bertrand at scale q/3; the chain of landings has no rule."
g23. L451-453 (R2.a): birth stretches "are gaps between consecutive twins below g, so this is the twin-gap sequence read as the machine's own gears' birth certificates".
g24. L499-502 (R2.a.i.a.1.b): "the square condition is implied by the range condition"; "q^2 = (+-q)^2, so the vector is the same for q and -q, i.e. for q and P - q".
g25. L506-507 (proposed): "the small gears' strikes are exact functions of q mod 210".
g26. L536-538 (W1/W3, proposed): "the strikers are now only the large gears, each striking the arc at most twice (the layer structure)".
g27. L547 (R3.h.i): "Junctions are ordinary openings, so the flank brick is F_2(M) itself."
g28. L552-559 (R3.h.i, proposed): "the tiling beyond each outer end is the negated tiling inside; for the 3-run to be maximal, the columns just beyond both outer ends are open, which by L6 constrains the residues inside at the two ends jointly with the middle gap's length"; stopped inside the proposal at L558-559: "a CRT count, which the escape-distance ceiling says cannot bound lengths; but the count can be ZERO for specific triples, and a zero is a bound".
g29. L610-612: "the forced strikers of a stretch of span S are exactly the gears with long arc below S + 2, a proven set that grows with S; a length bound in terms of a gear count is not forbidden by face A."

---

# 3. research/proof/dead_branches_reopened_2.md (lines 1-218, read in full)

Second pass of the unstick protocol: seven "new constraints" N1-N7, eight dead branches each with Object / Vectors / Failure / Idea 1 / Idea 2, and a closing list of four recurring ideas. The ideas are proposals; the document reports no results for them.

## a. OBJECTS

a1. The second pass (L3-5): "The unstick protocol applied to the branches that died in the second and third rounds (2g.i and children, 2f.i, R2.b and child, R2.a.i.a.1.c, R3.i, R2.c and child, and the sharp reading of thin place 3)."
a2. New constraints N1-N7 (L8-22): "bricks from this round".
a3. 2g.i (L28): "The two neighbours of a gap of moderate size."
a4. Second-neighbour profile (L32-37): "the maximum of g_1 + g_J as a function of the middle SUM (not the middle count)".
a5. Umbrella sets of the two outward walks (L40-44): "walk outward from the middle gap's two ends in the machine below and record, at each step, the smallest gear whose long arc is exceeded (the umbrella)".
a6. 2g.i.a (L50): "A colouring of the gears that blocks the glued target."
a7. The shadow and the move lemma (L52): "The glue buys one column (the shadow), most gears cannot move (move lemma)".
a8. Word glue (L55-58): "the left flank's word and the right flank's word concatenated is a word of the machine iff its junction letters are legal".
a9. 2f.i (L69): "The real teeth's CRT compatibility as the chain statement's ingredient."
a10. The basin (L82-85): "the distance in tooth-moves from the real machine to the nearest violator"; "the real machine sits in a 'basin' of the family".
a11. 2g.i.a.i (L89): "Flanks blocked by disjoint gear sets."; "Separation index" (L90).
a12. R2.b / R2.b.i (L106): "A length bound from a count of gears."; "the adversarial ladder A(K) to K = 12" (L107); "the hole-distance dictionary" (L109-110).
a13. R2.a.i.a.1.c (L124): "A vanishing fraction of failing q."
a14. The window object (L127-130): "Replace 'some island open in the arc' by 'some island open in the whole window' ... (islands over the whole window, of which there are about q^2/210)".
a15. The repulsion budget (L139): "treat the variance deficit as the machine's 'repulsion budget'".
a16. R3.i (L145): "The gap spectrum read through v -> v/2."
a17. Uncoupled even sizes and their depletion (L21-22, L148-149): "uncoupled even sizes are twice the twin columns above the machine, depleted by 12-128x but present".
a18. R2.c / R2.c.i (L168): "A covering-side bound on the interval the gears can cover."
a19. Fibres of a sub-machine (L172-174): "Use fibres modulo the product of the small gears only (which fits the window) and treat the remaining gears as a perturbation inside each fibre."
a20. Thin place 3, sharp reading (L190): "The record class as a formula."

## b. EXACT LAWS (with stated status)

b1. L9-12 (N1): "The one-block distortion inequality is trivially valid; any per-gear upper bound with a constant above 1 fails by accumulation (kills total the whole window)."
b2. L13-14 (N2): "Twin gears are the cheapest small gears: arc duplication helps blocking; which arcs is worth nothing; the real machine is an optimal 10-gear blocker."
b3. L15 (N3): "Coherence of separations is a liability; fully compatible members violate the budget."
b4. L16 (N4): "Junctions are ordinary openings; the flank brick is F_2(M)."
b5. L17 (N5): "Gluability is not separability; the shared gears are 5 and 7; the top gears are free."
b6. L18-19 (N6): "Any bound below 1 on the failing fraction of the certified island object is the conjecture."
b7. L20-22 (N7): "The letter gears of a gap size v are the prime factors of 3v +- 1 (column v/2); the fixed points of halving are the twin columns; uncoupled even sizes are twice the twin columns above the machine, depleted by 12-128x but present."
b8. L30-31: "N(10) = 48 > F + 1 = 44 at m29"; "F_2 - F <= a, false at m17, m29".
b9. L26, L33: "N(v) <= F_2 survives"; "the J-run outer law caps the ends of longer runs by F_2 whenever every middle is >= 6."
b10. L36: "the middle-sum lemma gives the sum >= k q' for legal words".
b11. L64: "the measured tightness (N(7) = 55 = F_2 at m29)".
b12. L76: "the allocation law of 5g holds at 340 of 348 REAL records".
b13. L91: "Counting forbids disjoint covers below y = 109; the shared gears are the anchor."
b14. L109-110: "A(3) = 7 has a one-paragraph proof by the hole-distance dictionary; the distortion budget proves A(K) < W_{K+1} for K <= 10." (the_wall.md L346-350 later records the budget claim as "FALSE" and the lemma for K <= 10 as "PROVED another way (docs/proofs/20)".)
b15. L117: "A(K) / W_{K+1} is flat (0.26-0.37)."
b16. L135-136: "The open-island count is sub-Poisson by a fixed factor with an exact mechanism (a generic gear costs -4/g^2, repaid while g < m)."
b17. L140: "the suppression law's deficits (x26..x1400)".
b18. L151-152: "the parity theorem says each size >= 2 occurs an even number of times; the total length and count are fixed; the mirror pairs sizes".
b19. L159-160: "Records live in columns 5 and 6 at m29/m31 (the top gears' home columns)."
b20. L161-162: "the fixed-point theorem says the halving descent of a record closes on twin columns".
b21. L177-178: "each fibre is an arithmetic progression of step Q_small, on which a big gear g strikes at rate 2/g exactly over g fibres".
b22. L191-192: "Distance to all-teeth columns (random)"; "No anchoring at the alignment points."
b23. L199: record position "Measured 0.3-0.7 or at the ends."

## c. UNEXPLAINED REGULARITIES

c1. L64: "N(7) = 55 = F_2 at m29" (the cap met with equality).
c2. L76, L193-196: the allocation law at "340 of 348", "the 8 exceptions".
c3. L117: "A(K) / W_{K+1} is flat (0.26-0.37)".
c4. L21-22, L148-149: uncoupled even sizes "depleted by 12-128x but present".
c5. L159-160: "Records live in columns 5 and 6 at m29/m31".
c6. L199: record position "0.3-0.7 or at the ends".
c7. L33: the J-run outer law (cap F_2 whenever every middle is >= 6).
c8. L140: "the suppression law's deficits (x26..x1400)" with no formula ("if they are the same number in two coordinates, the suppression law has an exact formula").

## d. OWNER'S WORDS

none attributed to the owner. (L80 quotes an unattributed "counting warning": "The family cannot decide by frequency; only a construction can.")

## e. CLOSINGS

e1. 2g.i, L30-31: (i). "N(10) = 48 > F + 1 = 44 at m29; the surviving cap F_2 cannot close the chain (needs F_2 - F <= a, false at m17, m29)."
e2. 2g.i.a, L52-53: (ii)/(i). "The glue buys one column (the shadow), most gears cannot move (move lemma), and the resistant run is the next record."
e3. 2f.i, L71: (i), no instance quoted. "Fully compatible members violate; coherence raises the violation rate."
e4. 2g.i.a.i, L91: (iv). "Counting forbids disjoint covers below y = 109; the shared gears are the anchor."
e5. R2.b and R2.b.i, L108: (iv) + (i) no instance quoted. "Forced gears saturate; which arcs is worth nothing; A(K) is a capacity statement."
e6. R2.a.i.a.1.c, L126: (iii). "Any bound below 1 on the failing fraction is the conjecture (N6)."
e7. R2.a.i.a.1.c Idea 1, L131-134 (closed inside the idea): (iii). "is a bound below 1 on ITS failing fraction also the conjecture? (Yes if 'no open island in the window' is 'no twin in the window', which it is.) ... 'for a positive fraction of q' is still twins infinite. So: no weaker object exists on this axis; record it and close."
e8. R3.i, L147: one-line reason, no instance or citation. "Coupling constrains strikes, endpoints are openings."
e9. R2.c and R2.c.i, L170-171: (ii) + (iii). "Fibres collapse; blocks are the trivial criterion; the survivor lower bound is the root."
e10. Thin place 3 sharp reading, L191-192: (i) measured, no instance quoted. "Distance to all-teeth columns (random)"; "No anchoring at the alignment points."
e11. N1-N7, L9-22: seven earlier closings restated as constraints; N6 is class (iii) ("is the conjecture"); N1 "trivially valid"; N2, N3, N5 measured reversals; N4 a theorem.

## f. LOOSE ENDS

Every idea below is a proposal with no result in this document.

f1. 2g.i Idea 1 (L32-38): "the profile of the SECOND neighbours"; a cap "outer sum <= F_2 - c x middle sum"; "if the profile is linear in the middle sum with slope near 1, the chain statement's deep cases follow from it directly."
f2. 2g.i Idea 2 (L39-46): "the cap as a two-sided walk from the MIDDLE"; umbrella sets; "see which gear the two walks share first."
f3. 2g.i.a Idea 1 (L54-59): "glue in the OTHER coordinate"; word search at the resistant runs.
f4. 2g.i.a Idea 2 (L60-65): "accept the shadow, bound it"; prove N(v) <= F_2 + 1; "test whether the shadow column is ever open at the resistant runs; if never, find what strikes it."
f5. 2f.i Idea 1 (L72-79): "the violators' common property is in the TOP gears' phases, not in separations"; "a violator that is NOT locally optimal would be a new brick".
f6. 2f.i Idea 2 (L80-85): "the counting warning as a tool"; the basin and its size by rung.
f7. 2g.i.a.i Idea 1 (L92-96): "separability with the anchor factored out".
f8. 2g.i.a.i Idea 2 (L97-102): "separability at the record's JUNCTIONS instead of its flanks"; "the record is a product of two independent systems joined by three gears".
f9. R2.b Idea 1 (L109-116): "PROVE the ladder for small K"; file under docs/proofs/; push exact A(K) to K = 5 or 6 by the dictionary mechanism. (the_wall.md L348-350: the lemma for K <= 10 "PROVED another way (docs/proofs/20)".)
f10. R2.b Idea 2 (L117-120): "the ladder's RATIO, not its value"; whether the ratio is decided by the first excluded prime.
f11. R2.a.i.a.1.c Idea 2 (L135-141): "use the sub-Poisson count"; whether the variance law predicts the record law's increments; the repulsion budget against the suppression law's deficits.
f12. R3.i Idea 1 (L148-158): "the depletion as a sum rule"; "a self-referential route with a finite computation at its base."
f13. R3.i Idea 2 (L159-164): "the record in column coordinates"; predict the record's letters at rungs 37..59 from the home columns of the top three gears.
f14. R2.c Idea 1 (L172-181): "fibres of a SUB-machine"; name the cross-fibre second moment exactly.
f15. R2.c Idea 2 (L182-186): "the small-K theorem as the base of an induction"; "find the exact reason the budget fails at K = 11".
f16. Thin place 3 Idea 1 (L193-198): "the record's residues from the allocation law".
f17. Thin place 3 Idea 2 (L199-203): "the record's position as a fraction of the period"; "if random members' records sit anywhere, the real machine's 0.3-0.7 is a which-residues fact."
f18. Reading 1 (L209-211): "Prove the small cases ... the base a later induction would need."
f19. Reading 2 (L212-214): "The spectrum's depletion as a sum rule ...: the only self-referential route on the tree with a finite computation at its base".
f20. Reading 3 (L215-216): "Fibres of a sub-machine ...: the one way to keep the distortion engine's content past the collapse".
f21. Reading 4 (L217-218): "Words, not columns ...: the glue and the separability both asked column questions; the machine's grammar is in gap words."

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L9-12 (N1): "any per-gear upper bound with a constant above 1 fails by accumulation (kills total the whole window). A covering argument must work with second moments over structure that keeps densities fractional (fibres) and those collapse on an interval." Stopped at L12.
g2. L41-44 (2g.i, proposed): "the two walks' umbrella gears must be distinct until the arcs exceed the sum". Proposal; not run.
g3. L52-53 (2g.i.a): "The glue buys one column (the shadow), most gears cannot move (move lemma), and the resistant run is the next record."
g4. L61-63 (2g.i.a, proposed): "the shadow column is either struck or it is an extra opening that splits the pair into a triple with a 1-gap; a 1-gap's neighbours are bounded by the alignment law's domino structure". Proposal; not run.
g5. L72-74 (2f.i): "Every violator (compatible or not) is a chain: the new gear's teeth land on old openings with legal spacing."
g6. L91 (2g.i.a.i): "Counting forbids disjoint covers below y = 109; the shared gears are the anchor."
g7. L131-134 (R2.a.i.a.1.c): "'no open island in the window' is 'no twin in the window' ... 'for a positive fraction of q' is still twins infinite." Stopped at L134: "no weaker object exists on this axis".
g8. L135-137: "a generic gear costs -4/g^2, repaid while g < m"; "the repayment stops at g = m (the island count)".
g9. L147 (R3.i): "Coupling constrains strikes, endpoints are openings."
g10. L148-150 and L156-158 (R3.i, proposed): "If twins were finite, no even y-rough size below y^2/3 would be depleted for y > Y"; "if an identity breaks, the machine's spectrum FORCES depleted sizes, and each depleted size is twice a twin column". Proposal; not run.
g11. L161-164 (R3.i): "the fixed-point theorem says the halving descent of a record closes on twin columns". Proposal built on it not run.
g12. L172-178 (R2.c): "Collapse happens when the product of gears used exceeds the interval"; "each fibre is an arithmetic progression of step Q_small, on which a big gear g strikes at rate 2/g exactly over g fibres". Proposal; not run.
g13. L98-102 (2g.i.a.i, proposed): "the letter gears (the top three) never strike the flanks' interiors ...; if so, the record is a product of two independent systems joined by three gears". Proposal; not run.

---

# 4. research/proof/dead_branches_reopened_3.md (lines 1-410, read in full)

Third pass (lateral lane, 2026-09-07): the unstick protocol "with the shadow step" over V2 of the turn ledger and three ROOT nodes (W103, the engine's skip half, L65). "Thinking and small spot checks only" (L13); "No tree or index edits" (L14).

## a. OBJECTS

a1. Vocabulary (L8-11): "ENGINE (primes <= q), VALVES (the engine acting inside the manifold's open set; the families (s, s')), MANIFOLD (primes in (q, Q]; smooth zone, quiet zone (Q, Q^2]), EXHAUST (primes above Q); charge = s x P (air s, fuel P), pure charge = family (1, 1), ember = a q-smooth number above Q, turn m = (mQ, (m + 1)Q]."
a2. The counterfactual fuel (L18): "F = {n > Q : gcd(n, q#) = 1, n = 1 (mod 3)}".
a3. The one-number-tooth manifold adversary (L25-27): "the free-phase sieve in which each manifold prime p in (q, Q] removes ONE class c_p of its choice".
a4. K(m) (L38): gears needed by the "greedy one-tooth cover of the twin candidates (n, n + 2 both coprime to q#) in turns 1..m by manifold primes with free classes".
a5. First twin spoke m_1(q) (L40): "least m with m q# +- 1 both prime".
a6. V2's object (L46-48): "The pure charge P_m of a turn as a consequence of the valves' structural laws: an inequality B_m <= c T_m with c < 1, or any lower bound on P_m, derived from imprint, onset, port, inventory and ember alone."
a7. The anti-domino (L66-69): "a two-class number-gear at distance 2 is an anti-domino: it strikes every column mod 3".
a8. The home strike / phase zero (L88-91): "its sieve has phase zero at every gear (each prime strikes its own multiples), which is the only sieve whose struck set is closed under multiplication".
a9. The exhaust as a machine (L98-100): "the exhaust X = primes above Q as a machine with teeth {0, -2} on the raw line. On the quiet zone its strikes are home strikes only (S3), so the fuel = X's home-strike set and the pure charge = X's twin gears".
a10. y_m (L105-106): "turn m of Q, (mQ, (m + 1)Q], is the top slice of the window of the machine y_m = sqrt((m + 1)Q), of relative length 1/(m + 1)."
a11. The exhaust's dominoes (L122-126): "prime P > Q places the domino {P - 2, P} on the pair line"; "the pure charge = the intersecting exhaust dominoes".
a12. The one-class sieve on the prime sequence (L128-130): "THE PURE CHARGE IS THE OPEN SET OF A ONE-CLASS SIEVE ON THE PRIME SEQUENCE (class -2 at every gear, phase fixed)".
a13. The classification of adversaries (L144-166): congruence adversaries; the one-tooth free-phase manifold adversary; "the full-equidistribution adversary ... F_lambda = {n : lambda(n) = -1, lambda(n + 2) = +1}".
a14. The real fuel's coordinate-free properties (L167-171): "intrinsic; balanced on every engine gear (Dirichlet); mirror-closed valve set; the open set of the one-tooth zero-phase sieve of the stack; multiplicatively generated together with the smooth numbers".
a15. The walk over charges (L179-183): "from a point x the next charge is min over q-smooth s of s x nextprime(max(Q, x/s))"; "the walk from a twin to the next twin in CHARGE units is 1 + (burnt charges in the gap)".
a16. The fuel-side covering reach (L222-223): "R(q, Q) = the most turns the free-phase one-tooth manifold can empty".
a17. W103's object (L238): "The manifold's quiet-zone record as a manifold quantity."
a18. The window record (L253-255): "the engine's record in the WINDOW (not the period): the window's longest opening gap, F_W(y) <= F(y)".
a19. R_m (L265-266): "per turn, the longest manifold-open gap R_m against the family count A(m) and the yield sum Sigma^log(m)".
a20. L_skip (L274-275): "L_skip(M), the longest realised legal word with a skip letter (2q', a + q', b + q'), and a uniform cap on it."
a21. The pullback machine (L286-290): "M^{(q')} (same gears, separations 2 u_g q'^{-1} mod g: the real machine read along an AP of step q', which is a member of the counterfactual family with the teeth moved by the factor q'^{-1} ...)".
a22. The rich-interval function (L291-296): "Omega_M(n) = the most openings of M^{(q')} in n consecutive multipliers over all phases. This is the dual of the record (F = the longest interval with no opening; Omega = the fullest interval of length n)".
a23. L65's object (L329-330): "An upper bound on the zone record, which needs a lower bound on the density of open pairs in a short interval above Q."
a24. The disjunction / union of families (L335-342): "the record of the UNION of the first A(m) families, which is a covering-by-families question".
a25. The brief "the rich half of the record" (L394-410).

## b. EXACT LAWS (with stated status)

b1. L17-20 (N8, V2): "Every proved valve law (imprint, onset, port, inventory, ember) uses only that a fuel is odd, above Q and coprime to q#; F ... obeys them all with P_m = 0 and B_m = T_m > 0 in every turn. No inequality forcing the pure charge follows from those laws; the alternating expression telescopes to an identity." (L51: "V2, proved by construction".)
b2. L21-22 (N9): "The manifold's quiet-zone record is a twin gap of the bottom stratum, identical across engines, shortened only by embers with a prime neighbour".
b3. L23-24 (N10): "Every cap on the engine's word depth L is a function of T = F(M + q')/q'; a constant cap on L_skip is equivalent to F(M + q') <= C q' along the ladder".
b4. L25-31 (N11, "this pass, measured"): the adversary "empties the pure charge of the first 60 turns at Q = 10^4 with 776 of the 1,226 gears (q = 5; 773 at q = 7)"; fuel balance "41,145 against 41,068"; "114 of 118 families present with their mirror".
b5. L37: family set of F "present iff s' = s + 2 (mod 3): 11 of 11 at (5, 10^3, 12 turns), 5 of 5 at (7, 10^4, 6 turns); NO family is present together with its mirror" (spot check).
b6. L38: "K(m) = 57, 87, 110, 148, 234, 369, 776 at m = 1, 2, 3, 5, 10, 20, 60; sum of 2/p over the gears used 1.93, 2.10, 2.18, 2.28, 2.44, 2.58, 2.78; smallest gear always 7 (11 at q = 7), largest 929 .. 9,629" (spot check).
b7. L39: "0 violations of onset, inventory, imprint, port, ember law and ember bound in all runs; P_m = 0 in every turn; B_m = T_m" (spot check).
b8. L40: "m_1(q) ... 1, 2, 1, 6, 8, 11, 4, 16, 22, 4, 74, 24, 37, 28, 14 at q = 5 .. 59" (spot check).
b9. L49-51: "The exact ledger (V1, 600 turns); seven candidate inequalities C1-C7 on the tables (all fail or are ROOT except the ember bound); the alternating (Legendre) expression for P_m (telescopes)".
b10. L59-63: "A family (s, s') exists in F iff s' = s + 2 (mod 3)"; "The real valve set is mirror-closed (... the mirror n -> -n - 2 carries R(s, s') onto R(s', s); every admissible family realised to max(s, s') = 1,500)."
b11. L69-71: "one number-class is what makes every gear a domino {x, x + 2} in pair coordinates (W3, the partner law, kernel)."
b12. L74: "S3, the exhaust cap: open iff prime".
b13. L80-83: "By CRT a free manifold phase vector is a translate of the real one by a multiple of q#".
b14. L84-86: "776 gears for 60 turns, the growth K(m) ~ m^0.64 extrapolating the full 1,226 gears to about 120 turns" (measured).
b15. L101-102: twin gears "collide at (g + 4)/3 with the shared short arc (g + 1)/3 (docs/proofs/21, Cor. 2.1, no size hypothesis)".
b16. L104-109: "Theorem (E) (5k): a column above Q is blocked under all primes iff blocked under {5..sqrt(6k + 1)}"; "P_1(Q) > 0 iff the machine {5..sqrt(2Q)} has an opening in the TOP HALF of its window, which follows from F(y) < W(y)/2 (measured F/W = 0.23-0.31 at y = 7..53), and P_m(Q) > 0 follows from F(y_m) < W(y_m)/(m + 1)" (stated "exact", L111).
b17. L112: "the ledger's V5 (P_1, P_2 > 0 for every Q >= 10)".
b18. L117: "667 twins to 5,000: a twin within 265 columns" (measured).
b19. L123-125: "two dominoes intersect iff the primes are twins"; "no three pairwise intersect (P, P + 2, P + 4 not all prime)."
b20. L127-128: "P goes to a burnt family iff P = -2 (mod p) for some engine gear (the placement law)."
b21. L136-137: "one-class Jacobsthal on the integers bounds a run of struck integers by j(q#) - 1".
b22. L183-186: "The manifold's hop collapse (L38/L58, chain <= 2) needs g > F_G + 3"; "5 against 924 at Q = 10^5".
b23. L187-188: "in turns 1 and 2 the only burnt charges are ember charges, at most 2 E_m, so the walk from a twin in charge units is at most 1 + 2 E_m (V1)".
b24. L192-193: "the (1, 3)/(3, 1) charges sit next to 37% of twins".
b25. L194-196: "the hit law and chain law of the anchor line, exact to {5..23}"; "the double hop rule (lower gap = 0 or +-d_g mod g)".
b26. L218-219: balance "measured 313,608 against 312,952 for (1, 3)/(3, 1)".
b27. L234: "layer 11 never hops twice".
b28. L239-241: "the split of a record by a smooth number with a prime neighbour (850,500 = 2^2 3^5 5^3 7 at q = 7); identical records across engines at 14 of 19 Q."
b29. L243-244: record's location "1.35-2.63 Q, the bottom stratum, sticky across Q".
b30. L247-252: "every twin gap in (Q, 3Q] is at most F({5..sqrt(3Q)}) columns"; looseness "L65's 3.2-24 against the prime-gap floor".
b31. L262-263: "the record of the zone at Q = 10^5 sits at 1.879 Q, in the top half of the window of y = 447."
b32. L276-281: "E1 (the small alphabet {a, b, q'} capped at CORRCAP_3 <= 8 by gears 5 and 7, uniform)"; "E2 (L + 1 <= 2 Omega(T + 1), T = floor((F(M + q') - 2)/q'), corridor part only)"; "E3 (the exact corridor-plus-span cap, slack 0 or 1 at nine of nine rungs, tight at m29 and m53)"; "the counting cap (vacuous, ratio 1.4-2.2)".
b33. L294-297: Omega "is universal (a gear >= 2n + 1 can be phased off any window of n multipliers, so only the gears <= 2n decide it ...), and by the one-orbit reduction it is the free-phase maximum."
b34. L310-311: "the arc-floor analogue: c(g, h; L) = 0 for L <= max(a_g, a_h) fails for random separations and holds for the real ones" (docs/proofs/21 Theorem 3, L284).
b35. L338-339: "the yield sum Sigma^log(m) grows to about 10-17 by turn 60 and the per-turn record falls."
b36. L356-357: "the zone record 924 at Q = 10^5 against 6 F(13) = 66: the record is a fuel effect by a factor 14 at the bottom".
b37. L214-215: "the needed L is of order Q^0.6 at Q = 10^5".
b38. L173-174: "dropping gears enlarges the fuel and the pure charge is monotone in the fuel, so the real fuel is the MINIMAL zero-phase fuel".

## c. UNEXPLAINED REGULARITIES

c1. L38: greedy cover "smallest gear always 7 (11 at q = 7)"; sum of 2/p over the gears used rising 1.93 to 2.78.
c2. L84-85: "the growth K(m) ~ m^0.64".
c3. L112: "P_1, P_2 > 0 for every Q >= 10" (the document reads it as the record law F < W/2, F < W/3, itself measured: L108 "measured F/W = 0.23-0.31 at y = 7..53").
c4. L117: "667 twins to 5,000: a twin within 265 columns".
c5. L279: E3 "slack 0 or 1 at nine of nine rungs, tight at m29 and m53".
c6. L234: "layer 11 never hops twice".
c7. L243-244: the record's location "1.35-2.63 Q ..., sticky across Q" (L244-246 offers the onset law as the reason; L269-270 leaves the mechanism statement as a proposal).
c8. L192-193: "(1, 3)/(3, 1) charges sit next to 37% of twins".
c9. L29-30: the adversary's valve set "114 of 118 families present with their mirror" (4 exceptions).
c10. L356-357: zone record 924 against 66, "a factor 14 at the bottom".

## d. OWNER'S WORDS

none. (No instruction, idea or prediction is attributed to the owner in this document; L134 refers to "the brief".)

## e. CLOSINGS

e1. V2 / N8, L17-20 and L52-54: (i) built counter-object + (ii) "proved by construction". "The laws never use primality; they hold for any set of odd integers above Q coprime to q#. The counterfactual F has no internal pairs at distance 2, so P_m = 0 while every law holds."
e2. C1-C7, L49-50: (i)/(iii), no instance quoted. "all fail or are ROOT except the ember bound".
e3. N11, L25-31: (i) built adversary. "So balance, mirror closure and 'one tooth per gear on the number line' do not force the pure charge per turn either."
e4. L80-84 free-phase manifold adversary over the whole zone: (iii). "i.e. F({5..Q}) >= W(Q): the root at rung Q, in the exhaust's coordinate."
e5. L93-96 the shadow (phase zero): (iv). "At the whole-window scale it is not typical in count ..., and that count is face A. So the shadow object is a which-residues property (phase zero) whose only known consequence at the window scale is a count."
e6. L103-104 (a) walking up: (ii) cited. "Walking UP is climbing cuts (docs/proofs/23: not progress)."
e7. L109-114 (a) the descent: (iii) + reason. "turn m >= 4 over-asks (face E)"; "no descent closes on the twin gears alone because tier k + 1's full gear set, not its twin pairs, decides zone k + 1."
e8. L116-120 (a) the twin-to-square walk: (iii). "the wall says a bound on it is twin-Bertrand at scale q/3 (E4)"; "which no measurement has suggested."
e9. L131-139 (b): (iii). "Prior art, one line: this is the sieve of the shifted primes {P + 2}, dimension 1, level of distribution 1/2 by Bombieri-Vinogradov, which is Chen's setting (P_2, not P_1, by parity)"; "on the SUBSEQUENCE of primes the classes -2 mod p of consecutive primes carry no constraint".
e10. L139-142 (b) pre-set kill rule, test not run in this document: "agreement with the geometric tail kills the candidate as a route and files it as FACT."
e11. L159-163 (c): (iii). "Prior art, one line: this is the pretentious / non-pretentious dichotomy ... the twin problem in that language is the von Mangoldt two-point correlation, out of reach). Nothing new to derive there".
e12. L171-177 (c) first test: (iii). "No, trivially and in the wrong direction ... the statement is the root. Filed as the reason the counterfactual axis is exhausted: every property short of 'phase zero at every prime up to Q' is satisfied by an adversary with zero pure charge for as many turns as its gear count allows."
e13. L183-186 (d) hop collapse: (i). "every engine gear is smaller than the manifold's record by two orders (5 against 924 at Q = 10^5), so the valves' walk is in the loaded regime and cannot collapse."
e14. L190-193 (d) first test, not run: closed on expectation. "expected unbounded from turn 3 ... A structural cap would be new; none is expected."
e15. L194-197 (d) column port: reason, no instance. "on a subsequence the gaps are unconstrained, so the chain depth per layer inherits no cap."
e16. L207-208 (a)(ii): expectation. "(they are not expected to be: R2.a found the walk decided by the old gears)".
e17. L212-216 (b)(ii): (iii). "Reopens: nothing unless the literature has a P_2 result at that scale, which it does not."
e18. W103, L242-243 and L21-22: (iii). "The record is a twin gap: the engine enters through the embers alone, and the twin primes are the same for every engine"; "bounding it is the root."
e19. W103 shadow, L252-253: "W103 descends to the engine's record; it is not a manifold object."
e20. Skip half, L282 and L23-24: (iii). "Every cap is a function of F/q'; the skip half's growth is the record in gear units"; "(ROOT)".
e21. L279-281: (iv) "the counting cap (vacuous, ratio 1.4-2.2)"; and "the merge forest's depth, the record's composition, the corridor and the gear-5 lock refuted as the shadow of the PAD alphabet" (no instance quoted).
e22. L65, L334: (iii). "Parity-blocked: every family is a binary linear prime problem."
e23. L65 shadow, L342-345: (iii). "For m = 1, 2 the union is the pure charge and the answer is the root; for large m ... bounded by nothing structural but small in practice."
e24. L65 Idea 2, L359-364: (iii). "price the disjunction in the literature once, cheaply, and close it ... file the disjunction as parity-blocked at every scale the zone needs; (ii) nothing else."
e25. L40: "no structural floor, the heuristic q^2 / log^2 q scale" for the first twin spoke: (i) data + label.
e26. Reading 1, L370-375: (iii) + (iv). "Every ROOT node here is the engine's record at another rung, read in another coordinate"; "The wall at the ledger is face A because the fuel's only unused property, phase zero at every prime up to Q, has as its only known window-scale consequence a count."
e27. Reading 2, L376-382: "The counterfactual axis is exhausted"; "Neither law is a route; both belong in the valves' parts ledger."

## f. LOOSE ENDS

f1. L63-65: "Mirror closure of the VALVE SET is a which-residues law of the fuel that the ledger never wrote down". (Proposed for filing at L217-221; L382 "both belong in the valves' parts ledger".)
f2. L115-120: "the invariant to look for is one that a twin at scale y transmits to scale y^2"; "Test that would count: a map twin -> twin near the square whose image is non-empty for a STRUCTURAL reason (an always-open neighbour of a square, the way column 0 is always open), which no measurement has suggested."
f3. L139-142 (b) first test: "the longest run of consecutive prime-led charges all burnt, per turn, against the geometric prediction". Not run in this document.
f4. L190-193 (d) first test: "the maximum over turns of the charge-count walk between consecutive twins, per turn". Not run.
f5. (a)(i) L200-204: "State and file the descent as a one-line theorem: P_m(Q) > 0 whenever F(sqrt((m + 1)Q)) < W(sqrt((m + 1)Q))/(m + 1)"; "a target for the certified ladder, not a route."
f6. (a)(ii) L205-209: "The twin-to-twin map ... Reopens the exhaust."
f7. (b)(i) L210-211: "The burnt-run law on the prime-led charges ... Reopens the valves as a one-class object on the primes."
f8. (b)(ii) L212-216: "The disjunction as the sieve's object".
f9. (c)(i) L217-221: "Add to the valve laws, as exact laws of the REAL valve set: balance ... and mirror closure of the inventory".
f10. (c)(ii) L222-229: "The fuel-side covering reach R(q, Q) ...: measure it fully ... and its growth with Q"; "a third column of the jacobsthal_check.md table, real <= this <= free class".
f11. (d)(i)-(ii) L230-234: charge-count walk per turn; engine's layered walk on the column-port charges; "the finding would be the first turn at which a layer hops three times".
f12. W103 Untouched (L243-246): "the record's LOCATION (1.35-2.63 Q, the bottom stratum, sticky across Q), and the reason it is the bottom stratum: the onset law."
f13. W103 (L253-255): "the window's longest opening gap, F_W(y) <= F(y), which no branch has measured as its own object at the rungs where F is known."
f14. W103 Idea 1 (L257-264): "the window record F_W(y) against the period record F(y)"; "Reopens the engine (its window record as a part)."
f15. W103 Idea 2 (L265-270): "the record's onset reading"; "Reopens the valves (the onset law as the record's cause)."
f16. Skip half Untouched (L283-285): "the pullback with ALL gears (only 5, 7, 11, 13 were used), the cover half of the skip words at m41-m47, and whether the arc floor ... has a pullback analogue."
f17. Skip half Idea 1 (L306-314): "Omega with all gears, and its law"; "coherence was measured worthless for F (branch 6) and for K (W3) and never for Omega."
f18. Skip half Idea 2 (L315-325): "records are made where the old machine is richest along the new gear's stride"; "a formula for the record's position at the new gear (thin place 3 in a new coordinate ...)".
f19. L65 Untouched (L334-336): "the disjunction as an object of the valves ..., and the record's stratum".
f20. L65 Idea 1 (L349-358): "the disjunction's covering form"; "the question is how the factor behaves with m."
f21. L65 Idea 2 (L359-364): "record the best known short-interval exponent for 'p + 2 = P_2' (a harvester line)".
f22. Reading 3 (L383-392): "the pullback's coherent separations are the only untested place where the real one-third separation could matter (measured worthless for F and K, never measured for Omega)."
f23. Brief to launch (L394-410): "Open 'the rich half of the record'" with pre-registrations P1 (Omega^{full}(n) falls below the corridor value first at n_0(q') <= 12), P2 ("the sharpened cap is tight at at least five of nine rungs"), P3 ("the record stretch sits at a richest translate at every rung from m23 on"). No result in this document.
f24. L202-203: rungs "<= sqrt(2 x 10^5) = 447, where SAT lower bounds exist but no upper bound".

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L52-54: "The laws never use primality; they hold for any set of odd integers above Q coprime to q#. The counterfactual F has no internal pairs at distance 2, so P_m = 0 while every law holds." Stopped there (V2).
g2. L55-58: "every element is 1 mod 3, i.e. 1 mod 6, so as a lower member it is always the left partner of a number divisible by 3 (port 1) and never enters the column port (n = 5 mod 6) ... The primes occupy both teeth of every engine gear at equal rates."
g3. L59-65: "A family (s, s') exists in F iff s' = s + 2 (mod 3) (from sP + 2 = s'P' with P, P' = 1 mod 3), so (s, s') and (s', s) are never both present (4 = 0 mod 3 is false)"; real set: "the mirror n -> -n - 2 carries R(s, s') onto R(s', s)".
g4. L66-71: "a two-class number-gear at distance 2 is an anti-domino: it strikes every column mod 3 ({0, 2} on n and on n + 2 covers all three classes), so it empties the pure charge on its own. The primes are the open set of a sieve with ONE class per gear on the number line (the multiples), and one number-class is what makes every gear a domino {x, x + 2} in pair coordinates".
g5. L72-76: "the exhaust is the open set, on the quiet zone, of the one-tooth zero-phase sieve of the whole stack below it (S3, the exhaust cap: open iff prime). So the pure charge of tier k is the twin gears of tier k + 1, and the valve laws are blind to the fact that the fuel is an OPEN SET at all."
g6. L77-87: "(i), (ii) and (iii) are each necessary and jointly insufficient ... By CRT a free manifold phase vector is a translate of the real one by a multiple of q#, so 'the free-phase manifold adversary empties the whole zone (Q, Q^2]' is 'some translate of the window of {5..Q} is fully blocked', i.e. F({5..Q}) >= W(Q)". Stopped at L83: "the root at rung Q, in the exhaust's coordinate."
g7. L88-96: "its sieve has phase zero at every gear (each prime strikes its own multiples), which is the only sieve whose struck set is closed under multiplication, which is what the exhaust cap's proof uses (n = pm forces a small factor)." Stopped at L95-96: "whose only known consequence at the window scale is a count."
g8. L104-114: "a column above Q is blocked under all primes iff blocked under {5..sqrt(6k + 1)}, so turn m of Q ... is the top slice of the window of the machine y_m = sqrt((m + 1)Q), of relative length 1/(m + 1). Hence: P_1(Q) > 0 iff the machine {5..sqrt(2Q)} has an opening in the TOP HALF of its window". Stopped at L109-114: "The descent spends the slack as 1/(m + 1): ... turn m >= 4 over-asks (face E), and the base case is the certified ladder ... no descent closes on the twin gears alone because tier k + 1's full gear set, not its twin pairs, decides zone k + 1."
g9. L122-130: "two dominoes intersect iff the primes are twins ...; no three pairwise intersect ... The engine acts on the prime-led charges with ONE tooth: P goes to a burnt family iff P = -2 (mod p) for some engine gear ... So THE PURE CHARGE IS THE OPEN SET OF A ONE-CLASS SIEVE ON THE PRIME SEQUENCE". Stopped at L131-139: "Chen's setting (P_2, not P_1, by parity)"; "on the SUBSEQUENCE of primes the classes -2 mod p of consecutive primes carry no constraint (a burnt run of prime-led charges is unbounded at the density's geometric rate)."
g10. L155-158: "An intrinsic set (a condition on n's own factorisation and residue) with no pairs at distance 2 must couple n to n + 2 exactly, and the only exact coupling between n and n + 2 is congruential, which forces one-sidedness on some gear." Stopped at L164-166: "'intrinsic + balanced + one-tooth + phase zero' is the list, and the first three are exactly what the free-phase manifold adversary has, so phase zero at the window scale is the whole difference."
g11. L169-171: "on the zone the fuel is the set of irreducibles of that monoid, vacuously since products of two fuels exceed Q^2".
g12. L172-177: "dropping gears enlarges the fuel and the pure charge is monotone in the fuel, so the real fuel is the MINIMAL zero-phase fuel and the statement is the root." Stopped there.
g13. L183-186: "The manifold's hop collapse (L38/L58, chain <= 2) needs g > F_G + 3, a gear larger than the record of the machine it joins; every engine gear is smaller than the manifold's record by two orders ..., so the valves' walk is in the loaded regime and cannot collapse."
g14. L186-190: "in turns 1 and 2 the only burnt charges are ember charges, at most 2 E_m, so the walk from a twin in charge units is at most 1 + 2 E_m (V1)". Holds for turns 1 and 2 only; L192 "expected unbounded from turn 3".
g15. L194-197: "the double hop rule (lower gap = 0 or +-d_g mod g) is a statement about consecutive lower openings, and on a subsequence the gaps are unconstrained, so the chain depth per layer inherits no cap."
g16. L242-246: "The record is a twin gap: the engine enters through the embers alone, and the twin primes are the same for every engine"; "The record sits where the charge set is the pure charge alone, which is the thinnest the zone ever is."
g17. L247-253: "by Theorem (E) the twins there are the openings of the engine {5..sqrt(3Q)} in its window; consecutive twins are consecutive openings (S3), so every twin gap in (Q, 3Q] is at most F({5..sqrt(3Q)}) columns." Stopped at L252-253: "W103 descends to the engine's record; it is not a manifold object."
g18. L286-304: "a realised word is a pair of opening sets of the PULLBACK MACHINE M^{(q')} ... in T + 1 consecutive multipliers. So the cap on L is the RICH-INTERVAL FUNCTION of a family member"; "a gear >= 2n + 1 can be phased off any window of n multipliers, so only the gears <= 2n decide it"; "the record of M + q' is the longest stretch of M all of whose openings lie on q'-teeth, i.e. a poor interval of M whose few openings are a rich pullback interval." Development stops at the brief to launch (L394-410, not run in this document); the branch's stated failure is L282 "Every cap is a function of F/q'".
g19. L337-347: "The record is made where the disjunction is shortest ... For m = 1, 2 the union is the pure charge and the answer is the root ... the record is at the bottom because the descent's slack is 1/(m + 1) and the bottom is m = 1."
g20. L404-405 (pre-registration P1): "a gear can be phased off an n-window only if both its teeth fit in the complementary g - n residues".

---

# 5. research/proof/dead_branches_reopened_4.md (lines 1-447, read in full)

Fourth pass (lateral lane, 2026-09-10): the unstick protocol with the shadow step over "the step at the core". "Thinking and small spot checks only" (L6-7); "No tree or index edits; nothing committed" (L7-8).

## a. OBJECTS

a1. Section, slot, stretch, L, t (L10-13): "A section [c, c') of a chain, c' the square of the first prime at or above c; the machines below the cut c strike the section; a SLOT is (n, n + 2), n = 5 mod 6; a STRETCH is L consecutive slots; L is the section's record (the longest twin-free stretch), and t = 6L + 1."
a2. Core and tail (L13-14): "The CORE is the primes in [5, t], the TAIL the primes in (t, c); a tail gear has at most one multiple among the 6L numbers a stretch spans."
a3. Core-free, core-open, K (L14-16): "A member is CORE-FREE if no core gear divides it; a slot is CORE-OPEN if both members are core-free; K is the number of core-open slots of a stretch (the core's leftover)."
a4. Depth (L16): "The DEPTH of a number n in the core is u = ln n / ln t."
a5. Survivors and S (L16-18): "The core's SURVIVORS are its core-free numbers; below t^2 they are the primes ...; S = the primes in (t, t^2)."
a6. Charge, air, fuel, families at the core (L18-21): "a composite core-free member P1 P2 is a CHARGE with AIR P1 (the smaller factor, a tail gear) and FUEL P2 (the larger); its family is (P1, 1) when the partner is prime, (P1, P1') when both members are composite; the pure charge (1, 1) is a twin."
a7. The blocker (L25-28): "The step at the core is that among a stretch's leftover slots, whose members are P or P1 P2 with all primes above t, at least one is PP; the size K of the leftover set is an extreme value of a count with no structural excess (S13); the TYPE of the leftover members (P against P1 P2) is what decides, and a sign-sensitive count cannot separate them (parity)."
a8. The exact finish (L179-181): "on a stretch of L slots with K > 0 core-open slots, at least one is a twin; equivalently, the tail cannot strike every core-open slot of any stretch as long as the section's record."
a9. The independent-slot prediction, starts against runs (L119-121, L168-171): "predicted twin-free starts (sum over starts of (1 - p_bin)^K)"; "twin-free RUNS (twin gaps >= L')"; "a twin gap of L + r slots contributes r + 1 starts".
a10. The second-order hand-up (L202-209): "The hand-up ... says a section's survivors become the next machine's gears; ... between depth 2 and 3 the core's survivors S strike the core's open set at the products of two of them, S.S, and nowhere else".
a11. S.S on the stretch (L211-214): "the products of two of the core's survivors cannot meet every core-open slot of a stretch as long as the section's record"; "The object is S.S restricted to the stretch, with S the primes in (t, t^2)".
a12. The tail as an engine (L229-232): "The tail T = primes in (t, c) as an engine acting on the core's open set on the stretch".
a13. The pairing graph (L267-270): "Vertices the core-free numbers of the stretch, an edge between two at distance 2 ... the graph is a matching of K disjoint edges".
a14. The Omega-census (L289-290, L311-313): "The census of core-free members by number of prime factors Omega"; "the step at the core in general is 'among the core-open slots of a stretch, whose members are t-rough with Omega <= floor(u), at least one has both members at Omega = 1'."
a15. The mirror at the core (L332): "The mirror n -> -n - 2 mod P_core swaps the two teeth of every core gear".
a16. S15, the depth law (L343-346): "A core-open slot (n, n + 2) with n + 2 < t^2 is a twin."
a17. S16, the tail-empty dichotomy (L351-354): "the tail is empty (no prime in (t, c)) iff every core-free member of the section is prime".
a18. R(t) (L354, L367-369): "the core's own composite record (S12: R(t) >= L)".
a19. The brief "the leftover at depth u" (L431-447).

## b. EXACT LAWS (with stated status)

b1. L17-18: below t^2 the core's survivors "are the primes (the exhaust cap, kernel CoreLeftover.twin_of_rough)".
b2. L59-60: "In every section the top c' is below t^3 (members are P or P1 P2, the two-prime lemma, kernel CoreLeftover.primeOrSemiprime_of_rough_lt_cube)."
b3. Table 1, L42-56: 13 computed record stretches (bases 3, 5, 7, 11, 13, 17, 19, 23, 31) with L, t, core, tail, record position, depth, K at record, PP / P+C / C+C; e.g. base 3 [16129, 260,467,321): L = 579, t = 3475, tail 1,390, record at 255,949,955, depth 2.37, K = 12, 0/9/3; base 7 [2809, 7,946,761): L = 254, K = 1, 0/1/0 (measured).
b4. Table 2, L62-86: "All 15 airs distinct, all 15 fuels distinct, all 30 prime factors distinct; every fuel in (16129, 65,111), i.e. a prime of the section itself ..., and every fuel below t^2 = 12,075,625"; "Base 7's single composite 4,871,171 = 2039 x 2389 has its fuel in the tail"; "12 core-open slots, 15 composites, 12 of 12 slots hold a composite, 3 hold two (the C+C slots): loose by 3."
b5. Table 3, L88-100: prime share and PP share by depth bin, "1.0000" in bins 0-7 (depth 1.19-1.98), then 0.9647/0.9310, 0.8887/0.7890, 0.8277/0.6860, 0.7782/0.6050; predicted twin-free stretches 0.00, 0.00, 0.15, 5.52, 24.58 against actual 0, 0, 0, 0, 1; base 7 "predicted twin-free stretches 1.07 + 34.01, actual 1".
b6. Table 4 Test 1, L104-117: PP among K leftovers against Binomial(K, p), K = 8..16 on base 3 (p = 0.6050), K = 3, 5 on base 7 (p = 0.8276) (measured).
b7. Table 4 Test 2, L119-136: runs observed / predicted at L' = 144..579: 30,237 / 29,004; 8,951 / 8,661; 806 / 809; 102 / 76; 29 / 23; 8 / 7.8; 2 / 2.3; 1 / 1.1; 1 / 0.72; starts at L: 30.3 predicted, 1 observed (measured).
b8. L140-143: base 3 section 4: "K 20.4 +- 4.0 (record 12, -2.1 sd); PP (twins per stretch) 13.7 +- 3.85 (record 0, -3.56 sd)"; composites "41.8 +- 16.2 (record 59, +1.1 sd)"; "7.39 +- 3.95 (record 15, +1.9 sd)".
b9. L143-144: "Of all 3,130,924 composite core-free members of the section, 553,795 (17.7%) sit in core-open slots (base 7: 6,256 of 33,456, 18.7%)."
b10. L145-147: "the tail's strikes on core-free numbers coincide with the composite core-free members at every one of the 43,407,953 starts (identity, both sections)."
b11. L147-148: "P(PP = 0 | K = 12) over the whole section: 1 of 456,049 starts against 0.67 by independent slots at the section's PP share 0.674."
b12. L152-155 (N12; kernel CoreLeftover.twin_of_rough, twin_of_not_blocked): "Below t^2 every core-open slot is a twin: ... exactly 1.0000 in every bin below depth 2 (8 of 12 bins on base 3, 6 of 8 on base 7)".
b13. L156-159 (N13): "The tail is empty in 11 of 13 computed sections, and in each the whole section lies below depth 2 ... and the record has K = 0. The two sections with a tail have their records at depth 2.10 and 2.37 with K = 1 and 12. The depth of the base-3 chain's record grows along the chain: 1.35-1.42, 1.69, 2.37."
b14. L160-162 (N14): "In a stretch of 6L numbers every prime above 6L has at most one multiple, so the airs of a stretch's charges are distinct, the fuels are distinct, and no factor is shared: 30 of 30 at the record."
b15. L163-167 (N15): "The types of a stretch's leftover slots are independent to the binomial ... The exact finish is not rarer than independence predicts." (measured)
b16. L168-173 (N16): "The independent-slot model's 30.3 twin-free STARTS against 1 at L is a start count, not an event count"; "37 of the 48 observed PP = 1 starts at K = 8 .. 16 sit at K = 12".
b17. L183-187: "supply never binds, 100% and 99.95% of stretches have T >= K"; "an extreme value, z in [4.2, 4.7], the same for real phases, random phases and integer sets; min K_L = 0 iff R(6L + 1) >= L"; "the type census (section 7: 0 / 9 / 3 against 13.9 / 5.6 / 0.7)".
b18. L205-208: "a tail strike on a core-free number is P1 P2 with P2 prime, since P1 P2 P3 > t^3 > c'".
b19. L215-219: "c < t^2 in every computed section"; fuels "all 15 below t^2 at the record"; "every record so far sits" near the top "(255.9 M of 260.5 M; 4.87 M of 7.95 M)"; "the fuel is above n / p_k > c and so is a gear of the section's OWN machine (15 of 15)."
b20. L233-237: the valves' laws read at the core: IMPRINT, ONSET ("opens at P1 x nextprime(t) > t^2, so no family is open below depth 2 (this IS the depth law, N12)"), PORT, INVENTORY, EMBER ("base 7's 2039 x 2389; 0 of 15 on base 3").
b21. L268-270: "a number coprime to 6 lies in exactly one slot ..., so the graph is a matching of K disjoint edges and the minimum vertex cover by composites is K" ("Fact (two lines)").
b22. L290-291: "the signed census cancels (phase_zero.md: 0.1% against a pure share of 8.2%)."
b23. L291-296: P1 P2 members per stretch "at most min(#tail, 2L) = 1,158 on base 3; measured max 87 (mean 41.8, record 59), and in core-open slots max 28 (mean 7.39, record 15). The bound is a factor 13 above the maximum ever attained".
b24. L299-301: prime share by depth "1.000, 0.965, 0.889, 0.828, 0.778 across the base-3 bins (the Buchstab profile of rough numbers at 2 < u < 3; prior art, one line)".
b25. L306-308: "579 slots at 2.6 x 10^8 is 9.3 x ln^2 c'"; next base-3 link depth "about 4".
b26. L325-328: expectation of the P1 P2 count "is about 42 on base 3 (measured 41.8)".
b27. L338-341: set algebra "(exact, verified at every start of both sections) ... 43,407,953 + 1,323,738 starts, 0 exceptions"; "twin-free iff S.S meets every core-open slot."
b28. L343-349: S15 "(THE DEPTH LAW, slot form; proved; kernel CoreLeftover.twin_of_rough / twin_of_not_blocked, round 40)"; "Verified. Table 3 ...; every K = 0 record at depth <= 1.95".
b29. L351-364: S16 "(THE TAIL-EMPTY DICHOTOMY; proved)"; converse "with its exact hypothesis" (a tail gear in [c / nextprime(t), c)); "Verified. 11 of 11 tail-empty sections have K = 0 at the record and no composite core-free member anywhere".
b30. L366-375: "Consequence (the location of the step)": tail-empty sections are "the composite record statement of the core"; sections with a tail need S.S; "L grows like ln^2 c' while c grows like c'^(1/2)".
b31. L391-402: scorecard: (a) held twice; (b) "refuted: loose by 3"; (c) held twice; (d) held twice; coordinator's lead "refuted (N15, N16)".

## c. UNEXPLAINED REGULARITIES

c1. L218 and Table 1 (L44-56): "near the top of a section, where every record so far sits (255.9 M of 260.5 M; 4.87 M of 7.95 M)"; in all 13 rows the record's depth is at or near the section's top depth. No mechanism given.
c2. L184-185: K at the record is "an extreme value, z in [4.2, 4.7], the same for real phases, random phases and integer sets".
c3. L163-167 (N15): types binomial given K and runs on the independent-slot prediction "at every length from L/4 to L"; stated as independence, no mechanism.
c4. L143-144: share of composite core-free members sitting in core-open slots 17.7% (base 3) and 18.7% (base 7).
c5. L306-308: "579 slots at 2.6 x 10^8 is 9.3 x ln^2 c'" ("the ln^2 scaling of twin gaps").
c6. L183-184: "supply never binds, 100% and 99.95% of stretches have T >= K".
c7. Table 4 Test 1 (L109-113): at K = 8, 10, 14, 16 the PP = 0 and PP = 1 cells are 0 / 3.0, 0 / 37.3; 0 / 3.6, 11 / 54.9; 0 / 1.2, 0 / 25.3; 0 / 0.4, 0 / 10.1 (observed below binomial), and at K = 12 they are 1 / 2.4, 37 / 43.6. L171-173 reads the K = 12 concentration as "the same start-clustering, not a structure".

## d. OWNER'S WORDS

none attributed to the owner. (The document tests a "coordinator's lead", L102 and L402: "the exact finish is about 40 times rarer than independence predicts"; verdict L402 "refuted (N15, N16)".)

## e. CLOSINGS

e1. L25-28 the blocker: (iii) + (iv). "the size K of the leftover set is an extreme value of a count with no structural excess (S13) ... a sign-sensitive count cannot separate them (parity)."
e2. L186: "the covering structure (withdrawn: strikes were counted, not leftovers)". Withdrawn with a reason.
e3. L191-198 "Failure, precisely": (iv) with data. "Every measured quantity of the leftover is a count that behaves as an independent count ... 0.72 such events were expected: a coincidence of independent placements, in the count's own terms, with no rarity beyond independence."
e4. L237-240 (a) the valves' laws at the core: (i)/(ii) by transfer of the counterfactual. "none of these laws uses that S is the prime set; replace the fuels by any set of t-rough numbers above t with no two at distance 2 from a core-free number and every law holds with PP = 0. Nothing forces the pure charge from the laws."
e5. L242-245 (a) shared-air structure: (ii) + (i). "each prime above 6L has at most one multiple in the stretch, so airs, fuels and all 30 factors are distinct. There is no shared-air structure to find".
e6. L257-258 (a)(i): (iv), conditional. "whose content is a count unless the bottom primes' residues mod the tail gears carry a law."
e7. L259-263 (a)(ii): closed on expectation, not run. "it will match the independent prediction too ... closes (a) as a route with one number; not opened unless someone claims S's primality matters to the finish."
e8. L270-272 (b) the cover as a graph: (ii) + (i). "12 edges, 15 composites, 12 of 12 covered, 3 spare (the C+C slots): loose by 3 ... There is no graph structure to use; the cover question is K independent one-slot questions, which is N15."
e9. L280-281 (b)(i): expectation. "the expected result is the independent rate 0.74 / 20.4 per slot."
e10. L282-285 (b)(ii): closed on expectation. "with the same independent answer expected. Noted; not a lever."
e11. L295-296 (c) the composite count as constraint: (i). "The bound is a factor 13 above the maximum ever attained: the composites are not the constraint".
e12. L299-301: (iii). "(the Buchstab profile of rough numbers at 2 < u < 3; prior art, one line)".
e13. L309-311 (c) the sign: reason. "The sign-count does not separate the types because it cannot see Omega at all above depth 3, not because P and P1 P2 have opposite signs."
e14. L325-328 (c)(ii): (iv). "A formula for a count; filed with the bound. Not a route."
e15. L332-336 (d) the mirror: reason from construction. "the mirror says nothing about which members are prime. Not forcing."
e16. L402 coordinator's lead: (i). "refuted (N15, N16): the 30.3 against 1 is starts against one run; runs 0.72 against 1; PP given K binomial at every K tested".
e17. L412-415 Reading 1: (iv). "Its count side is fully independent (N15) ... ROOT in the count; what is not a count in it is the depth (S15, S16) and the fuel's identity (Table 2)."
e18. L423-429 Reading 3: "What died here ... The coordinator's '40 times rarer' lead: dead, by the run count (N16) ... The cover as a graph: dead, a matching. Shared-air structure: impossible (N14). The composite count as the constraint: dead (factor 13 of slack)."
e19. L443-445 pre-set outcome, not run: "confirmation files the step at the core as ROOT in the (L, u) coordinate with the depth law as its only structure".
e20. L152-155, L199 (N12): (ii) kernel. "below depth 2 no decision exists at all".

## f. LOOSE ENDS

f1. L198-201: "What the measurements left untouched: (i) the depth coordinate as the parameter of the type census ...; (ii) the fuel's identity (Table 2: every fuel of the record is a prime of the section itself); (iii) the general object above depth 3, which no computed section reaches."
f2. L245-247: "What (a) leaves as an object: the fuel set of the record is {18,059, ..., 65,111}, primes of the section's own first 0.03%, and P2 > n / p_k is exact for every charge at the top of a section."
f3. (a)(i) L250-258: "The fuel map ... a connection between the two ends of one section, exact". Not run.
f4. (a)(ii) L259-263: counterfactual fuel one tier down. Not opened.
f5. (b)(i) L275-281: the incidence tail gear -> core-open slot; "a law in it (e.g. C+C slots forced at a rate) would be new". Not run.
f6. (b)(ii) L282-285: distance-4 and distance-6 edges, "the same question for other constellations". "Noted; not a lever."
f7. (c)(i) L316-324: "Measure the general object now, without the chain"; "Result that counts: a dependence on L' or on the section at fixed u (a trace of the construction beyond depth), or a run count off the independent prediction at depth > 3." Not run.
f8. (d)(i) L378-382: "The depth law along the chain as a law in the part's intrinsic parameters (L, u) ... Reopens the core's record R(t) as a function of position, which S12 stated at the section only."
f9. (d)(ii) L383-387: "S16's converse with its exact hypothesis ... and S15's slot form are kernel-ready one-liners on top of CoreLeftover; S16 forward is a Formalist item of a few lines."
f10. L218: records sit near the top of every computed section; not followed as its own question.
f11. L374-375: "the record's depth grows without bound along the chain (N13; about 4 at the next base-3 link)"; the next link is not computed.
f12. L428-429: "whatever is not a count in the step at the core is in the depth and in the identity of the fuels, or it is nowhere in this coordinate."
f13. Brief to launch, L431-447: "Open 'the leftover at depth u'" with pre-registrations P1 ("the PP share depends on u alone"), P2 ("the twin-free run count follows the independent prediction at every (L', u) including u > 3"), P3 ("at u > 3 the PP share continues the profile ... smoothly (Buchstab), with no step at u = 3"). No result in this document.

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L13-14 and L160-162 (N14): "In a stretch of 6L numbers every prime above 6L has at most one multiple, so the airs of a stretch's charges are distinct, the fuels are distinct, and no factor is shared ... No shared-air structure can exist on a stretch." Stopped there.
g2. L343-347 (S15): "A core-open slot (n, n + 2) with n + 2 < t^2 is a twin. Hence a twin-free stretch of L slots with K > 0 core-open slots has a composite core-free member m, m >= nextprime(t)^2 > t^2 ... Proof. A t-rough composite has two prime factors > t, so exceeds t^2." Proved; stops at depth 2 (L205 "that is why no decision exists there").
g3. L59-60: "In every section the top c' is below t^3 (members are P or P1 P2, the two-prime lemma ...)". Holds in the computed sections; L308-309 the next base-3 link is at depth about 4.
g4. L168-171 (N16): "a twin gap of L + r slots contributes r + 1 starts, the record gap contributes exactly one because L is its length by definition, and the run count ... is the event count."
g5. L202-212: "below depth 2 of a core its survivors are exactly the primes and their only strikes on the core's open set are home strikes ...; between depth 2 and 3 the core's survivors S strike the core's open set at the products of two of them, S.S, and nowhere else (... since P1 P2 P3 > t^3 > c'). So the P-against-P1 P2 decision is 'is this core-free number a survivor or a product of two lower survivors'". Stopped at L412-415: "Its count side is fully independent (N15) ... ROOT in the count".
g6. L214-221: "the airs are core survivors in (t, c) (the tail; c < t^2 in every computed section, so the tail is the core's survivor set there by the exhaust cap); the fuels are core survivors in (t, c'/t) ...; near the top of a section ... the fuel is above n / p_k > c and so is a gear of the section's OWN machine (15 of 15). The composite that kills a core-open slot at the top of section k + 1 is (a gear of machine k) x (a gear of machine k + 1 from the bottom of the section)." Stopped at L257-258: "whose content is a count unless the bottom primes' residues mod the tail gears carry a law."
g7. L230-231: "P1 <= sqrt(n) < p_k, so the smaller factor is always a tail gear".
g8. L233-240: "ONSET, family (P1, .) opens at P1 x nextprime(t) > t^2, so no family is open below depth 2 (this IS the depth law, N12)"; "none of these laws uses that S is the prime set ... Nothing forces the pure charge from the laws." Stopped at L240.
g9. L268-272: "a number coprime to 6 lies in exactly one slot (5 mod 6 as lower, 1 mod 6 as upper), so the graph is a matching of K disjoint edges and the minimum vertex cover by composites is K, one per slot ... There is no graph structure to use". Stopped at L272.
g10. L291-296: "each tail gear has at most one multiple in the stretch, so the count is at most ... min(#tail, 2L) = 1,158". Stopped at L295-296: "a factor 13 above the maximum ever attained: the composites are not the constraint".
g11. L305-313: "at the next link ... core-free members then have Omega up to 4, and P1 P2 P3 has the SAME Liouville sign as P. The sign-count does not separate the types because it cannot see Omega at all above depth 3".
g12. L332-336: "The mirror n -> -n - 2 mod P_core swaps the two teeth of every core gear, so the core-open slot pattern is mirror-symmetric on its period ...; but the mirror image of the section [c, c') is the stretch [-c', -c) mod P_core, outside the section, and the tail's period is not P_core: the mirror says nothing about which members are prime. Not forcing." Stopped at L335-336.
g13. L338-341: "leftover twin-free slots = core-open slots minus tail-struck slots; tail strikes on core-free numbers = composite core-free numbers = S.S on the stretch ...; so twin-free iff S.S meets every core-open slot."
g14. L351-361 (S16): "A composite core-free member is P1 P2 with t < P1 <= sqrt(n) < p_k ...; if there is no prime in (t, c) there is none in (t, p_k) either ..., so P1 cannot exist"; converse: "A tail gear P1 in [c / nextprime(t), c) gives the composite core-free member P1 x nextprime(t) inside [c, c')". Proved.
g15. L366-375: "For a section whose record has 6L + 1 above the last prime below c (S16), the step at that link is exactly the composite record statement of the core ... For a section whose record has 6L + 1 < c (... every larger section, since L grows like ln^2 c' while c grows like c'^(1/2)), the whole section lies above depth 2 of the core ..., K > 0 is possible, and twin-free needs S.S". Stopped at L373: "the step needs the products of survivors."
g16. L439: "a t'-rough number below t'^3 has Omega <= 2" (pre-registration P1, "kernel-shaped").

---

# 6. research/proof/tree_review.md (lines 1-591, read in full)

Whole-tree review by a Reviewer lane, 2026-09-11. Mandate (L3-6): "audit every node's verdict against its document, reconcile results across branches, list the promising leads not fully tested, and state whether anything already on record implies the step at any link of the stack. Reading, cross-referencing and two spot checks only ... Nothing here is committed; the tree and the novel index are not edited."

## a. OBJECTS

a1. The stack vocabulary (L17-22): "cuts c_1 = base, c_{k+1} = p_k^2 with p_k the first prime at or above c_k; section k+1 = [p_k^2, p_{k+1}^2); the composite machine acting on section k+1 is the set of primes below p_{k+1} ... Write Q = p_{k+1} for the cut's root, L for the section's composite record in slots, B = 6L + 1 for the core's top, so core = primes in [5, B] and tail = primes in (B, Q)."
a2. Theorem (E), corrected (L34-38): "the true form needs 6k + 1 < q'^2".
a3. The step at link k (L195-205): "step at link k <=> [window statement at rung y = p_{k+1}] or [(p_{k+1}, p_{k+1} + 2) is twin]"; "the step at link k is the window statement at rung q in its prefix form (an opening of {5..q} in (q/6, W(q)])".
a4. The straddling run and straddling condition (L219-225): "The straddling run of E8 (the run of {5..q'} through W(q)) is the twin-free run across the cut, joining the last twin of section k+1 to the first twin of section k+2"; "t_1 - t_0 >= q' + 6 implies t_1 - t_0 <= (t_0 + 7)/4.625 + 6".
a5. E6, E7, E8 (L235-240): "E6 says the new gear q' newly blocks at most two columns of [1, W(q)] (the twin column d_0(M), the square column)"; "E7 (prefix inheritance) says every maximal run of {5..q'} strictly inside [1, W(q) - 1] is a run of {5..q}".
a6. H_4.625 and tau (L245-248): "H_4.625(q') follows from H_4.625(q) plus the straddling condition at q'"; "top-run share tau".
a7. The window function (L257-259): "c^{(s)}_n(x) = #{ 0 <= j < n : x + j s is open under G }", with three names: the core's leftover K_L(x) = c^{(1)}_L(x) (L263); W101's two windows (L264-267); the rich-interval function Omega_{M^{(q')}}(n) = max_x c^{(q')}_n(x) (L268-271).
a8. The attainment identity (L276-279): "c^{(1)}_S(x) >= c^{(q')}_{T_1}(x_1) + c^{(q')}_{T_2}(x_2) ..., with equality iff q' strikes every opening of M in the stretch, and F(M + q') is the largest S admitting equality at some phase."
a9. Ember-type and fuel-type finishes (L293-298): "ember-type: P_2 < Q, the member is Q-smooth ...; exists only above B^2"; "fuel-type: P_2 > Q, the member is a charge s P with air s = P_1 (a single tail prime) and fuel P_2".
a10. The three strata of a section (L307-309): "none on [c, B^2), embers only on [B^2, B Q), embers and charges above B Q".
a11. The loaded record rule at fixed phases (L326-335): "the rule's only non-trivial direction at a fixed phase vector is cost_le_tail_of_coverable".
a12. The island witness's four classes (L339-341): "the offsets gears 5 and 7 cannot strike relative to a square".
a13. Phi = B_{L+1} and the order law (L352-359, L438-441): "Phi bounds the PERIOD record F(M + q') of the next engine from the depth-(L+1) table of M".
a14. The pad cap E1 (L363-364): "the legal word of ONE added gear over its small alphabet has length at most 8".
a15. The piece law W86 (L370-371): "a gear above L + 1 contributes at most one domino".
a16. W103's record against the composite record (L387-394): "W103's record is the longest CHARGE-FREE run"; "The composite record of a section ... is the longest TWIN-FREE run in [p_k^2, p_{k+1}^2)".
a17. proofs/CoreLeftover.lean (L405-412): S11 rigidity, the two-prime lemma, the depth lemma, S12 the crossing, the section identity.
a18. The untested list U1-U10 (L423-515).
a19. The smallest missing lemma (L556-558): "For every cut c = p_k^2 and its root Q = p_{k+1}: the primes below Q, striking their multiples, leave no run of (Q^2 - c)/6 consecutive struck slots beginning in [c, Q^2)."
a20. W32's first-hit record (L465-467): "F_range(N) = max{d : W/c(d) <= N} - 1".

## b. EXACT LAWS (with stated status)

b1. L34-37: Theorem (E) "is false outside the prefix (refuting instance q = 5, k = 8 in the kernel, E_needs_prefix)"; "column 8 = (47, 49): open under {5}, blocked under {5, 7} since 49 = 7^2".
b2. L50-51: node 4.i: "branching is bounded and bounds nothing (J_max x max piece fraction = 2.4, 2.0, 3.5 at m23, m29, m31)."
b3. L55-58: the pinned letter "F(M) <= a_L + r(a_L) <= F(M) + 3 at 8 of 8 rungs ... confirmed OUT OF SAMPLE at 31 -> 37"; "HALF REFUTED out of sample: at 37 -> 41 ... r(14) = 63, so a_L + r(a_L) = 77 against F = 88; the lower half fails by 11".
b4. L63-64: R4.d.i.a: "The witness = blind classes (proved) + ordinary density (a count)."
b5. L89-92: human.md: "The records F(M) = 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at q = 7..59 are exact"; docs/novel/README.md: "161 <= F(59) <= 178 with the lower bound an exhibited machine-53 window" (two documents disagree, M9).
b6. L122: "band [15, 36] at 29 -> 31 passes by complete enumeration".
b7. L123: Delta_J "measured in [-3, +4] to m41"; family "eps in [-21, +15]".
b8. L124: "N(v) <= F_2 (v >= 6), exceptionless to m31, mechanism proved (glue), law unproved; the J-run outer law likewise to m23".
b9. L126: "E1 caps the measured half, the skip half is ROOT; the theorem B_{L+1} <= F + q' is the single named lemma whose proof gives the budget at every rung" (unproved lemma).
b10. L127: short-letter row "stands (LP-duality certificates)".
b11. L136: manifold "census, record rule, walk and exhaust laws are in the kernel".
b12. L155-157: S14: "the real section's core leftover density is 6% below the CRT product at L*, 14% at L = 2000, rising with u."
b13. L164-165: "rich_half's E4 then proved the arc floor for ANY separations with arcs >= 2".
b14. L178: "the Q*_J peak sits at J <= 4 at all five rungs"; "the binding term is always the deepest fusion J = J_max (7 of 7)".
b15. L195-205: the correspondence step at link k <=> window statement at rung p_{k+1} or twin at p_{k+1} (derived here; uses "the kernel's open_iff_twin").
b16. L209-210: "The composite record on section k+1 is at most F({5..q}) ... So wherever F is certified the step is proved".
b17. L221-222: "the first twin above the cut, offset below the top gear's long arc, 0 exceptions to q = 10^7" (measured).
b18. L223-232: "straddling condition at rung p_{k+1} => step at link k+1, and not conversely"; "it is the step at the next link with a 21.6% margin condition added."
b19. L245-253: "(1 - tau) W >= 4.625 (tau W + L_1 + 1), which holds whenever tau <= 0.0833 and L_1 <= (2q' + 1)/3 for every q' >= 41"; "tau is measured only to 19,997".
b20. L261-283: the window-function identity ("exactly"): K_L(x) = c^{(1)}_L(x); W101's K_L(x) = c^{(2)}_{ceil(L/2)}(x) + c^{(2)}_{floor(L/2)}(x + 1); Omega = max_x c^{(q')}_n(x).
b21. L287-291: "B^3/Q^2 = 1.6 x 10^2 on base 3, 4.4 x 10^2 on base 7"; two-prime lemma "(round 40, primeOrSemiprime_of_rough_lt_cube)".
b22. L300-301: "Below B^2 the tail is silent on B-rough numbers, so every core-leftover slot is a twin: this is the round-40 kernel's section identity (leftover_eq_card_twins)".
b23. L302-306 (spot check): base-7 section, "54,183 core-leftover slots, types PP / P+C / C+C = 48,249 / 5,612 / 322; first ember-type finish at height 2,362,333 against the floor B^2 = 2,325,625; first fuel-type finish at 4,315,889 against the floor B Q = 4,298,975; 0 violations of 'fuel-type least factor P_1 <= height / Q' in 3,592 fuel-type finishes; min K_254 by stratum 1 / 2 / 1".
b24. L313-319: base-3 record "0 PP / 9 P+C / 3 C+C against 13.9 / 5.6 / 0.7 on random stretches"; "all twelve finishes at the record are fuel-type"; record above the floors "by a factor 20 ... and 4.6".
b25. L326-333: `cost_le_tail_of_coverable`; "the rule bounds only the free-phase record (25,267 slots against the real 3-leftover minimum at L* = 579)".
b26. L339-347: island witness "(322,186 against 321,052)"; "holds for every INTEGER coprime to 30 above 2849"; "the absolute offset of the free island never exceeds 2,392 columns to q = 200,000".
b27. L358-359: "37 -> 41 (m37 sticks at depth 2, B_2 = 161 > 129, k* predicted 3)".
b28. L364-372: "The section's record run on base 3 is fused by 181 tail gears each striking one slot (12 of them on core leftovers, 169 on core-struck slots)"; "T >= K on 100% of stretches".
b29. L376-381: "12 leftovers covered out of 181 strikes (169 wasted on core-struck slots, waste 93%, against an expectation of 3.75 leftovers covered by 181 uniform strikes on 12 of 579 slots)"; "The twin collision law (shared arc, onset (g + 4)/3)".
b30. L387-399: W103 record "in the bottom stratum (1.35-2.63 Q)"; composite record "base 3: at 2.56 x 10^8 = 0.98 of the section ...; base 23: at 187,913 = 0.64 of the section"; "on the bottom stratum (Q, 3Q] of any cut the two records agree unless an ember splits the twin gap".
b31. L405-412: "proofs/CoreLeftover.lean (green at 1036 jobs, standard axioms, zero sorries, not in defaultTargets)" with S11 rigidity, the two-prime lemma, the depth lemma, S12 the crossing, the section identity (kernel).
b32. L438-441 (U2): "k* = L + 1 at 9 of 9 computable rungs, B_{L+1} <= F + q' at 9 of 9, B_L > F + q' at 7 of 7"; "Phi = B_{L+1} is the only functional of eleven that bounds the next record and is budget-monotone".
b33. L457-459 (U4): "exceptionless to m31 (6.4 billion gaps) and m23 (3.3 million runs), tight once"; "F_2(37) = 90 exact".
b34. L465-467 (U5): W32 "within one unit at 19 of 21 checkpoints on three manifold wheels".
b35. L484 (U7): "776 of 1,226 gears empty 60 turns at Q = 10^4".
b36. L492-494 (U8): "the anchor {5..13} is rigid in every window (proved from the interval discrepancy of 180 re-toothed anchors)".
b37. L510-512 (U10): "the antipode (P +- 1)/2 is open at every machine (kernel, antipode_open)".
b38. L526-539: the step is proved "at exactly three links": base 3 link 1 (q = 7, F = 5, W = 20, record 4); base 5 link 1 (q = 23, 34, 140, 24); base 7 link 1 (q = 47, 118, 468, 27); via h_2 "30 < 112, 366 < 816, 1284 < 2760 in numbers".
b39. L544-545: "the composite record is 1.3 x 10^-5 of the section on base 3" (measured).
b40. L549-550: "the free-class record h_2 at the same gears, exact to p_n = 73, conjectured (Ziller-Morack Conjecture 6) to stay below p_n^2 - p_n".
b41. L553-554: "S12 says min K_L = 0 iff R(B) >= L".

## c. UNEXPLAINED REGULARITIES

c1. L221-222, L450: the first twin above the cut has "offset below the top gear's long arc" ((2q' + 1)/3), "0 exceptions to q = 10^7".
c2. L247-248: "measured top-run share tau <= 0.0833" (to 19,997).
c3. L124, L457-458: N(v) <= F_2 for v >= 6 "exceptionless to m31 (6.4 billion gaps)" and the J-run outer law to m23 "(3.3 million runs), tight once"; "mechanism proved (glue), law unproved".
c4. L438-439: the order law "k* = L + 1 at 9 of 9 computable rungs, B_{L+1} <= F + q' at 9 of 9, B_L > F + q' at 7 of 7".
c5. L466-467: W32's first-hit exactness "within one unit at 19 of 21 checkpoints" ("the exactness is the finding and the thing to try to break").
c6. L343-347: the island witness "holds for every INTEGER coprime to 30 above 2849"; "the absolute offset of the free island never exceeds 2,392 columns to q = 200,000".
c7. L55-56: the pinned letter's upper half, "<= F(M) + 3 at 8 of 8 rungs" (O-M4, L143).
c8. L378-380: at the base-3 record "12 leftovers covered out of 181 strikes ... against an expectation of 3.75".
c9. L178: "the binding term is always the deepest fusion J = J_max (7 of 7)" alongside "the Q*_J peak sits at J <= 4 at all five rungs".
c10. L123: "Delta_J <= s_min, measured in [-3, +4] to m41".
c11. L544-545: "measured true (the composite record is 1.3 x 10^-5 of the section on base 3), not proved."

## d. OWNER'S WORDS

d1. L120: "the owner retired the ladder as a proof framing (log 2026-09-07)". Reported effect: R1 per-step stands as "ROOT in substance (face E1)".
d2. L135: "the owner's construction moved to R4.d". Reported state: R4.d.i "the live node", children FACT/ROOT, Part II of its document unfilled (L139).
d3. L166-168: "The one correction of that kind on record (4.i.b, 'not a route is a bold claim') was made by the owner on 2026-09-06 and is on the node." Followed through: on the node; 4.i.b.ii is listed STRONG with one open lemma (L126) and lead U2 (L438-446).
d4. L180: "the window line was closed by the owner the same day; recorded as not opened, not as dead" (the child "the letter's N(l) as a 3-run and what the padded middle buys" was never opened).
d5. L183: log 2026-09-07 "follow the hot lead" (the island witness is the stack's step at a section start); the document gives the log as source and does not name the speaker. Followed through: "yes, R4.d.i.a (closed the same day)".

## e. CLOSINGS

e1. M1, L30-38: (i) + (ii). Theorem (E) as stated on node R2.e.i and ledger M6 "is false outside the prefix (refuting instance q = 5, k = 8 in the kernel, E_needs_prefix)".
e2. M2, L40-46: withdrawn. "the one-block inequality is trivially valid (each term is alpha_g^2) ...; the 'factor 3.7' assumed the fair share in the denominator and is withdrawn"; "The child was, rightly, never opened."
e3. M3, L48-52: (i). "NODE 4 REFUTED: branching is bounded and bounds nothing (J_max x max piece fraction = 2.4, 2.0, 3.5 at m23, m29, m31)."
e4. M4, L54-58: (i). "at 37 -> 41 ... r(14) = 63, so a_L + r(a_L) = 77 against F = 88; the lower half fails by 11".
e5. M5, L60-67: (iv). "The witness = blind classes (proved) + ordinary density (a count). ROOT for existence"; "both nodes now have the answer ('a count')".
e6. L120 R1 per-step: (iii). "ROOT in substance (face E1)"; "nothing short of twin-Bertrand at every rung".
e7. L121 pair statement: (iii). "ROOT (1e: at column 0 it is 2 d_0 <= F + q')"; "the conjecture in disguise".
e8. L122 chain statement as a law: (i) + (iii). "it needs the real higher gears (2f refuted) and over-asks (E1)"; "no route on the tree".
e9. L123 2b literal case: (i). "a proof of Delta_J = O(1), which the family refutes (eps in [-21, +15])".
e10. L124 2g: "no proof route on the tree (the glue as a covering statement is dead)".
e11. L128 node 5 made at the top: (iii). "closed (R3 line verdict: position objects, no length lever)".
e12. L129 5b: closed by identification. "rediscovery of the suppression law".
e13. L130 7b: "CANDIDATE OBJECT, DEAD as a route".
e14. L136 R4.b and children: "closed: the manifold has no open structural item".
e15. L100, L137 R4.b.iv first item: (iii). "NO UPPER BOUND, AND THE REASON IS EXACT (L65)"; "ROOT".
e16. L138 R4.c valves: "every child FACT or ROOT".
e17. L146: (iv)/(iii). "Everything else open is a count or the root."
e18. L162-165 node 6 coherent spacings: (ii). "rich_half's E4 then proved the arc floor for ANY separations with arcs >= 2, so coherence is irrelevant there too. DEAD stands; the one named test was run and confirmed it."
e19. L174: 2g.i.a "(DEAD)".
e20. L180: dropped with a stated reason. "no (the window line was closed by the owner the same day; recorded as not opened, not as dead)".
e21. L181: R4.c.ii "(ROOT)" (the rich half).
e22. L183: R4.d.i.a "closed the same day".
e23. L184: thin places 1-5 "all five opened and closed (R2.b, 2g.i.a, thin place 3 scan, 2f.i, R2.a.i.a.1.c)".
e24. L230-232 straddling condition: (iii). "The tree marks the straddling condition ROOT 'in face E's sense'".
e25. L242-243: "No inequality on the section above a cut follows from E6-E8."
e26. L279-281: "no bound flows between the min and the max: they are the two extremes of the same function over translates, and a bound on one extreme says nothing about the other."
e27. L318-321 the stratification: "does not bind at the record ... it does not bound anything. Reading for the tree: FACT".
e28. L326-335 loaded record rule at fixed phases: reason from definition. "No fixed-phase version exists in the kernel or on paper, and none can have content ... at one phase there is nothing to minimise."
e29. L339-348 island witness against section starts: (iv). "existence in the arc is a count"; "No identity beyond what is filed; no bound."
e30. L352 order law against the composite record: "No direct contact."
e31. L366-372 pad cap against the record's covering structure: "iterating E1 gear by gear gives nothing because the alphabet resets at every gear"; "No bound."
e32. L376-383 arc floor and collision laws against the exact finish: "Nothing in the collision laws speaks to a fixed phase vector; no bound".
e33. L394-401 W103 against the composite record: (i). "a coincidence of two censuses at different cuts (Q = 541 for the section, Q = 10^5 for the census), not an identity of objects"; "two ROOT objects ...; no cross-branch bound."
e34. L418-419: "Nothing in round 40 is a lever; it is the construction's bookkeeping made exact".
e35. L445-446 (U2): (iii). "it stays face E (the budget over-asks), so a positive result proves rungs, not the conjecture."
e36. L488 (U7): "it measures the slack in turn units and completes the adversary hierarchy; no route."
e37. L499-500 (U8): (iv). "it is a count-type bound and cannot by itself reach the window (face A4)."
e38. L514-515 (U10): "a period-scale one (face 5m says such constructions never reach the window)."
e39. L517-520: (iv)/(iii). "Not listed because they are counts or the root: the two-dimensional Buchstab closed form for S14's deficit (a formula for a count); the section-length minimum of K (the root); Omega with gears >= 13 to n = 26 (... low value after E4); the crossover height O-X6 (a citation, not a test)."
e40. L540-545: "No fourth link is reachable ... the only proved upper bounds on the paired record are Iwaniec-type with exponent 4.27 against the section's exponent 2." (iii).
e41. L547-554: "Only the trivial bound by the engine's period record at the section's rung ...; S12 says min K_L = 0 iff R(B) >= L, which is the statement to be bounded, not a bound."
e42. L561-571: (iii) + (iv). "There is no proper sub-lemma of it on the tree that is not itself the root at another rung or a count"; "above B^2 it is a count of coincidences"; "The honest name for what is missing is the same as the wall's: a lower bound on twin density in a short interval above the cut (face A at s = 2), or an invariant of the survivor set that forces two survivors at distance 2 without counting (skeleton 11b), which no node has identified."
e43. L155-159: 7d "(DEAD: the region past zero is thinner than the period mean, 0.79)"; S14 "a duplicate that should be linked".

## f. LOOSE ENDS

f1. M1 (L37-38): "node R2.e.i, ledger M6 and node R4 ... should carry the hypothesis 6k + 1 < q'^2." Not applied in this document (L6: tree not edited).
f2. M2 (L45-46): node R2.c.i text "rest[s] on the withdrawn reading".
f3. M3 (L51-52): "Node 4 should read DEAD (refuted)".
f4. M4 (L58): "The ledger's engine-measured row 3 has the corrected form; the node does not."
f5. M5 (L65-67): both island-witness nodes "should read FACT (blind classes) / ROOT (existence), with the 5m sentence amended."
f6. M6 (L69-74): the objects ledger's two gate sentences contradict each other.
f7. M7 (L76-80): stale register numbers W86 / W93 in the ledger.
f8. M8 (L82-87): "The 37 -> 41 record's translate rank stays unmeasured."
f9. M9 (L89-96): "I could not find the record that closed 161 <= F(59) <= 178 to equality; either it exists and the novel index is stale, or human.md and the three uses overstate. The manager should decide which; V8's certified range ... depends on it".
f10. M10 (L98-101): "The second (the first-hit exactness W32) is still open".
f11. M11 (L103-106): which prime starts machine 1 differs across three documents; "one sentence in the skeleton should fix it."
f12. M12 (L108-114): base_and_step.md Part II scorecard unfilled; "The full scan over every section with q'^2 <= 10^9 (about 3,400 sections, Q5) and the chain pairs (Q6) are on disk and unread."
f13. L141-146: "Genuinely open and not the root in disguise, on the whole tree: the chain statement at a rung as a finite object (2, O-M2); the monotone functional's one lemma (4.i.b.ii); N(v) <= F_2 and the J-run outer law as laws ...; the pinned letter's upper half (O-M4); the first-hit exactness W32; the complexity of the core minimisation (W101, class (b)); the crossover height O-X6 (a known theorem is the missing instrument); the moving-anchor rigidity (7b generalised, named twice, never done)."
f14. L150-154: 7b's "proved part of a DEAD node is load-bearing in two OPEN sentences and the generalisation is unformalised."
f15. L155-159: 7d and S14 "with no cross-reference".
f16. L178: 4.i.b.i child not opened; the two sentences "read as a tension; one line on 4.i.b.ii should say why both hold".
f17. L180: child "the letter's N(l) as a 3-run and what the padded middle buys": "no ...; recorded as not opened, not as dead".
f18. L185: unstick 2 item 4 "('words, not columns': the glue at the level of the gap word; separability at the junctions) never opened".
f19. L186: unstick 3 "(b)(i) burnt-run law on prime-led charges; (c)(ii) the free-phase manifold adversary's reach R(q, Q); (d)(i) the charge-count walk; W103 idea 2 (record per turn against A(m)); L65 idea 1 (the disjunction's covering form) ... none run; only the rich half was".
f20. L342-347: "Two facts from island_witness.md that the stack side has not used: (i) the witness holds for every INTEGER coprime to 30 above 2849 ...; (ii) the absolute offset of the free island never exceeds 2,392 columns to q = 200,000".
f21. U1 (L428-436): "Fill base_and_step.md Part II from the files on disk"; "it decides whether the composite record along the chain has any law beyond the twin-gap growth."
f22. U2 (L438-446): "The order law out of sample at 37 -> 41"; build D_3(m37), compute B_3(m37; 41); "the law predicts B_3 <= 129 = F(37) + 41 and B_2 > 129."
f23. U3 (L448-455): "The frontier floor to 10^7 without a frontier scan"; "if x_s/L_s ever falls below 4.625 that rung is a new brick."
f24. U4 (L457-463): "N(v) <= F_2 and the J-run outer law at m37".
f25. U5 (L465-473): "W32's first-hit exactness on the engine's own window"; "the one place a real-teeth exception would be a which-residues fact."
f26. U6 (L475-481): "The finish census across sections"; "a preference for particular airs would be new."
f27. U7 (L483-489): "The one-tooth free-phase manifold adversary's full reach R(q, Q)".
f28. U8 (L491-500): "The moving anchor: rigidity of the effective machine inside the window (7b generalised; named at R2.c.i and R4, never done)."
f29. U9 (L502-508): "Words, not columns (unstick 2 item 4, never opened)"; "the only untried coordinate on the gluability knock (the one face-C exception)."
f30. U10 (L510-515): "The antipode's neighbourhood (unstick 1, 7d idea 1, never run)."
f31. L519: "Omega with gears >= 13 to n = 26 (rich_half's own open item, low value after E4)".
f32. L570-571: "an invariant of the survivor set that forces two survivors at distance 2 without counting (skeleton 11b), which no node has identified."
f33. L572-575: "the step at link k+1 would follow from a bound on the twin gap across the cut p_{k+1}^2 of 21.6% of its position (the straddling condition) ... whose upper half is measured to 10^7 with room by a factor of about q'/(ln q')^2."
f34. L252-253: "tau is measured only to 19,997. Lead U3."
f35. L581-591 housekeeping: the wall's 5m needs the M5 amendment; W103 not in the register's tables ("add the row"); base_and_step.md Part II "must start at S15"; lscan.log and sections.log "should be checked before any commit"; leftover_depth.py and leftover_shadow.py "have no document yet".
f36. L321-322: the stratification "FACT, to be attached to R4.d.i.b with the round-40 kernel names."

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

g1. L36-37: "column 8 = (47, 49): open under {5}, blocked under {5, 7} since 49 = 7^2" (why Theorem (E) fails at the square column).
g2. L195-205: "No prime lies in [p_k^2, p_{k+1}), so the twin pairs with lower member in the section are exactly those with lower member in [p_{k+1}, p_{k+1}^2). An opening of the engine {5..p_{k+1}} in its window ... is a twin ... Hence step at link k <=> [window statement at rung y = p_{k+1}] or [(p_{k+1}, p_{k+1} + 2) is twin]." Stopped at L213-214: "the stack's statement per link is exactly the root at one rung, no more."
g3. L209-210: "The composite record on section k+1 is at most F({5..q}) ... So wherever F is certified the step is proved". Stopped at L540-543: "No fourth link is reachable ... the corpus stops at 59".
g4. L216-232: "the square column W(q) = (q'^2 - 1)/6 is the column of the cut c_{k+2} = p_{k+1}^2 ... The straddling condition ... gives, in either branch of its case split, a twin in (q'^2, max(1.216 q'^2, q'^2 + q' + 6)], which lies inside section k+2 because p_{k+2} >= q'^2." Stopped at L230-231: "not conversely (the step is existence; the straddling condition is a two-sided gap bound at the square, face E)."
g5. L234-243: "E6 says the new gear q' newly blocks at most two columns of [1, W(q)] ...; above W(q) theorem (E) (in its correct form) makes the effective machine the whole {5..q'} at every column of section k+2, so no sub-machine decides any column there. E7 ... the record of a section is a permanent feature of the line (it is a twin gap)". Stopped at L242-243: "No inequality on the section above a cut follows from E6-E8."
g6. L245-253: "By E8, H_4.625(q') follows from H_4.625(q) plus the straddling condition at q' ... (1 - tau) W >= 4.625 (tau W + L_1 + 1), which holds whenever tau <= 0.0833 and L_1 <= (2q' + 1)/3 for every q' >= 41." Stopped at L251-253: "PROVIDED tau stays below 0.0833 there; tau is measured only to 19,997."
g7. L268-281: "the pullback M^{(q')} ... is M read along an arithmetic progression of step q'"; "with equality iff q' strikes every opening of M in the stretch, and F(M + q') is the largest S admitting equality at some phase. This is why E2's cap is 'linear in T = F/q'' ... and why no bound flows between the min and the max". Stopped at L280-282.
g8. L287-301: "A core-leftover slot has both members B-rough and below Q^2 < B^3 ..., so by the two-prime lemma ... each member is a prime or P_1 P_2 ... A tail gear g strikes such a member iff the member is g x P_2 with P_2 a prime above B"; "by the onset law ... the tail gear P_1 can finish a core leftover by a fuel-type strike only at heights above P_1 Q >= B Q. Below B^2 the tail is silent on B-rough numbers, so every core-leftover slot is a twin". Stopped at L318-321: "the stratification does not bind at the record ... it is a mechanism, not a count; it does not bound anything."
g9. L326-335: "With the phases fixed the condition 'coverable' is literally 'every leftover slot is struck by a tail gear', which is the definition ... The min-over-phases is the rule's content; at one phase there is nothing to minimise. (S10, one phasing = one position, is the exact reason: the real phases are the period's origin, and the rule's minimum is over the period.)"
g10. L339-345: "the witness's four classes are the offsets gears 5 and 7 cannot strike relative to a square, the square fixes classes by exact availability fractions and adds no richness"; "the section start being a prime square is not what makes it work - a section could be cut at any square coprime to 30 and the same blind classes would carry the first twin". Stopped at L341-342: "existence in the arc is a count."
g11. L352-357: "the section record is at most F(q_k), so any theorem giving the budget at every rung (Phi's theorem, B_{L+1} <= F + q' for all M ...) would give the step at every link." Stopped at L358-359: "The undecided instance of the order law is 37 -> 41".
g12. L363-372: "E1 is a per-gear statement: the legal word of ONE added gear over its small alphabet has length at most 8, so one gear fuses at most nine old runs in a legal word ... iterating E1 gear by gear gives nothing because the alphabet resets at every gear"; "by the loaded rule's piece law (W86) a gear above L + 1 contributes at most one domino, one slot in slot units - the covering structure of the record is the piece law with real phases. No bound."
g13. L376-379: "The arc floor ... and the collision laws bound the MINIMUM over phases of two gears' overlap in a window; at the real phases the overlap is what it is". Stopped at L382-383.
g14. L387-394: "because there only primes and q-smooth numbers are open and the record gap holds no smooth number with a prime neighbour"; "charges do not split it, only twins do, so it grows with height like ln^2 x and sits near the TOP of the section"; "W103's record is the longest CHARGE-FREE run, which is shortened by every family that has fired and therefore sits where no family has: the bottom two turns."
g15. L406-417: "S11 rigidity (a pairwise-coprime replacement core does not exist; the least prime factor map is a bijection onto the primes in [5, N] and every member is a prime power)"; "the onset law itself (which is one line: n = P_1 P_2 > P_1 Q)"; "it needs L > Q^{2/3}/6, true since the record grows at least like the first twin gap above the cut". Stopped at L418-419: "Nothing in round 40 is a lever".
g16. L526-530: "the step at link k is the window statement at rung q = prevprime(nextprime(p_k^2)) (prefix form), so F({5..q}) < W(q) proves it. F is certified at q <= 59 ..." Stopped at L540: "No fourth link is reachable".
g17. L556-571: "By round 40 this is exactly 'min over x in the section of K_{L_sec}(x) > 0' for the core B >= Q (the whole machine) ... since every slot of the section is below Q^2 the section identity makes it 'the section holds a twin' ... the tail is silent below B^2, so the lemma's bottom stratum is 'the twin gaps in [c, B^2) are shorter than (B^2 - c)/6' (the root on the quiet part), and above B^2 it is a count of coincidences ... The recursion (the gears are the survivors of the sections below) enters only through the mean (S14 ...) and through rigidity (S11 ...): both are now kernel theorems, and neither is an inequality on the record." Stopped at L569-571.
g18. L164-165: "rich_half's E4 then proved the arc floor for ANY separations with arcs >= 2, so coherence is irrelevant there too."

---

READ STATUS: every line of every listed range was read, in the order listed, with the Read tool in consecutive chunks: the_wall.md 1-789; dead_branches_reopened.md 1-621; dead_branches_reopened_2.md 1-218; dead_branches_reopened_3.md 1-410; dead_branches_reopened_4.md 1-447; tree_review.md 1-591. Nothing in the list was left unread. No file outside the list was opened (other than the list file itself).

Item counts per document (a / b / c / d / e / f / g):
- the_wall.md: 45 / 75 / 18 / 11 / 68 / 25 / 32
- dead_branches_reopened.md: 52 / 49 / 14 / 2 / 28 / 81 / 29
- dead_branches_reopened_2.md: 20 / 23 / 8 / 0 / 11 / 21 / 13
- dead_branches_reopened_3.md: 25 / 38 / 10 / 0 / 27 / 24 / 20
- dead_branches_reopened_4.md: 19 / 31 / 7 / 0 / 20 / 13 / 16
- tree_review.md: 20 / 41 / 11 / 5 / 43 / 36 / 18
- totals: 181 / 257 / 68 / 18 / 197 / 200 / 128

LANE 47 COMPLETE
