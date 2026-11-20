# docs/handover.md

## Objects

- a.1 Gear (L8-9): "a wheel of circumference q that turns alongside all the others and blocks exactly one position per rotation, leaving every other position of that rotation open." Also L202-204.
- a.2 Twin prime in the model (L10-11): "a twin prime is a slot that every gear leaves open."
- a.3 Notation (L129-131): "q ranges over odd primes, y is the gear bound, P(y) = prod_{3<=q<=y} q, d = prod (1 - 2/q) is the density of open slots, A = prod (q-2) their count per period. F denotes a maximum gap, subscripted by frame".
- a.4 The 6-cycle (L209-210): "Gears 2 and 3 together make a 6-cycle. In it, only the residues 1 and 5 mod 6 can host a prime above 3, so the machine presents candidate slots in adjacent pairs (6k-1, 6k+1)."
- a.5 Pair index (L217): "slot k denotes the pair (6k-1, 6k+1)."
- a.6 Teeth (L222-225): "in pair-index space a gear presents two teeth, at +u_q and -u_q with u_q = 6^{-1} mod q"; "Tooth separation is 2u_q = 2 * 6^{-1} = 3^{-1} mod q, concretely (q+1)/3 or (q-1)/3."
- a.7 Roles (L227-231): "killer k = +- u_q mod q ... shield q | k ... miss everything else".
- a.8 Tooth budget (L233): "one shield, two killers, q-3 misses, universal in every gear."
- a.9 Arcs (L233-235): "Between the two teeth the gear leaves two arcs of open slots, of lengths q - 2u_q - 1 (about 2q/3) and 2u_q - 1 (about q/3), and the short arc is centred exactly on the shield."
- a.10 Cycle slip and machine slip (L239-242): "Cycle slip is |P - Q| between two periods - how far two cycles drift per revolution ... Machine slip is P mod q, the phase a composite machine of period P presents to a new gear q. The second is what composes."
- a.11 Sub-machine (L244-245): "any subset S of gears, with period P = prod_{q in S} q and an exposed set that is a union of complete residue classes mod P."
- a.12 Turn law (L246-251): "adding gear q to a machine of period P, an open class k_0 spawns q daughter classes k_0 + jP, of which exactly two are struck - at t = (+- u_q - k_0) * P^{-1} mod q - and q - 2 survive."
- a.13 Self-blocking / lower tooth (L254-255): "the lower tooth of gear q is the index of the pair containing q, and twin gears share their lower tooth".
- a.14 Window and window identity (L261-264): "Slot k is certified by the gears up to y precisely when 6k + 1 <= y^2"; "the window identity survivors(y,K) = T(6K+1) - T(y)".
- a.15 n-space (L273-275): "Positions are integers; gear q blocks its multiples, one per rotation."
- a.16 Pair-index (k) space, "the real frame" (L276-278): "gear q >= 5 blocks two residues +- 6^{-1} mod q, separation 3^{-1} mod q; gear 3 is inert ... F_k(y) is its maximum gap."
- a.17 The adjacent (halved) frame (L279-281): "Every odd prime, gear 3 included, blocks the adjacent pair {o, o+1} mod q."
- a.18 The separation family (L288-289): "gear q blocks two residues at arbitrary separation s_q. Frame 3 is s_q = 1, frame 2 is s_q = 3^{-1}."
- a.19 Cofactor reindexing (L292-294): "Index by the cofactor P/q rather than by q. Blocks then correspond to gears, the phase slope of a block is the gear's own step".
- a.20 The frequency domain (L295-296): "The indicator of the exposed set has an exactly factorised spectrum Ehat(k) = prod_q ehat_q(k t_q mod q)".
- a.21 Offset-vector or covering view (L300-302): "choose an offset per gear and ask which runs can be covered".
- a.22 Validator (L308-310): "decides whether a given slot is a twin: the gcd form ..., the order form (gear q threatens iff ord_q(6m) <= 2), and the unit-group form".
- a.23 Constructor (L313-314): "produces the next twin without walking: each gear's distance to its next tooth is min((u_q - m) mod q, (-u_q - m) mod q), and the minimum over gears is the distance to the next bite."
- a.24 Reduction A (L349-351): "the target follows from F_k(y) <= (y^2 - y)/6 for all sufficiently large y."
- a.25 The single pattern (L355): "F(2,y) = 1 + max gap of { n : n and n+1 are both coprime to P(y) }."
- a.26 N(L), G(L), h(L) (L376-380): "N(L) = #{m : m, ..., m+L-1 all blocked} = sum_g max(0, g-L) and G(L) = #{gaps > L}"; "h(L) = G(L)/N(L)".
- a.27 kappa (L387-389): "kappa(L) = (h(L)/d - 1)/d, kappa(1) = 1/(1-d) exactly."
- a.28 Gear-recursion constant C (L395): "F(2,y) <= C * sum_{3<=q<=y} q for a constant C."
- a.30 The opening alignment (L424-426): "aligning every gear so its block falls at the end of its cycle - gear 2 open at 1 blocked at 2, gear 3 open at 1-2 blocked at 3, gear 5 open at 1-4 blocked at 5 - so all slips start at offset 0".
- a.31 Exposure-window relationship tables A, B, C (L437-440).
- a.32 Generating polynomial (L445-447, L591-592): "prod (q - 2 + 2x), whose x^j coefficient counts slots threatened by exactly j gears".
- a.33 J(m0) (L477, L680-681): "J(m0) = sum_{J>=1} prod_{i=1..J} (1 - E(m0+i)) with E(m) = prod_q (1 - [q prime][q | 36m^2 - 1])".
- a.34 Merge transform (L513-514, L600-604): "adding gear q is q copies of the old pattern, each thinned at a different phase, and every exposed point is deleted in exactly 2 of the q laps".
- a.35 Chain condition (L514-515, L606-609): "A new gap merges k+1 consecutive old gaps when the k exposed points between them are deleted in one lap".
- a.36 F2 (L615-616): "F2 is the largest sum of two adjacent old gaps".
- a.37 The gear at infinity (L518-523): "The machine is fully constructed up to infinity ... infinite rotation resets the machine to its state at 0. At 0 every gear divides 0, so every gear shields - the complete-shield position".
- a.38 The contradiction shape and condition X (L532-534, L729-731).
- a.39 Repulsion form (L536-537, L664-666): "v(delta) = P(0 and delta both exposed), so kappa(L) >= 1 says exactly: conditioning on an exposed position at 0 reduces the expected count of exposed positions in (0, L] by at least d".
- a.40 w(S), W_q(S), c_j(L) (L642-645): "w(S) = |{s-1, s : s in S}| over the integers"; "N(L) = sum_j c_j(L) prod_{q>L}(q-j) with c_j(L) independent of y".
- a.41 psi (L651-655): "psi(delta) = v(delta)/d^2 the normalised pair weight"; "C = prod_{q>=5} (1 - 4/(q-2)^2) = 0.396880415".
- a.42 Lean objects (L705-741): blocking relation and cursor form; `Survivor y m` "says no prime q <= y divides m or m + 2"; the centred form "c is blocked by q exactly when q | c^2 - 1"; lockstep `survivor_step`.
- a.44 Clustering measure (L826-827): "the maximum gap against the mean gap, F(z) d_z".

## Laws, each with its status

- b.1 (L19-21) Closed-form next-twin method: "verified to k = 10^16". Also L476 "(192 s down to 0.081 s)" and L677-679.
- b.2 (L23-24, L717-721) Reduction equivalence. Status: Lean kernel. `twins_infinite_iff_survivor_in_window` "is an iff".
- b.3 (L53-56, L566-569) The +-1 walk. Status: "theorems"; item 2: "Verified for every sub-machine of up to four gears drawn from 5..59: P mod 6 is always 1 or 5."
- b.4 (L570) Item 3: "Slot 0 is always exposed - the complete-shield position - since 6^{-1} is never 0."
- b.5 (L571-572) Item 4, periodicity and symmetry: "the threat set is symmetric under m -> -m, so the pattern is symmetric about 0."
- b.6 (L563-565) Item 1, teeth: "tooth(q) = (q+1)/6 for q = 5 mod 6 and (q-1)/6 for q = 1 mod 6".
- b.7 (L573-574) Item 5, self-blocking law: "Zero failures to q = 2000."
- b.8 (L575-576) Item 6, window identity: "exact; verified y = 11 to 1009."
- b.9 (L577-578) Item 7, tooth budget: "Universal."
- b.10 (L579-585) Item 8, minimal size law: "Exhaustive to q = 19; the construction checked for all 45 odd primes below 200." "Minimal span with positions restricted to multiples of 3 grows like 1.9q, by exact bitmask dynamic programme."
- b.11 (L586-588) Item 9: "gears 29 through 47 contribute zero minimal forbidden configurations beyond those from gears <= 23" within "a search box of word length 16 and letters to 6".
- b.12 (L589-590) Item 10, gcd characterisation: "m is a twin slot iff gcd(36m^2 - 1, primorial(floor(sqrt(6m+1)))) = 1."
- b.13 (L591-592) Item 11: "p(1) = P, p(0) = prod(q-2) = A, p(1-k) = prod(q-2k), p(0) - p(-1) = run count."
- b.14 (L593-596) Item 12, factorised spectrum: "Agrees with a direct FFT to 1.1e-16. The L1 norm grows about 2.06 per gear".
- b.16 (L606-610) Item 14, chain condition "(exact)": "Verified exact in 15 cases (gear sets to 19, added gears to 31)."
- b.17 (L611-614) Item 15, deletion-spacing lemma "(proved, tight)": "Attained at q = 13 and q = 19."
- b.18 (L615-618) Item 16, saturation theorem "(proved)": "If q - 1 > F(M) then F(M+q) = F2(M)"; "Checked over 48 pairs, zero violations"; "gears to 7 plus any of 11..53 all give F = 21".
- b.19 (L622-629) Item 17, every configuration is one translate: "Verified: the all-offsets-1 configuration ... attains F(2,y) exactly at y = 7, 11, 13, 17, 19, 23, 29 - ratio 1.000 in all seven cases, the last by segmented sieve over all 3.2 * 10^9 positions."
- b.20 (L285-286, L342) "F(2,y) = 3 F_k(y) and F2_adjacent = 3 F2_k, verified for seven and six gear sets respectively."
- b.21 (L639) Item 18: "G(L) = N(L) - N(L+1)"; L379 "(proved, item 18)".
- b.22 (L640-641) Item 19: "rho(1) = N(2)/N(1) = (1-2d)/(1-d) and h(1) = d/(1-d), proved".
- b.23 (L642-646) Item 20, factorisation law: "|W_q(S)| = w(S) for every q > span(S) + 1"; "verified by reassembly at y = 13, 19, 23, 31. Validity needs y >= L+1."
- b.24 (L647-650) Item 21: "2, 4, 10, 19, 61, 181, 289, 721, 2548 contributing terms at L = 1, 3, 6, 9, 15, 21, 24, 30, 39 against 2^39 = 5.5e11. Every visited subset contributes."
- b.25 (L651-663) Item 22, second-order expansion of kappa: "psi(3) = 3C exactly. Checked against measured kappa at y = 100003 for thirteen L, agreeing to 0.03 at L=3 rising to 0.42 at L=63. mean psi -> 3 exactly (2.6926, 2.9320, 2.9858, 2.9980, 2.99976 at L = 63 .. 300000)"; "Minimum of the leading-order kappa over all block starts to L = 5 * 10^6 is 1.6343 at L = 6, never below 1."
- b.26 (L664-667) Item 23, repulsion form: "v(1) = v(2) = 0 outright".
- b.27 (L669-671) "Proved special cases. h(1), h(3), h(6), h(9) in the adjacent frame. Also F_h = 0 mod 3 for all thirteen known values, and exposed runs have length at most 2 in k-space".
- b.28 (L673-675) New computed values: "F(2,37) = 264, F(2,41) = 273, F(2,43) = 309; F(2,29) = 129 and F(2,31) = 174 in halved coordinates; and F2(2,y) = 21, 33, 48, 75, 93, 117, 165, 204, 270 for y = 7, 11, 13, 17, 19, 23, 29, 31, 37."
- b.29 (L680-681) J(m0): "verified at m0 = 1, 5, 20, 50, 100, 200, 400, 1000."
- b.30 (L687-697) `proofs/BlockedSlots.lean`: "31 theorems, no sorry"; "lake build completes successfully, 966 jobs"; "the key results depend only on the three standard Lean axioms".
- b.31 (L705-741) Lean statements, by name: `blocked_iff_cursor`; `prime_of_not_blocked`, `not_blocked_of_prime`; `exists_gapOK`, `nextGap_spec`, `no_prime_between`; `twin_of_not_blockedTwin`, `not_blockedTwin_of_twin`, `twinGap_spec`, `no_twin_between`, `sqrt_add_two_lt`; `survivor_iff_twin`; `twins_infinite_iff_survivor_in_window`; `survivor_in_window_of_gap_bound`; `twin_of_centreSurvivor`, `centreSurvivor_iff_twin`; `covering_of_not_infinite`; `centreSurvivor_factorial`, `exists_centreSurvivor`; `six_dvd_succ_of_survivor`; `card_blocked_by_le` ("gives L/q + 2 as the number of slots one divisor blocks in a run of L"); `survivor_step`.
- b.32 (L361-367) Measured slack table F_k(y)/((y^2-y)/6) for y = 7..43: "F_k 5 7 11 18 25 34 43 58 88 91 103"; "The requirement holds with a factor of roughly 2.5 and the ratio is flat, not climbing."
- b.33 (L391-393) "Measured k-frame minimum of kappa settles near 0.68 (values 0.3889, 0.6167, 0.6749, 0.6824, 0.6840, 0.6805 at y = 7..23)".
- b.34 (L395-402) "sum_{3<=q<=y} q <= (y^2+2y-3)/4 with no prime counting"; "C <= 1.8 suffices for all y >= 29"; "Measured C peaks at 1.354 at y = 37 and is not monotone."
- b.35 (L439-440) Table B: "pairwise coincidence is always exactly 4".
- b.36 (L479-482) Constructor cost: "the floor for producing it is pi(R)"; "the lazy-cursor form of rust2 is 15 times faster ..., and a per-candidate form is a further 2.9 times faster and within 1.5 of the floor; all three agree on 28,000 consecutive odd n."
- b.37 (L498-499) "h(1) = d/(1-d) is free because gear 3 annihilates the third-order term, four proved cases h(1), h(3), h(6), h(9)".
- b.38 (L773-788) Computational anchor: "at y = 23 the hazard table derived from the pattern matches the Rust enumeration of all 111,546,435 offset vectors to four decimals; at y = 29 the hole-covering search returns F2 = 165 against 3 * 55 = 165"; "kappa and the psi expansion to y = 100003 (9592 gears) at 80-digit precision"; "F(2,y) by exhaustive covering search to y = 47".
- b.39 (L802-811) Capacity table sum 2/q; "Capacity arguments work only up to y = 11, and never again. By y = 47 the gears carry 132% more covering capacity than a run needs."
- b.40 (L813-824) Two-scale table: "The best threshold is always z = 3, where the condition reduces to sum_{5<=q<=y} 1/q < 1/6 against an actual 0.51 already at y = 13."
- b.41 (L826-834) Clustering table F(z) d_z: "Equal to the mean gap at z = 3, eighteen times it at z = 47, and growing like y^2 / log^3 y".
- b.42 (L838-851) Increment table: "The gear-37 step reaches 2.432 q"; "Cumulative C is nevertheless 1.354, because the neighbours are 1.452 and 0.220."
- b.43 (L855-861) Chain length: "(k-1)(q-1) <= sum h_j <= (k-1) F(M)"; "Empirically k <= 3 always: for gears to 19 with q = 23, runs of one qualifying interior gap occur 11808 times, of two only 62 times, of three never."
- b.44 (L863-867) "sum_{delta <= L, 3 | delta} psi(delta) <= L - 1 for every L >= 3, verified over all 1.67 million block starts to L = 5 * 10^6, minimum margin 1.6343 at L = 6."
- b.45 (L914-915) "maximal gaps are strongly isolated - at y = 29 the only flanking pair is (2,2)."
- b.46 (L941-942) "they need mean psi <= 3 - 3/L and measure 3 - 104/L at L = 5e6."
- b.47 (L952-953) "the measured F ~ 0.68 y^2/log y".
- b.48 (L246-252) Turn law: "exactly two are struck ... and q - 2 survive. Iterating the turn law is exactly the prod (q-2) survivor count".

## Regularities whose mechanism is open

- c.1 (L363-368) The ratio F_k(y)/((y^2-y)/6) "is flat, not climbing" at 0.32 to 0.44 for y = 11..43. mechanism: open; "only the proof is missing."
- c.2 (L391-393) k-frame minimum of kappa "settles near 0.68". mechanism: open.
- c.3 (L401-402, L850-853) "Measured C peaks at 1.354 at y = 37 and is not monotone"; cumulative C is 1.354 "because the neighbours are 1.452 and 0.220. The two pieces trade off against each other rather than each staying small". The trade-off is observed, not derived (see f, 7.1).
- c.4 (L439-440) "pairwise coincidence is always exactly 4" (Table B). mechanism: open.
Stated as informative; mechanism: open.
- c.6 (L584-585) "Minimal span ... grows like 1.9q". Computed by exact DP; mechanism: open.
- c.7 (L586-588) gears 29 through 47 add no minimal forbidden configuration inside the box.
- c.8 (L660-663) "mean psi -> 3 exactly" (five measured values) and the leading-order kappa minimum "1.6343 at L = 6, never below 1" to L = 5 * 10^6. No derivation given for either.
- c.9 (L860-861) "Empirically k <= 3 always": chains of one qualifying interior gap 11808 times, two 62 times, three never (gears to 19, q = 23).
- c.10 (L914-915) "maximal gaps are strongly isolated - at y = 29 the only flanking pair is (2,2)."
- c.11 (L819-822) "The best threshold is always z = 3" in the two-scale table (y = 13..47).
- c.12 (L942) mean psi measures "3 - 104/L at L = 5e6" against the needed "3 - 3/L".
- c.13 (L952-953) "F ~ 0.68 y^2/log y", and "that margin widens with y".
- c.14 (L617-618) "above the threshold the increment is independent of q (gears to 7 plus any of 11..53 all give F = 21)": this one has a mechanism (saturation theorem, L615-617); listed for completeness as explained.
- c.15 (L847) incr/q sequence 0.545, 0.923, 1.235, 1.105, 1.174, 0.931, 1.452, 2.432, 0.220, 0.837: the 37 step and the 41 step are the outliers; mechanism: open beyond "trade off".

## Construction arguments

- g.1 (L49-56) "The only way the machine could stop presenting the twin configuration would be for a new gear to run faster than the lower cycle - and that is impossible by construction, since a larger circumference means a slower walk across the slots." Reached theorems (the +-1 walk, periodicity).
- g.2 (L58-66, L518-529) "At 0 every gear divides 0, so every gear shields ... and twins sit immediately beside it. To deny infinitely many twins is therefore to claim the machine stops presenting a configuration it presents next to 0, against its own periodicity."
- g.3 (L79-84, L532-538) "this is the mechanism that generates twin primes; for it to stop, condition X would have to hold; X cannot hold because of Y."
- g.4 (L211-213) "every gear and every combination of gears walks it at exactly +-1 per rotation ..., so the 1, 5 slots keep being presented at the maximum rate and later gears can only sample them." Argument for the walk at L566-568: "successive multiples of q step by q mod 6, every prime gear is 1 or 5 mod 6, and the units mod 6 are closed under multiplication so composites inherit it."
- g.5 (L254-257) "the machine's own components sit at identifiable teeth, which is why the certified window has a square-root shape - a gear can only decide slots below its square."
- g.6 (L261-266) "Slot k is certified by the gears up to y precisely when 6k + 1 <= y^2, since a surviving composite would need a prime factor above y." Leads to "a bound on how far apart consecutive openings can be, compared against the window (y, y^2], settles the conjecture."
- g.7 (L282-285) "gear 3 blocks one of any two adjacent positions, so it confines the exposed set to a single class mod 3 ... So the adjacent frame with gear 3 is the pair-index machine, scaled by 3."
- g.8 (L345-351) "Slot k = 0 is exposed for every gear set, and gaps are at most F_k(y), so an exposed slot exists in (y/6, y/6 + F_k(y)]. Therefore: REDUCTION A".
- g.9 (L321-324) "offset t is open iff gcd(n + t, primorial(R)) = 1, so the gap is the least t coprime to the primorial - the joint condition across all gears, whose period is exponential in R."
- g.10 (L600-604) Merge transform: "Since gcd(P,q) = 1 the shift generates, so every phase of gear q occurs in exactly one lap, and every exposed point of M is deleted in exactly 2 of the q laps."
- g.11 (L606-609) Chain condition: "those points lie in {phi, phi+1} mod q, so the partial sums of the interior gaps must all lie in {0,1} mod q or all in {0,-1} mod q. Since every point is deleted somewhere, F(M+q) is determined by the old gap word and q alone."
- g.12 (L611-614) Deletion spacing: "they differ by 0 or +-1 mod q, and gaps are at least 3, so delta = 0 mod q gives delta >= q, delta = 1 mod q gives delta >= q+1, and delta = -1 mod q gives delta >= q-1."
- g.13 (L615-617) Saturation: "because no interior gap can reach q-1, so only k=1 chains exist."
- g.14 (L622-626) CRT collapse: "The offset vector ... is, by CRT, exactly one residue c mod P ... The P offset vectors are precisely the P translations of one pattern."
- g.15 (L640-641, L657-658) Gear 3: "the third-order term is prod (1 - 3/q), which vanishes because gear 3 contributes 1 - 3/3 = 0"; "Only delta = 0 mod 3 contributes, because gear 3 divides one of delta-1, delta, delta+1 ... the gear-3 law emerging term by term rather than imposed."
- g.16 (L855-860) "The deleted points are consecutive exposed points, so the span holds exactly k of them and the interior gaps are genuine gaps of M: (k-1)(q-1) <= sum h_j <= (k-1) F(M). These are compatible for every k as soon as F(M) >= q-1 ... so the argument has that reach and no more."
- g.17 (L740-741) Lockstep: "advancing the divisor bound to the next prime y' can only destroy the survivor whose own member is y', so the removal side of the accounting leaks nothing."
- g.18 (L802-811) "Gear q covers about 2L/q positions of a run of length L, so a capacity contradiction needs sum 2/q < 1".
- g.19 (L813-824) "Those <= z can cover a run of F(z)-1 outright, so in a window of length L they leave at least L/F(z) - 1 uncovered, and the gears in (z,y] cover at most 2(L/q + 1) each."
- g.20 (L834-836) "The exposed set is far from uniform, and every bound that treats it as uniform loses exactly this factor. Note (item 17) that the difficulty is not a combinatorial fitting or design question - there is no design freedom - so the clustering is the whole of it."
- g.21 (L928-932) "the isolation of maximal gaps ... says a large F forces small neighbours, which caps F2 - F; while a large F2 - F means two medium gaps are adjacent, which limits how much a chain can add on top."
- g.22 (L664-667, L940-942) "v(1) = v(2) = 0 outright, since gear 3 blocks one of any two positions less than 3 apart"; "gives a deficit of 2d^2, and the question is whether the surviving multiples of 3 over-compensate".
- g.23 (L579-582) Minimal size law construction: "take S at residues 0, 2, 4, ..., q-1, whose dominoes {q-1,0}, {1,2}, ... tile Z_q with one overlap; integer positions with those residues and all = 0 mod 3 exist by CRT."
- g.24 (L726-727) Centred form: "c is blocked by q exactly when q | c^2 - 1, so the twin pattern is one fixed nested family."
---

## Open leads

- f.1 (L45-47) "the outstanding step is exactly the localisation claim of section 1. Open".
- f.2 (L76-77) "Not achieved for the bound on that formula's output, which is the open problem."
- f.3 (L82-83, L535-537, L731) "No condition X with a provable impossibility has been found"; "the repulsion is measurable but not yet bounded"; "What is missing is its impossibility."
- f.4 (L176-186) Audit note: "Two closures in this document do not fully meet the standard above, and should be re-examined rather than trusted".
- f.5 (L190-191) "If any exclusion below reads as ruling out a mechanism because its effect looks small, treat it as unproven and test it."
- f.6 (L359) "Item 17 is a short CRT argument and should be among the first things checked, since a great deal rests on it."
- f.7 (L324-325) "any formula producing the gap in time polynomial in log n would bound it and settle that question."
- f.8 (L469-471) 2.8 "Live, in the specific sense of pathway 7.2".
- f.9 (L500) 2.12 "Live - this is Reduction A form (b)/(c)."
- f.10 (L515-516) 2.14 "Live - this is Reduction A form (d), and pathway 7.1."
- f.11 (L529-530) 2.15 "Live as a frame, and it states precisely what a proof still owes."
- f.12 (L743-756) Not formalised in Lean: "Everything in section 3 from item 8 onward"; suggested order: item 17, items 15 and 16, item 19, item 8.
- f.13 (L799-800) "the claim that it explains all the failures is an interpretation and may be too broad."
- f.14 (L852-853) "the constant must be argued as a property of the running total or the average increment."
- f.15 (L859-860) "Bounding k needs the arithmetic of which gaps fall within 1 of a multiple of q."
- f.16 (L867-870) "What is missing is (i) a rigorous error term for the second-order expansion, currently only measured, and (ii) control of the average of psi with the error in the right direction."
- f.17 (L926-933) 7.1 "Formalise the trade-off: when F2(M) - F(M) is large the chain excess is small and vice versa ... A bound on the sum of the two, uniform in q, gives C and hence Reduction A."
- f.18 (L935-942) 7.2 "A uniform lower bound on kappa, in the k-frame ... Two sub-problems"; "the question is whether the surviving multiples of 3 over-compensate".
- f.19 (L944-953) 7.3 "A clustering-aware bound ... only its large-L behaviour is missing"; "any technique for pair-Jacobsthal bounds applies directly".
- f.21 (L914-915) "What is true and strengthens: maximal gaps are strongly isolated" (used only as an ingredient of 7.1).
