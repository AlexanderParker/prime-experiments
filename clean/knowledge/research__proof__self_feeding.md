# research/proof/self_feeding.md

## Objects

- a1. The column of a twin pair: "`u_g = (g+1)/6` ... `u_g` is a **column**: its members are `6 u_g - 1 = g` and `6 u_g + 1 = g + 2`"; "`u_g` is the **shared first tooth** of the two gears `g` and `g+2`" (L18-22).
- a2. `L(g)` = "the set of primes `y` with `sqrt(g+2) <= y < g`" (L28).
- a3. (C) The correspondence: "For every prime `y`, the openings of the machine `{5..y}` lying in its window `(y, y^2]` are exactly the columns `u_g` of the twin prime pairs `(g, g+2)` with `y < g` and `g + 2 <= y^2`." (L30-34).
- a4. The level map: "`lev(g)` = the smallest prime `y` with `y^2 >= g + 2`"; "'Level n to level n+1' means `y -> Y` with `Y` the largest prime `<= y^2`" (L36-39).
- a5. The four pinned double-kill classes "`+-u_g, +-u_g(g+1)` mod `g(g+2)`" (L60-61); "the twin-product column `c_2 = 6u_g^2 = (g+1)^2/6`; `c_3 = g(g+2) - u_g` and `c_4 = g(g+2) - c_2`" (L173-174).
- a6. The chain of landings: "`g_0 = q`; `g_{n+1}` = the landing of the layered walk from the column holding `g_n^2` under the machine `{5..g_n}`, which is the column of the first twin pair at or above `g_n^2`" (L78-79).
- a7. The top hop layer `T_n`: "the largest gear whose hit moved the landing" (L91-92); walk length `L` (`L_n`).
- a8. Flanking strikers: "For machine `{5..q}` and each opening `k` of its section `(p^2, q^2]`, the **flanking strikers** are the gears striking `k-1` and `k+1`" (L102-103); the free flank = "The flank gear 5 leaves free" (L236).
- a9. The square gate: "`g_n^2 - 2` is prime" (L85).
- a10. `N(y)` = "openings in the window" (L145).
- a11. The strike lattice of a pair about its birth column `k` (`g = 6k-1`, `g+2 = 6k+1`, "teeth `+-k` in both gears") - the straddle ladder (L182-189); the protected multiples `t*k`, `2 <= t <= g-2` (L192-193).
- a12. The walk's start and arc: `k0 = -c (mod q)` where `6c = 1 (mod q)`; `d = 2c mod q` (L206-207).
- a13. `k_0' = k(g-1) = 6k^2 - 2k`: "the first column of that pair's own walk one level up" (L257-258).
- a14. What counts as a rule: "(i) a statement about **positions or residues**, not a rate; (ii) checkable with an exact exception count over a stated range; (iii) **uniform across levels**" (L49-51).

## Laws, each with its status

- b1. The correspondence (C): machines run directly for `y = 5..199` against the twin pairs, "0 mismatches" (L160-161). Argued in 0.1 (L23-26).
- b2. `N(y)` = 2, 4, 7, 9, 15, 17, 21, 28, 30, 41 at `y = 5..37`; `N(101) = 201`, `N(1009) = 8278`, `N(4999) = 130343`; "The minimum over all primes `y <= 5000` is `N(5) = 2`" (L161-162). Exact.
- b3. P1.1: for all 2,159 twin pairs with `g <= 200000`, none of the other three pinned classes "has a representative at or below `(g^2-1)/6`, the top of *every* lower machine's window (0 exceptions)" (L170-172).
- b4. P1.2 (no cross-pair coincidence in a lower window): "CONFIRMED, proved, 0 exceptions" (L124). No proof text for it appears in the document.
- b5. N5 (the straddle ladder): `t = 6m+1 : g strikes t*k - m, g+2 strikes t*k + m`; `t = 6m+5 : g strikes t*k - (m+1), g+2 strikes t*k + (m+1)`; "0 mismatches at 26 pairs over 400,000 columns; and the pair strikes no multiple `t*k`, `2 <= t <= g-2`, 0 failures" (L186-193, L281-282). Mechanism given (L315-317); "elementary" (L331).
- b6. N1 (the one-strike rule): the walk from `q^2` "begins on a tooth of the top gear" (667 walks, 0 exceptions); the next strike is `d = 2c mod q` higher (667, 0 exceptions); "`L < d` ... 667, **1** (`q = 53`: `L = 27`, `d = 18`)" (L206-208, L246-251). Measured, every prime gear 5..4999.
- b7. N2 (the square-gate top layer): "the largest layer that hops is the top gear itself if and only if `q^2 - 2` is prime. Exceptions over the same 667 walks: **zero** in both directions (153 walks with the gate open, all with `T = q`; 514 with it shut, none with `T = q`)" (L253-255). Measured; mechanism L298-304.
- b8. N3 (the transfer rule): "A gear `h` that strikes column `k + j` at the birth level strikes column `k_0' + i` if and only if `h | (6j)^2 + 6i - 2` or `h | (6j)^2 + 6i` (h hit the LOWER member at k+j); `h | (6j+2)^2 + 6i - 2` or `h | (6j+2)^2 + 6i` (UPPER member)"; "Exceptions in 832,915 checks (341 pairs, `|j| <= 8`, `i <= 40`): **zero**"; at `i = 0`, `j = +-1` "the entire admissible set is `{7, 17, 31}`, and the census on real machines produced exactly those three gears and no other (3,093 carry-overs of 50,906)" (L257-271; census `{7: 1663, 17: 1149, 31: 281}` L242). Derived by substitution (L306-309).
- b9. N4 (the pair's own frame): "the two newest gears each strike the next level's walk interval **once**, at `k_0'` (gear `g`) and at nothing until `k_0' + 2k` (both gears), i.e. `(g+1)/3` columns on. Checked at all 667 landings (identity and spacing), with the whole `2k` gap brute-forced at the 30 smallest: **0 failures**. At the 17 landings whose own walk was also computed, `L(g) < 2k` in every case." (L273-279).
- b10. N6 (gear 5 owns a flank): "Every opening has at least one neighbour struck by gear 5, and both exactly when `k = 0 mod 5`. 8,309 openings, 0 exceptions." (L284-285). Mechanism L319-320; "the gear-5 lock (node 5g) read at a single column" (L285-286).
- b11. Walk statistics, 667 walks: "length min 1, median 19, max 265 (at `q = 4637`)"; "gear 5 makes 7,564 of 18,743 (40.4%), gear 7 makes 3,273 (17.5%), gears above `sqrt(q)` make 2,827 (15.1%). Distinct layers used per walk: min 1, median 9, max 44 - a median of 3.2% of the machine's gears" (L199-202). Measured.
- b12. "Above `q = 53` the tightest walk is `q = 137` with `L = 24` against `d = 46` (ratio 0.5217); median `L/d = 0.0231`, 90th percentile 0.1086" (L211-212). Measured.
- b13. Chain: "`g_{n+1} - g_n^2 = 6 L_n - 2` exactly at every level (0 exceptions), which is just the landing column read as a number" (L217-218); 97 levels from 46 starting primes (L216).
- b14. P2.3: "over 827 (level, hop gear) pairs the landing's only residue constraint modulo a hop gear is non-divisibility" (L220-221).
- b15. P2.4: "`T_n` takes 53 consecutive-pair values with 23 conflicting successors"; "`T_n > sqrt(g_n)` at 85 of 97 levels; `T_n = g_n` at 23 (the square-gate share, 23.7% against 22.9% of primes with `q^2-2` prime)" (L222-224).
- b16. P2.5: "walk lengths increase along 33 of 44 multi-level chains, not all; `L_n <= g_n` at every level" (L225-226).
- b17. P2.6: "nine `g` values are reached by two chains, and every one is chain inclusion" (L227-229).
- b18. The free flank: "smallest striker min 7, median 11, max 907; struck by no gear of the machine at 340 of 5,567 free flanks - those are the 170 prime quadruplets in the range, each counted from both ends" (L236-238).
- b19. Frame consequence: "level n's window is the top part of level n+1's pre-window, and a machine has no opening below its own window" (L43-45). Argued; called "a restatement of the horizon lemma" (L329-330).
- b20. "`{5..q}` has a twin gear pair `(g, g+2)` with `sqrt(q) < g` for every prime `q >= 7`" in the computed range (L164-165); "That count is `N` of the level below, so it is the same statement, not a second one" (L165-166).
- b21. Cited kernel law: "the two-teeth kill-spacing law, kernel `TwoTeeth.kill_spacing`" (L291-292).
- b22. Protected multiples' openness: "`t=5`: ratio 1.62 against `5/3 = 1.667`; `t=7`: 1.35 against `7/5 = 1.4`; `t = 2,3,4,6`: 0.91-1.00" (L194-195). "A rate, and an old one".

## Regularities whose mechanism is open

- c1. `L < d` at 666 of 667 walks, one exception `q = 53`; above 53 the worst ratio is 0.5217 and the median `L/d` is 0.0231 (L208-212). The document: "not forbidden by anything ... Both rules therefore rest on the same open size statement" (L372-376).
- c2. `N(y) >= 2` at every prime `y <= 5000` (L162).
- c3. "`L(g) < 2k` in every case" at the 17 landings whose own walk was computed (L278-279).
- c4. "`L_n <= g_n` at every level" of the chains (97 levels) (L226).
- c5. "at `q = 53` the second `q`-strike happens to carry a smaller striker, so N2 survives it" (L303-304).
- c6. Hop shares: gear 5 40.4%, gear 7 17.5%; "a median of 3.2% of the machine's gears do all the work of any one walk" (L200-202, L360-361).
- c7. `T_n > sqrt(g_n)` at 85 of 97 levels (L223).
- c8. Walk lengths increase along 33 of 44 multi-level chains (L225).

## Construction arguments

- g1. The correspondence: "a gear `q <= y` strikes column `u_g` iff `q | g` or `q | g+2`, and `g`, `g+2` are primes greater than `y`", so `u_g` is an opening of `{5..y}` for every prime `y < g` (L25-26). Complete.
- g2. The frame: "a machine has no opening below its own window (every column `k <= q/6` has a member `<= q+1`, hence a member that is either a gear or has a prime factor below `sqrt(q)`)" (L43-45). Complete.
- g3. P3.1: "a gear pair's entire action is a function of its birth column alone - the teeth of `6k-1` and `6k+1` are `+-k`, so nothing but `k` crosses from level `n` to level `n+1`" (L105-107). Completed by N3.
- g4. N1/N4: "the column holding `q^2` has `6k_0 + 1 = q^2`, so `6 k_0 = -1 (mod q)` and `k_0 = -c` - the walk begins standing on one tooth. It therefore has a whole tooth arc of room before the top gear can interfere again, and the arc is `d = 2c mod q`, one third or two thirds of `q`" (L292-295).
- g5. N2: "Gear `q` is its smallest striker iff nothing below `q` divides `q^2 - 2`, i.e. iff `q^2 - 2` is prime ... For `q` to be the smallest striker of a *later* traversed column `x`, one member must be `q m` with `m` free of primes below `q`, hence `m >= q` and, `m = q` being the start, `m >= q + 2`: that column is at least `d` further on. So the only way to break N2 is a walk with `L >= d`" (L298-303).
- g6. N3: "If `h` strikes `k+j` on the lower member then `6(k+j) - 1 = 0 (mod h)`, so `g = 6k - 1 = -6j (mod h)` and `g^2 = (6j)^2 (mod h)`. The members of column `k_0' + i` are `g^2 - 2 + 6i` and `g^2 + 6i`. Substituting removes `k` and `g` entirely." (L306-308). Complete; conclusion "this recursion has no memory: the only datum that crosses a level is the birth column `k`, and even that enters the next level only through `g = 6k-1` as a modulus" (L311-313).
- g7. N5: "`k` is invertible modulo both `6k-1` and `6k+1` (`6k = 1` and `6k = -1` respectively), so `t k = +-k` forces `t = +-1` modulo the gear" (L315-316). Complete.
- g8. N6: "Gear 5's teeth are `+-1 mod 5`, so an opening is at `k = 0, 2, 3 mod 5`; each of those puts at least one of `k+-1` on `+-1 mod 5`, and `k = 0` puts both." (L319-320). Complete.
- g9. P1.3: "moduli `g_1(g_1+2)` and `g_2(g_2+2)` are coprime, so the intersection is a CRT class, non-empty once the window exceeds `g_1^2 g_2^2` columns" (L177-178).
- g10. N4: "`k_0' = 6k^2 - 2k`, which is `2k` columns below the pair's twin-product column `6k^2`; both are strikes of the pair, and they are consecutive strikes of each member. So the two newest gears each strike the next level's walk interval **once**" (L273-276).
- g11. Interpretation: "The newest gears are almost inert where they are needed ... So the question 'does the walk from `q^2` land soon' is decided by the *old* gears" (L357-360).
- g12. P3.2: "the new pair never strikes `k-1` or `k+1` (teeth are never adjacent ...); so flanking strikers are always old gears" (L111-112).
---

## The owner's words

- d1. "The self-similarity the human asked about is real and is now stated exactly: an opening of level `n` is a gear pair of level `n+1` whose teeth are its own birth column, the window of level `n` is the top of the pre-window of level `n+1`, and the pair's only coincidence visible at its birth level is the birth column itself." (L385-388). The question is carried by the title and the parent observation: "the gears of a machine are primes, so a twin gear pair of a large machine IS an opening of a small machine inside that small machine's window; each level's openings are the next level's gears" (L3-5; not attributed by name there).

## Open leads

- f1. N1's exception `q = 53` and whether `L >= d` recurs above 4999: "That happens once in range (`q = 53`) and is not forbidden by anything" (L371-372).
- f2. "Both rules therefore rest on the same open size statement" (L375-376) - the statement `L < d` is not taken further.
- f3. P3.3's second half - "whether the openings with an unusually large smallest flanking striker are distinguished in any positional way at the next level" (L113-115): the scorecard's answer gives N6 and "median 11, max 907" (L135-136); no next-level result is reported.
- f4. N4's `L(g) < 2k` is checked at only "the 17 landings whose own walk was also computed" (L278-279).
- f5. P1.2 is marked "proved" (L124) and no proof is written in the document.
- f6. "the question 'does the walk from `q^2` land soon' is decided by the *old* gears: 40% of hops are gear 5, 58% gears 5 and 7" (L359-361). Stated; not followed.
- f7. Filing instructions not shown as done in this document: N6 to node 5g (L286), N5 "should be presented" as one line of algebra (L333), (C) "to the route" (L381-382).
- f8. Free flanks struck by no gear are "the 170 prime quadruplets in the range" (L237-238): noted only.
- f9. Chains are iterated only "while `g_n < 10^6`" (L149).
