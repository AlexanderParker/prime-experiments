# research/proof/gear_count.md

## Objects

1. Machine `M = {5..q}`; `u_g = 6^{-1} mod g`; "gear `g` strikes column `k` iff `k = +-u_g (mod g)`" (L23-24).
2. The two teeth "separated by `d_g = 2 u_g = 3^{-1} (mod g)`; the short arc is `a_g = min(d_g, g - d_g)` (so `3 a_g = g -+ 1`) and the long arc is `g - a_g`" (L24-26).
3. `n(M)` = number of gears of `M` = `pi(q) - 2`; "The brief's `pi(q) - 3` counts the gears ABOVE 7" (L26-27).
4. A stretch of span `S`: "a set of `S - 1` consecutive columns, all struck"; a maximal gap of span `S` has its two bounding columns open (L29-31).
5. A cover of a stretch: "a set of gears whose strikes include every column of it"; `cov(stretch)` = size of a minimum cover; `hold(stretch)` = number of gears striking at least one of its columns (L32-34).
6. `h_M(S)`: "the minimum, over every stretch of span `S` in the period of `M`, of `cov(stretch)`. Equivalently the least number of gears of `M` that can block `S - 1` consecutive columns" (L35-37). The NEEDED count.
7. `f_M(S) = #{g in M : g - a_g < S + 2}`, "the FORCED strikers of a span-`S` stretch" (L38-39).
8. `S_max^M(K)`: "the longest span any `K`-gear sub-machine of `M` can block = `max{ F(A) : A a subset of M's gears, |A| = K }`" with `F(A)` taken over `A`'s own full period (L40-42).
9. `W(q) = (q'^2 - 1)/6`, the window's top column; `F_W(q)` = the longest blocked stretch inside the window at rung `q` (L43-44).
10. The tool: `F(A)` by phase covering, "`A` blocks `L` consecutive columns iff one translate of each gear's tooth pair can cover `{0..L-1}`; `F(A)` is the least uncoverable `L`" (L50-52).
11. `A(K)`: "the free adversarial ladder", the best `K` gears by free choice over a pool of primes (L144, L229-239).
12. `S_sat = (q - a_q) - 1`, "one below the top gear's long arc" (L104-105, L175-176).
13. The umbrella bound: "a blocked stretch of span `S` contains a tooth of every gear whose long arc is below `S + 2`" (L8-9).
14. L4's sole-striker corollary: "in an above-record stretch every gear is a sole striker somewhere, so every gear is needed" (L9-11).
15. A bare domino of span `a_g`: a gear in state (ii) of the dichotomy (L286-289).
16. `h_A`: "the free minimum for a stretch of that span" (L344-347).
17. `K_columns(d)`: "the number of gears of the smallest machine with `F >= d`" (from `dead_branches_reopened.md`) (L250-251).
18. `drop(g)` of 5d.ii's deletion profile (L153, L217-218).
19. The effective machine at column `k`: "`{5..z}` with `z = sqrt(6k+1)` (the square gate, node 7d)" (L375-376).
20. Witness-cover quantities: strikes inside the run, waste, `sum 2/g` (L315-324).

## Laws, each with its status

1. The inversion identity ("stated, not predicted"): `h_M(S) = min{K : S_max^M(K) >= S}` (L46-48).
2. The umbrella bound: "proved, `flank_walk.md` F4/F13" (L38-39); "PROVEN" (L405).
3. L4's sole-striker corollary: "PROVEN" (L408).
4. The arc law `a_g = (g -+ 1)/3`: "PROVEN and ELEMENTARY (this branch)" (L410-411); "the recorded kill-spacing law `3 a_g = g -+ 1` (`docs/proofs/05`, `alignment-rules` 1.2)" (L485-486).
5. The dichotomy: every gear is either (i) `g - a_g < S + 2`, must strike the run, or (ii) `g - a_g >= S + 2`, contributes "at most a PAIR of columns at distance exactly `a_g`, or a single column". "proved here, elementary" (L283-291); table row "proof, not a check ... proved (R4)" (L446).
6. "two gears have the same short arc iff they are a twin prime pair" (L295-296). Proved in one line. Number of distinct arcs `n(M) - pi_2(q)`: 4, 5, 8, 10, 17, 30 at `q` = 23, 31, 47, 61, 101, 199 (L298-304).
7. G8, umbrella saturation: "`f_M(S) = n(M)` for every `S >= (q - a_q) - 1`, and `f_M(S) < n(M)` below it"; m7..m31, 8 machines, 201 spans; "exact, and a one-line consequence of the arc law" (L441). `S_sat = 4, 6, 8, 10, 12, 14, 18, 20` at m7..m31 and 664 at `q = 997` (L182).
8. G2: "`h_M(F(M)) = n(M)`: the record needs every gear"; m7..m31, "8 machines, all 1,013 non-empty subsets", "exact (lattice)" (L442; L212-214).
9. G9: "`f > h` somewhere, at every machine from m17", first at `S = 10` at each; exact (L443); maximum excess `f - h` = 0, 0, 1, 2, 3, 3, 4 at m11..m31 (L192-193).
10. "`S_max^M(K) >= F({5..p_K})` with equality only at `K <= 3` and `K = n`"; m17..m31; exact (L444).
11. `A(K)` = 2, 5, 7, 16, 22, 28 at `K = 1..6`: "EXHAUSTIVE and exact for `K <= 6` over the pool of all primes 5..149"; `K = 7, 8`: `>= 37`, `>= 45`, "certified lower bounds ... each proved by an exhibited cover" (L229-246). "`A(K)` unchanged when the pool grows 31 -> 101 -> 149", `K = 4, 5, 6`, exact (L445).
12. `S_max^M(K)` table for every sub-machine of `{5..7}` .. `{5..31}`: exact for every subset (L199-210).
13. `F - S_max^M(n-1) = 3, 2, 4, 2, 4, 9, 8, 13` at m7..m31; equals `min_g drop(g)`; exact, cross-check (L216-218, L448).
14. The one-gear sweep: `F({5,7,11,g})` over primes 13..103 is 16 iff `a_g = 6` (17, 19), else 11 (L269-277). Exact.
15. R7 inequality, "PROVEN": `S - 1 <= sum_{g : g - a_g < S+2} 2 ceil(S/g) + 2 (n - f(S))` (L421-424).
16. G6: `h(W(q)) > n(q)`, equivalently `A(n(q)) < W(q)`: "TRUE at the machines where it can be decided", `K = 4, 5, 6`: `A = 16, 22, 28` against `W = 48, 60, 88` (L384-393).
17. "`cov(window record stretch) >= h_A(F_W)`": 13 distinct stretches, rungs 7..997; "exact where `h_A` is exact (6 of 13), a bound elsewhere" (L447); `cov/h_A` from 1.0 to 1.7-2.1 (L370-371).
18. `A(K)/(K ln K)^2` = 0.52, 0.34, 0.24 at `K = 4, 5, 6`; `A/K^2` = 1.00, 0.88, 0.78 (L261-263). Measured.
19. Gates passed: the F ladder, 5d.ii's minimum covers, the m23 deletion value (L150-154).

## Regularities whose mechanism is open

1. `A(K)/F({5..p_K})` = 1.45, 1.22, 1.12, `>= 1.09`, `>= 1.05`, "measured falling" (L258-259); "appears to be shrinking" (L533-534). mechanism: open for the fall.
2. The sparing margin `F - S_max(n-1) = 3, 2, 4, 2, 4, 9, 8, 13`, "never 1, and growing"; at m31 "the gear that then goes is gear 23", "not the top gear" (L216-221, L495-497). mechanism: open for the size or for which gear.
3. `A(K) < W` at `K = 4, 5, 6` with "a margin of a factor 3.0, 2.7, 3.1 in span" (L392-393). Measured.
4. `cov/h_A` about two at the large window stretches; read as "the price of fixed phases, and it is the gear-count image of the span-side factor `F/W = 0.25` (a factor 2 in gears is a factor 4 in span)" (L370-374). The relation is asserted, not derived.
5. `f - h` crossover "at `S = 10` at every machine from m17" (L130, L191); the excess "grows" (L193).
6. "Extending the pool from 31 to 101 to 149 does not raise `A(4)`, `A(5)` or `A(6)`, so the optimum is a small-gear object" (L241-243). Measured.
7. The winning sets "are the near-perfect tilings (waste 1 and 2) and they have LESS counting capacity than the initial segments they beat" (L326-328). Measured.
8. "`F({5,7,11,17,g})` is 18 for every `g` except `g = 19` (arc 6, gives 21) and `g = 47` (arc 16, gives 20)" (L278-279). The arc-16 case is not explained.
9. "`cov` is far below `hold` and below `f`": at rung 919, struck by 133 of 155 gears, 70 forced, "32 suffice" (L366-369).

## Construction arguments

1. The inversion: "a span-`S` stretch covered by `K` gears is exactly a `K`-gear sub-machine blocking `S - 1` consecutive columns" (L47-48). Complete.
2. The tool: "over the full period of `A` every combination of phases occurs exactly once (CRT), so `A` blocks `L` consecutive columns iff one translate of each gear's tooth pair can cover `{0..L-1}`" (L50-52). Complete.
4. Umbrella saturation (L175-189): "past that every gear of the machine has its long arc below `S + 2`"; "`S_sat / q -> 2/3` exactly".
5. Forced is not needed (L191-195): "span 20 is blocked by 5 gears (`h = 5`) while all 9 are forced to strike it ... the umbrella bound cannot be used as a lower bound on the cover count". Stopped there.
6. The record needs every gear (L212-214): "The mechanism is L4's sole-striker corollary, not a new fact". Complete by citation.
7. The dichotomy (L283-291): "`g - a_g >= S + 2`: then `g > g - a_g > L`, so each of the gear's two residue classes meets the run at most once, and the long arc cannot fit inside it ... It is a bare domino of span `a_g`, and its size is invisible." Complete. Limit of validity at L333-337: "once `g < L` a gear is no longer a bare domino - its periodicity matters ... The rule holds where the gears exceed the run."
8. Arc collision (L295-296): "`a_g = a_h = a` with `g < h` forces `{g, h} = {3a-1, 3a+1}`". Complete.
9. The `K = 4` gap (L306-313): "The initial-segment machine is forced to spend two gears on one arc at every twin pair it contains; the free adversary is not ... gears 5, 7 and 11 at their best phases leave two holes 6 apart (columns 4 and 10), so the fourth gear must supply a domino of span exactly 6."
10. The window's redundancy (L370-374): "the only difference is that the window's gears sit at the phases the primes give them. So the measured redundancy is the price of fixed phases". Stopped there.
11. The smallest lemma (L399-417): parts PROVEN (umbrella, L4, arc law), MEASURED (`A(K)`).
12. The dichotomy inequality (L421-433): "each domino contributes at most two columns".
13. The mechanism paragraph (L455-469): "The machine `{5..q}` is one particular multiset of arcs, and not the best one: it is forced to buy both members of every twin pair, i.e. two copies of one arc.

## The owner's words

None attributed to the human.

## Open leads

1. Cheap: the same search with the arc list replaced." (L560-565). Not picked up in this document.
2. Child "5d.ii.i.b - the ratio `A(K)/F({5..p_K})`. Measured 1.45, 1.22, 1.12 and falling. Is it bounded, and by what?" (L566-568). Not picked up.
3. `A(K) < W(p_K')`, i.e. `A(K) < (p_{K+1}^2 - 1)/6` for every K" (L399-401); "MISSING, and it is the whole lemma: an upper bound on `A(K)` of the form `A(K) = O((K ln K)^2)` with a constant below `1/6`. No proven ingredient on the tree bounds `A(K)` above at all." (L414-415).
4. `A(K)` exact only to `K = 6`; `K = 7..12` certified lower bounds by hill climb (L145, L239-246).
6. "If that ratio is bounded - and it must be if the covering form is true - the bound has to come from the arc multiset, because size and capacity are both measured not to decide it." (L534-535).
7. The last window row's `h_A` "is an estimate: the F ladder stops at 161 and 242 is past it" (L346-347).
8. "Nothing here decides the asymptotic constant" (L263-264).
9. Results untracked (L14-15).
