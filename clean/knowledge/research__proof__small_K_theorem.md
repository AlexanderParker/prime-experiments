# research/proof/small_K_theorem.md

## Objects

1. Column, gear, strike (L19-20): "Column `k` is the pair `(6k-1, 6k+1)`. A **gear** is a prime `g >= 5`; it **strikes** column `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} (mod g)`."
2. Separation and arcs (L20-22): "`d_g = 2 u_g = 3^{-1} (mod g)`; the **short arc** is `a_g = min(d_g, g - d_g)`, the **long arc** is `g - a_g`, and `3 a_g = g -+ 1`."
3. Covers (L24-25): "A set `S` of gears **covers** `L` if there are phases (equivalently, integer translates of the run) making every one of `L` consecutive columns struck by some member of `S`."
4. `F(S)` and `A(K)` (L25-26): "`F(S)` is the least `L` that `S` cannot cover; `A(K) = max{F(S) : |S| = K, S a set of K distinct primes >= 5}`."
5. `W(K)` and the open lemma (L32-33): "`W(K) = (p_{K+1}^2 - 1)/6` with `p_{K+1}` the `(K+1)`-th prime above 3"; "The open lemma is `A(K) < W(K)` for all `K`."
6. Theorem A (L45-46): "For `K <= 10`, no `K` primes above 3, each striking two residue classes at its own separation `3^{-1} (mod g)` with any phase, cover `W(K)` consecutive columns."
7. Theorem B (L47-48): "`A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`, with the mechanism (hole-distance dictionary of the small part + the domino supply of the big part) written out."
8. The type-lemma split (L156-158): "small means `g - a_g <= L-1`, i.e. `g <= 1.5 L`"; small pool `Sm(L)` (L208).
9. The split by `g < L` and `T(L)` (L158-160): "`T(16) = {5,7,11,13}`, `T(22) = {5,..,19}`, `T(28) = {5,..,23}`".
10. The counting filter (L161-163): "`sum_{g in S} maxstrike(g, L) + 2 (K - |S|) >= L`".
11. Hole count and matching filter (L180-193); auxiliary gears (gears outside the small part, L183, L190).
12. The head collision (L195-198).
14. Engines (L113-117, L127): engine (1) "a direct exhaustive search over the phases of an explicit prime set"; engine (2) "the type-reduced search over ALL primes"; "The 0/1 feasibility program over the type-reduced item list".
15. The distortion route's quantities (L223-232): `eta`, the localised `eta`, "`eta_max = sum_g max(4/g^2, min(1, 2/m_g) min(1, 2/g + 2/L))`, `m_g = L/Q_{<g}`", "`L*(S)` ... the least `L` with `eta_max < 1`", `L*max(K)`.
16. The union bound (L281): "`sum_g 2 ceil(L/g) / L`".
17. The tiler function `h_S(L)` (L322): named, not defined here.

## Laws, each with its status

1. Recorded ladder (L29-30): `A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88, 101, 115` at `K = 1..12`. Status: "Recorded exact values (`research/proof/arc_multiset.md` R1)".
2. `W = 8, 20, 28, 48, 60, 88, 140, 160, 228, 280` at `K = 1..10` (L32-33).
3. G1 (L113-115): "`F({5..q}) = 5, 7, 11, 18, 25, 34, 43, 58` at `q = 7, 11, 13, 17, 19, 23, 29, 31`" reproduced by independent exhaustive search.
4. G2 (L116-117): the type-reduced search over all primes "reproduces `A(1..6) = 2, 5, 7, 16, 22, 28`".
5. G3 (L118-120): "`F({5,7,11,17}) = F({5,7,11,19}) = 16`, `F({5,7,11,23,29}) = F({5,7,11,23,31}) = 22`, `F({5,7,11,17,23,37}) = F({5,7,11,13,19,47}) = 28`."
6. G4 (L121-123): "Every type-reduced cover found at `K <= 5`, `L < A(K)` (47 of them) is realisable by an explicit set of distinct primes".
7. Theorem A (L127-133, L330-331): "**infeasible at `L = W(K)` for every `K = 1..10`** - the literal statement, with no appeal to monotonicity". Status: "proved, the case work by reasoning, the ten instances by exact finite certificate."
8. Infeasible at `L = A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88` and explicit covers of `A(K) - 1` columns listed (L135-148). Status: certified / explicit.
9. Ratio (L151-152): "`A(K) < W(K)` at `K = 1..10`, ratio `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31`."
10. Theorem B (L332-334): "proved; `K <= 3` entirely by reasoning plus a twelve-line table, `K = 4, 5, 6` by reasoning down to 5, 18 and 53 stated cases each settled by exhaustive enumeration."
11. Big-gear bound (L158-159): "a gear `g >= L` meets each of its classes at most once in the run and so strikes at most TWO columns." Status: stated with its reason.
12. Case table (L167-172): cases surviving the counting filter 0, 1, 5, 18, 53 at `(K, L) = (2,5), (3,7), (4,16), (5,22), (6,28)`; "every case is closed" (L178).
13. `K = 4` (L180-183): "**all five cases close on one number each**: the largest number of columns of a 16-run the small part can strike ... is 11, 13, 13, 11, 14 ... leaving 5, 3, 3, 5, 2 holes against the 4, 2, 2, 2, 0 that the auxiliary gears could take."
14. `K = 5` (L184-191): "14 of 18 cases close on the hole count; 4 need the matching filter".
15. `K = 6` (L192-193): "51 of 53 close on the hole count; two need the matching filter (`{5,7,11,17}` and `{5,7,11,17,23}`)."
16. The head collision (L195-198): "`maxstrike(5,L) + maxstrike(7,L)` is 12, 16, 20 at `L = 16, 22, 28` but the two gears can strike together at most 11, 15, 18 columns - a deficit of 1, 1, 2." Status: "(new ...)", computed.
17. The span lemma (L200-202): "a pair of columns at distance `t` inside a run shorter than the gear is struck by `g` only if `t = a_g` (t even, `g = 3t -+ 1`) or `t = g - a_g` (t odd, `g = (3t -+ 1)/2`). At most two primes span any distance, and the distance names them." Status: "(new in this form)"; proof in `docs/proofs/20`.
18. Second route (L208-213): at `L = A(K)`, "1, 1, 1, 35, 126 subsets at `K = 1..5`, **none covering**"; a cover found at `L = A(K) - 1`.
19. `A(3) = 7` by hand (L98): "2 cases, 4 hole sets, 12 pairings".
20. Audit, S5 (L234-237): "`L*max` = 2.00, 5.03, 10.32, 16.07, 24.98, 40.34, 76.55, 106.5, 158.9, 254.6, 632.9, 1025 at `K = 1..12`, below `W` through `K = 10` and above from `K = 11`." Status: arithmetic reproduced.
21. Audit, S4 (L239-242): "over every `K`-subset of the fourteen smallest gears, `K = 1..6`, the maximum of `L*` is attained at the `K` smallest gears, with no tie elsewhere." Status: numerical; "not tested above `K = 6`" (L95).
22. Audit, S3 (L244-252): five instances where "The envelope is BELOW the truth", e.g. "g = 5, L = 88 (K=6 window): true 0.16736 envelope 0.16000".
23. Audit, S2 (L260-274): nine covering sets with exact localised `eta` 0.7500, 0.9167, 0.6933, 0.6980, 0.8302, 0.9628, 0.9325, 0.9233, 1.0081; "Eight of the nine have `eta < 1` on an interval they cover."

## Regularities whose mechanism is open

1. The ratio `A(K)/W(K)` (L151-152): "0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31". Reported, mechanism: open.
3. The head-collision deficit 1, 1, 2 at `L = 16, 22, 28`, and "The counting filter's tight case is always `S = {5,7}`" (L195-198). Values reported; no derivation in this file.
4. Every optimal set listed in G3 contains `{5, 7, 11}` (L119-120). The document does not remark on it.
5. Every cover of `A(K) - 1` listed at L139-148 uses gears 5, 7 and (from `K = 3`) 11. The document does not remark on it.

## Construction arguments

1. Big gears strike at most two columns (L158-159): "a gear `g >= L` meets each of its classes at most once in the run and so strikes at most TWO columns." Stopped: complete; feeds the counting filter (L163).
2. The span lemma (L200-202): "struck by `g` only if `t = a_g` ... or `t = g - a_g` ... At most two primes span any distance, and the distance names them." Stopped: complete in this form.
3. The head collision (L195-198): "the two gears can strike together at most 11, 15, 18 columns ... The counting filter's tight case is always `S = {5,7}`, and the deficit kills it."
4. `K = 5` matching cases (L184-191): "by the span lemma a distance of 5 is spannable only by `(3*5 -+ 1)/2 = 7, 8` and a distance of 2 only by `3*2 -+ 1 = 5, 7` - gears 5 and 7, which are inside `S` already"; "every one of those primes is below 22, so none of them is an auxiliary gear, and no pair forms at all." Complete for `K = 5`.
5. Finite check (L69-70): "The type lemma makes the pool finite at each level, so the statement 'no `K` primes cover `L` columns' is a finite check for each `(K, L)`". Complete.
6. Monotonicity (L74-75): "Since coverability is monotone decreasing in `L`, infeasibility at `L = A(K) <= W(K)` gives Theorem A." Complete.
7. Completeness of the second route (L210): "Any `K`-set's small part sits inside one such `S`, so the enumeration is complete."
8. Type reduction is sound (L121-123): every type-reduced cover "is realisable by an explicit set of distinct primes ... So the type reduction is not inventing covers." Checked at `K <= 5`.
12. The `A(3)` gaps (L307-312): "'a big gear can join two holes only at an even distance' is true but the reason - the long arc is odd - is not given, and an ODD distance is joinable, by the gear `(3t -+ 1)/2`, which is why distance 5 has to be excluded by name (it is gear 7's long arc)".

## The owner's words

none attributed to the human. The parent file's item is quoted (L4-6, above) and "the brief" is cited three times:

## Open leads

1. "**What is still open.** No induction step. `A(K) < W(K)` for `K >= 11` is untouched" (L319-320).
2. "The residual is unchanged: a lower bound on the tiler function `h_S(L)`." (L321-322).
3. "the base a later induction would need" (L6): the base is written; no induction follows in this file.
4. "a solver whose infeasibility proof is not independently checkable; the four corroborations are listed in `docs/proofs/20` Status." (L316-318).
5. `A(7..10) = 37, 45, 68, 88` rest on the 0/1 program (L72, L135); Theorem B's mechanism is written to `K = 6` only (L47).
6. "This is a correction to `the_wall.md` 5f and `distortion_method.md` R7 and section 6 item 3." (L294-295).
7. S4 "not tested above `K = 6`" (L95).
