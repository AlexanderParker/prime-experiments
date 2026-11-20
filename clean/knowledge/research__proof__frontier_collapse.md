# research/proof/frontier_collapse.md

## Objects

1. Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; `q'` the incoming gear; `F_old = F(M)`, `F = F(M + q')`; `N_old` openings per old period; `m_old(v)` old gaps of size `v` per old period (L27-29).
2. `u = 6^{-1} mod q'`, `d = 2u`; letters `a_L = min(2u mod q', q' - 2u mod q')`, `b_L = q' - a_L` (file 05 T1) (L29-31).
3. Fusion word: "every gap `G` of `M + q'` is a run of `J >= 1` consecutive old gaps `(p_1, ..., p_J)` -- its fusion word -- whose `J - 1` interior openings are all struck by `q'` in one copy and whose two outer openings are not" (L33-35).
4. `mx(G) = max_i p_i` (the largest piece); `rest(G) = |G| - mx(G)` (the rest) (L37).
5. `Rest(a) = max { rest(G) : mx(G) = a }` over every gap of one full period of `M + q'`; the frontier is `a -> Rest(a)` (L9, L38-39).
6. The budget line `B(a) = F_old + q' - a` and the slack profile `s(a) = B(a) - Rest(a)` (L40-41).
7. The budget slack `min_a s(a) = F_old + q' - F` (minimiser `a*`) and the top slack `s(F_old)` (L43-45).
8. Neighbour quantities of the old machine: `n1(v)` = max over gaps of size `v` of max(left neighbour, right neighbour); `N(v)` = max of (left + right) (L47-50).
9. Classification of an attaining fusion word: left-heavy / right-heavy / balanced; one-sided (maximum is an END piece) / interior (L52-54).
10. M1 (suppression): "the old record's neighbours are short" (L72-73).
11. M2 (chain law): "a difficulty in being an INTERIOR piece" (L65-71).
12. M3 (rarity): `Rest(a)` "collapses with the sample" (L61-64).
13. The rarity null `n1_0(a)`: "the largest `r` such that `m_old(a) * P(a neighbour of a uniformly random old gap is >= r) >= 1`" (L112-114); "the largest neighbour expected from `2 m(a)` unconditional draws" (L366).
14. Interior-legal: size `= 0, +d` or `-d (mod q')` and `>= a_L` (L68, L286).
15. `has(a)`: occurrences of size `a` with a letter-sized neighbour (L310, L326 column, L394); `pbar` the machine-wide rate (L394).
16. `Rest_2(a)`, `Rest_{J>=3}(a)`: the frontier restricted to two-piece / three-or-more-piece fusions (L173, L409-410, L532).
17. `F_2(M)`: "the largest adjacent pair of the old machine" (L532-533).
18. The deep-chain cap `Rest(a) <= (J_max - 1) a` (L123).
19. `a_0`: threshold with `Rest(a) <= q'` for `a >= a_0` (L121, L444).
20. The uncovered band (L125, L563-565).
21. The family: "20 members plus the real machine at 13->17, 17->19, 19->23, full periods each; 400 further members at 13->17 and 17->19 with the incoming gear at its real tooth" (L165).
22. The budget violators (node 2f.i), incoming tooth swept (L166, L461-469).
23. The availability gate (L577-581, L604-606).

## Laws, each with its status

1. `F(M + q') = max over old sizes a of ( a + Rest(a) )`, "the forest rewrites the record exactly" (L5-7, L43). Status: exact (from the parent).
2. The budget inequality `F(M + q') <= F(M) + q'` "is exactly `Rest(a) <= F_old + q' - a` for every `a`" (L12-13). "The measured `Rest` lies under that line everywhere" (L13-14). Status: measured, 8 rungs; budget slack 4, 9, 9, 10, 12, 14, 20, 16 (L185-192).
3. `s(F_old) = q' - Rest(F_old)`: "identity", 8 of 8 (L180, L680).
4. The minimiser of `s` is the `a` at which the record is made, 8 of 8 "(it must be: `s(a) = F_old + q' - (a + Rest(a))`)" (L194-195).
5. THE TOP LAW: "`Rest(F_old) = N(F_old)` if `F_old = 0, +d` or `-d (mod q')` (and `>= a_L`), and `Rest(F_old) = n1(F_old)` otherwise" (L285-289). Status: "new, exceptionless, 8 of 8 rungs"; "measured" (L674).
6. `has(F_old) = 0`: 7 of 8 rungs (rung 7 excepted), measured (L309-311, L675).
7. "`n1(F_old) < a_L` or (`n1(F_old) >= a_L` and no neighbour of legal residue)": 8 of 8, measured (L311-321, L676).
8. THE FUSION-RATE IDENTITY: over the `q'` copies an old gap of size `v` lies inside a merged gap in exactly 4 / 3 / 2 copies and is interior in 0 / 1 / 2 copies according as `v` is generic / `+-d` / `0 (mod q')` (L351-354). Status: "proved here from file 05 (A), (C) + verified", 137 (rung, size) cells, 0 exceptions (L349, L673).
9. The regime switch (availability gate): not interior-legal and `has(a) = 0` implies no `J >= 3` fusion with `a` as largest piece, so `Rest(a) = Rest_2(a)` (L406-410). Status: "proved (file 05 T2) + verified", 40 cells, 0 exceptions (L677).
10. (A): `a >= 0.9 F_old` implies the attaining fusion is `J = 2`, unless `a` is interior-legal (then `J = 3` with `a` in the middle). 15 of 15 cells, measured (L247-263, L678).
11. (B): in the band `a in [0.5, 0.8] F_old` every interior piece of every attaining word is a letter. 26 of 26 `J >= 3` cells (of 39); "forced (file 05 T2) + verified" (L265-268, L679).
12. `Rest(a) <= q' + 3`: 8 of 8 rungs, "measured (tight once)" (L439, L681).
15. `max_a (a + Rest_{J>=3}(a)) = max_{J>=3} Q*_J`: 6 of 6 rungs on record, "gate against 2g.i" (L537-538, L684).
16. Family budget violators break at an interior-legal `a`: 5 of 5, measured (L471, L685).
17. No convex slack line: 63 of 63 family members; 5 of 5 real rungs from 17 up; measured (L451, L686).
18. Interior gap of a fusion must be `= 0, +-d (mod q')` and hence `>= a_L` (file 05 T2) (L67-68). Status: "the interior-gap floor `>= a_L` and the alternation grammar (file 05 T2-T3, kernel)" (L558-559).
19. File 05 (A): "each old opening is struck in exactly two of the `q'` copies, and the map copy -> deletion phase is a bijection" (L107-108). Cited.
20. File 05 (C): "the outer opening at distance `w` from the junction is struck in the same copy iff `w = 0, +-d (mod q')`" (L109-111). Cited.
21. "`max order = 1 + D_{q'}` (merge_forest 3.1, proved)" (L559).
22. The deep-chain cap `Rest(a) <= (J_max - 1) a`, listed among "Proved parts", "covers `a <= (F_old + q')/J_max` = 14 at m31" (L559-560).
23. The reduction: "the budget follows from (i) the pair statement and (ii) `a + Rest_{J>=3}(a) <= F_old + q'`" (L556-557). Stated.
24. The pair statement `F_2(M) <= F(M) + q'`: "node 1, OPEN, free through m31 (`F_2 - F = 4, 5, 7, 6, 5, 12, 10` against `q' = 7, ..., 31`)" (L550-551).
25. The availability gate is monotone at the top: "`has(a) = 0` at every `a` above 35 at m31, above 25 at m29, above 20 at m23 (with the legal `a` excepted)" (L577-578). Measured.
26. "Measured only: the top law, the neighbour shortness `n1(F_old) <= 7` at 8 of 8 rungs, and the suppression deficit." (L560-561).
27. Instrument gates "all passed" against merge_forest 2.1-2.2, 3.3 and neighbour_profile 2.3 (L169-174).

## Regularities whose mechanism is open

1. Neighbour shortness of the old record: `n1(F_old) = 2, 2, 3, 5, 7, 5, 5, 2`, `<= 7` at 8 of 8 rungs (L315, L497, L561). "Measured only" (L561). The top law's smallness rests on it: "Both branches of the law are small because the old record's neighbours are short." (L304-305). mechanism: open for the shortness is written; "one is bounded and the other grows like `q'/3`" (L498) uses the measured bound.
2. The top law itself, "measured", 8 of 8 (L674).
3. `has(F_old) = 0` at 7 of 8 rungs (L309-311); at `a = F_old` "what rarity alone predicts" (L402-403), but at `a ~ 0.65 F_old` "the observation is a tenth of it -- suppression again, and by a factor 10, not 2" (L403-404). mechanism: open for the factor.
4. `Rest(a) <= q' + 3` at 8 of 8 rungs, tight once (L439, L681). mechanism: open.
5. `Rest(a) <= q'` for `a >= 0.605 F_old`, 8 of 8 (L444-445). mechanism: open.
6. `max_a (a + Rest_2(a)) = F_2(M)` at 7 of 8 (L532-535); the one failure is explained ("the `F_2` pair `3 + 5` is not legally fusible"); the equality at the other 7 is stated without argument.
7. The budget inequality on the real machine (slack `>= 4` at 8 of 8 rungs, L185-192), the branch's root statement; open here.
8. The pair statement "free through m31" (L551); OPEN.
9. Family budget violators: 5 of 5 break at an interior-legal `a` (L471-475, L685). Measured, mechanism: open.
10. Monotone availability gate at the top (L577-578). Measured, mechanism: open.
11. `a*/F_old in [0.55, 0.75]` at the three real top rungs (0.600, 0.676, 0.581 / 0.698) (L238-239), while the family gives 8, 11, 5 of 20 (L452-454). mechanism: open for the real machine's band.
12. Suppression deficit `n1_0 - n1` of 7-11 columns on average for `a >= 0.5 F_old` (L368-385); "a rarity factor of about 2.3 and a suppression factor of about 1.6-2.3" (L387-389). Measured; suppression is referred to `docs/novel/suppression-law.md` as "a conditional-mean statement; the extremal form `n1(F_old) <= 7` is not on it" (L623-625).
13. The rung-31 maximum-rest word `(7, 10, 21, 10, 7)` is "a palindrome whose three interior pieces `10, 21, 10` are the two letters of 31" (L426-428). Noted without mechanism.
14. The real machine's `Rest(F_old)` never exceeds 7 over 8 rungs while violating counterfactuals reach 21 and 14 (L586-587).

## Construction arguments

1. `Rest(a) = 0` at least for every realised old size "(a survival has `J = 1`)" (L39). Complete.
2. M2 (L65-71): "by CRT every single old opening is struck in exactly two of the `q'` copies, so a ONE-junction (two-piece) fusion is essentially always available -- but ... an interior gap of a fusion must have size `= 0, +d` or `-d (mod q')` and hence `>= a_L` ... A gap that cannot be interior can never claim BOTH of its neighbours, so its `Rest` is a one-sided sum and never the neighbour sum `N`."
3. What CRT gives and does not (L107-111, L346-360).
4. Fusion-rate identity, "Proof in a line: the gap's two openings are struck in 2 copies each; the two pairs coincide in 0, 1 or 2 copies according as `v` is generic, `+-d`, or `0` mod `q'` ... Fused = union, interior = intersection." (L356-358). Complete.
5. Why no third piece (L307-321): "A `J >= 3` fusion with the old record at an END needs the record's own neighbour to be an INTERIOR gap of the fusion, hence `= 0, +-d (mod q')` and `>= a_L`".
6. The regime switch (L406-410): no letter-sized neighbour and not interior-legal, so "no `J >= 3` fusion exists with `a` as the largest piece". Complete (proved from file 05 T2).
7. The three tolls (L481-499): junction free; "The second junction is not free"; "The old record has no such neighbour".
8. The interior maximiser (L501-506): "`a ~ 0.65 F_old` is common ... so some occurrence does have a letter-sized neighbour, the second junction opens, and the word becomes `(big, letter, bigger)`".
9. The saw (L510-517): "`s` dips wherever a `J >= 3` fusion is available at `a` and rises wherever only `J = 2` is ... the saw's period is the letters' arithmetic".
10. Scope of the neighbour law (L521-528): "It bounds `Rest(a)` only for `J = 2` (one neighbour) and for `J = 3` with `a` in the MIDDLE. For `J = 3` with `a` at an END the rest reaches two steps away". Complete, with the 7 cells.
11. The minimal statement (L547-557): budget = pair statement plus the `J >= 3` part.
12. The availability gate (L577-581): "once `has(a) = 0` the frontier is `Rest_2` and hence the pair statement."

## The owner's words

None quoted. The document refers to "the brief" without attributing words to the human: "a third mechanism beside the brief's two" (L64); "the brief's three quantities" (L323); "the pre-registered "whichever quantity separates the two regimes"" (L389-390); section headings tagged "(item 1)" to "(item 7)" (L178, L217, L242, L283, L362, L415, L447, L545, L669).

## Open leads

1. The child named by the branch: "the availability gate `has(a) > 0` -- for which old sizes `a` does some occurrence have a neighbour of size `= 0, +-d (mod q')` and `>= a_L`? It is a statement about `M` alone ... That is the child this branch names." (L641-645; also L579-581). Not picked up in this document.
2. "the pair statement `F_2(M) <= F(M) + q'` -- node 1, OPEN" (L550-551).
4. "The exact residual, at m31 ... the uncovered band is `a in [15, 25]` ... and it contains one of the two record maximisers" (L563-565).
5. "Measured only: the top law, the neighbour shortness `n1(F_old) <= 7` at 8 of 8 rungs, and the suppression deficit." (L560-561).
6. Under `Rest(a) <= q' + c`: "together with the top law it leaves the three cells `a in {F_old - 2, F_old - 1, F_old}` to be covered separately" (L440-443).
7. "A proof must be case-split on availability, not on the size of `a`." and "The correct coordinate is not `a` but the pair (`a`, is a `J >= 3` fusion available at `a`)." (L515-517). Direction stated; no such proof here.
8. "the extremal form `n1(F_old) <= 7` is not on it" (the suppression law) (L624-625).
9. "Outside: not checked (no web access)." (L625).
10. Results outputs untracked (L18-19).
