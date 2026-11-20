# research/proof/fusion_lemma.md

## Objects

1. Engine `M = {5..q}`: "the primes `5..q` acting on columns over the anchor `2, 3, 5`. Column `k` is the slot `(6k - 1, 6k + 1)`; gear `g` strikes column `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`" (L23-25).
2. Opening: "a column no gear strikes"; period `P = prod M`, `N` openings per period; a gap is the distance between consecutive openings; `F(M)` the largest gap (L25-27).
3. The next gear `q'`, `u = 6^{-1} mod q'`, `d = 2u mod q'`; at a phase `z in Z_{q'}` "the gear strikes offset `o` iff `o + z in {0, d} (mod q')`: two residue classes, the two teeth, at distance `d`" (L28-30).
4. Letters: gap value `v` is PAD if `v = 0`, UP if `v = d`, DOWN if `v = -d (mod q')`, else BAD. A word is legal "iff every letter is `PAD`/`UP`/`DOWN` and no two consecutive nonzero letters are equal"; equivalently "its `|w| + 1` openings all sit on the two teeth of ONE phase" (L31-34). Consistent start tooth (L35-36).
5. `D_k(M)`: "the set of realised `k`-windows, i.e. `k` consecutive gaps that occur in `M`" (L37-38).
6. `L = L(M)`: "the length of the longest realised legal word"; `J_max = L + 2`; a maximal word is "a realised legal word of length exactly `L`" (L39-40).
7. A `J`-fusion at phase `z`: `J` consecutive gaps with interior openings struck at phase `z` and the two outer not; `Q*_J(M; q')` = the largest span of a realised `J`-fusion (L41-44).
8. Level-`k` admissible `J`-word: "every `k` consecutive gaps of it lie in `D_k(M)`"; `B_k(M; q')` = largest span of a level-`k` admissible `J`-word, `J <= J_max`, that fuses at some phase; `Phi := B_{L+1}` (L45-47).
9. The fusion lemma ("the brief's statement"): "for every engine `M` and next gear `q'`, every level-`(L+1)` admissible word that fuses at some phase of `q'` has span `<= F(M) + q'`; i.e. `Phi(M; q') <= F(M) + q'`" (L48-50).
10. Neighbourhood of a maximal word `m` ("this branch's objects"): `P(m) := max { a : (a, m) in D_{L+1}(M) }`; `S(m) := max { c : (m, c) in D_{L+1}(M) }`; `N(m) := max { a + c : (a, m, c) in D_{L+2}(M) }`; `|m|` its span; `R(M; q') := max over maximal words m of [ P(m) + |m| + S(m) ]` (L51-56); `pred(m)`, `succ(m)` (L163-166).
11. A struck chain and its word (L136-141); the deepest fusion `(g_1, m, g_{L+2})` (L142-145); the relaxation at order `L + 1` (L146-149).
12. The covering problem for a window: "one phase `t_g in Z_g` per gear of `M` such that no gear strikes any of the `L + 2` opening offsets and every other offset of `[0, g_1 + |m|]` is struck by some gear" (L150-153).
13. The overshoot `Phi - F(M + q')`, the margin `budget - R` (L92, table L282-293).
14. "`c | P`": "the widest successor of `m*` in a realisation whose predecessor is `P(m*)`" (L278-280).
15. The tooth families: "gears `5, 7, 11, 13` with teeth `+-v_g`, `v_g` free, and `q' = 17` with free tooth: `2 x 3 x 5 x 6 x 8 = 1,440` machines" and `17 -> 19` (12,960) (L103-105, L364-365).
16. The remainder: `R(M; q') <= F(M) + q'` (L101-102, L224).
17. Hypotheses H1 (the budget at the step) and H2 (`R <= F(M) + q'`) (L419-421).
18. The missing lemma in its `L = 1` form: `2 P(b) + b <= F(M) + q'`, `P(b)` = "the widest gap of M ever adjacent to a gap of size b" (L431-436).
19. The root lemma: "the widest realised `(L+2)`-window of `M` whose middle is a maximal legal word (and every shallower `Q*_J`) is at most `F(M) + q'`" (L451-454).

## Laws, each with its status

1. Legality criterion (docs/proofs/05 (F); docs/proofs/10 Theorem 1), record law `F(M + q') = max_{J <= J_max} Q*_J` (docs/proofs/09), `J_max = L + 2` (docs/proofs/10), copy law (docs/proofs/05 (A)), covering characterisation (`order_law_37_41.md` 2.2): "cited, never re-derived" (L33-34, L43-44, L112-113, L134-135).
2. Lemma 1 (phases of a word): a legal word with a nonzero letter has exactly one start tooth; all-pad or empty has both. QED (L168-173). Formalisation: "`WordLegal` reading with a fixed start tooth (exists)" (L248).
3. Lemma 2 (automatic flanks): for maximal `m`, the opening before (after) `m` in a realised `(a, m)` (`(m, c)`) is not struck at any phase of `m`. QED (L175-181). Formalisation: "one application of `WordLegal.chain_iff_word`" plus `WordLegal.realisedWord_mono` (L249-251). Measured: "0 struck flanks" at all ten steps and "on all 14,400 machines of the two tooth families" (L301-305).
4. Theorem A (i)-(v): the relaxed `J_max` term of `B_{L+1}` equals `R`; `Q*_{J_max} = max_m [N(m) + |m|]` with no phase quantifier; `B_{L+1}(M; q') = max( F(M + q'), R(M; q') )`. QED (L183-205).
5. Corollary B: `B_{L+1} - F(M + q') = max(0, R - F(M + q'))`; `R - Q*_{J_max} <= P(m*) + S(m*) - N(m*)` (L207-212).
6. Theorem C: `Phi(M; q') <= F(M) + q'  <==>  F(M + q') <= F(M) + q'  AND  R(M; q') <= F(M) + q'`. QED (L214-218).
7. Status line: "PROVED (in writing, formalisable): Theorem A, Corollary B, Theorem C. Kernel: none yet." (L503). "Nothing here needs primality, periodicity beyond the copy law, or the sizes of any gap." (L254-255).
8. T1: `Phi = max(F(M+q'), R)` with `R = 6, 10, 10, 21, 30, 35, 60, 55, 75, 98`: "CONFIRMED ten of ten" (L460; gates L269-274).
9. T3: "At the seven steps with positive overshoot the binding word `(P, m*, S)` is not realised (seven of seven)"; `R - Q* <= P + S - N` with equality at six (L307-310, L462).
10. T4 mirror: "`P(m) = S(reverse m)` at every word, 0 exceptions", "by the column-`0` mirror `k -> -k`"; "(a fact)" (L96-97, L312-313, L463).
11. The remainder `R <= F(M) + q'`: MEASURED "at ten of ten (margins 3, 6, 10, 7, 7, 13, 3, 19, 20, 31)" (L504); the addendum makes it "11 of 11 steps" with margin 16 at `41 -> 43` (L575-579).
13. Record law on the families: "`F(M + q') >= Q*_{J_max}` at 14,400 of 14,400" (L383-384). Measured.
14. `L = 1, 0, 1, 1, 1, 2, 1, 3, 3, 2` at the ten steps, reproduced (L269).
15. m41 with respect to 43: "The maximal words ... are five, not one"; the 23 other legal 2-words unrealised; "all 35 legal 3-word extensions of the five were tested and none is realised: `L(m41) = 2`" (L335-340). By covering problems.
16. Addendum: `P(43, 43) = 5`, `R(m41; 43) = 118`, `Phi = B_3(m41; 43) = 118 <= 134`; `Q*_{J_max}(m41; 43) = 100 <= F(43) = 103`; "Struck flanks realised: none, at all five" (L575-580).
17. m23 fact at `23 -> 29`: "no gap of size 27..34 ever sits next to a gap of 10" (L321-322). Measured (exhaustive period).
19. Real teeth's position on the family: remainder margin at the 57th percentile at `13 -> 17`, 55th at `17 -> 19` (L376-381). Measured.

## Regularities whose mechanism is open

1. The remainder `R <= F(M) + q'` at ten of ten (then eleven of eleven) real steps: "a true, unexplained, non-generic inequality about letter neighbourhoods" (L511-512); "carried at the real steps by facts of the real teeth ... with mechanism: open found" (L413-414).
2. At `23 -> 29`: no gap of 27..34 of m23 adjacent to a 10; "it is decided by covering problems, and it has reason: open" (L321-323).
4. The record law family-wide, 14,400 of 14,400 (L383-384); "the equality is round 30's result and was not re-derived".
5. `41 -> 43` shows "the same picture as `37 -> 41` (`(21, 14, 41, 22)` against `(21, 14, 41, 15)`), one letter up" (L358-360). Noted; mechanism: open.
6. "the real teeth are ordinary on this statistic ... unlike on `F` and `F_2` (17-26th percentile)" (L379-381). Measured.
7. The budget H1 "hold[s] at ten of ten steps" (L420); root.
8. The maximal words are few: "1 to 5 words at every step to m41" (L472-473). Measured.

## Construction arguments

1. Automatic flanks (L62-64, proved as Lemma 2, L175-181): "a struck flank would extend the word to a realised legal word of length `L + 1`", "contradicting the definition of `L`". Complete.
2. Lemma 1 (L168-173): "PAD keeps the tooth, UP is only consistent from `t = 0` to `t = d`, DOWN only from `d` to `0`; the first nonzero letter fixes `t_1`". Complete.
3. "As `x_0` runs over one period of `M + q'` every phase `z` occurs (the copy law ...), so "some phase" and "somewhere in `M + q'`" are the same quantifier." (L134-135). Complete (cited).
4. Theorem A (L183-205): the relaxed term is the neighbourhood maximum because "`a`, `c` range independently". Complete.
5. The covering problem per window (L150-155): "the left window is one covering problem, the right window another, and the whole word a third; the relaxation drops the third." Complete as a description.
6. The brief's reading (L229-236): "A fused `J_max`-word is `(a, m, c)`: TWO gaps of `M` (each `<= F(M)`) and a word of letters between them whose sum is not bounded by `q'`".
7. What the covering characterisation gives (L238-246).
8. The mechanism at the tight step `23 -> 29` (L315-323): "the relaxation buys `60 - 43 = 17` columns by taking the two 25s from two different occurrences of the gap 10".
10. 4.2 second conjunct (L409-415): "not implied by the budget, not implied by the two-tooth construction, and carried at the real steps by facts of the real teeth ... with mechanism: open found." Stopped there.
11. Mirror: "`P(m) = S(reverse m)` ... by the column-`0` mirror `k -> -k`" (L96-97). Complete.
12. "No hypothesis on `L` helps: `L` enters only through which words are maximal" (L425-426). Stopped there.
---

## The owner's words

None attributed to the human. Words attributed to "the brief":

## Open leads

1. "(i) `R <= F(M) + q'` at the real steps beyond m41 (43, 47, 53, 59): `fl_next.py` does a step in a few hundred covering problems; the maximal words of m43 ..., m47 ..., m53 ... A failure at any step ends `Phi`'s role ...; ten more successes make the remainder a measured law with margins, still without a mechanism." (L534-540). Not picked up in this document (the addendum completes `41 -> 43` only).
2. "(ii) A mechanism for `P(b) <= (F + q' - b)/2` at `L = 1`: which gears forbid a gap of 27..34 beside a 10 in m23? A covering-problem census of `(a, 10)` for `a = 26..34` with the gear that kills each ... would name the obstruction per `a`" (L540-544). Not run here.
3. "(iii) Formalisation of Lemma 2 and Theorem A (v) in `WordLegal`" (L544-546); "Kernel: none yet." (L503).
4. `(43, 43)` "not reached" and the remainder "undecided on `(43, 43)`" (L350, L354-357): picked up by the addendum (L562-581), `P(43, 43) = 5`, holds with margin 16.
5. "The lower half at this step (B_2(m41; 43) > 134, k* = 3) is the order-law prover's item (order_law_beyond_41.md), not decided here." (L580-581); "the lower half (`B_L > F + q'`) is untouched" (L510).
6. The root lemma, tightest at `31 -> 37`: `(11, 12, 37, 28)`, `88 <= 95` (L451-454). Root.
7. Results untracked, including "The dictionaries `D_10(m29)`, `D_6(m31)` on disk (untracked, `fl_ladder.py`), which r66 computed and did not save" (L488-489, L560).
