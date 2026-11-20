# research/proof/monotone_functional.md

## Objects

- a1. Machine: "`M` a machine with gears `5..y`, period `P`, `N` openings, cyclic gap sequence; `q'` the next gear, `u = 6^{-1} mod q'`, `d = 2u mod q'`, teeth `{u, -u}`" (lines 27-28).
- a2. Letters: "`PAD` (`v = 0 mod q'`), `UP` (`+d`), `DOWN` (`-d`), `BAD` otherwise, legality = no two consecutive equal nonzero letters with pads transparent" (lines 28-30).
- a3. "`L(M)` the longest realised legal word, `J_max = L + 2`" (lines 30-31); "`L = max(L_bare, L_pad)`" (line 356).
- a4. "`a_L(q') = min(d, q' - d)`, the letter floor" (line 31); "which is `(q' -+ 1)/3` for the real teeth" (line 397).
- a5. The operator `T_{q'}`: "acts on the multiset of realised `K`-windows of consecutive gap sizes, `D_K^#(M)`, and returns `D_m^#(M + q')` exactly" (lines 33-34); written out at lines 184-190 (mark `o_i` STRUCK iff `o_i + z = 0` or `d (mod q')`; if `o_0` is unstruck the pair `(w, z)` is one opening of `M + q'`).
- a6. Branching identity (count side): "`n_J = C_{J-1} - 2 C_J + C_{J+1}` with `C_r = W_{r-1} + Z_{r-1}`" (lines 39-40, 192-193); size side "`m_{M+q'}(v) = sum_J sum over J-windows of span v of eps_J`, `eps_J in {0, 1, 2}`" (lines 193-195).
- a7. "`Q*_J(M; q')` is the largest span of a realised `J`-fusion; the record law is `F(M + q') = max_{J <= J_max} Q*_J(M; q')`" (lines 44-45); "a `J`-fusion is a run of `J` consecutive gaps of `M` whose two flanks are BAD and whose `J - 2` middles form a legal word" (lines 45-46).
- a8. "`F_J(M)` (the widest stretch of `M` carrying `J - 1` openings) is its free relaxation" (lines 47-48).
- a9. USEFUL: "A functional `Phi` on the closure's state is USEFUL if (i) `Phi(S) >= F(S)`, and (ii) `Phi(T_{q'} S) <= Phi(S) + c(q')` with `c` explicit and `c(q') <= q'`" (lines 50-52).
- a10. "`E_x(M) = sum over gaps of (g - x)_+`, and its densities `E_x / P` and `E_x / N`" (lines 84-85).
- a11. Second-largest realised gap value `F^{(2)}` and top-`J` sum of realised values (lines 81-83).
- a12. "`Phi_letter(M; q') = max_{J >= 2} [Q*_J - (J - 2) a_L(q')]` - the record's span with the mandatory interior cost removed" (lines 97-99); chain half "`Phi_3 = max_{J >= 3} [Q*_J - (J-2) a_L]`" (line 102).
- a13. The scale-free triple: "`W_1/N`, `Z_1/N`, `S = sum_{r>=2} C_r / N`, `Var(order)`" (lines 104-105); "`W_r/N` the legal-word density by depth, `Z_r/N` the all-pad density ... `Var(order) = 2[(q'-4) + S(q'-2)]/(q'-2)^2`" (lines 428-429).
- a14. "`mu(M) = P/N` be the mean gap and `X(M) = max_J (F_J(M) - J mu(M))` the maximum excursion" (lines 281-282); "`X = max_j S_j - min_j S_j` with `S_j = op(j) - jP/N`" (line 373).
- a15. Level-`k` admissible: "A `J`-word `(g_1, ..., g_J)` is level-`k` admissible iff every `k` consecutive entries of it lie in `D_k(M)`, the set of realised `k`-windows" (lines 479-481).
- a16. "`B_k(M; q') := max { span of a level-k admissible J-word that fuses at some phase, over J <= J_max }`" (lines 483-484).
- a17. "`k*`, the order of interaction the budget needs" = "the least `k` with `B_k <= F(M) + q'`" (lines 498-499, 517).
- a18. "`Phi(M; q') = B_{L(M)+1}(M; q')` = the widest span of a level-(L+1) admissible word, of order J <= J_max, that fuses at some phase of q'" (lines 762-763).
- a19. The band `[15, 36]` at `29 -> 31`: realised 3- and 4-piece fusions of m29 whose largest piece `a` lies in the band (lines 114-115).
- a20. Deletion phase: "copy `j` realises deletion phase `r_j = -u - jP (mod q')`, a bijection of `Z_{q'}`" (lines 180-181).
- a21. Instrument terms: `over0`, `loss` ("`loss = 0` certifies it", line 190), span threshold `theta` (lines 124, 161), `mmin` (line 589), base depth `K_0` (line 159).

## Laws, each with its status

- b1. `T_{q'}` reproduces the records: "`F = 5, 7, 11, 18, 25, 34, 43, 58, 88` at m7..m37 from the machine one rung below, with `over0 = 0` and `loss = 0` at every unpruned rung; `sum m = (q'-2) N` and `sum v m = q' P` exactly at all ten rungs" (lines 168-170); 91 at `37 -> 41` pruned (line 213). Status: M1 CONFIRMED (line 132), exact computation.
- b2. Budget on record: "Ten rungs, no violation; the slack is 4, 9, 9, 10, 12, 14, 20, 16, 7, 38 and is not monotone" (line 239). Measured, rungs `5->7 .. 37->41`, 0 exceptions.
- b4. "Law (proved here)": `F_J(M + q') - F_J(M) >= 2 J mu(M) / (q' - 2) - X(M)`, "which exceeds `q'` for every `J > (q' + X(M))(q' - 2) / (2 mu(M))`"; uses `mu(M + q') = mu(M) q'/(q'-2)` (lines 281-292).
- b5. "The second-largest realised value is budget-monotone at 9 of 9 rungs - increments 2, 3, 4, 6, 7, 10, 7, 15, 30" (lines 308-309); slack 5, 8, 9, 11, 12, 13, 22, 16, 7 (lines 667-668). Status: "a new measured law" (line 309), 0 exceptions in 9.
- b7. Excess: "`(a + b - x)_+ >= (a - x)_+ + (b - x)_+` for `a, b >= 0`" (line 331); "Every column rises at every rung, 0 exceptions in 54 entries" (line 684). Status: identity plus measurement.
- b8. `J_max` = "3, 2, 3, 3, 3, 4, 3, 5, 5, 4 - not monotone in either direction" (lines 352-353); "Eight of eight corpus entries reproduced" (line 352).
- b9. "`L_bare <= 5` is proved (docs/proofs/12, KERNEL)"; measured `L_bare` "1, 0, 1, 1, 1, 2, 1, 3, 3, 1 - at or below 3 everywhere on this ladder" (lines 356-358); `L_pad` "0, 0, 0, 0, 0, 1, 1, 1, 2, 2 here, and the corpus continues 2, 2, 3, 3 at m41, m43, m47, m53" (line 359).
- b10. Excursion: "`F(M) <= X(M) + mu(M)`" (line 374); `X` increments 33.06, 85.45, 109.71 against `q'` 17, 19, 23 (lines 382-384). Measured m5..m23.
- b11. `Phi_letter`: "monotone with `c(q') = q'` at 9 of 9 rungs (increments 4, 4, 5, 9, 6, 8, 16, 18, 17) and exceeds `F(M)` everywhere"; "its maximum sits at `J = 2` at 8 of 10 rungs" (lines 414-416); "`Phi_letter(M) < F(M + q')` at 7 of 10 rungs" (line 419).
- b12. "`W_1/N` is NOT monotone, at five of the ten rungs" (line 444); "`Z_1/N` is NOT monotone" (line 448); "`Var(order)` IS monotone, strictly decreasing at 9 of 9 rungs" (line 450). Measured.
- b13. `B_k` "Three facts hold by construction": `B_1 >= B_2 >= ... >= B_{J_max}`; `B_k(M; q') >= F(M + q')` for every `k`; `B_k(M; q') = F(M + q')` for `k >= J_max` (lines 489-494).
- b14. "The order law (measured, no exception)": "`k*(M; q') = L(M) + 1 = J_max - 1`"; "`B_{L+1} <= F(M) + q'` at 9 of 9 rungs where it is computable (m5..m31), margins ... 3, 6, 9, 7, 7, 13, 3, 16, 7"; "`B_L > F(M) + q'` at 7 of 7 rungs from `13 -> 17` upward"; "`k* = L + 1` at 6 of 6 rungs, 0 exceptions" (excluding `5 -> 7` and `11 -> 13`) (lines 521-538). "not pre-registered" (lines 141-143, 468).
- b15. "At level `k = L`, the maximum of `B_L` is attained at `J = J_max` at 7 of 7 rungs" (line 548). Measured.
- b16. Independence check: order table "identical" from `K_0 = 15` and `K_0 = 16` ladders; dictionary sizes 41, 730, 7,184, 45,854 at m29 and 55, 1,253, 15,019, 115,193 at m31 (lines 579-586).
- b17. Merge inequality: "if a `J`-run of `M + q'` is made by deleting `t` openings inside a run of `M`, then `F_J(M + q') >= F_{J+t}(M)`" (lines 641-642); at `19 -> 23` "`F_J(m23) = F_{J+t}(m19)` exactly for `J = 3..8`, with `t = 3, 3, 4, 4, 4, 4`" (lines 652-653).
- b18. `B_{L+1}`: increments "every one at or below `q'` (8 of 8)"; "`B_{L+1}(M; q') >= F(M + q')` by construction, at 9 of 9 rungs with overshoot 1, 3, 0, 3, 5, 1, 17, 0, 0" (lines 749-752). Measured.
- b19. Conditional theorem (6.2): "If `B_{L(M)+1}(M; q') <= F(M) + q'` for every anchored machine `M` and its next gear `q'`, the budget inequality holds at every rung, because `F(M + q') <= B_k(M; q')` for every `k`" (lines 770-771).
- b20. Band check (gate item 2): "The chain statement holds on the band at `29 -> 31`, exactly and completely: the maximum span of a 3- or 4-piece fusion whose largest piece lies in `[15, 36]` is 58, against the budget 74 - margin 16" (lines 881-883); complete enumeration, `n_2, n_3, n_4` reproduced "digit for digit" (lines 871-873).
- b21. Band mechanisms (measured at one rung): middle "exactly 10 at 19 of the 21 values of `a` in the band" (lines 889-890); "the largest piece that supports a fusion at all is 43 at `J = 2` ..., 35 at `J = 3`, 22 at `J = 4`" (lines 896-898); "The `a`-curve peaks in the interior" (lines 900-904).
- b22. Spectrum is not a state: "the best bound on `F(M + q')` derivable from the set of realised sizes alone ... is `B_1` ... and it exceeds the budget from the rung `13 -> 17` on, by a factor rising to 2.4 at `29 -> 31` (179 against 74)" (lines 201-203).
- b23. New corpus rows: "`F_9(m29) = 99` and `F_10(m29) = 110`" (lines 215-217); "`F(41) = 91` recomputed from the closure alone with the span-threshold prune, `over0 = 0` at all four rungs" (lines 940-942).

## Regularities whose mechanism is open

- c1. The order law `k* = L + 1`, "6 of 6 rungs, 0 exceptions" (line 538); "order `L + 1` always suffices, order `L` never does" (lines 540-541). Section 4.4 gives a description ("Why one step and not two", lines 555-563); the statement that would prove the sufficiency half is "Lemma (open)" (line 794).
- c2. `B_{L+1} <= F(M) + q'` at 9 of 9 computable rungs, margins 3..16 (lines 528-530). Measured; lemma open.
- c3. "The second-largest realised value is budget-monotone at 9 of 9 rungs" (line 308); "no argument here derives it from the first" (line 670); the stated mechanism is "a rung that moves `F` a long way tends to move `F^{(2)}` with it" (lines 671-672).
- c4. The `F_J` budget "holds at `J <= 5` at every rung tested" (line 276). mechanism: open for the `J <= 5` half.
- c5. Equality at `19 -> 23`: "`F_J(m23) = F_{J+t}(m19)` exactly for `J = 3..8`" (lines 652-654): "The rung's own widest runs are simply the old machine's widest runs read `t` deletions later."
- c6. `Phi_letter` "monotone with `c(q') = q'` at 9 of 9 rungs" (line 414).
- c7. Budget slack on the record: "Ten rungs, no violation" (line 239) - the budget itself, measured.
- c8. "At level `k = L`, the maximum of `B_L` is attained at `J = J_max` at 7 of 7 rungs" (line 548).
- c9. Band: "The span-maximising `J = 3` witness has middle exactly 10 at 19 of the 21 values of `a` in the band", exceptions `a = 21` and `a = 31` named (lines 889-893).
- c10. Band: "The largest old piece falls with the depth of the chain ... 43 ... 35 ... 22" (lines 896-898); "At `J = 4` only `a = 21` and `a = 22` occur at all" (lines 903-904).
- c11. Measured `L_bare` "at or below 3 everywhere on this ladder, with its maximum at m29 and m31, not at the top" (lines 357-358) against the proved cap 5.
- c12. "`S`, which equals `W_1/N` to four figures" (lines 446-447).
- c13. `B_{L+1}` increments "every one at or below `q'` (8 of 8)" (line 750).

## Construction arguments

- g1. Operator state: "Adding `q'` makes `q'` copies of `M`'s period, and copy `j` realises deletion phase `r_j = -u - jP (mod q')`, a bijection of `Z_{q'}`" (lines 180-181).
- g3. Excess: "fusing gaps can only move excess mass up, and fusing is what a rung does" (lines 331-332); "a rung is nothing but merges; the number of gaps falls by the factor `(q'-2)/q'` while the mass above `x` cannot fall at all, so the density must rise" (lines 685-687). Ends at "there is no decreasing functional in this family" (line 333).
- g4. `L_pad`: "a PAD letter is any gap divisible by `q'`, so the padded alphabet is nonempty as soon as the machine realises the size `q'`, which it does from m19 on ... `L_pad` grows because the padded alphabet grows with the machine" (lines 361-364).
- g5. Letter floor: "Every middle of a `J`-fusion is a letter, hence `= 0` or `+-d (mod q')` and so at least `a_L(q')`" (lines 396-397).
- g6. "Why one step and not two. At `k = J_max - 1` exactly one term of the record law is relaxed ... only the joint realisability of the two flanks with everything between them is dropped. At `k = J_max - 2` two consecutive de Bruijn steps are free ... Two free de Bruijn steps buy the record twice; one free step does not" (lines 555-563).
- g7. Merge pull-back: "if a `J`-run of `M + q'` is made by deleting `t` openings inside a run of `M`, then `F_J(M + q') >= F_{J+t}(M)` ... no rung can help, because `t` is set by the arithmetic of the deletions and not by `q'`" (lines 641-656).
- g8. Record: "the record of `M + q'` is a fusion of a run of `M`, so `F` is moved by the deepest fusion available" (lines 625-626).
- g9. `J_max`: "`J_max` is set by the longest legal word over the new gear's alphabet, so it is a property of the incoming gear's letter structure and of the machine's realised gaps, not of the machine's size" (lines 697-699).
- g10. Excursion: "it is the accumulation of the `2/q'` density loss over a quarter of a period, which is exactly what a rung does to a long run" (lines 712-714).
- g11. "the failures are the shadow of the mean gap. Every rung multiplies the mean gap by `q'/(q'-2)` and adds at most `q'` to the record; a functional survives only if its dependence on the machine is confined to a bounded number of consecutive gaps ... a rung welds at most `J_max = L + 2` consecutive gaps into one, and the order at which that weld can be read off is one less than the weld's own length" (lines 833-838).
- g12. Band chain: "The `J = 4` extremal is `(2, 21, 10, 22)`: middles `21 = +d` then `10 = -d`, alternating, because two equal consecutive nonzero letters are illegal. The chain buys its span with the flanks and pays the minimum the alphabet allows in the middle" (lines 893-895); "a 4-chain cannot contain a piece above 22" (line 898).

## The owner's words

(No direct quotation marks around owner speech in this document; the items below are the document's reports of the owner.)
- d2. Lines 8-9: "opened under the owner's rule that the motor's gate items are worked before the clutch."

## Open leads

(Judged within this document; documents 7 and 8 of this lane, order_law_37_41.md and order_law_beyond_41.md, are read later in the lane and may pick some of these up - see their sections.)
- f1. "The rung still undecided. At `37 -> 41` ... `D_3(m37)` is still unavailable. What is known is `B_2 = 161 > 129`, hence `k* >= 3`; and `L(m37) = 2`, so the law predicts exactly `k* = 3`. That is the law's next test and a real one" (lines 588-595); table entries "?" at line 514.
- f2. "Lemma (open)" (lines 794-796), with "the exact instance to attack first" (line 815): "if `(a,b)` and `(b,c)` are realised 2-windows of `M`, `b` is a letter ... and the two flanks are BAD, then `a + b + c <= F(M) + q'`" (lines 799-801).
- f3. "(i) A cap on `L`" - gate item 1 "Status: OPEN" (lines 789-791, 863); "`L_pad` is the open half ...
- f4. Gate item 2 "as a general statement is untouched" (lines 907-908).
- f5. The second-largest-value law: "kept as a new measured law" (line 674), no derivation.
- f6. Result outputs "untracked" (lines 13-14, 150).
- f7. `F_J` rows at m37 beyond `F_3` are "-" ("the instrument's depth ran out", lines 247-248, 261).
