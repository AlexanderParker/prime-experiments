# research/proof/top_machine_5.md

## Objects

1. The machine with a small gear (l. 32-34): "Gear set `G` of pairwise coprime integers, each `>= 2`. Gear `g` strikes the pair `n = (n, n + 2)` iff `n = 0` or `n = -2 (mod g)`."
2. The three tooth regimes (l. 36-48): `g = 2`: "the two teeth **coincide** (`0 = -2 mod 2`)", "a single cell, every 2"; `g = 3`: "the two teeth are **adjacent** (`-2 = 1 mod 3`)", "a **solid** domino `{x, x + 1}`"; `g >= 5`: "a **gapped** domino `{x, x + 2}`". "Gear 5 is the first gear whose domino is gapped *with the gap inside the period*".
3. The two coordinates (l. 54-57): "Pair coordinate: the raw line, teeth `{0, -2}`. Column coordinate: `k` with members `6k - 1`, `6k + 1`; gear `g` strikes column `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`. The conjugacy ... exists iff `gcd(6, W) = 1`."
4. The three transitions T5, T3, T2 (l. 69-98): "gear 5, the gapped domino appears"; "gear 3, the domino becomes solid"; "gear 2, the teeth coincide".
5. The five definitions of "retains the simplicity" (l. 166-187): (a) the mex closed form is exact; (b) the parity law holds; (c) the record is a tiling by free dominoes; (d) the symmetry group is exactly `(Z/2)^m`; (e) the record depends on `m` and on the gears `<= F + 1` only.
6. "rel" (l. 102): "the law's truth is a relation between `q'` and `m`, not an absolute floor."
7. `t_g` and "the corrected form" (l. 253-257, 590): "`t_g = |{0, -2} mod g|` (2 for `g >= 3`, 1 for `g = 2`)"; "the constant is replaced by `|{0, -2} mod g|` ... that is the only change made."
8. `q_odd` (l. 589): "the smallest odd gear".
9. `M(x)` (l. 592-593): "`M(x) = mex {(-x) mod g, (-x - 2) mod g : g in G}`".
10. The mirror-self-paired gap (l. 612-614): "the gap `[a, a + d]` with `2a + d + 2 = 0 (mod W)`, the one carried to itself by `n -> -n - 2`."
11. The sub-lattice coordinate, `F_r(G)` and `F_col` (l. 528-530, 687-689): "the record of the same gear set in the sub-lattice coordinate - the machine with teeth `{0, -2 r^{-1}}` modulo each gear - and `F_col = F_6` is the bottom machine's record in **columns**."
12. `M_B(x)` with a cut-off `B`, and its certificate (l. 541-545, 700-707): "`M_B(x) = mex ( union_g { a_g + k g , b_g + k g : k >= 0 , term <= B } )`; `M_B(x) <= B ==> the next open column after x is exactly x + M_B(x)`", with `a_g = (u_g - x) mod g`, `b_g = (-u_g - x) mod g`.
13. Anchoring gear (l. 396-398, 729-730): "A gear folds the line - leaves exactly one open residue - iff `g - t_g = 1`".
14. The forward letter of the landing's tooth (l. 507, 720-722): "`2` in the pair coordinate ..., `2u_g` or `g - 2u_g` in the column coordinate, according to which tooth was hit."
15. Structure versus value (l. 786-794): "One half is *structure* ... The other half is *value* ... Those need a floor on `q'`".
16. Composite-gear probes (l. 175-176, 248): "odd composite but pairwise coprime gears (`9, 15, 21, 25, 27`) so that the boundary can be hit at every `m`."
17. The bottom machine as a top machine (l. 197-198, 485): "the gear set `{5..q}` in the column coordinate is the bottom machine's anchor-235 machine".
18. The fixed gear set on a range (l. 570): "Fixed gear set `{q'..97}` on `[1, 10^7]`".

## Laws, each with its status

1. L50 the sharp mex criterion (l. 592-610): "`M(x) < q' ==> L(x) = M(x)`, and consequently `F_top(G) < q'` implies the mex closed form is exact at every position." Proof written, QED. "**94,774 positions with `M(x) < q'` across 18 wheels with `q'` from 2 to 13, 0 exceptions**"; "The criterion `F < q'` predicts '0 failures' correctly in **26 of 26** gear sets".
2. L51 exactly one odd gap length (l. 612-622): "In every wheel exactly one gap length has an odd count, and it is the length of the unique **mirror-self-paired** gap". Evidence only: "15 wheels, `q'` from 2 to 13". "it needs no hypothesis at all".
3. L52 every counting law is a tooth-count law (l. 624-642): nine formulas with `t_g`; "exact for **every** gear set of pairwise coprime integers `>= 2`". "23 wheels: wheel count 23 of 23, run counts 138 of 138 ..., step-2 chain counts 92 of 92 ..., `N_1` ... 23 of 23, the census law every `d <= 12` - **0 mismatches in all of them**; **720 correlation values in 18 wheels, 0 mismatches**; **59,141 frequencies in 17 wheels, max error 6.7e-16**; the parity bias exact in 18 of 18".
4. L53 the two ceilings, corrected (l. 644-652): longest run "`max(q' - 3, 1)`"; longest step-2 chain "`q_odd - 2`". Mechanism stated. "run: 23 wheels; chain: **14 of 14, 0 exceptions**".
5. L54 the symmetry group, corrected (l. 654-662): order "`2^{#{g in G : g odd}}`", adjacency subgroup `Z/2`. Mechanism stated. "brute force over all `W^2` affine maps of `Z_W` at `W = 30, 70, 105, 165, 210, 286, 385`".
6. L55 the sharp parity threshold (l. 664-678): `F_top(G) = 2m - (m mod 2)` iff the record cover is a tiling by free distance-2 dominoes, exactly when "`q' >= 2m + 1` (m even), `q' >= 2m + 3` (m odd)". Mechanism stated. "35 gear sets, `m = 2..8` ...: **7 boundary pairs, 0 exceptions**. The tiling/parity equivalence: **28 of 28**."
7. L56 the anchor rescaling law (l. 680-698): "`F(G + {2}) = 2 F_2(G) + 1`, `F(G + {3}) = 3 F_3(G) + 2`, `F(G + {2, 3}) = 6 F_col(G) + 5`". Mechanism stated. "**30 of 30 exact**, 10 base gear sets and three anchors each, records from 5 to 107."
8. L57 the next open column of the bottom machine (l. 700-716): Proof written, QED. "**890,501 certified walks, 0 mismatches**, over `{5..q}` for `q = 7..31`; `B = F` certifies every position at 4 to 70 terms, `B = 2m` certifies 99.2-99.7% at 4 to 34 terms."
9. L58 the hop collapse transfers; the double-hop rule changes (l. 718-727): "pair coordinate: 18 ladder steps including `M` containing 2 and 3, longest chain exactly 2 in every one ... Column coordinate: 4 layers of `{5,7,11,13,17}`, **10,860 hits, 0 exceptions** to the modified rule, longest chain 2."
10. L59 the anchoring dichotomy (l. 729-741): a gear folds the line iff `g = 3` or `g = 2`; "Evidence. the whole of 3.1 and 3.2".
11. The law table (l. 270-335): for each law of documents 1-3, the "smallest smallest-gear at which the law **as written in its document** is still true", over "23 wheels ...; plus 18 ladder steps, 6 range machines to `N = 10^7`, and 8 column machines `{5..q}`" (l. 265-266). Measured floor 2: L1 teeth, L2 shield, L3, L4, L7 mirror, L11 (corrected), L12, L13, L14, L16, L22, L28 (both parts), L31 (document 2), L35 (document 2), L37 `W` divides, L32 general mex, L36 `C`-identities, L38 hop chain bound, L39, L40/L42/L44 (corrected), L41, L45 pair hole. Floor 3: L1 slot count, L5, L6 antipode and clump, L7 unique fixed point, L8, L10 chain, L37 open divides. Floor 5: L2 arcs, L9, L10 run, L15, L19, L20, L27, L34, L36 (document 2), L37 `N_1` divides, L33 counting bound ("5, and only for small `m`"), L34/L45 triple view. Floor 7: L30 (document 2). Floor 11: L24. "rel": L17, L18, L23, L25, L26, L29, L37 `F` step, L38 (document 2), L30/L31/L35/L37/L43 (document 3). "not tested" / "untested here": L21, L32, L33 (document 2).
12. Kernel names cited with their hypotheses (l. 15, 104-128): "The conjugacy L19 (kernel-checked, `TopMachine.conjugacy`)"; `card_open_residues` (`3 <= g`), `open_residues` (`3 <= g`), `not_strikes_neg_one` (`2 <= g`), `partner`, `strikes_iff_domino`, `no_gap_four` (none), `wheel_count` (gears `>= 3`, coprime), `two_open` (gears `>= 5`), `origin_clump` (gears `>= q' >= 3`), `open_mirror` (none), `affine_group` (gears prime, `>= 5`), `no_long_run` (`5 <= q'`), `chain_law`, `merge_law` (none), `parity_law` (odd, `> 2m + 1`), `exists_column` (`gcd(6, W) = 1`).
13. The conjugacy checked directly (l. 486-488): "**0 mismatches** at `{5,7}`, `{5,7,11}`, `{5,7,11,13}`, `{5,7,11,13,17}`, `{7,11,13}`".
14. The fixed sets on a range (l. 570-583): density against the corrected CRT product, "ratios 0.9998 to 1.0016"; gaps of 4: 0 at every `q'`; gaps of 1: 0 at `q' = 2, 3`.
15. Section 8 (l. 838-870): twenty-nine statements, each with range and "**0**" exceptions.

## Regularities whose mechanism is open

1. L51 (l. 612-618): "exactly one odd length and exactly one self-paired gap, the two agreeing every time" in 15 wheels; no proof block. "The odd length is `1` for every `q' >= 5` ..., `3` or `15` or `21` at `q' = 3`, and `6` at `q' = 2`"; no rule for which.
2. The hop chain bound below its hypothesis (l. 327): "**the bound holds at every `q'`**: 18 ladder steps, longest chain exactly 2 everywhere". mechanism: open for the bound outside `g > F_G + 3`.
3. The mex form exact with `F = q'` (l. 420-421, 609-610): "`{6,7,11}` and `{10,11,13,17,19}` have `F = q'` and the form is still exact." No account.
4. (b) and (c) the same condition (l. 425-429): "These two turned out to be **the same condition**: over 28 gear sets ... **28 of 28, 0 exceptions.**" Measured equivalence.
5. Certification rate at `B = 2m` (l. 561-562): "certifies 99.2% to 99.7% of positions". Measured.
6. Mex failure rates by `q'` (l. 407-414): 30.3% to 69.6% at `q' = 2`; 22.7% to 45.4% at 3; 2.86%, 6.25%, 3.08% at 5; 0.21%, 0.65% at 7; 0.042% at 9. Measured.
7. Records with small parts (l. 468-470): "every `m = 4` set with small part `{2,3}` has `F = 17`; every `m = 5` set with small part `{2,3,5}` has `F = 29`; every `m = 6` set with small part `{2,3,5}` has `F = 41`." Tabulated values of the L31 function.
8. Record multiplicity at `q' = 5` (l. 294): "`{5,7,11,13}` has 4 record blocks, `{5,11,13,17}` 2, against 24 for large-gear `m = 4`". 885).
9. The column run ceiling (l. 505): "**measured 2 for every `{5..q}`, `q <= 31`** - the bottom's alignment law".
10. Density of the fixed sets on `[1, 10^7]` (l. 572-581): ratio to the corrected CRT product 1.0009, 1.0016, 1.0014, 1.0007, 1.0001, 0.9998.

## Construction arguments

1. When the conjugacy exists (l. 15-19, 349-352): "the map `n -> 6^{-1}(n + 1)` exists exactly when `6` is invertible modulo the wheel, i.e. exactly when neither 2 nor 3 is a gear"; "Below 5 there is no column coordinate to be conjugate to, because 2 and 3 are the gears that *make* it."
2. The three tooth regimes (l. 36-48): what `{0, -2}` looks like modulo `g` fixes the piece: one cell at `g = 2`, a solid two-cell block at `g = 3`, a gapped domino from `g = 5`.
3. Gear 3 (l. 77-87, 359-375): "`-2 = 1 (mod 3)`, so gear 3's struck set is `{n = 0, 1 (mod 3)}` - a **solid** two-cell block ..."; hence "no two open pairs are ever adjacent", "the piece **crosses parity**, which is why the parity law's mechanism is gone", "`{0, -1, -2} = Z_3`, so no `n` starts three consecutive open integers."
4. The forbidden gap survives small gears (l. 83-84, 276, 367-368): "the partner law is still true (`0 -> -2 = 1 -> 0`)"; "`0 -> -2` is a strike at distance 2 for `g = 3` (`-2 = 1`) and for `g = 2` (`-2 = 0`) too".
5. Gear 2 (l. 89-96, 377-391): "one tooth, one slot"; "**all open pairs are odd**, so every gap is even"; "the mirror has **two** fixed points (`W` even)";
6. Gears 2 and 3 together (l. 96-97, 392-393): "**with 2 and 3 together the open pairs are exactly `n = 5 (mod 6)`** - one slot in six, the bottom machine's anchor recovered as a two-gear top machine."
7. The anchoring dichotomy (l. 396-398): "A gear folds the line (leaves one slot) iff `g - |teeth| = 1`, i.e. `g = 3` (two teeth, adjacent) or `g = 2` (one tooth). Every `g >= 5` leaves at least 3 slots. So **the two anchoring gears are 2 and 3 and there are no others**".
8. The sharp mex criterion (l. 599-603): "since `j < q' <= g` and both sides lie in `[0, g)`, the congruence is an equality"; "Conversely `M(x) >= q'` forces `L(x) >= q'`, so every failure of the mex form sits at a position whose walk is at least `q'`."
9. The parity threshold (l. 449-456, 670-673): "To beat the parity value the machine must cover `L = F + 1` cells, and the only parity-crossing piece is a gear's long letter `g - 2` (odd), available iff `g <= L + 1`. For **even** `m` ... `m + 1` gears in all, one too many. For **odd** `m` ... `m` gears exactly. **The long letter is worth a cell only at odd `m`.**" The written count considers spending one long letter.
10. The two ceilings (l. 648-650): "A run of `L >= 2` needs every gear to miss `L + 2` consecutive residues, impossible unless `g >= L + 3`; a run of 1 always exists. A step-2 chain lives inside one parity class, on which gear 2 imposes nothing at all, so gear 2 is invisible to the chain ceiling."
11. The symmetry group (l. 658): "Modulo 2 the two signs coincide, so gear 2 contributes one sign choice, not two."
12. The anchor rescaling (l. 691-695): "If a gear leaves one slot mod `r`, every open pair lies in that class, so a maximal struck run is exactly `r` times a struck run of the sub-lattice machine plus the `r - 1` positions of the class that fall outside it at the two ends. The sub-lattice machine has teeth `{0, -2}` rescaled by `r^{-1}`; for `r = 6` that is precisely `+-6^{-1}`, the column coordinate, which is L19."
13. The column mex and its recurrences (l. 563-566, 709-711): "Every `j <= B` is correctly classified ... So if the mex of the listed set is at most `B`, it is the true walk"; "**the small gears 5, 7, 11, 13 recur inside the window and each contributes `2 floor(B/g) + 2` numbers, not 2.**"
15. What transfers (l. 200-207, 510-519): counting and symmetry laws transfer "because the conjugacy is a bijection of residues"; the partner law does not because "the partner of a strike is at distance `2u_g`, which differs from gear to gear, so the struck set is not a union of dominoes of one width"; the parity law does not because "a distance-`2u_g` piece does not lie in one parity class";
16. The tooth-count substitution (l. 253-257): "every count law of the three documents is written with the constant `2` ... because a gear was assumed to have **two distinct teeth**. In the scripts the constant is replaced by `|{0, -2} mod g|`".
17. The census law at small gears (l. 298): "the inclusion-exclusion is written with `|E_g(S)|` and so absorbs every collapse at `g = 2, 3` automatically".
18. The odd gap length (l. 612-622): the one odd count belongs to "the unique **mirror-self-paired** gap"; at `{7,11,13}` it is "`[499, 500]` ...: **the antipodal adjacent open pair, identified as a property of the machine rather than of a coordinate.**"
19. The double-hop rule in two coordinates (l. 507, 718-722, 727): "a double hop occurs iff the `G`-gap at the landing equals the **forward letter of the landing's tooth**"; "*The chain bound survives the change of coordinate; the rule that names the number 2 does not.*"
20. Triple holes at `q' = 5` (l. 335): "gear 5's triomino makes the next twin candidate `1` or `4, 5, 6` away".
---

## The owner's words

1. (l. 9-13) Quoted verbatim, "the owner's question of 2026-09-06": "I wonder how much we learned about the top machine can apply to the bottom one; a way to try that would be to imagine a top machine that starts at gear 2, then 3, then 5, etc. and see if the proofs hold true there (what is the smallest top machine that retains the simplicity)."
2. (l. 21-22) Reported: "Construction rule (R4, owner): the machine on the raw line, on its own. No clutch beyond the conjugacy itself; no interpretation against the twin conjecture."

## Open leads

1. "**Document 2's L32 and L33 ..., and document 1's L21 (the gear zone), at small `q'`.** Not tested in this branch ... Left open, and noted as the only rows of the law table with no measurement." (l. 887-890)
3. L51 has evidence (15 wheels) and no proof block; the odd length at `q' = 3` ("`3` or `15` or `21`") has no rule (l. 616-618).
4. L50 is "*Not necessary*" (l. 609-610); the exact condition for the mex form is not given.
5. The hop chain bound at every `q'` (l. 327) has no proof outside `g > F_G + 3`; no corrected pair-coordinate double-hop rule is stated for the four small-gear cases listed there.
6. L53, L54, L55, L56 carry "*Mechanism*" and "*Evidence*", L58 and L59 "*Evidence*" only; in this document only L50 and L57 carry "*Proof*".
7. Kernel hypotheses reported as not sharp, with no kernel change recorded here: `two_open` "The Lean hypothesis `5 <= g` is **not sharp**; 3 suffices" (l. 279); `affine_group` "is the odd-gear case" (l. 661-662).
8. S11's prediction "`B = 2m` suffices at every `x`" and "10^6 positions per gear set" (l. 215-216); measured: `B = 2m` certifies 99.2-99.7%, and the larger wheels were taken "at 200,000 evenly spaced positions of `[0, 10^6)`" (l. 547-548, 561-562).
9. Two growth-rate predictions have no scorecard line: T3(ii) "the record grows like `3` per gear rather than `2`" (l. 82) and T2(vii) "the record grows by about 6 per further gear" (l. 97-98).
10. "That is the law to carry across the split." (l.
11. Column-coordinate tests stop at `q <= 31` (l. 547) and at "4 layers of `{5,7,11,13,17}`" (l. 725-726).
12. Numbering clashes (l. 4-6, 24-26), deferred to the register.
13. "No interpretation against the twin conjecture is offered; no clutch beyond the conjugacy itself." (l. 816)
