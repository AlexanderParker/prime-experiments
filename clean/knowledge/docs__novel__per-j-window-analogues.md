# docs/novel/per-j-window-analogues.md

## Objects

1. Obligation (D) - "at a step `M -> M + q'` says the new machine's record gap does not exceed `F(M) + q'`" (L10-11).
2. The triple inequality - "ONE inequality about the old machine alone (the *triple inequality*)", the J = 3 member of the family (L11-14).
3. Step parameters - "`M = {5..y}`, `q' = nextprime(y)`, `u' = round(q'/6)`, `a = 2u'`, `b = q' - 2u'` (so `a + b = q'`, `a < b`, `s_min = a`)" (L26-27).
4. Word-legal J-window - "a run of J consecutive gaps `(g_L, w_1, ..., w_{J-2}, g_R)` such that every middle `w_i` is `0` or `±2c` mod `q'` (T2) and the nonzero classes strictly alternate, padded middles (`≡ 0`) being transparent (T3)" (L29-32).
5. Q*_J, Delta_J, Phi_J - "Q*_J(M; q') = max span of a word-legal J-window (Q*_2 = F_2(M) identically); Delta_J(M) = Q*_J - F_2(M); Phi_J(M) = max flank sum g_L + g_R over word-legal J-windows" (L34-36).
6. The per-J analogue - "`Delta_J <= s_min(q')`, one statement per J" (L38-39).
7. Literal window / padded middles - "In a **literal** word-legal J-window the `J-2` middles alternate between class `a` and class `b`" (L44-45); "Delta columns are LITERAL middles; the padded column is separated" (L103).
8. J_max(M) and A_kill(M) - table columns "J_max", "A_kill+1" (L92).
9. L(M) - "the length of the longest *realised* word of legal letters with alternating nonzero classes" (L146-147).
10. The finite lemma list - "`L3: Delta_3 <= s_min`, `L4: Delta_4 <= s_min`, `L5: Delta_5 <= s_min`" (L216).

## Laws, each with its status

1. "by the merge law `max_J Delta_J = F(M+q') - F_2(M)`, so the whole increment law is exactly this finite list" (L39-40). Status: stated from the merge law.
2. THEOREM A (middle-sum lemma) - "middle sum >= k*q' (J even); middle sum >= k*q' + a (J odd) with equality iff every middle takes its smallest positive representative" (L46-51). Status: "PROVED from T1-T3" (L42; L192).
3. Flank envelope under the per-J analogue - "Phi_J  <=  F_2(M) + s_min(q') - m_min(J)" (L57). Status: what "The per-J analogue therefore forces" (L54) - conditional on the per-J analogue.
4. THEOREM B (J-parity of palindromes) - "For **J even** a literal word-legal J-window is **never a palindrome** ... For **J odd** the middle class word is forced palindromic" (L65-69). Status: "PROVED from T3" (L63; L193).
5. PROPOSITION C (reversal-uniqueness) - "the set of maximising WORDS is reversal-closed; if it is a single word, that word is a palindrome" (L75-76). Status: "PROVED, given Lateral's mirror theorem" (L71; L194).
6. THEOREM D (peel bound) - "Q*_J  <=  Q*_{J-1} + min(g_L, g_R) at the argmax" (L82). Status: "PROVED, hypothesis-free" (L78; L195).
7. The Delta_J table, machines 11..41 (L92-101). Status: "SCRIPT-VERIFIED, exact, gated"; "`EMPTY` means *certified empty*, not *no data*" (L86-90). Padded values: "`Delta_3`/`Delta_4` including padded middles are +17/+20 at m31 and +1 at m37 J=4; everywhere else the padded value is below the literal one" (L104-105).
8. "`J_max(M) = A_kill(M) + 1` at all eight censused machines" (L109). Status: script-verified by two independent vehicles (L197); section 1.7: "It is a **theorem**: `Q*_J(M; q') > -inf` iff `L(M) >= J - 2` ... Hence `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`", proof in `docs/novel/even-j-mechanism.md` section 1.1 (L143-151).
9. "`Delta_J` is bounded by a small constant uniformly in BOTH M and J: every literal cell lies in `[-3, +4]` ... (`Delta_5 = 0` exactly, at both machines where J = 5 is non-empty)" (L112-115). Status: "MEASURED (13 cells) - OPEN" (L200).
10. m41 - "`Q*_3(41) <= 116` ... (58 candidates, 0 realised, 0 undecided) and `Q*_4(41) <= 100` ... 678 candidates, 0 undecided ... the per-J analogue is CERTIFIED at every J at 41 -> 43" (L116-121).
11. "`A_kill(41) = 3` exactly (new)" (L122-124). Status: "SCRIPT-VERIFIED, scan-free" (L198).
12. Palindrome dichotomy - "J = 3 (11 cells) maximiser is a reversal PAIR - never a palindrome; J = 4 ( 4 cells) maximiser is a reversal PAIR ...; J = 5 ( 2 cells) maximiser is UNIQUE and SELF-REVERSE - a PALINDROME, both times" (L131-134); "At every cell the maximising word is unique up to reversal" (L128). Status: "MEASURED (13 cells, exhaustive per cell)" (L199).
14. Third vehicle - "21 of the 22 recorded `Q*_J` cells reproduced, 0 mismatches"; "the m31 **literal** `J = 4` maximiser ...: `(6, 25, 12, 28)`, span 71, `Phi = 34`, middle sum `37 = q'` exactly" (L161-165).
15. Gates - `perj_window.py` reproduces R68's table "(11, 8 / 16, 18 / 25, 25 / 31, 33, 34 / 39, 43 / 55, 58, 55, 55 / 68, 85, 88, 68 / 90, 90, 91)"; `perj_scanfree.py` reproduces "`Q*_4(19) = 34`, `Q*_4(29) = 55`, `Q*_4(31) = 88`, `Q*_4(37) = 91`, `Q*_5(29) = 55`, `Q*_5(31) = 68` and the EMPTINESS of `Q*_4(23)`, `Q*_5(19)`, `Q*_5(37)`" (L202-208).
16. "the peeled flanks at the measured argmaxes are 2..15" (L223-224); "`Delta_4 <= 3` at every measured step" (L226). Status: measured.
17. "`F(M) mod q'` is a legal letter at exactly one of the twelve corpus steps" (L245). Status: stated, pointer to companion note.

## Regularities whose mechanism is open

1. "every literal cell lies in `[-3, +4]`, against `s_min` growing linearly in `q'`" (L113) - "MEASURED (13 cells) - OPEN" (L200).
2. "`Delta_5 = 0` exactly, at both machines where J = 5 is non-empty" (L114-115).
3. J = 5 maximiser "UNIQUE and SELF-REVERSE - a PALINDROME, both times" (L134) - 2 of 2 cells.
4. J = 3 maximiser "never a palindrome" in 11 cells (L131) - "Theorem B explains half of it (even J cannot be palindromic at all) and measurement the other half" (L138-139); mechanism: open for J = 3.
5. "At every cell the maximising word is unique up to reversal (exactly one canonical class attains the maximum)." (L128-129).
6. m31 literal J = 4 maximiser has "middle sum `37 = q'` exactly" (L165) - the equality case of Theorem A, noted without comment.
7. "everywhere else the padded value is below the literal one" (L105).
8. "`F(M) mod q'` is a legal letter at exactly one of the twelve corpus steps" (L245).

## Construction arguments

1. "The deleted openings sit at spacings the new gear's two teeth allow, and those spacings must alternate between the two teeth ... the alternation makes the middle of the window almost completely determined - only the two end gaps are free. So the J-th question has only two free coordinates, however deep J is" (L18-23). Continued in Theorem A.
2. Theorem A: "the `J-2` middles alternate between class `a` and class `b`, so the two class-counts differ by at most one; every class-`a` middle is `>= a` and every class-`b` middle is `>= b`, with `a + b = q'`. Hence ..." (L44-49). Consequence: "A literal J-window's span exceeds its flank sum by an amount that grows by `q'` every two levels of J. The per-J analogue therefore forces the flank envelope to collapse at that rate" (L53-55).
3. Theorem B: "the middle class word has even length and strictly alternates, so reversing it exchanges the two classes, and `a != b` at every gear" (L65-67). Complete.
4. Proposition C: "occurrence counts are reversal-invariant by the mirror involution `k -> -k`; T2 is value-wise and T3's alternation is reversal-invariant ... if it is a single word, that word is a palindrome" (L73-76). Complete given the mirror theorem.
5. Theorem D: "Deleting either flank of a word-legal J-window leaves a word-legal (J-1)-window" (L80).
6. Depth: "`Q*_J(M; q') > -inf` iff `L(M) >= J - 2`" (L146); "`J = 6` is empty at every machine m11..m43 because `L <= 3` everywhere" (L155). Complete (proof in the companion note).
7. One-class comparison: "all removed points are `= 0 mod p_{k+1}`, so the middles of a killed run are all `= 0`, the "padded" case only" (L268-269). Complete.
8. "a 6- or 7-point pattern has small gear domains, so a J = 5 or J = 6 sweep at m41 costs seconds to minutes" (L219-221). Ends there.
---

## The owner's words

none attributed to the human. (Attributed to "the manager", a project role: "The manager's round-27 reduction turned the depth-3 part of that into ONE inequality about the old machine alone" L11-12 - extended here to the whole family; "the manager's round-28 "extremal implies palindromic" step is **true exactly at the deep odd layer** ... and **false at J = 3 and J = 4**" L136-138; "the form the manager pre-registered (`Delta_J <= s_min`, a linearly growing budget)" L183-184 - the measured table is stated to be stronger; "For the manager's palindrome route: it applies at odd J only (Theorem B), and at odd J >= 5 it is exactly right (measured 2/2)" L227-228; "The counterfactual obstruction (manager, round 28)" L242.)

## Open leads

1. "`Delta_J` bounded by a constant uniformly in J | **MEASURED** (13 cells) - OPEN" (L200).
2. L3, L4, L5: "this is the depth->=3 half of its sole open input, reduced to three inequalities per step" (L236-237); No proof of L3 or L4 here.
3. "The J >= 4 obligation is therefore genuinely new content, and it is where the residual work sits (it is small: `Delta_4 <= 3` at every measured step)." (L225-226).
4. ""kill the self-mirror windows" would close the deepest layer of the finite list outright" (L229-230) - stated as conditional; not carried out here.
5. The padded column: "it is the whole of the project's one failing step. `Delta_3`/`Delta_4` including padded middles are +17/+20 at m31" (L103-105) against s_min = 12 at that row (L99).
6. "At m41 the two live cells are bounds, not exact values" (L116).
7. "The even-`J` half of the family ... is worked out in the companion note." (L167-168) - pointer.
9. "below m47 it terminates at J = 5" (L110-111) - m47 and above not treated here.
10. Cell counts differ: section 1.6 lists 11 + 4 + 2 cells (L131-134); the status table says "13 cells" (L199, L200). Not reconciled in the document.
11. "21 of the 22 recorded `Q*_J` cells reproduced" (L163) - the one cell not reproduced is not identified.
