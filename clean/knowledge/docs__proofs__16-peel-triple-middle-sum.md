# docs/proofs/16-peel-triple-middle-sum.md

## Objects

- Flanks and middles of a `J`-run: "**flanks** `g_L = x_1 - x_0`, `g_R = x_J - x_{J-1}` and **middles** `x_1 -> x_2, ..., x_{J-2} -> x_{J-1}`" (L18-19).
- Word-legal, literal: "**word-legal** if the middles are all `= 0` or `+-2c (mod q')` with the nonzero classes strictly alternating, and **literal** if moreover no middle is `= 0 (mod q')`" (L20-21).
- `Phi_J`: "the largest flank sum `g_L + g_R` over literal word-legal `J`-runs" (L23).
- `m_min(J)`: "`m_min(J) = k q'` or `k q' + a`" with "`k := floor((J-2)/2)`" (L45, L51).
- `Delta_J`: "`Delta_J = Q*_J - F_2(M)`" (L95); the per-`J` increment inequality "`Delta_J <= s_min(q')`" (L94-95).
- Palindrome: a run whose "gap sequence read backwards" equals itself (L54).
- "flank envelope" (L96, L142): the bound on `Phi_J`; not defined separately.

## Laws, each with its status

- Theorem D (peel bound): "Deleting either flank of a word-legal `J`-run (`J >= 3`) leaves a word-legal `(J-1)`-run"; "`Q*_J <= Q*_{J-1} + min(g_L, g_R)`" at a run attaining `Q*_J` (L31-35). Status: "Kernel: none (written proofs only). Ingredients used: `WordLegal.alt_take`, `WordLegal.legal_take` ... `TwoTeeth.teeth_letters` (`a + b = q'`), T3 (file 05)" (L114-116).
- Triple inequality: "For ANY three consecutive gaps `g_L, w, g_R` of `M`, `g_L + w + g_R <= F_2(M) + min(g_L, g_R)`. In particular a depth-3 run can exceed `F_2(M) + s` only if both its flanks exceed `s`" (L37-42). Status: written. Measured: "the triple inequality discharges 6 of 8 steps outright" (L121-122).
- Theorem A (middle-sum lemma): "(sum of middles) `>= k q'` (J even), `>= k q' + a` (J odd), with equality iff every middle is its least positive representative. Consequently `Phi_J <= Q*_J - m_min(J) <= F(M + q') - m_min(J)`" (L44-51). Status: written. Measured: "Theorem A's margins `+5, +10, +9` at m19, m29, m31" (L119).
- Theorem B (parity of palindromes): "For `J` even a literal word-legal `J`-run is never a palindrome ... For `J` odd the middle class word is forced palindromic (`a, b, a, ..., a`), so the run is a palindrome exactly when its middle values are symmetric and its two flanks are equal" (L53-56). Status: written. Measured: "the palindrome dichotomy at 13 measured cells (`J = 3, 4`: reversal pairs, never palindromes; `J = 5`: unique and self-reverse, `(7,10,21,10,7)` at m29 and `(3,25,12,25,3)` at m31)" (L120-121).
- Open (stated as such): "`Delta_J <= s_min(q')` (the per-`J` increment inequality) and `Delta_J = O(1)` are measured statements; `Delta_3` measured `-3, 2, 0, 2, 4, 3, 2, 0` at m11..m37" (L124-126).
- Recorded consequence flagged conditional: "`Phi_J <= F_2(M) + s_min(q') - m_min(J)` ... ASSUMES the per-`J` increment inequality ... which is measured (file 17), open" (L92-95).

## Regularities whose mechanism is open

- "`Delta_J <= s_min(q')`" measured (L124-125); "`Delta_3` measured `-3, 2, 0, 2, 4, 3, 2, 0` at m11..m37" (L125-126).
- At the 13 measured cells, "`J = 3, 4`: reversal pairs, never palindromes; `J = 5`: unique and self-reverse" (L120-121): Theorem B forbids palindromes at even `J` only; the `J = 3` "never" and the `J = 5` "unique and self-reverse" are reported as measured.
- "the triple inequality discharges 6 of 8 steps outright" (L121-122): the two remaining steps are not named here.
- "Theorem A's margins `+5, +10, +9` at m19, m29, m31" (L119): reported numbers.

## Construction arguments

- Peel: "A prefix of a legal word is legal (the tooth reading restricts); a suffix is legal (read it from the tooth the full reading has reached at that point)" (L65-67), so each depth is bounded by the depth below plus the smaller flank.
- Triple: "`g_L + w` and `w + g_R` are each sums of two consecutive gaps of `M`, so each is `<= F_2(M)`" (L74-75).
- Middle sum: "the `J - 2` middles are alternately of class `a` and class `b`" and "`a + b = q'`. With `J - 2 = 2k` (even) the middles pair off into `k` pairs of one class each, summing to `>= k q'`" (L82-86).
- Palindromes: "its first and last classes differ. Reversing the run reverses the middles ... Since `a` and `b` are distinct residues mod `q'` (`4u' != 0`), a middle of class `a` cannot equal a middle of class `b`" (L103-106).

## The owner's words

none (the source line names "the manager's round-27 reduction", L166; no statement is attributed to the human).

## Open leads

- "the discharge of the depth-3 obligation except at triples with both flanks above `s_min`" (L141-142; also L152-153, L159): the triples with both flanks above `s_min` are left open in this document.
- "`Delta_J <= s_min(q')` ... and `Delta_J = O(1)` are measured statements" (L124-125). File 17 takes up the increment statement and records its failure at 31->37.
- "the palindrome route applies only at odd `J`" (L161): the route at odd `J` is named and not developed here.
- "the observation that the deep layers are the cheap ones (the flank envelope shrinks by `q'` every two levels relative to `Q*_J`)" (L160-161): stated as an observation, relative to `Q*_J` only.
- "Kernel: none (written proofs only)" (L114).
- Recorded "NOVEL AS FAR AS SEARCHED" (L137).
