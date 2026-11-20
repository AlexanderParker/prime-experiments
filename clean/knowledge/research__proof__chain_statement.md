# research/proof/chain_statement.md

## Objects

- a1. Machine and letters (lines 48-49): "Machine M = {5..p}, next prime q', u' = round(q'/6) (so 6u' =
  q' -+ 1), letters a = 2u', b = q' - a (a + b = q', 3a = q' -+ 1, a < b)."
- a2. Legal letter, legal word (lines 49-52): "A gap value v is a legal letter iff v mod q' in {0, a,
  b}; 0 is padded, a/b literal. A legal word is a run of consecutive gaps of M, all legal letters,
  whose nonzero classes strictly alternate (T3, padded letters transparent)."
- a3. Word-legal J-run and Q*_J (lines 52-53): "J consecutive gaps (g_L, w_1..w_{J-2}, g_R) whose J-2
  middles form a legal word; Q*_J(M) is its maximal span, -inf if none."
- a4. The chain statement (line 55): "Q*_J(M) <= F(M) + q' for every M and every J >= 3."
- a5. The pair statement (line 57): "F_2(M) <= F(M) + q'".
- a6. Literal / padded (lines 60-61): "A word-legal J-run is LITERAL if every middle is a or b mod q',
  PADDED if some middle is 0 mod q'."
- a7. Flank envelope (lines 71-72): "Phi(w) = max over occurrences of (g_L + g_R)".
- a8. Ingredient set I (lines 96-98): "every gap <= F; every two adjacent gaps sum <= F_2; T1-T3; the
  class minima a, b, q'; the peel bound; the middle-sum and same-tooth lemmas; the mirror; attainment;
  the realisability CSP."
- a9. The tooth-counterfactual family (lines 13-15, 111-112): "same gears, mirror-symmetric teeth at
  +-v_q, v_q ranging over 1..(q-1)/2", incoming tooth free or pinned to "v_{q'} = round(q'/6)".
- a10. Degenerate gear (lines 129-131): "DEGENERATE if v_q = (q-1)/2 (its two teeth adjacent, 2v = -1
  mod q; the antipode is struck)".
- a11. Per-word slack (line 184): "F + q' - span(w) - Phi(w)".
- a12. Par trading step eps (lines 202-208): "Phi(u.x) <= Phi(u) - x + c"; "eps = Phi(u) - Phi(v) - x"; "the chain step Q*_J - Q*_{J-1} = -eps"; "eps = d - g_out".

## Laws, each with its status

- b1. Attainment identity (lines 57-58): "max(F_2(M), max_{J >= 3} Q*_J(M)) = F(M + q') (R68, both
  directions)"; with the pair statement the chain statement "is the budget inequality exactly".
- b2. Middle-sum lemma (lines 63-64): middle sum "S is >= k q' (J even) or >= k q' + a (J odd)
  (middle-sum lemma, Theorem A)".
- b3. Lemma 1 (lines 74-84): "(exact restatement). PROVED. The chain statement at (M, q') holds iff
  Phi(w) <= F(M) + q' - span(w) for every realised legal word w of M". Line 274-275: "not yet a named
  declaration" in the kernel.
- b4. Lemma 2 (lines 88-92): "(the floors and the onset). PROVED (on record: T2-T4, R90, onset gate)."
- b5. Lemma 3 (lines 94-107): "PROVED, and INSUFFICIENT": "Q*_3 <= F_2 + min(g_L, g_R) at the argmax <=
  F_2 + F", "Q*_J <= (J/2) F_2 (J even)", "Q*_J <= ((J-1)/2) F_2 + F (J odd)", "and nothing sharper".
- b6. Lemma 4 (lines 109-127): "(the obstruction is exact). EXACT, exhaustive on the family": chain
  violators free 1/180, 1/1440, 36/12960, 193/142560; pinned 0/30, 0/180, 3/1440, 46/12960; "Max
  excess Q*_J - F - q': 1, 1, 6, 11 (free) and 0, 0, 3, 9 (pinned) at m11..m19 - growing."
- b7. Violator classification (lines 134-149): non-degenerate pinned "0 of 8 rows", "0 of 40", "0 of
  280", "0 of 2240";
- b8. Lemma 5 (lines 170-178): "(the real old gears carry the statement, whatever the incoming
  letters). EXACT, m11..m23": "worst margins F + q' - max_J Q*_J are 4 (m11, a = 6), 5 (m13, a = 5), 9
  (m17), 9 (m19, a = 2, where L = 3), 13 (m23)";
- b9. Lemma 6 (lines 180-198): "(the real machine, and where it is tight). EXACT, m11..m37"; smallest
  slack 12, 10, 12, 14, 20, 16, 7, 38 at m11..m37; "The minimum slack in the corpus is 7, at the
  padded 2-word (12,37) of m31 (the F_3-wall event); the literal cells never go below 10. The binding
  word is always of length 1 or 2."
- b10. Kernel references (lines 131, 247-248, 275): "AnchorChain.neighbour_of_hit", "Mirror.antipode_
  open", "WordLegal.chain_iff_word".
- b11. The m23 sample (lines 295-300): "600 members, q' = 29, v' = 5 (a = 10): chain violators 0; pair
  violators 0; margin ... min 2, median 16, max 27"; "nothing here is a law."

## Regularities whose mechanism is open

- c1. The non-degenerate pinned sub-family (lines 143-144, 298-300): "NO violator found in 2,568 rows
  to m19"; plus "600 sampled rows at m23 - with a margin of 2 at one m23 member". mechanism: open: "the
  two facts are needed TOGETHER, and mechanism: open on record combines them" (lines 253-254).
- c2. Every pinned violator has an adjacent-teeth gear (lines 141-142, 249-250, 280-281): "3 of 3 at
  m17, 46 of 46 at m19"; "the unpredicted rider".
- c3. Lemma 5 (lines 172-178): with the real old teeth the chain statement "holds at every (M, v'),
  m11..m23", for every incoming tooth;
- c4. The real machine's slack (lines 187-198): non-negative at all eight machines m11..m37, minimum 7; "The binding word is always of length 1 or 2." mechanism: open.
- c5. The pair statement at chain violators (lines 114-122, 281-282): "pair holds at 1 / 1 / 36 / 192
  of 1 / 1 / 36 / 193 violators".
- c6. Near-constancy of the layer step on the real machine (lines 236-237): "the observed
  near-constancy Delta_J in [-3, +4] on the real machine is a cancellation (d = 27 against g_out = 28
  at m31), not an algebraic property of the operator." The cancellation itself has mechanism: open.
- c7. Isolation of large gaps (lines 226-228): "'a gap of size q' has small neighbours', the isolation
  of large gaps, on record as unexplained."
- c8. The violator shape (lines 156-158): "the violating run is the odd-J palindrome (a, b, a) with b
  the old record - the shape the record already named for the counterfactual increment violators."

## Construction arguments

- g1. The split (lines 63-69): "Literal: the middles alternate between the classes a and b ... the
  middle sum S is >= k q' ... Padded: some middle is a positive multiple of q', so the run contains an
  old gap >= q' and q' <= F(M) is necessary (onset gate)." Ends as Lemma 2: "they are floors, not
  obstructions" (line 92).
- g2. Lemma 1 (lines 79-84): "A gap of M + q' with >= 2 deletions is a word-legal J-run with J >= 3 by
  T2 + T3 (necessity), and every word-legal J-run is a stretch inside a gap of M + q' at some
  translate (attainment, CRT)." Complete.
- g3. Lemma 2 (line 90): "Literal J >= 4: x_3 - x_1 = w_1 + w_2 = 0 mod q' is a 2-run of M, so q' <=
  F_2(M)." Complete.
- g4. Lemma 3 (lines 100-107): bounds from I by peel and pairing; "nothing sharper: these are attained
  by abstract gap sequences satisfying I."
- g5. The family satisfies I (lines 111-112): "I is proved from CRT and two symmetric teeth". Hence any
  member is a legitimate test of a proof from I.
- g6. Par trading (lines 203-210): "Iterating it from Phi(empty) = F_2 gives Q*_J <= F_2 + (J-2) c ... The decomposition lemma eps = d - g_out says why: eps is the difference of two flank order
  statistics, each of size up to F, and I bounds neither the difference nor the flank g_out below F."
- g7. Pair statement as a black box (lines 213-217): "g_L <= F + q' - w_1 and g_R <= F + q' - w_{J-2},
  hence g_L + g_R <= 2F + 2q' - w_1 - w_{J-2}; at (a,b) that is 2F + q' against the needed F." Stopped
  there.
- g8. The padded recursion (lines 223-226): "A padded middle w = j q' is an old gap >= q'. It is a
  merge at the previous step only if w > F(M^-) ... the recursion has no base and, where it applies,
  it lower-bounds w by old gaps rather than upper-bounding the flanks."
- g9. Layers (lines 232-237): "A layer-to-layer map that appends a letter x and swaps one flank has
  weight x + g_new - g_old, unbounded in sign under I; there is no contraction constant".
- g10. What a proof must use (lines 245-256): "Any proof must use the OLD gears' teeth 6u_q = +-1 mod q
  (Lemma 5 says those alone carry it at m11..m23, for every incoming letter pair)."

## The owner's words

none. (No words of the human are quoted or attributed. Line 6 states a rule without attribution:
"Nothing here calls the budget inequality a law.")

## Open leads

- f1. Where a proof would live (lines 256-258): "A proof, if there is one, lives in the interaction
  between the incoming letters a = (q' -+ 1)/3 and the old gears' non-adjacent teeth - i.e. in the
  arithmetic of the real tooth 3^{-1} at every level at once." Not picked up in this document. (Within
  this lane, chain_from_teeth.md, section 4 above, is the round that took it up; its verdict is "NO
  PROOF".)
- f2. "The smallest open statement" (lines 260-272): the three flank statements for a, q' and (a,b)
- f3. Lines 253-256: "mechanism: open on record combines them: the corridor's size-blindness (escape
  distance 1) is on record, and nothing on record converts 6u_q = +-1 into a flank bound."
- f5. Kernel (lines 274-275): "Lemma 1 (the equivalence) is a two-line consequence of
  WordLegal.chain_iff_word and the attainment theorem, and is not yet a named declaration."
- f6. The m23 sub-family (lines 291-300): full sweep "out of budget"; sample minimum margin 2, "so the
  statement is not comfortably true there either". (chain_from_teeth.md 2.6 lists the full sweep as
  pending and does not fill it.)
- f7. Lemma 5's contrast (lines 175-178): "a property of the old gears' actual teeth 6u_q = +-1, not of
  the incoming tooth - the opposite of the increment law, where the record found the incoming tooth
  carrying most of it." Not followed.
- f8. The classification table's note "50 (9 more have a = 1)" at m19 (line 138): the nine are not
  described further.
- f9. Binding cell at m17: the table gives smallest slack "12" with word "(13)" (line 190); lines
  219-220 and 268-269 say "The a-cell is the binding literal cell at m11..m29 (slacks 12, 10, 14, 15,
  20, 16 for the letter a ...)". Left as written.
