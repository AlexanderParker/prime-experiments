# docs/proofs/08-attainment-identity.md

## Objects

- `c`, `T`: "`c = 6^{-1} mod q'`, teeth `T = {c, -c}`" (L16).
- `J`-run: "a block of `J` consecutive gaps, spanning `J + 1` consecutive openings `x_0 < x_1 < ... < x_J`; its **flanks** are the first and last gap, its **middles** the `J - 2` gaps `x_1 -> x_2, ..., x_{J-2} -> x_{J-1}`, its **span** is `x_J - x_0`" (L17-19).
- Letter of a gap value: "`pad` if `v = 0 (mod q')`, `up` if `v = +2c`, `down` if `v = -2c`, and is illegal otherwise" (L19-21).
- Legal word: "a word of letters is **legal** if no two consecutive nonzero letters are equal (file 05 (F))" (L21-22).
- Word-legal run: "A `J`-run is **word-legal** for `q'` if all its middles have letters and the middle word is legal" (L22-23).
- `Q*_J(M; q')`: "the largest span of a word-legal J-run of M (J >= 2; -inf if none)", with "`Q*_2(M; q') = F_2(M)` (a 2-run has no middles)" (L25-27).
- `Q_j` (relaxed form): the merge bound "where each middle is required to be `>= 2u'` (the qualifying floor) rather than to carry a legal word", "with `Q_j >= Q*_j`" (L85-87).
- Kleene-star identity: "`F(M+q') = L (x) K* (x) R` in max-plus" (L102-103).
- "tooth-counterfactual machines" (L109-110): named, not defined in this document.

## Laws, each with its status

- Attainment identity (R68): "`F(M + q') = max_{J >= 2} Q*_J(M; q') = max( F_2(M), max_{J >= 3} Q*_J(M; q') )`" (L35-37). Status: "The identity as stated: written proof only" (L102); "No Lean theorem states the identity itself" (L90). Measured: "exact at the eight steps m11..m37 ... with `max_J Q*_J = F(M+q') = 11, 18, 25, 34, 43, 58, 88, 91`; two out-of-scan confirmations `Q*_max(43; 47) = 118 = F(47)` and `Q*_max(47; 53) = 145 = F(53)`; `F(59) = 161` computed on machine 23's period by the same vehicle; 27,570 tooth-counterfactual machines with zero exceptions" (L106-110).
- Attainment half (`>=`): "If `x_0 < ... < x_J` are consecutive openings of `M` whose middle word is legal for `q'`, then `x_J - x_0 <= F(M + q')`" (L41-42). Status: "the existence of the copy `j` is `AnchorChain.phase_bijective`; the translation step (steps 2-3) is written" (L89-90).
- Merge half (`<=`): "Every gap of `M + q'` is the span of a word-legal `J`-run of `M` for some `J >= 2`, or a single gap of `M`" (L43-44). Status: kernel `MergeLaw.newgap_le_step` "only in the relaxed form ... i.e. the kernel proves `F(M+q') <= max(F_2(M), max_j Q_j(M))` with `Q_j >= Q*_j`; the sharp `<=` with `Q*_J` (step 7) is the written assembly of `chain_iff_word` with the merge law" (L84-88).
- Lemma (killable iff legal): "Residues `x_1, ..., x_m in Z_{q'}` all lie in `{r + c, r - c}` for some `r` iff their consecutive differences form a legal word" (L48-49). Status: kernel "`WordLegal.killable_iff`; over a machine's opening enumeration, `WordLegal.chain_iff_word`" (L82-84); also `WordLegal.killed_of_word`, `WordLegal.word_of_killed` (L99-100).
- Further kernel names listed: `MergeLaw.newgap_le`, `MergeLaw.interior_gap_mod` "(the merge half, qualifying-floor form)" (L100-101).
- `Q*_J(M; q') <= F(M + q')` for every `J >= 2`; "For `J = 2` this is `F_2(M) <= F(M + q')`, file 07 with `r = 1`" (L64-65). Status: written.
- "a gap of `M`, at most `F(M) < F_2(M)`" (L73).
- Negative rider: "Because `max_J Q*_J` equals `F(M+q')`, the statement \"the word-legal criterion certifies `F(M+q') <= F(M) + q'`\" is the same statement as the budget inequality in another representation" (L92-94). Status: "on record and load-bearing" (L92).

## Regularities whose mechanism is open

none (the zero-exception counts at L106-110 are checks of the proved identity).

## Construction arguments

- A word-legal run must become one gap in some copy: by the Lemma "there is a residue `r` with `x_i = r +- c (mod q')`" for the interior openings; "`P` is invertible mod `q'`, so there is `j` with `jP = -r (mod q')`. Translation by `jP` preserves the openings of `M` ... in copy `j` every interior opening is a tooth of `q'`, i.e. struck" (L53-59).
- Every gap of the bigger machine must come from a word-legal run: "the interior openings `x_1, ..., x_{J-1}` all have residues in `T = {0 + c, 0 - c}`, so by the Lemma (with `r = 0`) their consecutive differences -- the middles of the run -- form a legal word" (L75-77).

## Open leads

- "No Lean theorem states the identity itself" (L90); "the sharp `<=` with `Q*_J` (step 7) is the written assembly" (L87-88); "the translation step (steps 2-3) is written" (L89-90).
- "the pair statement (`J = 2`) and the chain statement (`J >= 3`), both open" (L135-136). Later files in this lane take both up (files 10-19); they are still stated open there.
