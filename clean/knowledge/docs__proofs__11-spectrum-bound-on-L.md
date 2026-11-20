# docs/proofs/11-spectrum-bound-on-L.md

## Objects

- `a`, `b`: "`a := 2u'`, `b := q' - 2u'` (so `a + b = q'`, `a < b`, `3a = q' -+ 1`); `c = 6^{-1} mod q'`, so `{2c, -2c} = {a, b}` as residues" (L15-16).
- Padded / nonzero legal gap: "A gap value is **padded** if `= 0 (mod q')`, **nonzero legal** if `= +-2c`" (L16-17).
- Legal word: "a run of consecutive gaps of `M` all padded or nonzero legal, with the nonzero classes alternating (file 05 (F))" (L17-19).
- `L(M)`: "the length of the longest legal word realised in `M` (file 10)" (L19).
- `G`, `T`: "`G := F(M + q')` is the record of the next machine. `T := floor((G - 2)/q')`" (L20).
- `m`, `p`, `n`: a realised legal word has "`m` letters, of which `p` are padded and `n = m - p` nonzero" (L28-29).
- Requirement (B): "\"`L` bounded by an absolute constant\"" (L101, L120).
- `c_A = 4`: "a literal-letter constant" (L123); "the measured `c_A = 4`" (L116).
- "tooth-counterfactual family" (L87): named, not defined here.

## Laws, each with its status

- Theorem: "(SIMPLE) `m <= 2T + 1`, and letter-aware `m <= 2T + 1 - p`; (PARITY) `m <= max( 2T, 2 floor((G - 2 - a)/q') + 1 )`. Consequently `L(M) <= 2T + 1 <= 2 F(M+q')/q' + 1`" (L28-34). Status: "Kernel: none (written proof only). Its ingredients: file 08 (attainment; written) and file 05 T3 (`TwoTeeth.spacing_from_lo`, `TwoTeeth.spacing_from_hi`, `WordLegal.legal_iff_noRepeat`; kernel), `TwoTeeth.teeth_letters` for `a + b = q'`" (L80-82). Measured: "on every realised word on record at the twelve corpus machines m11..m53 (173 assertion gates), and (SIMPLE), (PARITY), letter-aware at every one of 165,584 rows of the tooth-counterfactual family, zero violations, including the family's `L = 5` member where (PARITY) equals 5 exactly" (L84-88).
- Class minima: "each padded letter has value `>= q'`, and each nonzero letter has value `>= a` or `>= b` according to its class" (L38-41). Status: written step.
- (*): "`span(word) >= p q' + floor(n/2) q' + [n odd] a`" (L51). (**): "`span(word) <= G - 2`" (L59). Status: written steps.
- "No use is made of the cover half of realisability, of phase saturation, or of any property of the gears of `M` beyond the openings being distinct integers with a next and a previous one" (L71-72).
- Measured row: "Corpus row (PARITY) `1, 1, 2, 3, 3, 3, 5, 4, 5, 5, 5, 5` against `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3`; tight at m11, m13, m29" (L88-90).
- Measured: "`F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus" (L74-75).
- Substituted consequence: "it gives the budget inequality under `8F(M) <= q'^2 - (F_2 - F + 12) q' + 16` -- conditional on the open padded case (`c_A = 4` is a literal-letter constant)" (L121-123). Status: conditional; "its substituted consequence uses the measured `c_A = 4`" (L115-116).

## Regularities whose mechanism is open

- Measured `L` sits at or below the bound and is tight only at three machines: "(PARITY) `1, 1, 2, 3, 3, 3, 5, 4, 5, 5, 5, 5` against `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3`; tight at m11, m13, m29" (L88-90). mechanism: open for the distance between `L` and the bound.
- "`F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus" (L74-75): a measured range, mechanism: open.
- "the measured `c_A = 4`" (L116): a measured constant used in the substituted consequence; mechanism: open.

## Construction arguments

- A long grammatical run must be long in columns: "In a legal word the nonzero letters alternate between the two classes (file 05, T3), so any two consecutive nonzero letters (padded letters in between ignored) are one of each class and sum to at least `a + b = q'`" (L42-44); and the run plus two flanks is word-legal so "by the attainment half of file 08, `x_{m+2} - x_0 <= G`" (L55-56).

## Open leads

- "`L` bounded remains open" (L75-76).
- "the substituted increment chain is conditional on the open padded case" (L107-108); "closing the budget inequality through it needs the open padded constant" (L114-115).
- "Kernel: none (written proof only)" (L80).
