# docs/proofs/10-word-reduction.md

## Objects

- `op(n)`, `gap(n)`: "Let `op(0) < op(1) < ...` enumerate the openings of `M` and `gap(n) := op(n+1) - op(n)`" (L15-16).
- Realised legal word of length `m`: "an index `i` and a legal word `w_1 .. w_m` with `gap(i + j - 1)` of letter `w_j` for `j = 1..m`. `L(M)` is the largest `m` for which one exists" (L20-22).
- Word-legal `J`-run at gap index `i`: "the block `gap(i), ..., gap(i + J - 1)` whose `J - 2` middles ... form a legal word"; "`J_max(M)` is the largest such `J`" (L23-26).
- `k`-chain at `n`: "`k` consecutive openings `op(n), ..., op(n + k - 1)` all on the teeth of ONE phase `r`"; "`A_kill(M -> q')` is the largest `k` for which a `k`-chain exists (the arity of the deepest deletion `q'` makes in one copy; by the chain law of file 05 (C) this is the chain depth `D_{q'}` of file 09)" (L27-30).
- `S`: "the sum of its letters as residues (`pad = 0`, `up = 2c`, `down = -2c`)" (L52).
- Literal run: "a **literal** (no padded middle) `J`-run" (L56).
- Per-`J` table and its `EMPTY` cells (L133-134, L152): named, not defined in this document.

## Laws, each with its status

- Theorem 1 (chain iff word): "A `(k+1)`-chain exists at `n` iff the `k` gaps `gap(n), ..., gap(n + k - 1)` form a legal word" (L39-40). Status: kernel `WordLegal.chain_iff_word`, `WordLegal.killable_iff`, `WordLegal.word_of_killed`, `WordLegal.killed_of_word` (L107-108).
- Theorem 2 (word reduction, R89): "`Q*_J(M; q') > -inf iff L(M) >= J - 2`. Hence `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`. (The second identity needs no periodicity.)" (L42-49). Status: kernel `WordLegal.word_of_window`, `WordLegal.window_of_word`, `WordLegal.qstar_iff_word` "(hypothesis: periodicity of the gap residues, `hper`)", `WordLegal.jmax`, `WordLegal.akill`, `WordLegal.realisedWord_mono`, `WordLegal.legal_take`, `WordLegal.alt_take` (L108-111); "Instantiated at m11, m13, m17 with `L = 1`" (L114-116). Measured: "`J_max` and `A_kill` rows reproduced 16/16 at m11..m41"; "`D_g = A_kill` at seven gears by two vehicles" (L118-119).
- Theorem 3 (same-tooth lemma, R90): "`S = (end tooth) - (start tooth) in {0, +-2c}`, and `S = 0 (mod q')` iff the number of non-padded letters is even"; a literal `J`-run with `J` even has "`x_{J-1} - x_1 = 0 (mod q')`: its first and last struck openings sit on the same tooth, and its middle span is a positive multiple of `q'`" (L51-58). Status: kernel `WordLegal.sum_eq_tooth_sub`, `WordLegal.endTooth_eq_iff`, `WordLegal.same_tooth`, `WordLegal.middle_span`, `WordLegal.same_tooth_window`, `WordLegal.literal_even_span`, `WordLegal.two_mul_ne_zero`, `WordLegal.val_injective` (L111-114). Measured: "the same-tooth lemma on all 38 realised legal words with an exact source" (L120).
- "`2c != 0 (mod q')` (from `6c = 1`: `2c = 0` would give `1 = 6c = 0`)" (L93-94).
- Middle span of a literal even run "is positive, hence `>= q'`. (The sharper `>= ((J-2)/2) q'` is the middle-sum lemma of file 16.)" (L97-98).
- Rider (a), instances: "the two padded even-`J` maximisers on record, `(12, 37)` at m31 and `(41, 14)` at m37, have middle sums `49 = 12 (mod 37)` and `55 = 14 (mod 41)`" (L100-102).
- Rider (b), measured: "`L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3` at m11..m53" (L103).

## Regularities whose mechanism is open

- `L` stays small: "measured `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3` at m11..m53" with "`L(M)` bounded is still open" (L102-103).
- The two padded even-`J` maximisers: "middle sums `49 = 12 (mod 37)` and `55 = 14 (mod 41)`" (L100-102), reported as the cases Theorem 3 does not cover; no rule for the padded case is given in this document.

## Construction arguments

- The gear can strike `k + 1` consecutive openings in one copy exactly when the `k` gaps between them spell a legal word: "`gap(n + j) = (t_{j+1} - t_j) c`, which is `0` (`pad`), `2c` (`up`, from `-` to `+`) or `-2c` (`down`, from `+` to `-`)" (L64-67), and conversely (L68-71).
- "word-legality constrains only the middles, so any flanks do" (L78-79): any realised legal word extends to a run.
- Same tooth: "A padded letter keeps the tooth and a non-padded letter flips it, so the end tooth equals the start tooth iff the number of non-padded letters is even" (L92-93).

## Open leads

- "`L(M)` bounded is still open" (L102-103); "`L` bounded is open" (L148). Files 11-13 give caps on `L`; the bounded statement stays open.
- Rider (a): "Theorem 3 is for literal middles" (L100); the padded even-`J` maximisers at m31 and m37 are outside it.
- Recorded "NOVEL AS FAR AS SEARCHED" (L137).
