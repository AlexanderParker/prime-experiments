# Lane 04 reader report

## Files and line ranges read

All paths are relative to C:/dev/primes. Each file was read with the Read tool, in the order listed, over the full range given in `research/proof/review_2026-11-14/lists/lane_04.txt`.

| # | file | lines read |
|---|---|---|
| 1 | docs/proofs/06-saturation.md | 1-115 (whole file) |
| 2 | docs/proofs/07-deletion-ladder.md | 1-106 (whole file) |
| 3 | docs/proofs/08-attainment-identity.md | 1-149 (whole file) |
| 4 | docs/proofs/09-record-law-and-nested-formula.md | 1-192 (whole file) |
| 5 | docs/proofs/10-word-reduction.md | 1-160 (whole file) |
| 6 | docs/proofs/11-spectrum-bound-on-L.md | 1-128 (whole file) |
| 7 | docs/proofs/12-bare-word-cap.md | 1-157 (whole file) |
| 8 | docs/proofs/13-literal-and-polignac-caps.md | 1-203 (whole file) |
| 9 | docs/proofs/14-corridor.md | 1-226 (whole file) |
| 10 | docs/proofs/15-layer-and-shadow-laws.md | 1-134 (whole file) |
| 11 | docs/proofs/16-peel-triple-middle-sum.md | 1-167 (whole file) |
| 12 | docs/proofs/17-increment-law-literal-steps.md | 1-149 (whole file) |
| 13 | docs/proofs/18-case-split-31-37.md | 1-185 (whole file) |
| 14 | docs/proofs/19-prover-lemmas.md | 1-189 (whole file) |
| 15 | docs/proofs/20-adversarial-lemma-small-K.md | 1-496 (whole file; read as 1-250 and 250-496) |
| 16 | docs/proofs/21-collision-laws.md | 1-512 (whole file; read as 1-260 and 260-512) |
| 17 | docs/proofs/22-top-machine-laws.md | 1-763 (whole file; read as 1-200, 200-399, 399-588, 588-763) |

Every line in the lane 04 list was read: 17 documents, 4,031 lines. The line counts of the files on disk match the list. Nothing in the list was left unread. No file outside the list was read (apart from the list file itself), no scripts or data were opened, and no search was used in place of reading.

Item counts across the 17 documents (one bullet = one item): a 151, b 182, c 61, d 2, e 75, f 92, g 68.

Notes on how the report is built:

- Statements under d (OWNER'S WORDS) are limited to what these documents themselves attribute to the owner. Sixteen of the seventeen documents attribute nothing to the human; file 22 refers to "the owner's construction rule".
- Under e (CLOSINGS), where the document's reason fits none of the five classes cleanly, the entry says so and quotes the reason given.
- Several documents carry later notes that revise their own body (file 21 L512; file 22 L599-656). Both the body and the note are reported, each with its line.

Conventions used in this report: "L37" means source line 37 of the document named in the section heading. Quotes are verbatim. The reader reports what is written and does not evaluate.

---

## docs/proofs/06-saturation.md (lines 1-115, whole file)

### a. OBJECTS

- Column `k`: "the pair `(6k-1, 6k+1)`" (L14).
- `M`: "a finite set of gears with period `P` and openings `O_M`" (L14-15).
- `F(M)`: "the largest gap between consecutive openings (max-gap convention: the difference of the two openings)" (L15-16).
- `F_2(M)`: "the largest sum of two consecutive gaps, i.e. the largest `x_2 - x_0` over three consecutive openings `x_0 < x_1 < x_2`" (L16-17).
- `u_q`, `a`: for a gear `q` not in `M`, "`u_q` is its tooth value (`6u_q = q -+ 1`) and `a = 2u_q` its smaller letter (file 05)" (L17-18).
- Adjacent frame: "gear 3 included, positions counted among all `n` coprime to 6"; "all lengths are three times the column lengths" (L21-22).
- `M' = M + q` (L35).

### b. EXACT LAWS

- Saturation theorem: "Let `q` be a gear not in `M` with `F(M) < 2u_q`. Then `F(M + q) = F_2(M)`" (L26-28). Status: "Kernel: none for the equality (written proof only)" (L68). Measured: "48 `(M, q)` pairs with zero violations" (L72).
- Sufficient size form: "Since `2u_q >= (q-1)/3`, the hypothesis is implied by `3 F(M) < q - 1`" (L30).
- Step 1, no two consecutive openings both struck when `F(M) < 2u_q` (L37-40). Status: kernel `TwoTeeth.kills_gap_ge` (L69).
- Step 2, upper bound `F(M') <= F_2(M)` (L41-46). Status: "merge-law bookkeeping `MergeLaw.newgap_le_step` (step 2)" kernel-checked (L70).
- Step 3, lower bound `F(M') >= F_2(M)`: the copy in which the middle opening is struck, "there are exactly two such `j`" (L47-53). Status: kernel `AnchorChain.copy_phase` and `AnchorChain.phase_bijective` (L69).
- "`F(M+q) >= F_2(M)` always, with equality in the saturated regime" (L107-108). Status: stated; the lower half is "file 07 at `r = 1`" (L92).
- Remark (exact condition for step 1): "What step 1 really needs is that no gap of `M` is congruent to `0`, `+2u_q` or `-2u_q` mod `q` (file 05, T2)" (L56-57). Status: written remark; "The exact rule is the attainment identity of file 08" (L60).
- Instance: "`M = {5, 7}` has `F = 5`, `F_2 = 7`, gap values `{1, 2, 3, 5}`, and `F(M + 11) = 7 = F_2(M)` although `2u_11 = 4 <= 5`: the class `4 mod 11` is simply not a gap of `M`" (L58-60).
- Measured: "`{5, 7}` plus any of `q = 11, 13, 17, 19, 23, 29, 37, 41, 53` gives `F = 7` in column units (`21` in the adjacent frame), an increment of 2 (`6`) every time" (L73-74).
- Limitation, stated as fact: "along the consecutive chain `q'` is the next prime after the top gear of `M` and `q' < F(M)` from machine 13 on (`47` against `354` at m47)" (L62-63).

### c. UNEXPLAINED REGULARITIES

- "`q' < F(M)` from machine 13 on (`47` against `354` at m47)" (L62-63): stated with one quoted instance and no mechanism in this document. The prior-art section points to an outside record of the same boundary: "Ziller 2020 (arXiv:2007.01808) records `2 p_{k-1} < h(k-1)` for `k > 18`, the same place where the next prime stops being large against the record" (L95-97).
- "`{5, 7}` plus any of `q = 11, 13, 17, 19, 23, 29, 37, 41, 53` gives `F = 7`" (L73-74): the theorem covers gears with `F(M) < 2u_q`; for `q = 11` the document gives the residue reason (L58-60); the list is otherwise reported as a computed check without a per-gear reason.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The saturation theorem as a tool for the rungs is closed. "Limitation recorded with the theorem: along the consecutive chain `q'` is the next prime after the top gear of `M` and `q' < F(M)` from machine 13 on (`47` against `354` at m47), so the theorem never applies to the rungs the budget inequality needs" (L62-64). Also "The catch, stated in the file: along the actual sequence of primes the next gear is always small compared with the record, so this theorem never applies to the steps that matter" (L9-10) and "Exact and closed, but in a regime provably disjoint from the rungs the conjecture needs: from machine 13 on the next prime is smaller than the record. No progress on the open size statement" (L101-103). Class: (i) refuting instance in the repo's own data, quoted: "`47` against `354` at m47" (L63). The words "provably disjoint" (L101) are not accompanied by a cited proof in this document.
- Residue-free arguments are closed at the same boundary: "marks the boundary of what residue-free arguments deliver: the same two steps are vacuous once `F(M) >= 2u_q`, which is the regime of every rung" (L108-109). Class: (i), same instance (L63).
- Novelty of the lower half and of the one-class form closed by outside names: "The lower half `F(M+q) >= F_2(M)` is elementary and implicit in any gap-merging picture -- it is file 07 at `r = 1`, and Holt-Rudd's recursion gives it in one class -- and the same check concedes that in the one-class frame the whole statement looks derivable from their machinery" (L91-94). Class: (iii) closed by a label (outside name), no refuting instance.

### f. LOOSE ENDS

- "Kernel: none for the equality (written proof only)" (L68): no kernel statement of the saturation equality is recorded in this document.
- The exact residue condition of the remark (L56-57) is handed to file 08 ("The exact rule is the attainment identity of file 08", L60); picked up there (see file 08 section).

### g. CONSTRUCTION ARGUMENTS

- "No two consecutive openings are both struck": consecutive openings of `M` are less than `2u_q` apart, and "any two distinct struck columns of `q` are at least `2u_q` apart" (L37-40). Stopped at: "the same two steps are vacuous once `F(M) >= 2u_q`, which is the regime of every rung" (L109); "`q' < F(M)` from machine 13 on" (L62-63).
- The record `F_2(M)` must appear: "By file 05 (A) there is a copy `j` in which `x_1 + jP` is struck by `q` (there are exactly two such `j`). Translation by `jP` preserves the openings of `M`" and by step 1 the neighbours are not struck, so "`x_2 - x_0 = F_2(M)` is a gap of `M'`" (L47-53). Stopped at: the same line (L109), since the argument uses step 1.
- Every new gap is at most two old gaps merged: "By step 1 there is at most one opening of `M` strictly between `y` and `z`, so `z - y` is one gap of `M` or the sum of two consecutive gaps of `M`" (L41-46). Stopped at: the same line (L109).

---

## docs/proofs/07-deletion-ladder.md (lines 1-106, whole file)

### a. OBJECTS

- `F_j(M)`: "the largest sum of `j` consecutive gaps of `M`, i.e. the largest `x_j - x_0` over `j + 1` consecutive openings `x_0 < x_1 < ... < x_j` (a stretch spanning `j - 1` interior openings); `F_1 = F` is the record" (L14-16).
- Strike rule: "A gear `q` strikes column `k` iff `k = +-u_q (mod q)`, `6u_q = q -+ 1` (file 02)" (L16-17).
- Classical reading of `F_j(M)`: "the longest stretch of columns containing exactly `j - 1` twin candidates (pairs free of the primes of `M`) strictly inside it, with candidates at both ends" (L19-21).
- The translation `s`: "`s = 0 (mod P)` and `s = u_{q_i} - x_i (mod q_i)` for `i = 1, ..., r`" (L39-41).
- "Free caps past the scan wall" (L66): upper bounds on old-machine spectra read from records above the step.

### b. EXACT LAWS

- Theorem: "Let `q_1, ..., q_r` (`r >= 1`) be distinct gears not in `M`. Then `F_{r+1}(M) <= F(M + q_1 + ... + q_r)`" (L25-27). Status: "Kernel: none (written proof only)" (L61). Measured: "all 32 `(M, j)` pairs at which both sides are known exactly, with one equality `F_2(17) = 25 = F(19)` and tightest non-equality `F_2(37) = 90` against `F(41) = 91`" (L64-65).
- Corollaries: "`F_2(M) <= F(M + q')` for any gear `q'` not in `M`" and "`F_j(M) <= F(M + the next j-1 primes)`" (L29-32). Status: as the theorem.
- `M'` has openings: "`prod (q - 2) > 0` of them per period, e.g. column `0`" (L48).
- Measured slack: "its slack `F(M+q') - F_2(M)` is `3, 1, 0` at 29->31, 37->41, 41->43" (L56-57).
- Caps obtained: "`F_2(41) <= 103`, `F_2(43) <= 118`, `F_3(43) <= 145`, `F_4(43) <= 161`, `F_2(53) <= 161`" (L66-67).

### c. UNEXPLAINED REGULARITIES

- The slack values "`3, 1, 0` at 29->31, 37->41, 41->43" (L56-57) and the single equality "`F_2(17) = 25 = F(19)`" among 32 pairs (L64-65) are reported as numbers; no mechanism is given for when the ladder inequality is tight.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The ladder as an induction step is closed: "as an induction step it is circular -- it prices `F_2(M)` by the very `F` the next rung is meant to certify" (L55-56); repeated "the file's own remark is the real limit: as an induction step it is circular, since it prices `F_2(M)` by the very record the next rung must certify" (L86-88) and "A lower bound on the record of the bigger machine, the direction opposite to the budget inequality ... circular as an induction step" (L92-94). Class: closest fit (iii), closed by the statement that it is the target itself (circularity); no refuting instance and no impossibility proof is cited.
- Novelty closed by outside name: "The mechanism is Holt-Rudd's CRT closure argument in gear language; the `r = 1` statement is credited on the record to Mechanic and is three lines" (L84-85). Class: (iii) label.

### f. LOOSE ENDS

- "Prior art for the `r`-gear generalisation itself is not checked beyond that adjacency" (L85-86).
- "Kernel: none (written proof only)" (L61).

### g. CONSTRUCTION ARGUMENTS

- A stretch with `r` interior openings must become one gap after adding `r` gears: "Since `gcd(P, q_i) = 1` for each `i` and the `q_i` are distinct primes, the Chinese remainder theorem gives an integer `s >= 0`" with `s = 0 (mod P)` and each interior opening put on a tooth of its own gear; "Translation by `s` preserves the openings of `M`" (L38-45); "By step 3 no opening of `M'` lies strictly between `x_0 + s` and `x_{r+1} + s`" (L47). Stopped at: "as an induction step it is circular -- it prices `F_2(M)` by the very `F` the next rung is meant to certify" (L55-56).

---

## docs/proofs/08-attainment-identity.md (lines 1-149, whole file)

### a. OBJECTS

- `c`, `T`: "`c = 6^{-1} mod q'`, teeth `T = {c, -c}`" (L16).
- `J`-run: "a block of `J` consecutive gaps, spanning `J + 1` consecutive openings `x_0 < x_1 < ... < x_J`; its **flanks** are the first and last gap, its **middles** the `J - 2` gaps `x_1 -> x_2, ..., x_{J-2} -> x_{J-1}`, its **span** is `x_J - x_0`" (L17-19).
- Letter of a gap value: "`pad` if `v = 0 (mod q')`, `up` if `v = +2c`, `down` if `v = -2c`, and is illegal otherwise" (L19-21).
- Legal word: "a word of letters is **legal** if no two consecutive nonzero letters are equal (file 05 (F))" (L21-22).
- Word-legal run: "A `J`-run is **word-legal** for `q'` if all its middles have letters and the middle word is legal" (L22-23).
- `Q*_J(M; q')`: "the largest span of a word-legal J-run of M (J >= 2; -inf if none)", with "`Q*_2(M; q') = F_2(M)` (a 2-run has no middles)" (L25-27).
- `Q_j` (relaxed form): the merge bound "where each middle is required to be `>= 2u'` (the qualifying floor) rather than to carry a legal word", "with `Q_j >= Q*_j`" (L85-87).
- Kleene-star identity: "`F(M+q') = L (x) K* (x) R` in max-plus" (L102-103).
- "tooth-counterfactual machines" (L109-110): named, not defined in this document.

### b. EXACT LAWS

- Attainment identity (R68): "`F(M + q') = max_{J >= 2} Q*_J(M; q') = max( F_2(M), max_{J >= 3} Q*_J(M; q') )`" (L35-37). Status: "The identity as stated: written proof only" (L102); "No Lean theorem states the identity itself" (L90). Measured: "exact at the eight steps m11..m37 ... with `max_J Q*_J = F(M+q') = 11, 18, 25, 34, 43, 58, 88, 91`; two out-of-scan confirmations `Q*_max(43; 47) = 118 = F(47)` and `Q*_max(47; 53) = 145 = F(53)`; `F(59) = 161` computed on machine 23's period by the same vehicle; 27,570 tooth-counterfactual machines with zero exceptions" (L106-110).
- Attainment half (`>=`): "If `x_0 < ... < x_J` are consecutive openings of `M` whose middle word is legal for `q'`, then `x_J - x_0 <= F(M + q')`" (L41-42). Status: "the existence of the copy `j` is `AnchorChain.phase_bijective`; the translation step (steps 2-3) is written" (L89-90).
- Merge half (`<=`): "Every gap of `M + q'` is the span of a word-legal `J`-run of `M` for some `J >= 2`, or a single gap of `M`" (L43-44). Status: kernel `MergeLaw.newgap_le_step` "only in the relaxed form ... i.e. the kernel proves `F(M+q') <= max(F_2(M), max_j Q_j(M))` with `Q_j >= Q*_j`; the sharp `<=` with `Q*_J` (step 7) is the written assembly of `chain_iff_word` with the merge law" (L84-88).
- Lemma (killable iff legal): "Residues `x_1, ..., x_m in Z_{q'}` all lie in `{r + c, r - c}` for some `r` iff their consecutive differences form a legal word" (L48-49). Status: kernel "`WordLegal.killable_iff`; over a machine's opening enumeration, `WordLegal.chain_iff_word`" (L82-84); also `WordLegal.killed_of_word`, `WordLegal.word_of_killed` (L99-100).
- Further kernel names listed: `MergeLaw.newgap_le`, `MergeLaw.interior_gap_mod` "(the merge half, qualifying-floor form)" (L100-101).
- `Q*_J(M; q') <= F(M + q')` for every `J >= 2`; "For `J = 2` this is `F_2(M) <= F(M + q')`, file 07 with `r = 1`" (L64-65). Status: written.
- "a gap of `M`, at most `F(M) < F_2(M)`" (L73).
- Negative rider: "Because `max_J Q*_J` equals `F(M+q')`, the statement \"the word-legal criterion certifies `F(M+q') <= F(M) + q'`\" is the same statement as the budget inequality in another representation" (L92-94). Status: "on record and load-bearing" (L92).

### c. UNEXPLAINED REGULARITIES

none (the zero-exception counts at L106-110 are checks of the proved identity).

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The word-legal criterion as a route to the budget is closed: "the statement \"the word-legal criterion certifies `F(M+q') <= F(M) + q'`\" is the same statement as the budget inequality in another representation. There is no slack in the criterion to exploit; its whole value is that it is computed on the old machine without building `M + q'`" (L92-95); repeated "certifying `max_J Q*_J` against the budget is the budget inequality in another representation, not a weaker statement" (L128-130) and "Being an equality it carries no slack: it relocates the size statement to the old machine and does not make progress on it" (L136-137). Class: (iii) closed as "this is the conjecture" (the reason given is that the identity is an equality); no refuting instance.
- Novelty of the two halves closed by outside names: "The `<=` half is Holt-Rudd's merge in gear language at two classes, and the `>=` half is the CRT translation of file 07; `docs/novel/merge-law.md` records PARTIAL OVERLAP on precisely that split" (L125-128). Class: (iii) label.

### f. LOOSE ENDS

- "No Lean theorem states the identity itself" (L90); "the sharp `<=` with `Q*_J` (step 7) is the written assembly" (L87-88); "the translation step (steps 2-3) is written" (L89-90).
- "the pair statement (`J = 2`) and the chain statement (`J >= 3`), both open" (L135-136). Later files in this lane take both up (files 10-19); they are still stated open there.

### g. CONSTRUCTION ARGUMENTS

- A word-legal run must become one gap in some copy: by the Lemma "there is a residue `r` with `x_i = r +- c (mod q')`" for the interior openings; "`P` is invertible mod `q'`, so there is `j` with `jP = -r (mod q')`. Translation by `jP` preserves the openings of `M` ... in copy `j` every interior opening is a tooth of `q'`, i.e. struck" (L53-59). Stopped at: "Being an equality it carries no slack: it relocates the size statement to the old machine and does not make progress on it" (L136-137).
- Every gap of the bigger machine must come from a word-legal run: "the interior openings `x_1, ..., x_{J-1}` all have residues in `T = {0 + c, 0 - c}`, so by the Lemma (with `r = 0`) their consecutive differences -- the middles of the run -- form a legal word" (L75-77). Stopped at: the same line (L136-137); and "There is no slack in the criterion to exploit" (L94).

---

## docs/proofs/09-record-law-and-nested-formula.md (lines 1-192, whole file)

### a. OBJECTS

- `g`, `u`, `d`, `M'`: "`g` is a gear not in `M`, `u = u_g` its tooth value (`6u = g -+ 1`), `d := 2u`, teeth `{u, -u} mod g`; `M' := M + g` has period `Pg`" (L16-17).
- Phase: "a residue `r in Z_g`"; two-class set of phase `r`: "`{r, r + d} subset Z_g`" (L18-19).
- Phase-`r` sequence: "`S_r := { x in N : x mod P in O_M and x mod g not in {r, r + d} }`" (L27-29).
- `t_r`: "`t_r := (-u - r) P^{-1} (mod g)`" (L31).
- `next_M(x)`, `next_G(x)`, hit `H`: "`next_M(x)` be the least element of `M` above `x`, and `next_G(x)` the least element of `M` above `x` not in `H`" (L52-55).
- Chain depth `D_g`: "the longest run of consecutive hits" (L62); "the longest run of consecutive lower openings all on the teeth of `g` in one copy" (L129-130).
- Kernel-side objects at machine 17: `lowOpen(k)`, `surv r y := lowOpen(y mod 5005) and y mod 17 not in {r, r + 6}` (L90-93); `tOf r = ((31 - r) * 5) mod 17` (L95); `openT17` "machine 17's own opening test written in the same shape" (L97-98); the walk `mg` over `[0, 5005 + 64)` (L100-103).
- Admissible gaps (for a chain): "the elements of `{d, g - d, g, g + d, ...}` at most `F(M) + 1`" (L133-134).

### b. EXACT LAWS

- Theorem 1 (phase reduction), (i): "`x in S_r iff x + t_r P is an opening of M'`, and `r -> t_r` is a bijection of `Z_g`; the phase `r = -u` is `M'` itself (`t = 0`)" (L31-35). (ii): "`F(M') = max over r in Z_g of max{ z - y : y < z consecutive in S_r, 0 <= y < P }`" (L37). (iii): every gap of `S_r` is a gap of `M` or "gap before + run span + gap after" (L41-44). Status: "Theorem 1 in the abstract: `AnchorChain.copy_phase`, `AnchorChain.phase_bijective` (step 1); steps 2-3 written" (L144-145). Measured: "the phase reduction reproduces the records at `{5..7} .. {5..29}` from full lower periods, at 31 and 37, and at 41 on a partial sweep (`F = 42` for `{5..29}` from 7,952,175 lower openings instead of a `6.5e9`-column period)" (L150-152). (As written: this document gives `F = 42` for `{5..29}`; file 20 L309 gives "`F({5..q}) = 5,7,11,18,25,34,43,58` at `q = 7..31`", i.e. 43 at `q = 29`, and file 21 L404 lists `F(M) - 1` as 42 there.)
- Theorem 2 (record law at machine 17, "kernel-checked at both ends"): phase maxima "`16, 16, 18, 18, 18, 16, 18, 18, 16, 15, 16, 18, 18, 16, 18, 18, 18` for `r = 0..16`, maximum `18`; and `F({5, 7, 11, 13, 17}) = 18` exactly, attained at the openings `117` and `135`" (L46-50). Status: kernel `AnchorRecord17.surv_shift`, `AnchorRecord17.openT17_iff`, `AnchorRecord17.mg0 .. mg16`, `AnchorRecord17.record_max`, `Machine17.gap_le`, `AnchorRecord17.gap18_realized`, `AnchorRecord17.F17_eq_18` (L96-107; full list L139-144). Scope: "the kernel does NOT prove that the walk `mg` correctly computes the largest gap of the phase-`r` sequence; it computes the seventeen numbers and, separately, proves `F(17) = 18`" (L109-111).
- Theorem 3 (nested next-opening formula): if the first `k` lower openings above `x` are all hits and the next is not, "`next_G(x) = next_M^{k+1}(x)`" (L52-59). Status: kernel `AnchorChain.nextM`, `nextG`, `nextM_le_nextG`, `hop_zero`, `lt_iterate`, `M_iterate`, `iterate_le_of_hits`, `hop_iter`, `hop_one` "(all abstract in the machine)" (L145-148). Measured: "the nested formula equals the walk at every column on the full periods `{5, 7} .. {5..19}`" (L152-153).
- Chain depth values: "`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`" (L134-135). Status: "measured per machine"; "`D_g` bounded is OPEN; by file 10 it equals `A_kill = L + 1`" (L135).
- Arithmetic used at machine 17: "`5005 = 7 (mod 17)` and `7^{-1} = 5 (mod 17)`" (L94).
- Records obtained with the law: "`58, 88, 91` at 31/37/41 on machine 29's period, `161` at 59 on machine 23's period" (L184-185); "the `L = 1` row of the phase table is `F_2` of the lower machine" (L185-186).

### c. UNEXPLAINED REGULARITIES

- Chain depth stays small: "`D_17 = D_19 = 2`, `D_23 = 3`, `D_29 = 2`, `D_31 = 4`, `D_37 = 4`, `D_41 = 3`" (L134-135), with "nothing in the residue arithmetic bounds its length; `D_g` is a fact about the SIZES of the lower gaps" (L132-133) and "`D_g` bounded is OPEN" (L135).
- The seventeen per-phase maxima at machine 17 take only the values 15, 16, 18 (L49); the list is given with no account of which phases reach 18.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- Residue arithmetic as a bound on chain depth is closed: "By the chain law (file 05 (C)) such a run alternates freely between the two classes `r` and `r + d`, so nothing in the residue arithmetic bounds its length; `D_g` is a fact about the SIZES of the lower gaps" (L130-133). Class: closest fit (ii), argued inside the repo with the citation "the chain law (file 05 (C))"; no refuting instance is quoted.
- Relevance to the size statement closed: "Computational machinery ... No bearing on the open size statement; the chain depth that caps the nested formula is measured, not proved" (L178-180). Class: closest fit (v), stated without a refuting instance or a cited impossibility.
- Novelty closed by outside name: "The copies-and-phases picture is Holt-Rudd's one-class recursion in gear language; the register's recorded verdict for this entry is PARTIAL OVERLAP on exactly that" (L170-171). Class: (iii) label.

### f. LOOSE ENDS

- "`D_g` bounded is OPEN" (L135). Files 10-13 restate it as "`L` bounded" and give caps on `L`; it remains stated open there.
- "the kernel does NOT prove that the walk `mg` correctly computes the largest gap of the phase-`r` sequence" (L109-110); "The identity \"max over phases = `F(17)`\" is therefore verified at both ends (`18` and `18`) rather than derived from one to the other" (L111-112).
- Theorem 1 "steps 2-3 written" (L145): no kernel statement of (ii) and (iii) in the abstract.
- Phase reduction checked "at 41 on a partial sweep" (L151).

### g. CONSTRUCTION ARGUMENTS

- Every placement of the new gear is one phase of the old cycle: "`x + tP` is on a tooth of `g` iff ... `x mod g in {r, r + d}` with `r = -u - tP`. Solving for `t`: `t = (-u - r) P^{-1} =: t_r`, a bijection `r -> t_r` since `P` is a unit mod `g`" (L69-72). Stopped at: "No bearing on the open size statement" (L179).
- The walk must land on the `(k+1)`-th lower opening: "`next_G(x) != m_i` (because `m_i` is a hit and `next_G(x)` is not), so `next_G(x) > m_i`, hence `next_G(x) >= m_{i+1}` by minimality" (L121-124). Stopped at: "The number of terms is bounded by the longest run of consecutive hits, the **chain depth** `D_g` -- a measured per-machine quantity, not a theorem" (L61-63).
- The length of a run of hits cannot be bounded by residues: "such a run alternates freely between the two classes `r` and `r + d`, so nothing in the residue arithmetic bounds its length; `D_g` is a fact about the SIZES of the lower gaps" (L131-133). Stopped at: "`D_g` bounded is OPEN" (L135).

---

## docs/proofs/10-word-reduction.md (lines 1-160, whole file)

### a. OBJECTS

- `op(n)`, `gap(n)`: "Let `op(0) < op(1) < ...` enumerate the openings of `M` and `gap(n) := op(n+1) - op(n)`" (L15-16).
- Realised legal word of length `m`: "an index `i` and a legal word `w_1 .. w_m` with `gap(i + j - 1)` of letter `w_j` for `j = 1..m`. `L(M)` is the largest `m` for which one exists" (L20-22).
- Word-legal `J`-run at gap index `i`: "the block `gap(i), ..., gap(i + J - 1)` whose `J - 2` middles ... form a legal word"; "`J_max(M)` is the largest such `J`" (L23-26).
- `k`-chain at `n`: "`k` consecutive openings `op(n), ..., op(n + k - 1)` all on the teeth of ONE phase `r`"; "`A_kill(M -> q')` is the largest `k` for which a `k`-chain exists (the arity of the deepest deletion `q'` makes in one copy; by the chain law of file 05 (C) this is the chain depth `D_{q'}` of file 09)" (L27-30).
- `S`: "the sum of its letters as residues (`pad = 0`, `up = 2c`, `down = -2c`)" (L52).
- Literal run: "a **literal** (no padded middle) `J`-run" (L56).
- Per-`J` table and its `EMPTY` cells (L133-134, L152): named, not defined in this document.

### b. EXACT LAWS

- Theorem 1 (chain iff word): "A `(k+1)`-chain exists at `n` iff the `k` gaps `gap(n), ..., gap(n + k - 1)` form a legal word" (L39-40). Status: kernel `WordLegal.chain_iff_word`, `WordLegal.killable_iff`, `WordLegal.word_of_killed`, `WordLegal.killed_of_word` (L107-108).
- Theorem 2 (word reduction, R89): "`Q*_J(M; q') > -inf iff L(M) >= J - 2`. Hence `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`. (The second identity needs no periodicity.)" (L42-49). Status: kernel `WordLegal.word_of_window`, `WordLegal.window_of_word`, `WordLegal.qstar_iff_word` "(hypothesis: periodicity of the gap residues, `hper`)", `WordLegal.jmax`, `WordLegal.akill`, `WordLegal.realisedWord_mono`, `WordLegal.legal_take`, `WordLegal.alt_take` (L108-111); "Instantiated at m11, m13, m17 with `L = 1`" (L114-116). Measured: "`J_max` and `A_kill` rows reproduced 16/16 at m11..m41"; "`D_g = A_kill` at seven gears by two vehicles" (L118-119).
- Theorem 3 (same-tooth lemma, R90): "`S = (end tooth) - (start tooth) in {0, +-2c}`, and `S = 0 (mod q')` iff the number of non-padded letters is even"; a literal `J`-run with `J` even has "`x_{J-1} - x_1 = 0 (mod q')`: its first and last struck openings sit on the same tooth, and its middle span is a positive multiple of `q'`" (L51-58). Status: kernel `WordLegal.sum_eq_tooth_sub`, `WordLegal.endTooth_eq_iff`, `WordLegal.same_tooth`, `WordLegal.middle_span`, `WordLegal.same_tooth_window`, `WordLegal.literal_even_span`, `WordLegal.two_mul_ne_zero`, `WordLegal.val_injective` (L111-114). Measured: "the same-tooth lemma on all 38 realised legal words with an exact source" (L120).
- "`2c != 0 (mod q')` (from `6c = 1`: `2c = 0` would give `1 = 6c = 0`)" (L93-94).
- Middle span of a literal even run "is positive, hence `>= q'`. (The sharper `>= ((J-2)/2) q'` is the middle-sum lemma of file 16.)" (L97-98).
- Rider (a), instances: "the two padded even-`J` maximisers on record, `(12, 37)` at m31 and `(41, 14)` at m37, have middle sums `49 = 12 (mod 37)` and `55 = 14 (mod 41)`" (L100-102).
- Rider (b), measured: "`L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3` at m11..m53" (L103).

### c. UNEXPLAINED REGULARITIES

- `L` stays small: "measured `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3` at m11..m53" with "`L(M)` bounded is still open" (L102-103).
- The two padded even-`J` maximisers: "middle sums `49 = 12 (mod 37)` and `55 = 14 (mod 41)`" (L100-102), reported as the cases Theorem 3 does not cover; no rule for the padded case is given in this document.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The reduction as an answer to bounded depth is closed as the same question: "The reduction moves the open question, it does not close it: `L(M)` bounded is still open" (L102-103); "the open question \"is the alignment depth bounded\" becomes \"is `L` bounded\" without a change of content" (L134-135); "converting the open question ... without answering it" (L147). Class: (iii) "this is the same open statement"; no refuting instance.
- Novelty closed by outside names: "Theorem 1 (chain iff word) is file 05's legality criterion re-read over an opening enumeration, and the forward half of the reduction is Mechanic's round-28 index observation on the record. Ziller 2020's `D(k)` is the one-class case ... and Holt-Rudd remark (vi) is a one-class run constraint in gear language" (L139-142). Class: (iii) label.

### f. LOOSE ENDS

- "`L(M)` bounded is still open" (L102-103); "`L` bounded is open" (L148). Files 11-13 give caps on `L`; the bounded statement stays open.
- Rider (a): "Theorem 3 is for literal middles" (L100); the padded even-`J` maximisers at m31 and m37 are outside it.
- Recorded "NOVEL AS FAR AS SEARCHED" (L137).

### g. CONSTRUCTION ARGUMENTS

- The gear can strike `k + 1` consecutive openings in one copy exactly when the `k` gaps between them spell a legal word: "`gap(n + j) = (t_{j+1} - t_j) c`, which is `0` (`pad`), `2c` (`up`, from `-` to `+`) or `-2c` (`down`, from `+` to `-`)" (L64-67), and conversely (L68-71). Stopped at: "The reduction moves the open question, it does not close it: `L(M)` bounded is still open" (L102-103).
- "word-legality constrains only the middles, so any flanks do" (L78-79): any realised legal word extends to a run. Stopped at: the same line (L102-103).
- Same tooth: "A padded letter keeps the tooth and a non-padded letter flips it, so the end tooth equals the start tooth iff the number of non-padded letters is even" (L92-93). Stopped at: "Theorem 3 is for literal middles: the two padded even-`J` maximisers on record ..." (L100-102).

---

## docs/proofs/11-spectrum-bound-on-L.md (lines 1-128, whole file)

### a. OBJECTS

- `a`, `b`: "`a := 2u'`, `b := q' - 2u'` (so `a + b = q'`, `a < b`, `3a = q' -+ 1`); `c = 6^{-1} mod q'`, so `{2c, -2c} = {a, b}` as residues" (L15-16).
- Padded / nonzero legal gap: "A gap value is **padded** if `= 0 (mod q')`, **nonzero legal** if `= +-2c`" (L16-17).
- Legal word: "a run of consecutive gaps of `M` all padded or nonzero legal, with the nonzero classes alternating (file 05 (F))" (L17-19).
- `L(M)`: "the length of the longest legal word realised in `M` (file 10)" (L19).
- `G`, `T`: "`G := F(M + q')` is the record of the next machine. `T := floor((G - 2)/q')`" (L20).
- `m`, `p`, `n`: a realised legal word has "`m` letters, of which `p` are padded and `n = m - p` nonzero" (L28-29).
- Requirement (B): "\"`L` bounded by an absolute constant\"" (L101, L120).
- `c_A = 4`: "a literal-letter constant" (L123); "the measured `c_A = 4`" (L116).
- "tooth-counterfactual family" (L87): named, not defined here.

### b. EXACT LAWS

- Theorem: "(SIMPLE) `m <= 2T + 1`, and letter-aware `m <= 2T + 1 - p`; (PARITY) `m <= max( 2T, 2 floor((G - 2 - a)/q') + 1 )`. Consequently `L(M) <= 2T + 1 <= 2 F(M+q')/q' + 1`" (L28-34). Status: "Kernel: none (written proof only). Its ingredients: file 08 (attainment; written) and file 05 T3 (`TwoTeeth.spacing_from_lo`, `TwoTeeth.spacing_from_hi`, `WordLegal.legal_iff_noRepeat`; kernel), `TwoTeeth.teeth_letters` for `a + b = q'`" (L80-82). Measured: "on every realised word on record at the twelve corpus machines m11..m53 (173 assertion gates), and (SIMPLE), (PARITY), letter-aware at every one of 165,584 rows of the tooth-counterfactual family, zero violations, including the family's `L = 5` member where (PARITY) equals 5 exactly" (L84-88).
- Class minima: "each padded letter has value `>= q'`, and each nonzero letter has value `>= a` or `>= b` according to its class" (L38-41). Status: written step.
- (*): "`span(word) >= p q' + floor(n/2) q' + [n odd] a`" (L51). (**): "`span(word) <= G - 2`" (L59). Status: written steps.
- "No use is made of the cover half of realisability, of phase saturation, or of any property of the gears of `M` beyond the openings being distinct integers with a next and a previous one" (L71-72).
- Measured row: "Corpus row (PARITY) `1, 1, 2, 3, 3, 3, 5, 4, 5, 5, 5, 5` against `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3`; tight at m11, m13, m29" (L88-90).
- Measured: "`F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus" (L74-75).
- Substituted consequence: "it gives the budget inequality under `8F(M) <= q'^2 - (F_2 - F + 12) q' + 16` -- conditional on the open padded case (`c_A = 4` is a literal-letter constant)" (L121-123). Status: conditional; "its substituted consequence uses the measured `c_A = 4`" (L115-116).

### c. UNEXPLAINED REGULARITIES

- Measured `L` sits at or below the bound and is tight only at three machines: "(PARITY) `1, 1, 2, 3, 3, 3, 5, 4, 5, 5, 5, 5` against `L = 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3`; tight at m11, m13, m29" (L88-90). No mechanism is given for the distance between `L` and the bound.
- "`F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus" (L74-75): a measured range, no mechanism in this document.
- "the measured `c_A = 4`" (L116): a measured constant used in the substituted consequence; no mechanism in this document.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The bound as a constant cap on `L` is closed: "`L` is `O(F/q')`, not `O(1)`; `F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus, so this does not bound `L` by a constant, and `L` bounded remains open" (L74-76); "It does not make the count bounded by a constant, because the record grows faster than the gear" (L9-10). Class: closest fit (i), the repo's own measured range is quoted (L75); it is a range, not a single instance.
- Requirement (B) as posed is retired: "It is what retired the project's requirement (B) as posed -- \"`L` bounded by an absolute constant\" is replaced by a bound linear in `F(M+q')/q'` -- so the remaining obligation is named precisely rather than assumed" (L100-102); repeated L113-114 and L120-121. Class: none of (i)-(iv) is stated; the requirement is retired by replacement with a proved weaker bound, with no refuting instance of "`L` bounded" (closest fit (v)).

### f. LOOSE ENDS

- "Prior art is not checked: `docs/novel/spectrum-bound-on-L.md` records the check as not yet run" (L105-106).
- "`L` bounded remains open" (L75-76).
- "the substituted increment chain is conditional on the open padded case" (L107-108); "closing the budget inequality through it needs the open padded constant" (L114-115).
- "Kernel: none (written proof only)" (L80).

### g. CONSTRUCTION ARGUMENTS

- A long grammatical run must be long in columns: "In a legal word the nonzero letters alternate between the two classes (file 05, T3), so any two consecutive nonzero letters (padded letters in between ignored) are one of each class and sum to at least `a + b = q'`" (L42-44); and the run plus two flanks is word-legal so "by the attainment half of file 08, `x_{m+2} - x_0 <= G`" (L55-56). Stopped at: "`L` is `O(F/q')`, not `O(1)`; `F(M+q')/q'` is measured `0.54 .. 2.64` and growing along the corpus, so this does not bound `L` by a constant, and `L` bounded remains open" (L74-76).

---

## docs/proofs/12-bare-word-cap.md (lines 1-157, whole file)

### a. OBJECTS

- Bare letters: "`a := 2u' = (q' -+ 1)/3` and `b := q' - a`" (L16).
- Gear 5 and gear 7 teeth: "Gear 5 has teeth `{1, 4}` and gear 7 has teeth `{1, 6}` (file 02: `u_5 = u_7 = 1`)" (L16-17).
- Bare word, `L_bare(M)`: "A **bare word** of length `m` is a run of `m` consecutive gaps of `M` whose values are all in `{a, b}`. `L_bare(M)` is the length of the longest bare word that is a legal word (nonzero classes alternating, file 05 (F)) realised in `M`" (L19-21).
- Offsets, fits: "its **offsets** are the partial sums `0, v_1, v_1 + v_2, ..., v_1 + ... + v_m`"; "An offset list **fits** gear `g` (teeth `{u, g - u}`) if some translate `t in [0, g)` has `t + o mod g` off both teeth for every offset `o`" (L22-25).
- `aOfClass(c)`, `bOfClass(c)`, bare alternation at class `c`, `PSORD(c)`: "`PSORD(c)` is the largest `m` such that one of the two bare alternations of length `m` fits both gear 5 and gear 7" (L26-29).
- `S`: "`S := {c : PSORD(c) <= 2}`" (L30).
- Padded letter and non-bare literal: "a padded letter (a gap `= q'`) or a non-bare literal (a gap `= a + q'`, `b + q'`, ...)" (L94).
- `L_pad`: appears in "the decomposition `L = max(L_bare, L_pad)`" (L131); not defined separately.
- "`S`-machines" (L96): machines whose `q' mod 210` lies in `S` (as used; not defined separately).

### b. EXACT LAWS

- Theorem: "For every machine `M` containing 5 and 7 and every prime `q' >= 11`, `L_bare(M) <= PSORD(q' mod 210) <= 5`, and over the 48 classes `c` mod 210 coprime to 210, `PSORD` takes only the values 1, 2, 3, 5" with the class table: 1 on 24 classes, 2 on `29, 59, 151, 181`, 3 on 14 classes, 4 on none, 5 on `37, 53, 83, 127, 157, 173` (L38-50). Status: kernel `BareAlt.*` list (L101-113), "`proofs/BareAlternation.lean`, no `decide` on any machine's period"; "instantiated at m23, m37, m41, m43" (L113-116); "The assembly of steps 1-5 into the displayed inequality is written" (L116). Measured: "at m11..m53, `L_bare <= PSORD` everywhere, tight at m29 and m37/m41/m43; three vehicles sharing no code agree element for element" (L119-121).
- "`S` is the union of the first two rows, `|S| = 28`; `S` is closed under `c -> 210 - c`; and `c in S` iff the literal cap of file 13 satisfies `capC(c) <= 3` (`PSORD(c) = capC(c) - 1` at every class)" (L52-54). Status: kernel `S_card`, `S_mirror`, `S_iff_psord`, `inadmissible_iff_capC` (L87-91).
- Step 1: "a bare word has no padded letter, and legality ... forces it to be `(a, b, a, ...)` or `(b, a, b, ...)`" (L58-62). Status: written step.
- Step 2: "the columns `x + o` for every offset `o` of `(v_1, ..., v_m)` are openings of `M`, hence not on the teeth of gear 5 nor of gear 7" (L63-66). Status: kernel `BareAlt.open_of_gapWord`, `BareAlt.fitsB_of_open`; contrapositive `BareAlt.no_gapWord`, `BareAlt.no_bare_run`, `BareAlt.no_bare_run_ge` (L66-69).
- Step 3: "`a = aOfClass(c) (mod 70)` and `b = bOfClass(c) (mod 70)`" (L74-75). Status: kernel `BareAlt.aOfClass_mod_five`, `aOfClass_mod_seven`, `bOfClass_mod_five`, `bOfClass_mod_seven`, `bareAdmAB_congr`, `no_bare3_of_class_mem` (L76-78).
- Step 4: "Fitting is downward closed (a prefix of a fitting list fits: `BareAlt.bareAdm_downward`)" (L80-82).
- Step 5: kernel `BareAlt.psord_le_five` ("no class fits a 6-letter alternation"), `psord_ne_four`, `psord_eq_one_iff`, `psord_eq_two_iff`, `psord_eq_five_iff`; cross-check by "an independent vehicle (`AlternationOrder`, offsets built from `3^{-1} mod g` instead of integer division: `bareFits_eq_fits`, `bareAdm_eq_survMax`, `psord_succ_eq_psMax`)" (L83-91).
- Measured: "`L` exceeds `L_bare` at m37, m41, m43, m53, exactly the `S`-machines whose record is carried by a word containing the letter `q'`" (L95-96).
- Decomposition: "`L = max(L_bare, L_pad)`" (L131, L151). Status: stated.
- "gears 5 and 7 leave 15 residues of 35 open, which is `(5-2)(7-2)`" (L134-135).
- "at m41 and m43 every bare decision is free" (L151-152).

### c. UNEXPLAINED REGULARITIES

- `PSORD` takes "only the values 1, 2, 3, 5", "4 | none" (L42, L49; "never 4", L130). Kernel-decided by finite check (`psord_ne_four`); no reason for the absence of 4 is stated.
- "`S` is closed under `c -> 210 - c`" (L52), kernel `S_mirror`; no reason stated beyond the table.
- "`L` exceeds `L_bare` at m37, m41, m43, m53, exactly the `S`-machines whose record is carried by a word containing the letter `q'`" (L95-96): a measured coincidence, no mechanism given.
- "tight at m29 and m37/m41/m43" (L120): no account of where the cap is tight.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The bare cap as a bound on `L` is closed: "this bounds `L_bare`, not `L`. A legal word may use a padded letter (a gap `= q'`) or a non-bare literal (a gap `= a + q'`, `b + q'`, ...), and those are untouched. Measured: `L` exceeds `L_bare` at m37, m41, m43, m53 ... Nothing on record bounds `L_pad`" (L93-97); "It does not touch the padded half `L_pad`, which carries the record at m37, m41, m43, m53 and is unbounded on record; so it is not progress on the open size statement" (L144-145). Class: (i) refuting instance in the repo's own data: "`L` exceeds `L_bare` at m37, m41, m43, m53" (L95).
- Novelty of the ambient arithmetic closed by label: "gears 5 and 7 leave 15 residues of 35 open, which is `(5-2)(7-2)`, the ordinary two-class local count" (L134-135). Class: (iii).

### f. LOOSE ENDS

- "Nothing on record bounds `L_pad`" (L96-97); "the open requirement is exactly \"`L_pad` bounded\"" (L131-132); "reduces requirement (B) to \"`L_pad` bounded\"" (L151).
- "Prior art is not checked -- `docs/novel/bare-word-uniform-cap.md` section 6 records \"not yet checked\" and lists the search terms" (L136-138).
- "The assembly of steps 1-5 into the displayed inequality is written" (L116).

### g. CONSTRUCTION ARGUMENTS

- Gears 5 and 7 forbid long bare runs: "the columns `x + o` for every offset `o` ... are openings of `M`, hence not on the teeth of gear 5 nor of gear 7" (L64-65); "Whether an offset list fits gear 5 depends only on the offsets mod 5 ... `a = aOfClass(c) (mod 70)`" (L70-75); "a realised bare legal word of length `m` forces one of the two class alternations of length `m` to fit both gears, so `m <= PSORD(c)`" (L79-80). Stopped at: "this bounds `L_bare`, not `L`. A legal word may use a padded letter (a gap `= q'`) or a non-bare literal (a gap `= a + q'`, `b + q'`, ...), and those are untouched" (L93-95).
- A bare legal word must alternate: "these are the two nonzero legal classes, distinct residues ... So a bare word has no padded letter, and legality ... forces it to be `(a, b, a, ...)` or `(b, a, b, ...)`" (L58-62). Stopped at: the same line (L93-95).

---

## docs/proofs/13-literal-and-polignac-caps.md (lines 1-203, whole file)

### a. OBJECTS

- Corridor `E_35`: "the set of residues mod 35 open for both gears 5 and 7 (file 14): `{0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}`; a column `k >= 1` is **exposed** if `k mod 35 in E_35`" (L16-18).
- Literal chain of gear `q` based at `r` with parity `ph`: "`member_i := r + floor((i + ph)/2) * q + [ (i + ph) odd ] * 2u_q`" ... "consecutive struck columns of `q` at the alternating spacings. Its **length** is the number of leading members that are exposed" (L20-26).
- `capC(c)`: the per-class maximum (L39-43); "`capC(c) = PSORD(c) + 1`" (L29).
- `sOf(c)`: "`sOf(c) := (c -+ 1)/3`" (L68); the walk `wpos(c mod 35, sOf(c) mod 35, r mod 35, ph, i)` (L71).
- Halved frame: "a position `n` denotes the pair `(2n + 1, 2n + 1 + 2e)`, and (after one CRT translation) an odd prime `q` blocks `n = 0` and `n = -e (mod q)`" (L48-50).
- Literal chain for gap `d`: "a maximal run of consecutive strikes of `q'` (spacings alternating `e`, `q' - e`) that survive gear 3, all of which survive gears 5 and 7; strikes that gear 3 blocks are skipped and neither count nor end the run" (L50-53).
- `cap(gcd(e, 105))` (L53-56); the kernel scan `capOK e L 26` (L112); normalisation `PolignacCap.adm e q n` (L96).
- `E_e` with "`|E_e| = prod_{q in {3,5,7}} (q - r_q)`" (L170).
- "word-indexed identity" (L177, L194): named, not defined here.

### b. EXACT LAWS

- Theorem 1 (literal cap): "If `member_0, ..., member_{L-1}` are all exposed then `L <= capC(q mod 210) <= 6`", with `capC = 6` on `{37, 53, 83, 127, 157, 173}`, 4 on 14 classes, 3 on `{29, 59, 151, 181}`, 2 on the remaining 24; "The table is exact"; "No class has cap 5"; word form "`ell < capC(q mod 210)`" (L36-46). Status: kernel `LiteralCap.s_eq`, `LiteralCapTable.cap_table_maximal`, `LiteralCap.no_run_seven`, `LiteralCapTable.literal_chain_le_capC`, `LiteralCap.literal_chain_le_six`, `LiteralCapTable.cap_table_realized`, `LiteralCap.cap_six_classes_sharp`, `cap_two_classes`, `cap_three_classes`, `cap_four_classes`, `cap_six_classes`, `no_cap_five`, `cap_spectrum_counts`, `LiteralCapTable.word_length_lt_capC` (L65-84; full list L143-153). Measured: "the per-class caps against a 140-step maximal-run computation at all 48 classes and class invariance against every prime to 2000 and 5000 ... zero mismatches; every realised chain length in `research/data/fuel_census.csv` respects its class cap, saturating it at `q' = 19` and `31`" (L160-163).
- Census: "`{2: 24, 3: 4, 4: 14, 6: 6}`" (L81). Status: kernel.
- Theorem 2 (Polignac cap): "the length of every such chain is at most `cap(gcd(e, 105))`" with caps `6, 6, 6, 6, 10, 6, 6, 12` for `gcd = 1, 3, 5, 7, 15, 21, 35, 105`; "**12 is the absolute ceiling over all even gaps**, for every gear, and each cap is attained. The twin case `e = 1` is Theorem 1's uniform bound 6" (L48-59). Status: kernel `PolignacCap.cap_gcd_1` ... `cap_gcd_105`, `PolignacCap.capOf_le_twelve`, `PolignacCap.exists_mul_mod_eq` "(no axioms beyond the kernel's). Steps 5, 7 and 9 of Theorem 2 (the model, the reduction to `gcd`, and the adequacy of 26 steps) are written" (L153-158); "Sharpness of each cap (the scan fails at `cap - 1`) was checked numerically before formalising" (L135-136). Measured: "the eight Polignac spectra reproduced row for row" (L164).
- "`2u_q = sOf(c) (mod 35)` (kernel: `LiteralCap.s_eq`)" (L69).
- Refuted statement: "\"killed runs are bounded by 6\" is FALSE" (L87).
- "over all 1,225 pairs `(t, s)` mod 35 the run spectrum reaches 140; the restriction to `t` invertible and `s = sOf(t)` does real work" (L88-89). Status: recorded scope note.
- Modelling trap: "treating gear 3 like gears 5 and 7 (as ending a run rather than filtering the candidate list) gives caps `2/4` instead of `6/10/12`" (L138-139).
- `LiteralCapTable.tripled_teeth_antipode`: "`{3u, q - 3u} = {(q-1)/2, (q+1)/2}`" (L152-153). Status: kernel.
- "`capC(c) <= 3 iff c in S`" (L195). Status: kernel (file 12, `inadmissible_iff_capC`).
- Conceded known: "the product `|E_e| = prod_{q in {3,5,7}} (q - r_q)` is the Hardy-Littlewood local factor, used here only as a cross-check" (L169-171).

### c. UNEXPLAINED REGULARITIES

- "No class has cap 5" (L45; kernel `no_cap_five`, L82): decided by the finite check; no reason stated.
- The Polignac cap values: 10 at `gcd = 15`, 12 at `gcd = 105`, 6 at all six other classes including `gcd = 21` and `35` (L55-56): decided by the finite scan; no reason for the values is stated.
- Realised chain lengths respect the class cap, "saturating it at `q' = 19` and `31`" (L163): no account of where saturation occurs.
- "over all 1,225 pairs `(t, s)` mod 35 the run spectrum reaches 140; the restriction to `t` invertible and `s = sOf(t)` does real work" (L88-89): the restriction is stated to do the work; no mechanism for why it gives 6.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- "\"killed runs are bounded by 6\" is FALSE" (L87; repeated L184). The reason given: "Padded runs (a gap `= q'`, i.e. the same tooth one lap later) escape the cap" (L86-87). Class: stated false by mechanism; no refuting run longer than 6 is quoted in this document.
- The cap as a density statement is closed: "the cap is not a density statement either (over all 1,225 pairs `(t, s)` mod 35 the run spectrum reaches 140; the restriction to `t` invertible and `s = sOf(t)` does real work)" (L87-89). Class: (i), the repo's own number is quoted ("reaches 140").
- Relevance closed: "It bounds only literal (tightest-spacing) chains; padded runs escape it; no bearing on the size statement beyond file 12's" (L189-190). Class: follows the padded-run scope above; no further instance.
- A model is discarded: "treating gear 3 like gears 5 and 7 (as ending a run rather than filtering the candidate list) gives caps `2/4` instead of `6/10/12`" (L138-139). Class: recorded as a "Modelling trap"; the two sets of numbers are quoted, no further reason.
- Novelty closed by labels: "The admissible-residue arithmetic is standard (`nu(q) = q - 2` for `q >= 5`; the 15 residues mod 35), and the `|E_e|` product is the classical local factor" (L180-181). Class: (iii).

### f. LOOSE ENDS

- Theorem 2 steps 5, 7, 9 "are written" (L157-158); "(This step is written; the kernel statement is literally step 8.)" (L133-134).
- "Sharpness of each cap (the scan fails at `cap - 1`) was checked numerically before formalising" (L135-136): no kernel name for Polignac sharpness is listed.
- Padded runs "escape the cap" (L86-87): nothing in this document bounds them.
- "the Polignac cap is the first all-gap statement in the ledger" (L196): no later use of the all-gap statement is given in this document.
- Recorded "NOVEL AS FAR AS SEARCHED (2026-08-23)" (L176-177).

### g. CONSTRUCTION ARGUMENTS

- A gear cannot make seven consecutive tightest strikes inside the corridor of 5 and 7: "Exposure of `member_i` depends only on `member_i mod 35` ... Both `q mod 35` and `2u_q mod 35` are functions of `c := q mod 210`" (L65-67), so the chain is a finite walk and "the first `capC(c) + 1` walk members are all in `E_35` ... never" (L73-74). Stopped at: "Scope, from the record: literal chains only. Padded runs (a gap `= q'`, i.e. the same tooth one lap later) escape the cap, and \"killed runs are bounded by 6\" is FALSE" (L86-87).
- All even gaps: "the whole run structure of `q'`'s strike sequence is a walk on `Z_105` determined by `(e mod 105, t)`" (L100-101); "the cap is a function of `gcd(e, 105)` alone" (L108-109); "26 steps suffice" (L118-134). Stopped at: "It bounds only literal (tightest-spacing) chains; padded runs escape it; no bearing on the size statement beyond file 12's" (L189-190).

---

## docs/proofs/14-corridor.md (lines 1-226, whole file)

### a. OBJECTS

- Exposed column: "A column `k >= 1` is **exposed** if neither 5 nor 7 divides either member" (L17-18).
- `E_35`: "`E_35 := {0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}` (15 residues)" (L33).
- Shape, occurs: "A **shape** is a finite list of offsets `X = {0 = o_0 < o_1 < ... < o_{n-1}}`; the shape **occurs** at column `k` in machine `M` if `k + o` is an opening of `M` for every `o in X`" (L18-20). A shape fits gear `q` when some translate avoids both teeth (L50-51).
- Carrier: "the **carrier** of a list of gaps `g_1, ..., g_l` is the set of residues `r` mod 35 such that every partial sum `r, r + g_1, r + g_1 + g_2, ...` is in `E_35` (mod 35)" (L20-22).
- Padded link: "a pair of consecutive openings of `M` both struck by `q'` in one copy on the same tooth, so their gap is `= 0 (mod q')` (file 05)" (L22-24).
- Tier A: "an empty carrier forbids the configuration in every machine containing 5 and 7, with no period scan" (L43-44).
- Flank-word-flank triples "with the binding word and record of each step", e.g. "`(7; 4; 7)`" (L44-45).
- "the `c_q` family" (L192): named, identified as "the Hardy-Littlewood prime-quadruplet local factor".

### b. EXACT LAWS

- (a) Exposed set: "`k` is exposed iff `k mod 35 in E_35`"; "Every opening of every machine containing 5 and 7 is exposed" (L32-34). Status: kernel `Corridor.Exposed`, `Corridor.exposedSet`, `Corridor.exposed_iff_mem` (L157).
- (b) Endpoint and adjacency laws: "for `G = 34 (mod 35)` this is `{3, 18, 33}`"; "exactly 294 of the 1225 pairs `(g_1, g_2) mod 35` have empty carrier and never occur as adjacent gaps in any machine containing 5 and 7" (L36-40). Status: kernel `Corridor.endpoint_law`, `Corridor.endpoint_law_34`, `Corridor.allowed3`, `Corridor.adjacency_law`, `Corridor.no_chain_of_forbidden`, `Corridor.forbidden_first_examples`, `Corridor.forbidden_pairs_count` (L158-160).
- (c) Tier A: "`(7; 4; 7)`, `(11; 6; 11)`, `(18; 13; 18)`, `(34; 19; 34)`, `(43; 10; 43)` have empty carrier (no word occurrence at 11->13, 13->17, 17->19, 23->29, 29->31 has the old record on both flanks); `(25; 8; 25)` at 19->23 has carrier `{0, 5, 7, 12}` -- tier A does not close that step" (L44-48). Status: kernel `TierA.offsets`, `TierA.carrier`, `TierA.mem_carrier_of_chain`, `TierA.no_chain_of_carrier_empty`, `TierA.flanked`, `TierA.no_maximal_flanks`, `TierA.flanks_11_13`, `flanks_13_17`, `flanks_17_19`, `flanks_23_29`, `flanks_29_31`, `TierA.flanks_19_23_nonempty`, `TierA.no_adjacent_maximal_13` (L160-164).
- (d) Completeness lemma: "A shape of `n` points can fail to fit gear `q` ... only if `q <= 2n`"; "for `n <= 5` the mod-35 test (gears 5 and 7) is the entire obstruction, for `n <= 3` gear 5 alone; gear 11 first matters at `n = 6`, gear 13 at `n = 7`" (L50-54). Status: "Written proofs only" (L170-171); measured `research/corridor_complete.py` (L179).
- (e) The 32-cap: "For `k >= 2`, `k = 1 (mod 35)` or `k = 34 (mod 35)` forces both members composite"; "a run of columns each carrying at least one prime member has length at most 32, at every scale; and any `W` consecutive columns contain at least `floor(W/33)` columns with both members composite" (L56-59). Status: kernel `Corridor.exists_class_in_run`, `Corridor.both_composite_of_class`, `Corridor.both_composite_in_run`, `Corridor.double_slot_in_run`, `Corridor.prime_adjacent_run_le`, `Corridor.n2_packing` (L164-166). Measured: "the 32-cap unchanged by adding gears through 23" (L179).
- (f) Adjacent-gap exclusion law (mod 5): three openings are impossible when "`(g_1 mod 5, g_2 mod 5) in {(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)}`; for each of the other 19 classes such a triple occurs in every machine" (L61-64). Status: written proof only (L171). Measured: "full-period censuses m11..m31 (1,589 populated lag-1 cells, none in a forbidden class)" (L176-177).
- (g) AP lemma: "No four openings of a machine containing gear 5 form an arithmetic progression with common difference coprime to 5"; openings AP theorem: "an arithmetic progression of `L` openings has common difference divisible by every gear `q <= L + 1` of the machine" (L66-70). Status: written proofs only (L171-172). Measured: "the AP lemma over all `(r, g)` mod 5; the openings AP theorem on full periods m13..m29 (longest run of equal gaps 3-4, always `g = 5`)" (L177-178).
- (h) Padding: onset gate "padded links exist only if `q' <= F(M)`"; count "`6 p q' <= 6F + 5q'`; below onset at most one; once `F >= (13/6) q'` the budget no longer excludes three"; adjacent equal padded links "impossible by the corridor iff `q' mod 35 in {1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}` (12 of the 24 invertible classes), e.g. at `q' = 41`; and the equal shape `(1, 1)` is corridor-impossible iff both unequal shapes `(1, 2)` and `(2, 1)` are corridor-possible" (L72-79). Status: kernel `TierA.onset_gate`, `TierA.padding_count_le`, `TierA.padding_three_not_excluded`, `TierA.padding_at_most_one_below_onset`, `TierA.no_adjacent_equal_padded`, `TierA.no_adjacent_padded_41`, `TierA.equal_padding_forbidden_classes`, `TierA.equal_padding_forbidden_card`, `TierA.padding_shape_dichotomy` (L167-170). Measured: "padding shapes for every prime to 4000" (L179-180).
- Recorded limitation: "every pair of gap residues mod 35 is within distance 1 of an allowed pair, and lifting the modulus adds no exclusion tier A did not already give" (L186-187). Status: "Recorded limitation"; no kernel name given.
- Use: "`j = 2, 4` literal links between two padded links are impossible" (L219).

### c. UNEXPLAINED REGULARITIES

- "the equal shape `(1, 1)` is corridor-impossible iff both unequal shapes `(1, 2)` and `(2, 1)` are corridor-possible" (L78-79): a dichotomy found by "finite evaluations (kernel)" (L153); no reason stated.
- Exactly "12 of the 24 invertible classes" forbid two equal padded links (L77): finite evaluation; no reason for the half split stated.
- "longest run of equal gaps 3-4, always `g = 5`" on full periods m13..m29 (L178): measured.
- "every pair of gap residues mod 35 is within distance 1 of an allowed pair" (L186): recorded as a property; no mechanism stated.
- "the 32-cap unchanged by adding gears through 23" (L179): measured; no statement of whether or why further gears leave it unchanged.
- Tier A closes five of six listed steps and not 19->23 (L44-48): no account of why that step differs.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- Corridor arithmetic for the size question is closed: "Recorded limitation: corridor arithmetic constrains WHERE configurations sit, never how BIG they are -- every pair of gap residues mod 35 is within distance 1 of an allowed pair, and lifting the modulus adds no exclusion tier A did not already give" (L185-187); "by the recorded escape-distance-1 property they constrain positions and never sizes ... no progress on the size statement" (L212-214). Class: closest fit (ii), a property of the mod-35 table recorded inside the repo; no kernel name or source is cited for it in this document, and no refuting instance is quoted.
- Lifting the modulus is closed in the same sentence: "lifting the modulus adds no exclusion tier A did not already give" (L186-187). Class: stated; no instance and no citation in this document (closest fit (v)).
- Tier A at step 19->23: "`(25; 8; 25)` at 19->23 has carrier `{0, 5, 7, 12}` -- tier A does not close that step" (L47-48). Class: (i), instance quoted.
- The padding count bound at larger records: "once `F >= (13/6) q'` the budget no longer excludes three" (L75). Class: (ii), kernel `TierA.padding_three_not_excluded` (L167-168).
- Novelty closed by labels: "the `c_q` family is the Hardy-Littlewood prime-quadruplet local factor ... and the completeness lemma's threshold `q > 2n` is that factor being positive" (L192-194); "read as \"certain three-term patterns are inadmissible mod 35\" the bare fact is a routine admissibility computation"; "The AP lemma is the usual pigeonhole on residues" (L204-207). Class: (iii).

### f. LOOSE ENDS

- "Written proofs only: (d) the completeness lemma, (f) the exclusion law, (g) the AP lemma and the openings AP theorem" (L170-172).
- "`(25; 8; 25)` at 19->23 ... tier A does not close that step" (L47-48): nothing later in this document closes it.
- "(Occurring as three openings, not necessarily as three CONSECUTIVE openings: the exclusion is what is proved.)" (L132-133): occurrence as consecutive openings is not established.
- "gear 11 first matters at `n = 6`, gear 13 at `n = 7`" (L53-54): shapes of six or more points, where further gears obstruct, are not developed in this document.
- "once `F >= (13/6) q'` the budget no longer excludes three" (L75): the count of padded links past that point is left unbounded here.

### g. CONSTRUCTION ARGUMENTS

- Every opening sits on one of fifteen positions, so shapes with empty carrier cannot occur: "Every partial sum lands on an opening, hence in `E_35`, so `x mod 35` is in the carrier; if the carrier is empty there is no such `x`" (L92-93). Stopped at: "corridor arithmetic constrains WHERE configurations sit, never how BIG they are" (L185-186); and at 19->23, "tier A does not close that step" (L48).
- Only small gears can forbid a shape: "Gear `q` blocks the translate `t + X` iff ... `t in {+-u_q - o : o in X}`, a set of at most `2n` residues. If `q > 2n` some `t` is not in it" (L96-98). Stopped at: this is itself the boundary, "By step 1 only gears `q <= 2n` can fail" (L101).
- The 32-cap: "The residues `1` and `34` are cyclically `33` and `2` apart, so among any 33 consecutive integers one is `= 1` or `= 34 (mod 35)`" (L110-111). No stopping line is given for this argument.
- Mod-5 exclusion: "Openings of a machine containing 5 have `k mod 5 in {0, 2, 3}`. For each forbidden class the three residues ... cannot all lie in `{0, 2, 3}`" (L116-117). Stopped at: "Occurring as three openings, not necessarily as three CONSECUTIVE openings" (L132-133).
- AP: "Four terms `k, k + g, k + 2g, k + 3g` with `g` invertible mod 5 occupy four distinct residues mod 5, but openings occupy only the three residues `{0, 2, 3}`" (L136-137); "if `L >= q - 1` that is more than the `q - 2` open residues, contradiction" (L141-142). No stopping line given.
- Padding onset: "A padded link's two openings are on the same tooth, so their gap `w` satisfies `q' | w`, `w > 0`, hence `w >= q'`; and `w` is a gap of `M`, so `w <= F(M)`" (L145-146). Stopped at: "if `13q' <= 6F` then `6 * 3 q' <= 6F + 5q'`, so three are not excluded" (L148-149).

---

## docs/proofs/15-layer-and-shadow-laws.md (lines 1-134, whole file)

### a. OBJECTS

- Members: "the members of a set of columns are the numbers `6k +- 1`" (L14-15).
- Layer: "For a prime `y` and the next prime `y'`, the **layer** is the interval of members `(y^2, y'^2)`: the new part of the window when the horizon advances from `y^2` to `y'^2` (file 01)" (L15-17).
- Ledger line: "`R_q(S) :=` the number of composites `m in S` whose least prime factor is exactly `q`; its **partners** are the cofactors `m/q` of those `m`. \"`q` exposes `m`\" means `q | m`" (L17-19).
- Novel workload of gear `y` in the layer: "exactly `{y^2} cup {y c : c prime}`" (L37).
- Square gate: "a gear is droppable from a window's certificate iff it owns no pseudo-twin there" (L129). "pseudo-twin" is not defined in this document.

### b. EXACT LAWS

- (a) Slot cap: "A prime `q >= 3` never divides both members of one column" (L26). Status: kernel `Layer.slot_cap` (L89).
- (b): for composite `1 < m < y'^2` with no prime strictly between `y` and `y'`, "the least prime factor of `m` is `< y` or `= y`" (L28-29). Status: kernel `Layer.minFac_lt_or_eq` (L89).
- (c) Semiprime shape: least prime factor exactly `y` and `y^2 < m < y^3` gives "`m = y c` with `c` prime and `y < c`" (L31-32). Status: kernel `Layer.eq_mul_prime_of_minFac_eq` (L89-90).
- (d) Layer law: "Every composite `m` in the open layer `y^2 < m < y'^2` is either exposed by a prime strictly below `y`, or is `y c` with `c` prime, `y < c`"; "`c < y'^2/y < 4y`" (L34-38). Status: kernel `Layer.layer_novelty` "(d, with `y'^2 <= y^3` as hypothesis)" (L90); "Step 6's use of Bertrand is written" (L94-95).
- (e) Shadow law: "A composite whose least prime factor is `q` is at least `q^2`. Hence if every member of `S` lies in `(1, q^2)`, `R_q(S) = 0`: a gear's ledger line opens at `q^2`" (L40-41). Status: kernel `Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq` (L90-91).
- (f) One line, exactly: "If every member of `S` lies in `(1, q^3)` and `q` is prime, then `R_q(S)` equals the number of primes `c >= q` with `q c in S`" (L43-44). Status: kernel `Gear.semiprime_of_fiber`, `Gear.not_prime_mul`, `Gear.minFac_mul`, `Gear.partners`, `Gear.R_eq_card_partners`, `Gear.mem_partners`, `Gear.window_bounds` (L91-93).
- Per-gear cap: "`Gear.R_le_card_multiples`, `Gear.R_prefix_le` (`R_q` over the first `t` columns is at most `6t/q + 2`)" (L93-94). Status: kernel.
- Measured: "the nine layers 13->17 .. 43->47; seven of nine owe nothing in-band beyond `y^2`, the exceptions being `221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L97-99).
- Use: "full-set sieving is equivalent to graded sieving inside a window (a gear first matters in its own section)" (L128).

### c. UNEXPLAINED REGULARITIES

- "seven of nine owe nothing in-band beyond `y^2`, the exceptions being `221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L97-99): two exceptions in nine, each noted as sitting beside a prime; no account of when a layer owes more than `y^2`.

### d. OWNER'S WORDS

none attributed. Note: two quoted phrases appear without attribution: "\"The tower's complexity lives in the number of layers, never inside one\"" (L127), listed under "Where it is used"; and "the record's \"one to three explicit numbers per layer\"" (L69). The source line reads "The session's layer law (`docs/band-attribution.md`, `docs/gear-at-infinity.md`)" (L133). As written here: the layer law is kernel-checked (`Layer.layer_novelty`, L90); nothing in this document takes up "the number of layers".

### e. CLOSINGS

- Inside a layer is closed as the place of difficulty: "So each layer is simple; the difficulty is only in the number of layers" (L9-10); "it locates the difficulty in the number of sections rather than inside any one of them" (L111-112). Class: (ii), by the proved layer law (`Layer.layer_novelty`, L90).
- Relevance closed: "Bookkeeping about which gear does the work in each layer ... No bearing on the record or the budget inequality" (L121-122). Class: closest fit (v), stated without an instance or a cited proof.
- Novelty closed by labels: "Nothing here is offered as new mathematics" (L108); "All four statements are the standard least-prime-factor argument in the project's vocabulary; the layer law is \"a composite below the next square is caught by a prime below the current one\", i.e. the sieve of Eratosthenes read one section at a time" (L114-116). Class: (iii).

### f. LOOSE ENDS

- "Prior art for the ledger-line form is not checked -- the result is not carried as an entry in `docs/novel`" (L116-117).
- "the difficulty is only in the number of layers" (L9-10): the number of layers is not taken up in this document.
- The two exceptions "`221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L98-99) are recorded and not followed.
- "Step 6's use of Bertrand is written" (L94-95).

### g. CONSTRUCTION ARGUMENTS

- A gear explains nothing below its own square: "If `m > 1` is composite with least prime factor `q`, then `q^2 <= m`. If `1 < m < q^2` for every `m in S`, no `m in S` is rooted at `q`" (L73-74). Stopped at: "So each layer is simple; the difficulty is only in the number of layers" (L9-10).
- The new composites of a layer must be `y^2` or `y` times a larger prime: "Let `r` be the least prime factor of the composite `m`. Then `r^2 <= m < y'^2`, so `r < y'`. If `r > y` then `r` is a prime strictly between `y` and `y'`, contradicting the hypothesis" (L51-54); with (c), "`m = y c`, `c` prime, `c > y`" (L65-66). Stopped at: "No bearing on the record or the budget inequality" (L122).
- A gear cannot strike both members of a column: "If `q | m` and `q | m + 2` then `q | 2`, so `q <= 2`" (L48). No stopping line given.

---

## docs/proofs/16-peel-triple-middle-sum.md (lines 1-167, whole file)

### a. OBJECTS

- Flanks and middles of a `J`-run: "**flanks** `g_L = x_1 - x_0`, `g_R = x_J - x_{J-1}` and **middles** `x_1 -> x_2, ..., x_{J-2} -> x_{J-1}`" (L18-19).
- Word-legal, literal: "**word-legal** if the middles are all `= 0` or `+-2c (mod q')` with the nonzero classes strictly alternating, and **literal** if moreover no middle is `= 0 (mod q')`" (L20-21).
- `Phi_J`: "the largest flank sum `g_L + g_R` over literal word-legal `J`-runs" (L23).
- `m_min(J)`: "`m_min(J) = k q'` or `k q' + a`" with "`k := floor((J-2)/2)`" (L45, L51).
- `Delta_J`: "`Delta_J = Q*_J - F_2(M)`" (L95); the per-`J` increment inequality "`Delta_J <= s_min(q')`" (L94-95).
- Palindrome: a run whose "gap sequence read backwards" equals itself (L54).
- "flank envelope" (L96, L142): the bound on `Phi_J`; not defined separately.

### b. EXACT LAWS

- Theorem D (peel bound): "Deleting either flank of a word-legal `J`-run (`J >= 3`) leaves a word-legal `(J-1)`-run"; "`Q*_J <= Q*_{J-1} + min(g_L, g_R)`" at a run attaining `Q*_J` (L31-35). Status: "Kernel: none (written proofs only). Ingredients used: `WordLegal.alt_take`, `WordLegal.legal_take` ... `TwoTeeth.teeth_letters` (`a + b = q'`), T3 (file 05)" (L114-116).
- Triple inequality: "For ANY three consecutive gaps `g_L, w, g_R` of `M`, `g_L + w + g_R <= F_2(M) + min(g_L, g_R)`. In particular a depth-3 run can exceed `F_2(M) + s` only if both its flanks exceed `s`" (L37-42). Status: written. Measured: "the triple inequality discharges 6 of 8 steps outright" (L121-122).
- Theorem A (middle-sum lemma): "(sum of middles) `>= k q'` (J even), `>= k q' + a` (J odd), with equality iff every middle is its least positive representative. Consequently `Phi_J <= Q*_J - m_min(J) <= F(M + q') - m_min(J)`" (L44-51). Status: written. Measured: "Theorem A's margins `+5, +10, +9` at m19, m29, m31" (L119).
- Theorem B (parity of palindromes): "For `J` even a literal word-legal `J`-run is never a palindrome ... For `J` odd the middle class word is forced palindromic (`a, b, a, ..., a`), so the run is a palindrome exactly when its middle values are symmetric and its two flanks are equal" (L53-56). Status: written. Measured: "the palindrome dichotomy at 13 measured cells (`J = 3, 4`: reversal pairs, never palindromes; `J = 5`: unique and self-reverse, `(7,10,21,10,7)` at m29 and `(3,25,12,25,3)` at m31)" (L120-121).
- Not proved (stated as such): "`Delta_J <= s_min(q')` (the per-`J` increment inequality) and `Delta_J = O(1)` are measured statements; `Delta_3` measured `-3, 2, 0, 2, 4, 3, 2, 0` at m11..m37" (L124-126).
- Recorded consequence flagged conditional: "`Phi_J <= F_2(M) + s_min(q') - m_min(J)` ... ASSUMES the per-`J` increment inequality ... which is measured (file 17), not proved" (L92-95).

### c. UNEXPLAINED REGULARITIES

- "`Delta_J <= s_min(q')`" measured (L124-125); "`Delta_3` measured `-3, 2, 0, 2, 4, 3, 2, 0` at m11..m37" (L125-126).
- At the 13 measured cells, "`J = 3, 4`: reversal pairs, never palindromes; `J = 5`: unique and self-reverse" (L120-121): Theorem B forbids palindromes at even `J` only; the `J = 3` "never" and the `J = 5` "unique and self-reverse" are reported as measured.
- "the triple inequality discharges 6 of 8 steps outright" (L121-122): the two remaining steps are not named here.
- "Theorem A's margins `+5, +10, +9` at m19, m29, m31" (L119): reported numbers.

### d. OWNER'S WORDS

none (the source line names "the manager's round-27 reduction", L166; no statement is attributed to the human).

### e. CLOSINGS

- A recorded consequence is withdrawn to conditional: "The recorded consequence `Phi_J <= F_2 + s_min - m_min` is not proved here: it assumes the per-`J` increment inequality, which is measured, and the file flags that explicitly" (L146-148; the note at L92-98). Class: no refuting instance in this document; reason given is that the hypothesis is "measured (file 17), not proved" (L95).
- The palindrome route at even `J` is closed: "For `J` even a literal word-legal `J`-run is never a palindrome" (L53-54); "the palindrome route applies only at odd `J`" (L161). Class: (ii), proved inside the repo (Theorem B, written proof L102-107).
- Relevance closed: "They establish neither `Delta_J <= s_min` nor `Delta_J = O(1)` (both measured), and the recorded flank consequence assumes the former. No progress on the size statement" (L154-155). Class: closest fit (v), stated.
- Novelty closed by labels: "The peel bound's mechanism is Holt-Rudd's flank closures in gear language, and the triple inequality is two applications of the definition of `F_2`" (L145-146). Class: (iii).

### f. LOOSE ENDS

- "the discharge of the depth-3 obligation except at triples with both flanks above `s_min`" (L141-142; also L152-153, L159): the triples with both flanks above `s_min` are left open in this document.
- "`Delta_J <= s_min(q')` ... and `Delta_J = O(1)` are measured statements" (L124-125). File 17 takes up the increment statement and records its failure at 31->37.
- "the palindrome route applies only at odd `J`" (L161): the route at odd `J` is named and not developed here.
- "the observation that the deep layers are the cheap ones (the flank envelope shrinks by `q'` every two levels relative to `Q*_J`)" (L160-161): stated as an observation, relative to `Q*_J` only.
- "Kernel: none (written proofs only)" (L114).
- Recorded "NOVEL AS FAR AS SEARCHED" (L137).

### g. CONSTRUCTION ARGUMENTS

- Peel: "A prefix of a legal word is legal (the tooth reading restricts); a suffix is legal (read it from the tooth the full reading has reached at that point)" (L65-67), so each depth is bounded by the depth below plus the smaller flank. Stopped at: "What is NOT proved and must not be read into this file: `Delta_J <= s_min(q')` ... and `Delta_J = O(1)` are measured statements" (L124-125).
- Triple: "`g_L + w` and `w + g_R` are each sums of two consecutive gaps of `M`, so each is `<= F_2(M)`" (L74-75). Stopped at: "If `g_L + w + g_R > F_2 + s` then `min(g_L, g_R) > s`" (L76-77), i.e. the case of both flanks above `s_min` (L142).
- Middle sum: "the `J - 2` middles are alternately of class `a` and class `b`" and "`a + b = q'`. With `J - 2 = 2k` (even) the middles pair off into `k` pairs of one class each, summing to `>= k q'`" (L82-86). Stopped at: "the collapse of the flank envelope \"at rate `q'` per two levels\" is a theorem relative to `Q*_J`, and relative to `F_2 + s_min` only under that hypothesis" (L96-98).
- Palindromes: "its first and last classes differ. Reversing the run reverses the middles ... Since `a` and `b` are distinct residues mod `q'` (`4u' != 0`), a middle of class `a` cannot equal a middle of class `b`" (L103-106). Stopped at: odd `J`, where "The run is then a palindrome iff the middle values themselves are symmetric and `g_L = g_R`" (L110); and the statement covers literal runs only (L53).

---

## docs/proofs/17-increment-law-literal-steps.md (lines 1-149, whole file)

### a. OBJECTS

- Machine `mN`: "machine `mN` is `{5..N}`" (L14).
- `s_min(q')`: "`u' = round(q'/6)` and `s_min(q') := min(2u', q' - 2u') = 2u'`, the smallest positive legal letter (file 05)" (L16-17).
- Increment law: "the statement `F(M + q') - F_2(M) <= s_min(q')`" (L19).
- Literal step: "A step `M -> M + q'` is **literal** if the record of `M + q'` is carried by a run whose middles are all literal letters (no padded middle); the six literal steps are 11->13, 13->17, 17->19, 19->23, 23->29, 29->31" (L21-24).
- Padded strike: "the same tooth one lap later", "worth a full `q'`" (L21).
- `v`: "the exhibited `c - a`" of three consecutive openings `a < b < c` of the old machine (L32, L35).
- Increment width and budget width: "the increment width `W_inc = v + s_min`, strictly smaller than the budget width `F(M) + q'`" (L72).
- Case-split LP-duality certificate: "the two smallest gears' phases are held (35 cases), and in every case an exact rational dual certificate shows that no stretch of width `W_inc` is fully blocked" (L73-74).
- "tooth-counterfactual family" (L51): named, not defined here.

### b. EXACT LAWS

- Theorem (six instances): at each literal step three consecutive openings with `c - a = v` and every gap of the new machine `<= v + s_min(q')`: 11->13 (`s_min` 4, `v` 11, `<= 15`), 13->17 (6, 16, `<= 22`), 17->19 (6, 25, `<= 31`), 19->23 (8, 31, `<= 39`), 23->29 (10, 39, `<= 49`), 29->31 (10, 55, `<= 65`) (L31-41). "the exhibited `v` is sharp at 19, 23, 29 (`F_2(19) = 31`, `F_2(23) = 39`, `F_2(29) = 55` exactly)" (L44-45). Status: kernel `Increment.increment_law_literal_steps`, `Increment.increment_11_13` ... `increment_29_31`; realisers `Increment.f2_11`, `f2_13`, `f2_17`, `f2_19`, `f2_23`, `f2_29`; upper halves `Increment.g13_le_11`, `g17_le_18`, `g19_le_25`, `IncCert23.F_le`, `IncCert29.F_le`, `IncCert31.F_le`; sharpness `Increment.f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`, `Increment.pair_attained`; "1,749 kernel jobs" (L91-99).
- Upper bounds used: "`F(13) <= 11 < 15`, `F(17) <= 18 < 22`, `F(19) <= 25 < 31` (`Machine13.spectrum_one`, `Machine17.spectrum_one`, `Machine19.spectrum_one`, period scans ...)"; at 19->23, 23->29, 29->31 the bound "(`39`, `49`, `65`) is a case-split LP-duality certificate at the increment width ... strictly smaller than the budget width `F(M) + q'` (`48`, `63`, `74`)" (L67-76). Status: kernel.
- Refuting instance: "it is not true at the padded step 31->37, where `F(37) = 88` against `F_2(31) + s_min(37) = 68 + 12 = 80` (measured, +8)" (L48-49).
- Measured: "It is measured to hold at 11 of 12 testable corpus steps and out of sample at 53->59" (L49-50); "`F(59) = 161` against `F_2(53) + 20 = 179`" (L102-103); "differences `F(M+q') - F_2(M)` against `s_min`: `0, 2, 0, 3, 4, 3, 20, 1, 0` at 11->13 .. 41->43" (L103-104).
- Measured: "It also fails on 13-22% of the tooth-counterfactual family (0-6.5% with the incoming tooth pinned)" (L50-51).
- "The quantity that decides certifiability at a step is `W_inc - F(M+q')`, negative at exactly one corpus step, the padded 31->37, where the increment width asks for something false" (L85-87).
- "The increment law at a step implies the budget inequality there exactly when `F_2(M) - F(M) <= q' - s_min(q')`, which is measured true at every computed step (`F_2 - F = 2, 2, 4, 5, 7, 6, 5, ...` against `q' - s_min = 5, 7, 9, 11, 13, 15, 19, ...`) but is not itself a theorem" (L140-143).
- Outside witness: "the increment fails for the published two-class maximum at the step `{5,7,11} -> {5,7,11,13}` (A072753 jumps `10 -> 24`, i.e. `14 > 13`)" (L125-126).
- "the 37->41 step certified by the LP thread at the increment width (round 29, mixed split) but not kernelised" (L104-105).

### c. UNEXPLAINED REGULARITIES

- The increment statement holds "at 11 of 12 testable corpus steps, failing only at 31->37 by +8; confirmed out of sample at 53->59" (L101-102). The document's reading of the exception is the padded strike ("when it is worth a full `q'`", L21); no proof at the other steps beyond the six instances.
- "`F_2(M) - F(M) <= q' - s_min(q')`, which is measured true at every computed step (`F_2 - F = 2, 2, 4, 5, 7, 6, 5, ...` against `q' - s_min = 5, 7, 9, 11, 13, 15, 19, ...`) but is not itself a theorem" (L140-143).
- The real machine against the counterfactual family: the statement "fails on 13-22% of the tooth-counterfactual family (0-6.5% with the incoming tooth pinned)" (L50-51) while holding at 11 of 12 real steps; the document concludes a proof "must use the real teeth" (L127) and gives no mechanism for what the real teeth supply.
- "`W_inc - F(M+q')`, negative at exactly one corpus step" (L86).

### d. OWNER'S WORDS

none (the source line names "Manager round 26 (the statement)", L147; no statement is attributed to the human).

### e. CLOSINGS

- The increment law as a general theorem is closed: "it is not true at the padded step 31->37, where `F(37) = 88` against `F_2(31) + s_min(37) = 68 + 12 = 80` (measured, +8)" (L48-49); "It is not called a law here beyond the six steps" (L52-53); "Kernel base cases of a statement that is not a theorem and is false at 31->37" (L132). Class: (i) refuting instance in the repo's own data, quoted.
- A class of proofs is closed: "It also fails on 13-22% of the tooth-counterfactual family (0-6.5% with the incoming tooth pinned), so no proof from \"same gears, same density, symmetric teeth\" can exist" (L50-52). Class: (i), the repo's counterfactual family, quoted as percentages.
- Another class of proofs is closed: "the increment fails for the published two-class maximum at the step `{5,7,11} -> {5,7,11,13}` (A072753 jumps `10 -> 24`, i.e. `14 > 13`), so no proof can pass through \"any two classes per prime\" and must use the real teeth" (L125-127). Class: a refuting instance, quoted from an outside published sequence rather than the repo's data.
- Induction through the LP vehicle is closed: "there is no induction step, and the LP vehicle cannot supply one (its cost is a primorial in the number of held gears)" (L84-85). Class: none of (i)-(iv) is given; the reason stated is cost.

### f. LOOSE ENDS

- "the 37->41 step certified by the LP thread at the increment width (round 29, mixed split) but not kernelised" (L104-105).
- "`F_2(M) - F(M) <= q' - s_min(q')` ... measured true at every computed step ... but is not itself a theorem" (L140-143).
- The padded reading "unless the strike is padded (the same tooth one lap later), when it is worth a full `q'`" (L20-21): no statement for padded steps is formulated or tested in this document.
- "0-6.5% with the incoming tooth pinned" (L51): the residual failures with the tooth pinned are not examined here.
- "no induction step exists" (L133).

### g. CONSTRUCTION ARGUMENTS

- "Reading: one more aligned strike buys at most one small letter over the old two-gap maximum -- unless the strike is padded (the same tooth one lap later), when it is worth a full `q'`" (L19-21). Stopped at: "it is not true at the padded step 31->37, where `F(37) = 88` against `F_2(31) + s_min(37) = 68 + 12 = 80`" (L48-49).
- Covering at the increment width: "the two smallest gears' phases are held (35 cases), and in every case an exact rational dual certificate shows that no stretch of width `W_inc` is fully blocked" (L73-74). Stopped at: "The base cases are kernel facts; there is no induction step, and the LP vehicle cannot supply one (its cost is a primorial in the number of held gears)" (L84-85).

---

## docs/proofs/18-case-split-31-37.md (lines 1-185, whole file)

### a. OBJECTS

- Machine 37: "`{5, 7, 11, 13, 17, 19, 23, 29, 31, 37}`" with teeth "`(1,4), (6,1), (2,9), (11,2), (3,14), (16,3), (4,19), (24,5), (26,5), (6,31)`" (L14-16).
- Stretch, fully blocked: "A **stretch** of width `W` at column `p >= 1` ... is `{p, p+1, ..., p + W - 1}`; it is **fully blocked** if it contains no opening" (L18-19). ("the round notes call it a window, which in this series means only the certified range", L18.)
- (phase, offset) coordinates and phase vector: "gear `q` blocks offset `i` of the stretch at `p` iff `(p mod q + i) mod q` is a tooth of `q`; so whether a stretch is fully blocked depends only on the **phase vector** `(p mod 5, ..., p mod 37)`" (L19-21).
- Held gears and free gears: "The **held gears** are 5, 7, 11" with "`5 * 7 * 11 = 385`" phase values (L43-44); "the seven **free gears** `13, 17, 19, 23, 29, 31, 37`" (L52).
- `Pos_c`, `n_c`: "the list of offsets `i < 95` blocked by none of the held gears at those phases"; "`n_c := |Pos_c|`, e.g. 34 in case 0" (L48-51).
- `c_a(r, t)`, `D(t)`: "\"free gear `a` at phase `r` blocks position `t in Pos_c`\" and `D(t) := sum_a c_a(r_a, t)`" (L57-59).
- Certificate: "weights `w_t >= 0` (one per position), a vector `u` (the dual multipliers of the phase-consistency links), and the numbers below computed from them" (L59-61).
- `lo(t)`: "the smallest index `a` with `c_a(r_a, t) = 1`" (L64).
- `N_ab`, `S_a(r)`, `rhs_c`, recursion row (R): "`N_ab := #{t : a = lo(t), c_b(r_b, t) = 1}`"; "`S_a(r) := sum_t (w_t + 1) c_a(r, t)`"; "`sum_a S_a(r_a) - sum_{a<b} N_ab(...) >= sum_t w_t + n_c =: rhs_c`" (L74-80).
- `P_0b`, `M_1b`, `E_1b`, `N'_ab`: two-phase lower bounds on the pair terms (L82-90).
- `L_a(r)`, `aS_a(r)`, `aP_ab`: the decoupled terms (L91-94). Block maxima `MS_a`, `MP_ab` (L102-103).

### b. EXACT LAWS

- Theorem: "Every stretch of 95 consecutive columns (from column 1 on) contains an opening of machine 37. Hence every gap of machine 37 is at most `95 = 58 + 37`: the budget inequality holds at the step 31 -> 37" (L29-31). Status: kernel `CaseCert37.blocked`, `CaseCert37.no_run`, `CaseCert37.F_le`, `CaseCert37.D_31_37_case`, `CaseCert37.nocase0 .. nocase384`, `CaseCert37.nocov0 .. nocov384`, `cert0 .. cert384`, `CaseSplit.*`, `Machine37.opSeq37_gap_empty` (L132-140). "The inputs are the primes up to 37 and, per case, 1049 integers; no census of any machine and no period scan enter" (L33-34). Measured: "the 385 certificates with margins `1/5 .. 3`"; "`F(37) = 88` exactly by scan, so the width 95 has slack 7" (L144-145).
- Lowest-blocker identity: "`1 + #{ (a, b) : a < b, a = lo(t), c_b(r_b, t) = 1 } = D(t)`" (L66). Status: kernel `CaseSplit.lowest7` "checked over all `2^7` blocking patterns"; `CaseSplit.degpos7` (L69-70).
- Pair-term bounds: "`N_0b = P_0b(r_0, r_b)` ... exactly"; "`N_1b ... >= P_1b(r_1, r_b) - M_1b(r_1, r_b)`"; "`N_ab >= 0` always" (L82-89). Status: kernel `CaseSplit.ind_low2`, `le_mxr`, `CaseSplit.ind_nonneg`.
- Decoupling identity `hid` "by `ring`" (L98-100). Block maxima by `decide +kernel` (`CaseSplit.mxr`, `mxr2`, `le_mxr`, `le_mxr2`) (L102-106).
- Certificate inequality: "`cert_c : sum_a MS_a + sum_{a<b} MP_ab < rhs_c` (case 0: `32 < 34`, margin 2)" (L107-109). Status: kernel.
- From stretches to gaps: `CaseCert37.F_le`, `CaseCert37.D_31_37_case` "`g37 n <= 58 + 37`" (L115-118). Status: kernel.
- "`CaseCert23` and `CaseCert31` are the same construction at 19->23 (5 cases) and 29->31 (35 cases)" (L141-142). Status: kernel.
- "That `k = 3` held gears is the smallest number that certifies this rung is a proof on the LP side (exact in-polytope refutations at `k = 1, 2`), not a kernel statement" (L126-128).
- `F(31) = 58` (L17).

### c. UNEXPLAINED REGULARITIES

- "the record notes that the row is numerically almost entirely a Kounias row at the smallest free gear" (L151-152): a numerical observation with no mechanism given.
- The number of held gears needed: 5 cases at 19->23, 35 at 29->31, 385 at 31->37 (L141-142, L44); "`k = 3` held gears is the smallest number that certifies this rung" (L126-127). No account of how the needed number of held gears depends on the rung.
- Certificate margins "`1/5 .. 3`" (L144) and "the width 95 has slack 7" (L145): reported numbers.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The method as a route to the general statement is closed: "progress on the certified ladder (rung ten), not on the general statement. The method costs a primorial in the number of held gears and supplies no induction step" (L172-174). Class: none of (i)-(iv) is given; the reason stated is cost.
- Fewer held gears is closed: "That `k = 3` held gears is the smallest number that certifies this rung is a proof on the LP side (exact in-polytope refutations at `k = 1, 2`), not a kernel statement" (L126-128). Class: (ii), proved impossible inside the repo on the LP side, cited as "exact in-polytope refutations at `k = 1, 2`".
- The flat proof root is dropped: "The root is tiered (35 sub-roots of 11 cases) because the flat 385-import root exhausted the machine (Formalist R29.5, R30)" (L140-141). Class: an engineering reason, stated.
- Novelty closed by labels: "The dual certificate is ordinary LP duality and the pair bound is the classical degree-2 Bonferroni inequality in the machine's coordinates; the consistency machinery is Sherali-Adams" (L162-164); "PARTIAL OVERLAP, 2026-08-25" (L166). Class: (iii).

### f. LOOSE ENDS

- "Prior art for the case-split strengthening specifically is not checked -- `docs/novel/restricted-covering-certificates.md` section 7 records it as not yet run" (L167-168).
- "the only rung past 29->31 that is kernel-checked; the template for any further rung the LP thread emits" (L179-180): no further rung is recorded in this document.
- Minimality of `k = 3` is "not a kernel statement" (L128).
- "the row is numerically almost entirely a Kounias row at the smallest free gear" (L152): recorded and not followed here.
- "supplies no induction step" (L174).

### g. CONSTRUCTION ARGUMENTS

- "whether a stretch is fully blocked depends only on the **phase vector** `(p mod 5, ..., p mod 37)`" (L20-21), because "gear `q` blocks offset `i` of the stretch at `p` iff `(p mod q + i) mod q` is a tooth of `q`" (L19-20). No stopping line; it is the coordinate system of the proof.
- The seven free gears cannot cover what the three held gears leave open: "the lowest blocker pairs with each of the other `D(t) - 1` blockers exactly once" (L68-69), summed with weights into row (R) (L71-80), decoupled by `u` (L91-101), bounded by block maxima (L102-106), and "this is a contradiction: no phase tuple of the free gears covers `Pos_c`" (L109-110). Stopped at: "The method costs a primorial in the number of held gears and supplies no induction step" (L173-174).

---

## docs/proofs/19-prover-lemmas.md (lines 1-189, whole file)

### a. OBJECTS

- `M`, `q'`: "`M = {5..p}` is a machine with period `P` and openings `O_M`; `q'` is the next prime after `p`" (L22-23).
- Pair statement and chain statement: "The **pair statement** PS is `F_2(M) <= F(M) + q'`; the **chain statement** is `Q*_J(M; q') <= F(M) + q'` for all `J >= 3` (file 08)" (L24-25).
- `g_L`, `g_R`: "the gaps immediately left and right of `x`" (L25-26).
- `d_0(M)`: "the least positive opening of `M`" (L26).
- Sole striker: "A gear `q` is the **sole striker** of a column if it is the only gear of `M` striking it" (L27-28).
- Tooth-counterfactual family: "a symmetric two-tooth machine is a set of primes `q >= 5` where gear `q` strikes `k = +-v_q (mod q)` for some chosen `1 <= v_q <= (q-1)/2`; the real machine is `v_q = u_q = round(q/6)`" (L30-32).
- Letters and separation in the family: "the letters are `{2v' mod q', q' - 2v' mod q'}` and `a := min` of the two; the **separation** of an old gear is `a_q := min(2v_q mod q, q - 2v_q mod q)`" (L33-34).
- Named facts: "**(L)** `a = 2 round(q'/6)`; **(T)** no old gear has adjacent teeth, `2v_q != +-1 (mod q)`" (L35).
- Re-phased machine `M'`: "obtained by moving the teeth of each `q in S` to `T_q`" (L58-59).
- "the twin-Bertrand obstruction" (L161): the theory tree's name for the twin-existence statement contained in the pair statement.

### b. EXACT LAWS

- L1 (reduction): "The budget inequality `F(M+q') <= F(M) + q'` holds iff both PS and the chain statement hold; and PS is implied by the budget inequality at the same rung" (L44-45). Status: written, "on record"; from files 07 and 08 (L73-75).
- L2 (trivial discharge): "For every opening `x`: `g_L + g_R <= F(M) + min(g_L, g_R)`. Hence PS holds at every opening whose smaller flank is `<= q'`; a violating pair needs both flanks in `[q' + 1, F]`, so PS holds outright whenever `F_2(M) <= 2q' + 1`" (L47-49). Status: written. Measured: "PS free through m31 (`F_2 = 11, 16, 25, 31, 39, 55, 68` against `2q' + 1 = 27, 35, 39, 47, 59, 63, 75`), first content at m37" (L136-137).
- L3 (column-0 instance): "the gaps at 0 are `(d_0, d_0)`, and PS at column 0 is exactly `2 d_0 <= F(M) + q'`, i.e. `F(M) >= 2 d_0 - q'`. Moreover `d_0 > (p-1)/6`, and if `6 d_0 + 1 < q'^2` then `6 d_0 +- 1` are both prime and `d_0` is the column of the least twin prime pair both of whose members exceed `p`" (L51-55). Status: written; kernel ingredients `Mirror.mirror_gear`, `Horizon.prime_of_no_prime_factor_lt` (L132-133). Measured: "`d_0 <= q'` for all 78,496 primes `5 <= p <= 10^6` (max `d_0/q' = 0.2857`)" (L137-138).
- L4 (re-phasing): "The machine `M'` obtained by moving the teeth of each `q in S` to `T_q` is a translate of `M`; in particular `F(M') = F(M)`. Corollary: if `g_L + g_R > F(M)` at an opening `x`, then every gear of `M` is the sole striker of at least one column of `(x - g_L, x + g_R)` other than `x`" (L57-61). Status: written. Measured: "every pair with `g_L + g_R > F` certified at m11..m23 (20/20, 88/88, 124/124, 400/400, 130/130) and one-class `P_5..P_9`" (L140-142).
- Prover C, Lemma 1: "(a) (L) holds iff `v' = round(q'/6)`. (b) (T) holds at gear `q` iff `a_q >= 2` iff `v_q != (q-1)/2`. (c) At gear 5, (T) forces the real tooth `v_5 = 1`; at gear 7 it allows `v_7 in {1, 2}`, of which 1 is real. (d) ... (T) + (L) say \"no gear, old or new, has letter 1, and the incoming letter is `(q' -+ 1)/3`\"; the real machine has every gear's separation equal to `(q -+ 1)/3`" (L63-69). Status: written. Measured: "checked on the 142,560-row family at m19" (L142).
- Status of all four: "Kernel: none for the four lemmas (written proofs only)" (L131). (T) for the real machine is kernel `AnchorChain.neighbour_of_hit` (L36, L132).
- Refuted form: "the teeth-free form \"columns `1..d_0 - 1` blocked forces a gap `>= 2d_0 - q'`\" is FALSE at the family member `V(19) (1,1,4,3,5,2)` (`F = 26`, `d_0 = 25`, `q' = 23`)" (L138-140).
- Not proved (stated as such): "PS itself ...; the chain statement (Prover C: no proof from (T) + (L), and a family member with `Q*_4 = F + q'` exactly, so any proof must be exact); `d_0 <= q'` for all `p`" (L145-148).

### c. UNEXPLAINED REGULARITIES

- "`d_0 <= q'` for all 78,496 primes `5 <= p <= 10^6` (max `d_0/q' = 0.2857`)" (L137-138): zero exceptions; "`d_0 <= q'` for all `p`" is listed as not proved (L148); no mechanism given.
- "PS free through m31 ... first content at m37" (L136-137): measured.
- "a family member with `Q*_4 = F + q'` exactly" (L147-148): an exact equality in the family, reported without mechanism.

### d. OWNER'S WORDS

none (the source lines name Prover A, Prover C and "the manager's one-class sole-coverer argument (round 32)", L187-189; no statement is attributed to the human).

### e. CLOSINGS

- The pair statement at column 0 is closed as a twin-existence statement: "its column-0 instance `F(M) >= 2d_0 - q'` is a twin-existence statement -- a twin pair in `(p, 6q' + 1]` would suffice and is open" (L145-147); "the pair statement contains a twin-existence statement at every prime, which the theory tree names the twin-Bertrand obstruction" (L160-161); "which is a statement about the existence of a twin pair, not about gaps" (L9-10). Class: (iii) closed by a label ("twin-existence statement", "twin-Bertrand obstruction"); no refuting instance.
- The teeth-free form of L3 is closed: "FALSE at the family member `V(19) (1,1,4,3,5,2)` (`F = 26`, `d_0 = 25`, `q' = 23`)" (L139-140). Class: (i) refuting instance from the repo's counterfactual family, quoted.
- A proof of the chain statement from (T) + (L) is closed: "Prover C: no proof from (T) + (L), and a family member with `Q*_4 = F + q'` exactly, so any proof must be exact" (L147-148). Class: (i), a family member is cited (its numbers are not quoted in this document).
- "the literature sweep did not locate the twin-Bertrand statement L3 reduces to" (L168-169): recorded as a search result.

### f. LOOSE ENDS

- "Kernel-shaped items noted by Prover A and not built: L2 as a one-line inequality on naturals; L3's equivalence; L4's translation lemma" (L133-134).
- "`d_0 <= q'` for all `p`" not proved (L148).
- "a twin pair in `(p, 6q' + 1]` would suffice and is open" (L146-147).
- "Prior art is not checked for any of the four lemmas: none is carried as an entry in `docs/novel`" (L167-168).
- "L4 is the only mechanism that converts a two-flank statement into a gap of `M`, and it is one-class as well" (L182-183): the sole-striker corollary has no further use recorded in this document.
- "at gear 7 it allows `v_7 in {1, 2}`, of which 1 is real" (L66-67): what pins gear 7 (and larger gears) to the real tooth is not stated.
- PS has "first content at m37" (L137): the pairs with both flanks above `q'` from m37 on are not treated here.

### g. CONSTRUCTION ARGUMENTS

- L2: "`g_L <= F(M)` and `g_R <= F(M)` (each is a gap). So `g_L + g_R <= F(M) + g_R` and `<= F(M) + g_L`; take the smaller" (L78-79). Stopped at: "a pair with `g_L + g_R > F + q'` has both flanks `> q'`, and both `<= F`" (L80-81).
- L3: "Column 0 is an opening (file 03 (a)) and the opening set is closed under `k -> -k` (file 03 (c)) ... So the openings adjacent to 0 are `-d_0` and `d_0`" (L85-88); "For `1 <= k <= (p-1)/6` ... a gear of `M` strikes `k`. Hence `d_0 > (p-1)/6`" (L89-91). Stopped at: "PS itself (its column-0 instance `F(M) >= 2d_0 - q'` is a twin-existence statement -- a twin pair in `(p, 6q' + 1]` would suffice and is open)" (L145-147).
- L4: "`O_{M'} = O_M + s`, the gaps of `M'` are those of `M`, and `F(M') = F(M)`" (L103-104); corollary: if some gear `q_0` were nowhere the sole striker, re-phasing it onto `x` gives "a gap `>= g_L + g_R > F(M) = F(M')`. Contradiction" (L105-112). Stopped at: "Nothing here proves the pair statement, the chain statement or the budget inequality" (L174-175).
- Lemma 1: "Gear 5: `v in {1, 2}`, and `(5-1)/2 = 2` is excluded, leaving `v_5 = 1 = u_5`" (L123). Stopped at: "Gear 7: `v in {1, 2, 3}`, `3` excluded, leaving `{1, 2}`" (L124); and "no proof from (T) + (L)" (L147).

---

## docs/proofs/20-adversarial-lemma-small-K.md (lines 1-496, whole file)

### a. OBJECTS

- Gear, strike, teeth: "A **gear** is a prime `g >= 5`; it **strikes** column `k` iff `g` divides `6k-1` or `6k+1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} (mod g)`" (L23-24).
- Separation and arcs: "their **separation** is `d_g = 2 u_g = 3^{-1} (mod g)`; the **short arc** is `a_g = min(d_g, g - d_g)` and the **long arc** is `g - a_g`" (L25-27).
- Run, cover, phase: "A **run of `L`** is `L` consecutive columns. A set `S` of gears **covers** a run of `L` if there are phases -- one integer per gear, the position of one of its teeth -- making every column of the run struck by some member of `S`"; "gear `g` at phase `c` strikes the columns `k = c` and `k = c + d_g (mod g)`" (L29-33).
- `F(S)`: "the least `L` that `S` cannot cover" (L35).
- `A(K)`: "`A(K) = max{ F(S) : S a set of K distinct primes >= 5 }`, the least run length that **no** `K` primes cover" (L37-39). Convention: "`A(4) = 16` means \"some four primes cover 15 consecutive columns and no four primes cover 16\"" (L47-49).
- `W(K)`: "`W(K) = (p_{K+1}^2 - 1)/6`, with `p_j` the `j`-th prime above 3, is the window the conjecture's route (file 01) attaches to a machine of `K` gears: `W = 8, 20, 28, 48, 60, 88, 140, 160, 228, 280` at `K = 1..10`" (L39-41).
- `maxstrike(g, L)`: "`2 floor(L/g) + e`, `e = 2` if `(L mod g) > a_g`, 1 if `1 <= (L mod g) <= a_g`, 0 if `L mod g = 0`" (L72-73).
- Types at level `L`: "the primes with `g - a_g <= L-1` (equivalently `g <= (3L-2)/2`), one by one; for each even `a < L` a *domino of arc `a`* with multiplicity the number of primes among `{3a-1, 3a+1}` that are big at `L`; and one *single-column* type of unbounded multiplicity" (L92-94).
- `T(L)`, `S`, `m`, auxiliary gears: "`T(L) = {primes 5 <= g < L}`"; "`S` be those of them that lie in `T(L)` and `m = |S|`"; the other `K - m` gears are the auxiliary gears (L148-150).
- Holes `H`, `D(g)`, `M(H)`: "`H` be the set of columns of the run that `S` leaves unstruck"; "`D(g) = {a_g, g - a_g} n [1, L-1]`"; "`M(H)` is the largest number of pairwise disjoint pairs of holes that can be assigned injectively to distinct primes `g >= L` with the pair's distance in `D(g)`" (L154-162).
- Counting filter (C): "`sum_{g in S} maxstrike(g, L) + 2 (K - m) >= L`" (L152). Matching filter (M): "`|H| - M(H) <= K - m`" (L160).
- Head collision: "`maxstrike(5, L) + maxstrike(7, L)` is 12, 16, 20 at `L = 16, 22, 28`, but the largest number of columns gears 5 and 7 can strike *together* is 11, 15, 18" (L241-242).
- The 0/1 feasibility program over the type list (L279-284).
- `eta`, `eta_max` of the withdrawn distortion route: "the hypothesis `eta = sum_i E[alpha_i^2] < 1` of BBMST's Theorem 3.1" (L349-350); "`eta_max` ... is the union bound `sum_g 2 ceil(L/g) / L` on the collapsed gears plus `4/g^2` on the head" (L361-362).
- Tiler function `h_S(L)`: named in "a lower bound on the tiler function `h_S(L)` -- \"`k` prime gears cannot leave fewer than `2(K-k)+1` holes in a run of `W(K)` columns\"" (L465-467).
- Free-residue adversary: "the record of the *free-residue* adversary, the one `the_wall.md` face 5a names as strictly stronger than the root" (L398-399).

### b. EXACT LAWS

- Theorem A (adversarial lemma for `K <= 10`): "No `K` primes above 3, each striking two residue classes at its own separation `3^{-1} (mod g)` with any phase, cover `W(K) = (p_{K+1}^2 - 1)/6` consecutive columns" (L53-55). Status: "Kernel: **none**. Nothing in this file is in Lean" (L320); "Proved by a finite certificate that is a computation rather than a hand-checkable object ... Its ten infeasibility results come from HiGHS through `scipy.optimize.milp`" (L335-337); corroboration (i)-(iv) listed "in the absence of a checkable infeasibility certificate" (L337-344).
- Theorem B (exact ladder): "`A(K)` = 2, 5, 7, 16, 22, 28" at `K = 1..6`; "the longest run `K` primes can cover is `1, 4, 6, 15, 21, 27`, and covers of exactly those lengths exist" (L57-63). Status: `A(1) = 2`, `A(2) = 5` "Proved by reasoning, with no computation anywhere in the argument" (L322-323); `A(3) = 7` "Proved by reasoning plus a table small enough to check by hand" (L325-326); "`A(4) = 16` (5 cases, 6,595 phase vectors, 1,005 search nodes), `A(5) = 22` (18 cases, 756,870 phase vectors, 15,475 nodes, of which four cases need the matching filter), `A(6) = 28` (53 cases, 29,418,815 phase vectors nominal, 266,643 nodes ..., of which two cases need the matching filter)" by "reasoning down to a stated finite list of cases, each case then settled by exhaustive enumeration in a script" (L328-333).
- Lemma 1 (arc law): "For every gear `g`, `3 a_g = g -+ 1`; hence `a_g` is **even**, the long arc `g - a_g = 2 a_g -+ 1` is **odd**, and `g = 3 a_g +- 1`" (L67-68). Status: proved by reasoning (L322).
- Lemma 2 (capacity): gear `g` strikes at most `maxstrike(g, L)` columns in a run of `L`, "and the bound is attained. In particular every gear with `g >= L` strikes at most 2" (L70-75). Status: proved by reasoning.
- Lemma 3 (span lemma): "`t` **even** forces `t = a_g` and `g in {3t - 1, 3t + 1}`; `t` **odd** forces `t = g - a_g` and `g in {(3t-1)/2, (3t+1)/2}`. So at most two primes in all can strike two columns of the run at any given distance, and which two is decided by the distance alone" (L77-84). Status: proved by reasoning.
- Lemma 4 (type lemma): if `g - a_g >= L` the struck set is "`{}`, `{i, i + a_g}` with `i + a_g <= L-1`, `{i}` with `i < a_g` or `i >= L - a_g`, a list depending on `a_g` alone" (L86-91). Status: proved by reasoning.
- Monotonicity: "if `K` gears cover a run of `L` they cover any shorter run inside it, so the coverable lengths form an initial segment and `A(K)` is exactly the threshold" (L142-144). Status: proved by reasoning.
- Explicit covers: `K = 1`: `5@0`; `K = 2, L = 4`: `5@0, 7@3`; `K = 3, L = 6`: `5@0, 7@3, 11@0`; `K = 4, L = 15`: `7@0, 5@1, 11@9, 17@4`; `K = 5, L = 21`: `5@0, 11@8, 29@3, 7@4, 23@6`; `K = 6, L = 27`: `5@3, 23@1, 11@2, 37@16, 7@0, 17@5` (L174-180). Status: "checked by direct arithmetic".
- `A(4)` case table: five subsets survive (C), with "max columns S can strike" 11, 13, 13, 11, 14 and "holes at best" 5, 3, 3, 5, 2 against `2(K-m)` = 4, 2, 2, 2, 0 (L226-236). Status: the fourth column is "the exact maximum, over all phase vectors of `S`" by enumeration (L233-235).
- Head collision numbers: sums 12, 16, 20 against joint maxima 11, 15, 18 at `L = 16, 22, 28` "(35 phase pairs at each `L`)" (L241-243). Status: enumerated.
- `A(5)` matching cases: `{5,7,11}` leaves `[4,10,15,17]`, `M = 0`; `{5,7,11,13}` leaves `[10,15]` (distance 5); `{5,7,11,17}` leaves `[15,17]` (distance 2); `{5,7,11,19}` leaves `[10,15]` (distance 5) (L250-254). "No prime `>= 22` has short arc 2 or long arc 5" (L257-258).
- `A(6)` matching cases: `{5,7,11,17}` leaves `[3,6,11,13]`, "of the six distances 3, 5, 7, 8, 10, 2 only 10 is spannable by a prime >= 28 (29 or 31)"; `{5,7,11,17,23}` leaves `[6,13]`, "distance 7, spannable only by `(3*7-+1)/2 = 10, 11`; 11 < 28 and is spent" (L265-271).
- Program results: infeasible at `L = W(K)` for `K = 1..10` with 53 to 34,099 binaries (L286-293). "The same program is infeasible at `L = A(K)` for `K = 1..10` -- `A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88` -- and feasible at `L = A(K) - 1` with an explicit cover; with monotonicity that is the stronger statement `A(K) < W(K)`, the ratio running `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31`" (L297-300). Status: solver result.
- Gate: "`F({5..q}) = 5,7,11,18,25,34,43,58` at `q = 7..31` reproduced" (L309).
- "`F(M) - 1 <= A072753` is therefore a theorem, verified: 1, 4, 6, 10, 17, 24, 33, 42, 57, 87 against 2, 4, 10, 24, 31, 42, 60, 74, 94, 117 at `{5}` to `{5..37}`, equal at `{5,7}` alone" (L403-405). Status: stated as a theorem by the CRT reading of `j_2` (L399-402).
- "`A(K) >= F({5..p_K})` at every `K` (with equality at `K <= 3` and at `K = 10`, `arc_multiset.md` R1)" (L457-458). Status: recorded.
- Refuted inequality of the withdrawn route: "\"`eta < 1` implies no cover of the interval\" is false": "`{5,7,11,17}` covers 15 columns with `eta = 0.693`; `{5,7,11,23,29}` covers 21 with `eta = 0.698`; `{5,7,11,13,17,23,31,37,47}` covers 67 with `eta = 0.923`" (L353-356).
- "the union-bound part is a genuine theorem and is vacuous (above 1) at every `K >= 4`" (L362-363).

### c. UNEXPLAINED REGULARITIES

- "the recorded ratio `A(K)/W(K)` is flat at `0.26-0.37` over `K = 4..12` with no proof that it stays bounded" (L464-465); the listed ratios `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31` (L299-300).
- The leftover holes land at distances no free prime spans: "the leftover positions can be finished off only at particular distances, and usually they are at the wrong ones" (L18-19); "In each of the last three rows the two surviving holes sit at a distance that only gear 5 or gear 7 could span -- and both are already spent inside `S`" (L256-257). Which holes are left is found case by case by enumeration; no general reason is given for where they fall.
- Head collision: "The two smallest gears cannot both be maximal and disjoint" with deficits 1, 1, 2 at `L = 16, 22, 28` (L241-243, L441-442): found over 35 phase pairs at each `L`; "the same thing recurs at `K = 5` and `K = 6`" (L239); no statement for general `L`.
- "`A(K) >= F({5..p_K})` at every `K` (with equality at `K <= 3` and at `K = 10`)" (L457-458): the equality at `K = 10` is recorded without a reason.
- "the fixed separation costs more than the free choice of primes buys at every `K` except `K = 2`, where both are 4" (L392-393): stated from the two tables.
- Most cases close by hole count alone: 14 of 18 at `K = 5`, 51 of 53 at `K = 6` (L246, L262).

### d. OWNER'S WORDS

none (no statement is attributed to the human; the source list says `research/proof/dead_branches_reopened_2.md` "reading-as-a-whole item 1, which set this round", L493).

### e. CLOSINGS

- The distortion route is withdrawn: "`research/proof/distortion_method.md` R7 and `research/proof/the_wall.md` 5f record \"the localised budget proves the adversarial lemma for `K <= 10`\". That is not a proof, and this round refutes the inequality it rests on rather than merely finding it unproved" (L346-349). Class: (i) refuting instances in the repo's own data, quoted: "`{5,7,11,17}` covers 15 columns with `eta = 0.693`; `{5,7,11,23,29}` covers 21 with `eta = 0.698`; `{5,7,11,13,17,23,31,37,47}` covers 67 with `eta = 0.923`" (L353-354).
- The tabulated `eta_max` is closed as a bound: "not an upper bound on the localised second moment either -- exact evaluation beats it per gear at `g = 5, L = 88` (`0.1674 > 0.1600`), at `g = 7, L = 610` (`0.0824 > 0.0816`) and at `g = 11, L = 610` (`0.0357 > 0.0331`)" (L356-359). Class: (i), instances quoted.
- The union bound is closed: "vacuous (above 1) at every `K >= 4`" (L363). Class: (i)/(ii), computed inside the repo (`sk_distortion.py` part E, L365).
- A recorded link is closed: "**Theorem A is not a partial result toward Conjecture 6 and must not be recorded as one**: neither statement implies the other ..., Conjecture 6's adversary is the larger at every `K = 1..10` except `K = 2` and its window the smaller (`(37^2 - 37)/6 = 222` columns at `K = 10` against `W(10) = 280`), and every instance of Conjecture 6 in this range is already verified by Ziller-Morack's own computation to `p_21 = 73`" (L406-411). Class: argued inside the repo with quoted numbers; it corrects "`research/proof/law_register.md` verdict 1" (L396-397).
- Induction is closed: "What they do **not** give is any induction step. There is no argument here that passes from `K` to `K+1`; each `K` is a separate finite computation whose cost grows with the item list" (L462-463); "No general method is known to reach the lemma at any `K`" (L474-475). Class: none of (i)-(iv) is given; the reason stated is cost.
- The residual is characterised as capacity with a count: "a lower bound on the tiler function `h_S(L)` ... which is a capacity statement with a gear count attached, and capacity is loose by a factor of two (face A)" (L465-468). Class: closest fit (iv), closed as a count, with a pointer to "face A" of the wall; no instance in this document.
- The covering-systems literature is set aside: "Every conclusion in the corpus is about the **density** of the uncovered subset of `Z`; none has an interval in its conclusion (`distortion_method.md` 2.4)" (L424-426). Class: (iii) by description of outside results.
- Conjecture 6 labelled: "Their Conjecture 6, `h_2(n) < p_n^2 - p_n`, is the same shape as the open lemma `A(K) < W(K)` but about their object" (L393-394); "What Conjecture 6 **is** ... is the *adversarial* form of the project's window statement" (L411-412). Class: (iii) label.

### f. LOOSE ENDS

- "the open lemma `A(K) < (p_{K+1}^2 - 1)/6` for all `K`" (L455).
- "the recorded ratio `A(K)/W(K)` is flat at `0.26-0.37` over `K = 4..12` with no proof that it stays bounded" (L464-465).
- "The residual named on the record is unchanged: a lower bound on the tiler function `h_S(L)`" (L465-466).
- "the lemma is the covering form of the route of file 01 and the one formulation face A does not forbid (`the_wall.md` 5d, 5e)" (L479-481): named as the one formulation not forbidden; no induction on `K` is recorded.
- "Kernel: **none**. Nothing in this file is in Lean" (L320).
- Theorem A rests on a solver "in the absence of a checkable infeasibility certificate" (L337-338); the solver-free corroboration is stated for `K <= 6` (L338-339) and `K <= 5` (L339-340); for `K = 7..10` the listed corroboration is agreement of the `A(K)` values with round 50's implementation, "cross-checked at `K = 7, L = 37` by brute force" (L340-343).
- "**Prior art not checked** for the span lemma and the head collision as isolated statements" (L446-447); "No fresh literature search was run in this round" (L369).
- The head collision is named "because the same thing recurs at `K = 5` and `K = 6`" (L239); it is not stated or tested beyond `L = 16, 22, 28`.
- "the recorded values `A(K)` for `K = 1..12` ... here re-derived independently for `K <= 10`" (L379-380): `K = 11, 12` are not re-derived here.
- "the converse (every listed set is realised) is true for the pairs and the singletons but is not needed" (L139-140).
- "**Erdos problem #689** ... is adjacent in shape and open" (L430-431).
- "Outputs land in `research/anchor235/r53/results/` (untracked)" (L316).

### g. CONSTRUCTION ARGUMENTS

- Arc law: "`3 d_g = 1 (mod g)` and `1 <= d_g <= g-1` give `3 <= 3 d_g <= 3g - 3`, so `3 d_g in {g+1, 2g+1}`" (L100-101); hence the short arc is even and the long arc odd (L108-109). No stopping line.
- Capacity: "the struck columns of `g` are periodic of period `g`, two per period, at distances `a_g` and `g - a_g` alternately" (L111-112); "If `g >= L` then `q = 0` and `e <= 2`" (L118). No stopping line.
- Span: "`g >= L` means each residue class mod `g` meets the run at most once, so the two struck columns are in different classes and their difference satisfies `t = +-d_g (mod g)` ... the parity of `t` decides which" (L120-123). No stopping line.
- Type: "the partner tooth sits at `i + a_g` or `i - a_g` in the integers ... and it must be outside the run" (L129-131). No stopping line.
- The split: "By Lemma 2 the other `K - m` gears strike at most two columns each" (L149-150); "Each auxiliary gear covers at most two holes, and by Lemma 3 it covers two only if their distance `t` lies in `D(g)`" (L155-156). Stopped at: what the small gears `S` can leave as holes is obtained by enumeration from `K = 4` on ("the exact maximum, over all phase vectors of `S`", L233-234).
- `A(1) = 2`: "A gear never strikes two adjacent columns (file 02(d)), so no gear covers a run of 2" (L187-188). `A(2) = 5`: "two gears strike at most 4 < 5" (L191). `A(3) = 7`: "Every one of the twelve contains a distance no prime `>= 7` spans (1 or 3), or asks twice for a distance that only the single prime 7 supplies" (L219-220).
- `A(5)`: "the two surviving holes sit at a distance that only gear 5 or gear 7 could span -- and both are already spent inside `S`. No prime `>= 22` has short arc 2 or long arc 5" (L256-258).
- Where the argument by reasoning stops: "Proved by reasoning, with no computation anywhere in the argument: Lemmas 1-4; monotonicity; the split and both filters; `A(1) = 2`; `A(2) = 5`" (L322-323); from `A(4)` on "each case then settled by exhaustive enumeration in a script" (L328-329); and "There is no argument here that passes from `K` to `K+1`; each `K` is a separate finite computation whose cost grows with the item list" (L462-463).

---

## docs/proofs/21-collision-laws.md (lines 1-512, whole file)

### a. OBJECTS

- Gear with separation and phase: "with **separation** `s_g` and **phase** `c_g` it **strikes** the columns `k = c_g` and `k = c_g + s_g (mod g)`. The real machine has `s_g = 3^{-1} (mod g)`"; "the **short arc** is `a_g = min(s_g, g - s_g)` and the **long arc** is `g - a_g`" (L31-35).
- `max_g(L)`: "the most columns of a run of `L` that gear `g` can strike, over its phases" (L40).
- `joint_max(B; L)`: "the most columns of a run of `L` that a set `B` of gears can strike between them (the size of the union), over all phase vectors" (L49-50).
- Block deficit and collision deficit: "`c_B(L) = sum_{g in B} max_g(L) - joint_max(B; L) >= 0`, and for a pair we write `c(g, h; L) = c_{{g,h}}(L)`, the **collision deficit**" (L51-55).
- Onset: "the **onset** `L0(g, h)` is the least `L >= 2` with `c(g, h; L) > 0`" (L57). Permanent onset: "`L1 = 1 + (last zero in [1, gh])`, beyond which `c > 0` for good" (L87-88).
- Twin pair of gears: "`(g, g+2)` with both prime" (L60).
- One-orbit reduction: "by CRT every phase vector is a diagonal translate ... Quantifying over all phases is therefore the same as sliding a window of length `L` over one period of the one fixed pattern `U_B = union_{g in B} ({0, s_g} + g Z)`" (L62-66).
- Four-point shape: "the four residues mod `gh` that both gears strike" (L72); "`{0, S_g, S_h, S_g + S_h}`" (L193).
- `bound_b(K, L)`: "the maximum, over every `K`-set of gears (those `>= L` granted 2 strikes each with no deficit ...), of the best block-`b` value of Theorem 5" (L141-143).
- `rho_b(S)`, `rate(B)`: "`rho_b(S) = sum_{g in S} 2/g - max over partitions into blocks of size <= b of sum_B rate(B)`, `rate(B) = sum_{g in B} 2/g - (1 - prod_{g in B} (1 - 2/g))`" (L162-163).
- `c_max`, `c_dis`: "the deficit under joint maximality" and "the deficit under disjointness" (L254-255).

### b. EXACT LAWS

- Theorem 1 (linear deficit law): "For every pair of gears `g < h`, with **any** separations, and every `L >= 1`, `c(g, h; L + gh) = c(g, h; L) + 4`"; "`c(g, h; L) >= 4 floor(L/gh)`; every zero of `c` lies in `[1, gh]`"; block form "`c_B(L + P) = c_B(L) + sum_{g in B} 2P/g - (P - prod_{g in B} (g - 2))`, which is `+4` for a pair and `4(g+h+k) - 8` for a triple" (L81-93). Status: "Proved by reasoning, with no computation in the argument" (L343); kernel note: "`proofs/ArcFloor.lean` (namespace `ArcFloor`) now carries Theorem 1 as `collision_add`" (L512). Checks: "228 pairs `g < h <= 97`, 248,334 instances | **0**"; random separations "120 draws, 67,400 instances | **0**"; triples "20 triples, 61,980 instances | **0**" (L366-371).
- "`|U| = gh - (g - 2)(h - 2) = 2g + 2h - 4`" (L189); "`c(g,h;gh) = 4` | 228 pairs | **0**" (L369).
- Theorem 2 (shared-arc law): "If two gears have the same short arc, `a_g = a_h = a`, then `c(g, h; a + 1) >= 1`" (L95-97). Status: proved by reasoning (L345). Check: "14,340 shared-arc configurations over all 253 pairs and all arcs, not only the real separation (value 1 in 13,328, value 2 in 1,012) | **0**" (L372).
- Corollary 2.1 (twin gears): "every twin pair `(g, g+2)` collides at `L = a + 1 = (g + 4)/3`" (L99-105). Status: the collision is proved by reasoning; the "exactly" uses Theorem 3 (L229-230). Checks: "twin pairs have onset exactly `a + 1` | 7 of 7 twin pairs to `(71, 73)`"; "twin pairs have onset `< g`; non-twin pairs do not | 7 of 7 and 246 of 246" (L373-374).
- Theorem 3 (arc floor): "For the **real** separation, `c(g, h; L) = 0` for every `2 <= L <= max(a_g, a_h)`" (L107-110). Status in the body: "CERTIFICATE, not proved" (L107); "253 pairs `g < h <= 97`, 5,009 instances, 0 exceptions; and the failure under random separations is 134 exceptions in 12,306 instances, carried by 134 of 759 draws" (L240-242). Status in the closing kernel note: "Theorem 3's arc-floor content as `collision_eq_zero_of_arcs` (zero collision on runs `2 <= L <= max arc` whenever both arcs are at least 2, with the arc-1 exception exact as `collision_two_of_arc_one`)"; "the separation's value `3a = g -+ 1` never enters (this file's remark that any proof must use it is withdrawn)" (L512).
- Theorem 4 (head collision, permanent collision of 5 and 7): "`c(5, 7; 16), c(5, 7; 22), c(5, 7; 28) = 1, 1, 2`"; "`c(5, 7; L) > 0` for every `L >= 21`, with `L = 20` the last zero" (L114-120). Status: "Proved by reasoning plus a table small enough to check by hand" (L349); the table: "the values at `L = 21..35` are `1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4`" (L258).
- "at `L = 28` gears 5 and 7 **cannot strike disjointly at all**, at any phase" (L255-256); "`c_max = 1, 1, 2`" and "`c_dis = 1, 2, undefined`" (L254-255). Status: computed over the period 35.
- Theorem 5 (block bound): for any partition of a covering set into blocks, "`L <= sum_{i} joint_max(B_i; L) = sum_{g in S} max_g(L) - sum_{i} c_{B_i}(L)`" (L123-126). Status: proved by reasoning (L345). Check: "the block bound never violated by an explicit cover | the 7 recorded covers, blocks of size 2 | **0**" (L377).
- Theorem 5b (all-pairs form false): refuted by "the nine-gear cover of 67 columns (`sum max = 98`, all-pairs sum `33`, \"bound\" `65 < 67`) and the ten-gear cover of 87 columns (`sum max = 135`, all-pairs sum `57`, \"bound\" `78 < 87`)" (L136-138).
- Corollary 5.1: `bound_b(K, W(K))` table: `b = 1`: 26, 51, 72, 113; `b = 2`: 24, 46, 65, 102; `b = 3`: 21, 42, 61, 95; `b = 4`: -, 38, 55, 87, against `W(K)` = 28, 48, 60, 88 at `K = 3..6` (L145-152); "At `K = 7..10` block size 4 is not enough: `147, 178, 264, 335` against `140, 160, 228, 280`" (L156-157). Status: "proved by reasoning plus stated computations" (L140); the numerical half is a "Certificate, exhaustive over a stated finite range" over "64, 1,093, 4,944 and 82,160 subsets" (L353-356).
- "At `K = 4` the whole margin is one pair deficit, `c(5, 7; 48) = 5`, applied to the set `{5, 7, 11, 13}` where counting alone gives 51" (L298-299).
- Recorded fact 6 (order obstruction): "the least block size with `rho_b < 1` is" 1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`; "so `b >= K - 3` from `K = 6` on" (L167-172). Status: "Recorded fact, neither proved nor claimed general" (L358).
- All-pairs increment: net rate "`(2/q')(1 - 2 sum_{g in M} 1/g)` which turns **negative** once `sum_{g in M} 1/g > 1/2`, that is from `M = {5,7,11,13}` on (`1 - 2 sum 1/g` runs `+0.600, +0.314, +0.133, -0.021, -0.139, -0.244, -0.331` ...)" (L280-283).
- "at `K = 5`, `rho_2 = 0.997 < 1` but `bound_2(5, 60) = 65 > 60`" (L320-321).
- Measurements (stated as "measurements, not results"): "at the real machines `m11..m23` the record stretch is almost exactly maximal gear by gear (the shortfall from per-gear maximality is `0, 1, 0, 1, 2`)"; "the sum of the pairwise deficits at the record length tracks that price to within one unit at four of five rungs (`1, 0, 5, 12, 14` against `1, 2, 5, 10, 15`)"; "The valid matching part is much smaller -- 27% of the price at `m23`" (L465-472).
- Kernel note additions: "the rich direction's law as `coincidence_add`"; "the near gear needs only `3 <= g`"; "green at 1231 jobs; axioms standard; zero sorries" (L512).

### c. UNEXPLAINED REGULARITIES

- "twin pairs have onset `< g`; non-twin pairs do not | 7 of 7 and 246 of 246 | **0**" (L374): the non-twin half has no proof or mechanism in this document.
- Shared-arc deficit "value 1 in 13,328, value 2 in 1,012" (L372): when the value is 2 is not explained.
- "at the real machines `m11..m23` the record stretch is almost exactly maximal gear by gear (the shortfall from per-gear maximality is `0, 1, 0, 1, 2`), so the record's whole price is overlap" (L466-468): a measurement.
- "the sum of the pairwise deficits at the record length tracks that price to within one unit at four of five rungs (`1, 0, 5, 12, 14` against `1, 2, 5, 10, 15`)" (L468-470): called "an accounting coincidence".
- The block-size ladder `1, 2, 2, 3, 4, 5, 6, 7, 8, 8` (L170): "no argument here shows that the ladder continues, only that it does so to `K = 12`" (L315-316).
- The four `bound_b` values that matter are "each attained at the `K` smallest gears" (L297-298): no reason stated.
- Arc floor: in the body, 0 exceptions in 5,009 instances with "No proof is on record" (L234, L240-241); the closing kernel note records a kernel proof with weaker hypotheses (L512).

### d. OWNER'S WORDS

none (no statement is attributed to the human; the source line refers to "the eight predictions and their verdicts" of the branch document `research/proof/collision_laws.md`, L501-502, which are not listed in this file).

### e. CLOSINGS

- The all-pairs form is closed: "is **not** a valid bound. Two recorded covers refute it: the nine-gear cover of 67 columns (`sum max = 98`, all-pairs sum `33`, \"bound\" `65 < 67`) and the ten-gear cover of 87 columns (`sum max = 135`, all-pairs sum `57`, \"bound\" `78 < 87`)" (L136-138); "this is a refutation, not a gap" (L285-286). Class: (i), instances quoted.
- Bounded-order interaction laws are closed: "no interaction law of bounded order can reach the adversarial lemma at every `K` -- pairs die at `K = 6`, triples at `K = 7`, quadruples at `K = 8`" (L172-174); "Item 6 is a stop sign for the search ... effort of that shape is spent" (L490-492); "So the induction step the search has been looking for is not a pairwise law, and cannot be made one by improving constants" (L459-460). Class: rests on the computed table to `K = 12` for the `K` smallest gears; the document says it is "recorded here as a fact about this family of bounds, not proved as a theorem about all `K`" (L314-315) and names its source as "Bonferroni truncation" (L458). No refuting instance of a specific bounded-order law is quoted beyond the `bound_b` rows.
- The branch document's mechanism sentence for the arc floor is closed: "the one-sentence mechanism the branch document offers (\"below the larger short arc neither gear can be forced onto the other\") cannot be the whole argument ... the sentence never mentions the separation, yet the statement is **false** for general separations" (L234-237). Class: (i), "134 exceptions in 12,306 instances, carried by 134 of 759 draws" (L241-242).
- That closing is itself revised in the kernel note: "the separation's value `3a = g -+ 1` never enters (this file's remark that any proof must use it is withdrawn)" (L512), against the body's "Any correct proof must use `3 a_g = g -+ 1`" (L239). Class: (ii), by the kernel theorem `collision_eq_zero_of_arcs`.
- Corollary 5.1 past `K = 6`: "Corollary 5.1 stops at `K = 6`: at `K = 7..10` block size 4 leaves `147, 178, 264, 335` against `140, 160, 228, 280`, and the exhaustive maximum at block size 5 and above was not run (4.5e6 subsets at `K = 7` already)" (L385-388). Class: (i) for block size 4 (numbers quoted); block size 5 and above not run, reason stated is size.
- Induction closed: "There is no induction step here. Every `K` is a separate finite computation, and the cost of the computation grows with the block size that would be needed" (L451-452). Class: none of (i)-(iv); reason stated is cost.
- The pairwise-deficit sum as a bound on the record's price is closed: "in both directions, so it is an accounting coincidence and not a bound" (L470). Class: (i), the two rows `1, 0, 5, 12, 14` against `1, 2, 5, 10, 15` are quoted.
- "The budget inequality `F(M+q') <= F(M) + q'` is untouched by this file; nothing here is an increment statement about the record" (L464-465). Class: stated.

### f. LOOSE ENDS

- "The one candidate the branch leaves open, and it is weak: a statement of the form \"at every `L`, some growing number of disjoint pairs of the machine's gears are past their permanent onset\" would give a deficit growing with `K` rather than a fixed one. Item 6 says a fixed number of pairs is not enough; nothing here supplies a growing number, and nothing here forbids it" (L493-497).
- "the exhaustive maximum at block size 5 and above was not run" (L387).
- "no argument here shows that the ladder continues, only that it does so to `K = 12`" (L315-316).
- "Prior art not checked" for the linear deficit law (L420) and the shared-arc law (L424); "No fresh literature search was run for this file" (L393).
- The Status section still reads "Kernel: **none**. Nothing in this file is in Lean" (L341) and "The arc floor has no proof" (L384), while the kernel note at L512 records `ArcFloor.collision_add` and `collision_eq_zero_of_arcs`; the body was not revised.
- The kernel note names "the rich direction's law as `coincidence_add`" (L512); "the rich direction" is not explained in this file.
- Theorems 2, 4 and 5 are not named in the kernel note (L512).
- "Two smaller readings of the record are worth stating and are measurements, not results" (L465-466): "the record's whole price is overlap" (L468) is not followed in this file.
- "What a new gear costs the adversary is not a bounded number of pairwise collisions but a share of every higher-order overlap" (L460-462): stated; no law for that share is given.
- "blocks whose period exceeds 9,000,000 are not evaluated and that block option is dropped" (L300-301).
- The random-separation rows are "**sampled**, not exhaustive" (L380).

### g. CONSTRUCTION ARGUMENTS

- One-orbit reduction: "the moduli are pairwise coprime, so by CRT every phase vector is a diagonal translate" (L62-63), so all phases is one window slid over one period. No stopping line.
- Linear deficit: "A window of length `L + gh` starting at `t` is the window `[t, t + L)` together with the full period `[t + L, t + L + gh)`, which contains exactly `|U|` marks whatever `t` is. So every window count rises by exactly `|U|`" (L185-187); "The `4` is exactly the number of residues mod `gh` that **both** gears strike" (L192). No stopping line for the law.
- Shared arc: "A run of `a + 1` columns has room for exactly one arc of length `a`, and there is only one place to put it" (L215-216); "If both gears strike two columns, by step 8 both strike the same two columns, the two ends, and the union has size 2" (L220-221). No stopping line for the law.
- Arc floor: the offered mechanism "\"below the larger short arc neither gear can be forced onto the other\"" stopped at "No proof is on record" (L234) in the body; the kernel note (L512) records the proof.
- Permanent collision of 5 and 7: "For `L >= 36`, Theorem 1 gives `c(5, 7; L) = c(5, 7; L - 35) + 4 >= 4 > 0`" (L259). No stopping line.
- Block bound: "Every column of the run is struck by some gear of `S`, hence lies in the union of the strikes of the block containing that gear" (L268-269). Stopped at: "Corollary 5.1 stops at `K = 6`" (L385-386).
- Why all pairs cannot be subtracted: "subtracting every pairwise deficit subtracts each higher-order coincidence repeatedly" (L278-279); the net rate "turns **negative** once `sum_{g in M} 1/g > 1/2`, that is from `M = {5,7,11,13}` on" (L281-282).
- Order obstruction: "capacity is an order-1 sum `sum 2/g` while the truncated tail's leading term is order 2, and a partition into blocks of size `b` allows only about `K/b` of the pairs" (L316-318). Stopped at: "is a reading of the identity, not a proof of a growth rate" (L318-319).

---

## docs/proofs/22-top-machine-laws.md (lines 1-763, whole file)

### a. OBJECTS

- The line: "The integers, unfolded. No anchor `2, 3, 5`, no sixfold, no columns" (L39).
- Gear, pair, strike: "A **gear** is a prime `g` (in use, a prime in `(q, Q]`). A **pair** is `(n, n + 2)`, indexed by its lower member ... Gear `g` **strikes** the pair `n` iff `g | n` or `g | n + 2`, i.e. iff `n = 0 (mod g)` or `n = -2 (mod g)`" (L41-45); "every gear therefore has exactly **two teeth**, at `0` and at `-2`, of **separation 2**, and leaves `g - 2` open residues. A pair struck by no gear of the set `G` is **open**" (L47-49).
- Wheel, slot: "The **wheel** of `G` is `W = prod_{g in G} g`; the open set is `W`-periodic. A **slot** is an open residue class of the wheel"; "The wheel of the smallest three or four gears is the top machine's own anchor: `7*11*13 = 1001` ..." (L51-54).
- Run, step-2 chain, gap, record: "A **run** is a maximal block of consecutive open pairs; a **step-2 chain** is `n, n+2, n+4, ...` all open ... A **gap** is the difference of consecutive open pairs; the **record** `F_top(G)` is the longest block of consecutive `n` carrying **no** open pair, so `gap = record block + 1`. `m = |G|` throughout, and `q'` is the smallest gear" (L56-60).
- Letters, domino, member-sharing pair, shield, origin clump, mirror: "The **letters** of `g` are the two spacings between its teeth, `2` and `g - 2`. A **domino** is two adjacent open pairs `n, n + 1` ...; a **member-sharing pair** is `n, n + 2` both open ... The **shield** is the residue `n = -1`, whose members are `-1` and `+1`. The **origin clump** is the forced block of open pairs around `0`. The **mirror** is `n -> -n - 2`, which exchanges the two members of a pair" (L62-67). (The word domino is also used for a gear's struck pair `{x, x + 2}`, L96.)
- Gear zone: "On a range `[1, N]` with gears `(q, Z]`, `Z = floor(sqrt(N))` or thereabouts ... the **gear zone** is `[1, Z]`, where a gear can strike its own home" (L69-71).
- Motor, wheels, clutch: "the bottom machine `{5..q}` is the motor and the top machine, the primes in `(q, Q]`, is the wheels; a twin is a column where **both** machines are open, and that joint condition is the clutch" (L704-706).
- The conjugacy map: "`n -> k = 6^{-1}(n + 1) (mod W)`" (L181).
- `A(L)` / `s(L)`: "`A(L) = prod (g - 2 - L)`" (L164); "`s(L) = prod (g - 2 - L)` for the number of starts of `L` consecutive open pairs" (L366).
- The cover pieces: "`S_g = {x in [0, L) : (x + s_g) mod g in {0, g - 2}}`" (L129).
- Later kernel objects named in the round notes: the mex form "the next open pair after `x` is `x + mex{off g x, off g (x+2)}`" (L552-553); the loaded record rule with "core phasing", "domino cost" and "tail count" (L560-562); the gap census law W22 (L570-572).

### b. EXACT LAWS

- L1 (two teeth, separation 2): "exactly two teeth in pair coordinates, at `n = 0` and `n = -2 (mod g)`, and exactly `g - 2` slots" (L86-87). Status: kernel `TopMachine.strikesR_iff`, `TopMachine.card_open_residues` (L227).
- L2 (arcs, shield): "The slots of one gear form exactly two arcs, of lengths `g - 3` ... and `1` (the residue `-1`, the **shield**). The top machine's arc asymmetry is `(g - 3) : 1`; the bottom machine's is `(2u_g - 1) : (g - 2u_g - 1)`, about `1 : 2`" (L89-92). Status: kernel `TopMachine.open_residues`, `TopMachine.not_strikes_neg_one` (L229-231).
- L3 (partner law): "Every strike of a gear has a partner strike of the same gear at distance exactly `2` ... a strike never comes alone" (L94-97). Status: kernel `TopMachine.partner`, `TopMachine.strikes_iff_domino`, "no hypothesis on `g` at all" (L233-235). Measured: "8 wheels, 5.6 million struck residues | **0**" (L523).
- L4 (forbidden gap, strong form): "If `n` and `n + 4` are open then `n + 2` is open. Hence a gap of exactly `4` between consecutive open pairs is impossible in any top machine" (L99-100). Status: kernel `TopMachine.open_of_open_add_four`, `TopMachine.no_gap_four` (L240-241). Measured: "12 wheels; 27 range machines to `N = 10^7` | **0**" (L524).
- L5 (wheel count): "exactly `prod_{g in G} (g - 2)` open pairs per turn" (L102-103). Status: kernel `TopMachine.wheel_count`, `TopMachine.card_filter_crt` (L243-245).
- L6 (always-open pair, antipodes, origin clump): "`n = -1` is open for every gear set"; "`n = 2` and `n = -4` are open for every gear set"; "every `n` with `-(q' - 1) <= n <= q' - 3` is open except `n = 0` and `n = -2`: the origin carries `2(q' - 3) + 1` slots" (L105-110). Status: kernel `TopMachine.shield_open`, `two_open`, `neg_four_open`, `open_of_small`, `clump_open`, `origin_clump` (L251-252).
- L7 (mirror): "`n -> -n - 2` maps the open set of any gear set onto itself, and its unique fixed point mod `W` is the shield `n = -1`" (L112-113). Status: kernel `TopMachine.strikes_mirror`, `open_mirror`, `mirror_fixed_iff` (L256).
- L8 (symmetry group): the affine maps preserving the open set "are exactly the maps `n -> c(n + 1) - 1` with `c = +-1 (mod g)` for every gear `g`, a group `(Z/2)^m`; ... the adjacency-preserving group is `Z/2`" (L115-118). Status: kernel `TopMachine.strikes_affine`, `open_affine`, `affine_teeth`, `affine_step`, `affine_one`, `affine_neg_one` (L259-264); the assembly "proved, round 33": `TopMachine.isolate`, `affine_gear`, `affine_group`, `affine_group_form`, `exists_symmetry`, `sign_count`, `exists_crt`, `crt_unique` (L265-272). "The one place primality enters the whole library" (L272-273).
- L10 (alignment law, chain ceiling): "The longest run of consecutive open pairs is exactly `q' - 3`, whatever the other gears are; the longest step-2 chain of open pairs is exactly `q' - 2`. The number of starts of a run of `L` is `prod (g - 2 - L)` and of a step-2 chain of `L` is `prod (g - 1 - L)`" (L122-125). Status: kernel `TopMachine.no_long_run`, `run_lt`, `no_long_chain2`, `chain2_lt`, `run_attained`, `chain2_attained` (L280-288); the start counts are written proofs (L516-517).
- L16 (the record is a cover): "`F_top(G)` is exactly the largest `L` such that `[0, L)` can be covered by choosing one phase `s_g` per gear ... The record block is a tiling of `L` consecutive integers by the gears' letters -- there are no flanks" (L127-132). Status: "This is a written proof; it is **not** in the kernel. Validated against full-period scans on 15 wheels, 15 agreements and 0 disagreements" (L304-306). Later: "the loaded record rule that closes this file's L16/L17 in both directions (register W88, kernel `loaded_record_rule`)" (L646-647; round 36, L559-565).
- L17 (parity law): "If every gear exceeds `2m + 1` then `F_top(G) = 2m - (m mod 2)` ... Increments therefore alternate `+3, +1, +3, +1, ...` in that regime" (L134-139). Status: upper bound kernel `TopMachine.parity_core`, `TopMachine.parity_upper` (L316-318); attainment kernel `TopMachine.parity_attained`, equality `TopMachine.parity_law` "as an `IsGreatest` statement" (L323-326); second kernel proof `parity_law_of_rule` (L565-566). Measured: "389 gear sets (`m = 1..11`, consecutive primes in `[5, 200)`), 0 failures" (L327-328); "170 cases ... | **0**" (L535).
- L12 (chain law, `d = 2`): two openings are both struck by a new gear in some copy "iff `y - x = 0, +2` or `-2 (mod g)`" (L145-146). Status: kernel `TopMachine.chain_law`, "an iff, with **no hypothesis** on `g`" (L336). Measured: "118,341 opening pairs, four ladder steps | **0**" (L531).
- L13 (merge law): "Every gap of `M + g` is a gap of `M` or a sum of consecutive gaps of `M` whose interior openings are all struck by `g`" (L148-149). Status: kernel `TopMachine.merge_law` (L341). Measured: "34,646 gaps | **0**" (L532).
- L14 (letters and alternation): "The letters of `g` are `a = 2` and `b = g - 2`, `a + b = g` ... the nonzero letter classes strictly alternate"; the fuel cap "becomes `k <= (x_k - x_0)/2` and is **vacuous**" (L151-156). Status: "Recorded as **measured**: 0 exceptions in 816 struck runs" (L348-349).
- L9 (mirror parity of the gap census): "Every gap length has an even count per wheel except length `1`, which has an odd count" (L160-161). Status: written proof (L355-365); "the branch records L9 as measured (12 of 12)" (L364-365). Later status: "**L9 is REFUTED** -- \"every gap length has an even count except length 1\" is false as soon as `N_1 = 0`; the true statement, needing no hypothesis, is register W67" (L624-626).
- L11 (run spectrum): "The number of maximal runs of exactly `L` open pairs is the second difference of `A(L) = prod (g - 2 - L)` ... for a **three-gear wheel it is an arithmetic progression of common difference exactly `6`, whatever the gears** (`17, 19, 23`: `88, 82, 76, 70, 64, 58, 52, 46, 40, 34, 28, 22` at `L = 2..13`), and for a four-gear wheel a quadratic with second difference `24` ... The top length `L = q' - 3` ... occurring exactly `prod (g - q' + 1)` times" (L163-169). Status: written proof (L366-373); "0 mismatches over every `L` in 12 wheels" (L373-374).
- L15 (dominoes, member-sharing pairs): "Adjacent open pairs `(n, n + 1)` number `prod (g - 4)` per wheel; open pairs sharing a member, `(n, n + 2)`, number `prod (g - 3)`" (L171-172). Status: written (L375-378); "12 of 12 each".
- L18 (universal record multiplicity): "For large-gear machines the number of record blocks per wheel depends only on `m`, not on the gears: `18, 24, 480, 720` at `m = 3, 4, 5, 6`. So do the counts just below the record for even `m`" (L174-177). Status: "Recorded as **measured**, with no mechanism: 0 exceptions in 14 large-gear wheels" (L379). Later: "the universal census of L18/L22 is the edge cover polynomial of a path ... evaluated at `prod (g - e)` (W97-W98) ... with the record multiplicity in closed form `r! C_r(d)` (W96)" (L653-656).
- L19 (conjugacy): "The map `n -> k = 6^{-1}(n + 1) (mod W)` carries the top machine's open-pair set exactly onto the opening set of the **same gears** written in the bottom machine's column coordinate"; "Every **counting or symmetry** law of a gear machine is coordinate-free and transfers between the two coordinates unchanged. Every **metric** law ... does not, because the conjugating map is not an isometry" (L181-189); "`2 * 6^{-1} = 3^{-1}`"; "The only gears unmoved by the change of coordinate are `g = 5` and `g = 7`" (L191-194). Status: kernel `TopMachine.strikes_iff_col`, `TopMachine.conjugacy`, `TopMachine.exists_column`, `TopMachine.conjugacy_census` (L390-392); "0 mismatches in 12 wheels, 2.2 million residues" (L392-393). The reading in item 24 is a written proof (L517).
- L20 (no fold): "in every wheel the six classes mod 6 differ from equality by at most `2`" (L199-200). Status: "Recorded as **measured**" (L407).
- L21 (gear zone): "a pair `n <= Z` is open iff both members are `q`-smooth ... the machine's longest pair-free run on `[1, N]` lies in the gear zone, immediately above the origin clump" (L203-206). Status: "the smoothness half (proved)" as a written proof (L411, L517); "the location half (measured) ... in 18 of 18 range machines" (L416-417).
- W1: "The counts of gap `3` and gap `5` are exactly equal in every wheel whose gears all exceed `7`, and unequal exactly when `7` is a gear ... Mechanism open" (L211-215). Later: "`W1` is **closed** at register W24, and is a KNOWN VARIANT" (L642).
- W2: "The range record of a fixed-gear machine climbs slowly toward the wheel record from below and does not reach it: `21, 24, 27` (gears `7..31`) and `15, 16, 17` (gears `13..41`) at `N = 10^5, 10^6, 10^7`, against wheel records `32` and `18`" (L217-219). Later: "**refuted** by the register ... an artefact of stopping at `N = 10^7` -- register W32 reaches it at 0.005% to 10.9% of the period" (L639-641).
- The twelve wheels table (L441-454): "Every \"open pairs\" entry is `prod (g - 2)`, every \"longest run\" is `q' - 3`, every \"dominoes\" is `prod (g - 4)`" (L456-457).
- Ladders (L464-471). Measured: "Over all 69 exact ladder steps the increment `F_top(M + g) - F_top(M)` never exceeds **7**, against new gears of size up to 97" (L473-474); "the record grows linearly in the number of gears, about 2 per gear, not with the gear" (L475); "In the optimal covers the strikes per gear go as `2L/g`, so the **smallest** gears do the work (at `{7..31}`, `L = 32`: `7:9, 11:6, 13:6, 17:4, 19:4, 23:4, 29:2, 31:2`, each top gear contributing exactly one domino)" (L476-478).
- Round 34 kernel (`proofs/TopMachineWalk.lean`): "`TopMachine.mex_form` ... `mexS_le_parity` ... `triple_mex_form` and `triple_law` (the run-of-three record is exactly `3m`; attainment with no size hypothesis), `no_start_gap` ..., `pair_corr`" (L551-557).
- Round 36 kernel (`proofs/TopMachineRecord.lean`): "`TopMachine.loaded_record_rule` (`[0, L)` is fully struck for some `n` iff some core phasing leaves an uncovered set of domino cost at most the tail count ...), `record_isGreatest_iff`, the piece law (`ends_join_iff`: both ends struck iff `g = L + 1`), the matching lemma (`domCost_union_parity`, `domCost_run`), and `parity_law_of_rule`"; "`cut_succ_gt_four_mul` / `cutMono_of_five_le`: the stack's cut sequence is monotone for every prime base `q >= 5`, so `stack_open_iff_twin` is unconditional there" (L559-568).
- Round 37 kernel (`proofs/TopMachineCensus.lean`): "`TopMachine.gap_census`, the number of consecutive open pairs at distance `d` per wheel as the alternating sum over interior subsets of `prod (g - |E_g(S)|)`"; `card_filter_forall_not`, `card_avoid_prod`, `gap_four_zero` (L570-577).
- Kernel totals: "88 declarations, **zero sorries, no `native_decide`, no `Lean.ofReduceBool`, no `decide` at all**" (L486); "No theorem assumes primality" (L488).
- "`F(M) - 1 <= A072753` is a theorem (`D = 2` is one competitor in the maximum): 1, 4, 6, 10, 17 against 2, 4, 10, 24, 31 at `{5}, {5,7}, ..., {5..17}`, **equal at `{5,7}` alone**" (L613-615).
- External check: "`6 F(M)` against the **real** twin-candidate max cyclic gap at `p_n#` -- 12, 30, 42, 66, 108, 150, 204 at `n = 3..9`, 7 of 7 exact by direct sieve" (L620-621).
- Register classification: "Of the 21 laws here, 3 are KNOWN (L5, L15, L21), 5 are KNOWN VARIANT (L6, L7, L10, L13, L16), 6 are NEW as far as searched (L3, L4, L8, L11, L17, L18), 6 are STANDARD TOOL (L1, L2, L12, L14, L19, L20), and **L9 is REFUTED**" (L622-624).
- "the record already on file (`period_scale.md`, R4.a) is `1.9` to `3.7` times the *sum* of the two machines' own closed records" (L714-716).

### c. UNEXPLAINED REGULARITIES

- The section heading itself: "Two measured facts kept without mechanism" (L209). W1: gap-3 and gap-5 counts "exactly equal in every wheel whose gears all exceed `7`, and unequal exactly when `7` is a gear ... No shift and no reflection of `Z_W` carries one set to the other. Mechanism open" (L211-215). The later note says W1 "is **closed** at register W24" and that the published one-class coincidence holds "for a different reason (parity annihilation, not equal class counts)" (L642-645); the closing mechanism is not written in this file.
- L18: record multiplicity "`18, 24, 480, 720` at `m = 3, 4, 5, 6`" independent of the gears (L174-175); "Recorded as **measured**, with no mechanism"; "the sub-record counts for even `m` are likewise unexplained" (L379-382). The later note gives a closed form "`r! C_r(d)` (W96)" (L656).
- The budget analogue: "the increment `F_top(M + g) - F_top(M)` never exceeds **7**" over 69 exact ladder steps with gears to 97 (L473-474, L540): measured; L17 covers only the large-gear regime.
- L20: "the six classes mod 6 differ from equality by at most `2`" in every wheel (L199-200, L538): measured.
- L21 location half: "The longest pair-free run of the in-use machine lies inside `[1, Z]` in 18 of 18 range machines" (L416-417): measured.
- L14 alternation: "0 exceptions in 816 struck runs" (L348-349), "Recorded as **measured**" although the document states it "is forced because there are only two teeth" (L347-348).
- "In the optimal covers the strikes per gear go as `2L/g` ... each top gear contributing exactly one domino" (L476-478): measured in the optimal covers.
- "the record already on file ... is `1.9` to `3.7` times the *sum* of the two machines' own closed records" (L714-716): "a clutch fact and not in this file".
- Rows with gear 7 "are exactly the rows whose record and multiplicity break the universal pattern" (L457-459): attributed to 7 not exceeding `2m + 1`; no rule for the small-gear regime is given.

### d. OWNER'S WORDS

- The owner's construction rule (reported, not quoted verbatim): "Under the owner's construction rule this file studies the top machine on its own, on the raw line, not in the bottom's coordinate and not against the bottom's kills" (L707-708); "the owner's gears are primes above `q`" (L274); "the owner's construction (primes above `q`, so `g >= 7`)" (L489-490). Followed through: yes, this file is the result. What happened: the 21 laws L1-L21 on the raw line, kernel files `TopMachine.lean`, `TopMachineWheel.lean`, `TopMachineCrt.lean` and the later `TopMachineWalk`, `TopMachineRecord`, `TopMachineCensus` (L482-485, L551-577); "No interpretation against the twin conjecture is offered here" (L708-709); "Nothing here bounds a twin-free run" (L711).
- The analogy motor / wheels / clutch: "the way a car that will not move might be diagnosed by listening to the engine and guessing at a gearbox. This file takes the second machine off the car and turns it over in the hand" (L7-9); "These are the wheels, described alone; the clutch that engages them with the motor comes later" (L34-35). The source line gives the framing as "`research/proof/theory_tree.md` node R4 (the period-scale formulation, the construction rule, the analogy motor / wheels / clutch)" (L759-760); the file does not say in whose words the analogy is. Followed through: the wheels are described here; the clutch is not in this file ("a clutch fact and not in this file", L717).
Note, not attributed to the human: "Three pre-registered predictions of the branch failed" (L584) and "the twelve pre-registered predictions and their verdicts" of the branch document (L754-755); the three failed predictions are listed under e.

### e. CLOSINGS

- Three pre-registered predictions are closed: "\"the record is made at the top gears\" (the *smallest* gears do the work, `2L/g` strikes each); \"the first stretch above 0 is the most open\" (for the in-use machine the gear zone above the origin clump is the *least* open stretch and carries the record); and \"the top machine is non-periodic on a range\" (for a *fixed* gear set the density is flat to four or five figures on a range `10^4` times below the wheel ...)" (L584-590). Class: (i), the repo's own data: the cover at `{7..31}` (L477-478), 18 of 18 range machines (L416-417), and the density measurement as described.
- W2 is closed: "\"the range record climbs slowly toward the wheel record and does not reach it\", was an artefact of stopping at `N = 10^7` -- register W32 reaches it at 0.005% to 10.9% of the period" (L640-641). Class: (i), cited to register W32.
- L9 is closed: "**L9 is REFUTED** -- \"every gap length has an even count except length 1\" is false as soon as `N_1 = 0`; the true statement, needing no hypothesis, is register W67" (L624-626). Class: a refuting condition is stated (`N_1 = 0`); no specific wheel is quoted in this file. The written proof of L9 at L355-365 remains in the file.
- An earlier identification by outside name is withdrawn: "The sentence that stood here first said `F_top + 1` **is** Ziller-Morack's `h_2` and that their Conjecture 6 **is** this project's window statement. Both are false beyond the second gear set" (L605-607). Class: (i), the repo's computation: "1, 4, 6, 10, 17 against 2, 4, 10, 24, 31 at `{5}, {5,7}, ..., {5..17}`, **equal at `{5,7}` alone**" (L614-615). The replacement statement: "Their **Conjecture 6 ... is therefore the adversarial window statement, strictly stronger than this project's**" (L615-616).
- W1 is closed by an outside name: "`W1` is **closed** at register W24, and is a KNOWN VARIANT: the one-class coincidence `K(2,P) = K(4,P)` is in Steven Brown, arXiv:2311.06873 ... for a different reason (parity annihilation, not equal class counts)" (L642-645). Class: (iii) label with a pointer to register W24; the body's "Mechanism open" (L215) is not replaced by a mechanism in this file.
- Shift and reflection as the mechanism of W1 are closed: "not induced by any shift or reflection of `Z_W` (all `W` shifts and all `W` reflections tested at three wheels)" (L593-594). Class: (i), tested at three wheels.
- The top machine's own record as an account of twin-free stretches is closed: "**Nothing here bounds a twin-free run** ... by L17 it is tiny" (L711-712); "it cannot by itself account for a long twin-free stretch. That is the negative fact the clutch work starts from" (L744-745). Class: (ii), by the kernel parity law (L17) and the measured ladders.
- The fuel cap is closed for the top machine: "becomes `k <= (x_k - x_0)/2` and is **vacuous**" (L155); "forbids nothing that the pigeonhole does not already allow" (L350-351). Class: (ii), argued in the file.
- The bottom machine's "one third" and sixfold are closed as separate structures: "not two more structures to explain -- the first is separation 2 seen through `6^{-1}`, and the second belongs to the anchor `2, 3, 5` alone (L20)" (L722-725). Class: (ii) for the first (kernel L19); the second rests on L20, which is measured.
- Reuse of the bottom machine's kernel files is dropped: "The bottom machine's `MergeLaw` / `TwoTeeth` infrastructure did **not** specialise to `d = 2` ... the reuse would have cost more than the two- and six-line direct proofs" (L341-344). Class: reason stated is cost.
- The period scan is dropped: "the period scan is hopeless (abandoned at seven gears, period `10^9` and rising)" (L749-750). Class: reason stated is size. Two ladder rungs are cut off: "`>=` marks the two rungs where the covering search was cut off" (L461-462). Class: (v), no reason given for the cut-off.
- A closing reversed: "**Closed in round 33 (previously \"will not close\").** Both were blocked on one lemma, the `Finset`-indexed CRT existence statement, now `TopMachine.exists_crt`" (L542-543).
- Labels on the laws: "3 are KNOWN (L5, L15, L21), 5 are KNOWN VARIANT ..., 6 are STANDARD TOOL" (L622-624); "the loaded record rule ... is the two-class form of the standard Jacobsthal rejection criterion" (L646-648). Class: (iii).
- "**No interpretation against the twin conjecture is offered here, and none should be read into it**" (L708-709). Class: stated, under the owner's construction rule.

### f. LOOSE ENDS

- "the clutch that engages them with the motor comes later" (L34-35); the joint record "is a clutch fact and not in this file" (L717); "As the **wheels' rulebook** for the clutch work under R4" (L734).
- W1: "Mechanism open" (L215); the later note says closed at register W24 (L642) without giving the mechanism here.
- "L18 has no proof" (L594); "the sub-record counts for even `m` are likewise unexplained" (L381-382). The later note names a closed form (W96, L656); no kernel name for it is given in this file.
- "The two `>=` ladder rungs are lower bounds" (L594-595): `q' = 7` at 37 and `q' = 11` at 47 (L466-467).
- "**Written proof, not in the kernel:** L16 ...; L9 ...; L11 ...; L15 and the run/chain start counts of L10 ...; L21's smoothness half; the reading of L19 in item 24" (L514-517).
- L9's replacement "register W67" (L626) is named and not stated in this file.
- L14, L20 and L21's location half remain "measurements over stated finite ranges" (L728-729).
- L21 smoothness half: "(up to the two-element edge)" (L413).
- The budget analogue "`F_top(M + g) - F_top(M) <= 7`" is in the measured table (L540), not proved outside L17's regime.
- "the collision law behind it (register W29, the strongest novelty claim in the wheels)" (L638-639): named, not stated here.
- "section 8 for the dead ends" of the branch document (L755-756): the dead ends are not listed in this file.
- "the smallest gears do the work" (L476): recorded as the refutation of a prediction and not developed further here.

### g. CONSTRUCTION ARGUMENTS

- Partner law: "The teeth are `0` and `-2`, so `n = 0 (mod g)` forces `n - 2 = -2 (mod g)` and `n = -2 (mod g)` forces `n + 2 = 0 (mod g)`" (L232-233). No stopping line.
- Forbidden gap: "If its tooth is `0` at `n + 2` then it also strikes `n` (tooth `-2`) ...; if its tooth is `-2` at `n + 2` then `n + 4 = 0 (mod g)` and it strikes `n + 4`" (L236-238). No stopping line.
- Shield and origin clump: "members `-1` and `+1`, neither divisible by any `g >= 2`" (L229-230); "a pair both of whose members are nonzero and smaller in absolute value than every gear is open" (L247-248). The clump ends at "`q' - 3`; then the gear zone begins" (L419-420).
- Mirror: "`g | -n - 2` iff `g | n + 2`, and `g | (-n - 2) + 2 = -n` iff `g | n`: the mirror exchanges the two divisibility conditions" (L253-254). No stopping line.
- Symmetry group: "An affine map preserves the struck set of one gear iff it permutes that gear's tooth pair `{0, -2}`" (L257-258). Stopped at: "for a composite gear sharing a factor with `c` the isolation argument gives no contradiction" (L273-274).
- Run ceiling: "A run of consecutive open pairs contains no strike of `q'`, so it lies strictly inside one of `q'`'s arcs; the long arc has `q' - 3` slots" (L278-279); attained at the origin "in **every** machine" (L288-289). No stopping line.
- Record as a cover: "by CRT every phase vector is realised somewhere in the period; so the covering formulation is an exact characterisation, not a relaxation" (L299-301). Stopped at: "This is a written proof; it is **not** in the kernel" (L304), later taken up by `loaded_record_rule` (L560).
- Parity law: "by L3 all of one gear's strikes inside the window lie in a single domino `{x, x + 2}` -- and a distance-2 domino **never crosses parity**. So each gear serves the even positions of the window or the odd positions, never both, and covers at most two of them" (L308-311). Stopped at: the hypothesis "every gear exceeds `2m + 1`" (L134), with the gear-7 rows "outside L17's large-gear regime" (L457-458); and for the conjecture at "**Nothing here bounds a twin-free run**" (L711).
- Chain law: "Each of the two strikes uses tooth `0` or tooth `-2`; the four combinations give `y - x = 0, +2, -2, 0 (mod g)`" (L333-335). Merge law: "any opening `z` of `M` strictly between them must be struck by `g`, since otherwise `z` would be an opening of `M + g` inside the gap" (L339-340). No stopping lines.
- Alternation: "consecutive nonzero spacings must alternate tooth, which is forced because there are only two teeth" (L347-348). Stopped at: "Recorded as **measured**" (L348) and the fuel cap "forbids nothing that the pigeonhole does not already allow" (L350-351).
- Gap census parity: "a reflection of an odd cycle fixes exactly one vertex and exactly one edge, so exactly one gap is self-mirror" (L359-360). Stopped at: "**L9 is REFUTED** ... false as soon as `N_1 = 0`" (L624-625).
- Record multiplicity: "The natural reading is that L17 makes the record a combinatorial object of `m` alone, so its multiplicity should be too" (L380-381). Stopped at: "that is a reading, not a proof" (L381).
- Conjugacy: "`g | n` iff `g | 6k - 1`, and `g | n + 2` iff `g | 6k + 1`" (L386-387); "A bijection of residue sets preserves everything defined by counting and by the symmetries that commute with it, and destroys everything defined by distance" (L394-395). No stopping line.
- Gear zone: "any prime factor of a member exceeding `q` is itself a gear, and it strikes its own home" (L204-205). Stopped at: "(up to the two-element edge)" (L413) and "the location half (measured)" (L416).

---

LANE 04 COMPLETE
