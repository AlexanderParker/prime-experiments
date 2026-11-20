# docs/proofs/12-bare-word-cap.md

## Objects

- Bare letters: "`a := 2u' = (q' -+ 1)/3` and `b := q' - a`" (L16).
- Gear 5 and gear 7 teeth: "Gear 5 has teeth `{1, 4}` and gear 7 has teeth `{1, 6}` (file 02: `u_5 = u_7 = 1`)" (L16-17).
- Bare word, `L_bare(M)`: "A **bare word** of length `m` is a run of `m` consecutive gaps of `M` whose values are all in `{a, b}`. `L_bare(M)` is the length of the longest bare word that is a legal word (nonzero classes alternating, file 05 (F)) realised in `M`" (L19-21).
- Offsets, fits: "its **offsets** are the partial sums `0, v_1, v_1 + v_2, ..., v_1 + ... + v_m`"; "An offset list **fits** gear `g` (teeth `{u, g - u}`) if some translate `t in [0, g)` has `t + o mod g` off both teeth for every offset `o`" (L22-25).
- `aOfClass(c)`, `bOfClass(c)`, bare alternation at class `c`, `PSORD(c)`: "`PSORD(c)` is the largest `m` such that one of the two bare alternations of length `m` fits both gear 5 and gear 7" (L26-29).
- Padded letter and non-bare literal: "a padded letter (a gap `= q'`) or a non-bare literal (a gap `= a + q'`, `b + q'`, ...)" (L94).
- `L_pad`: appears in "the decomposition `L = max(L_bare, L_pad)`" (L131); not defined separately.
- "`S`-machines" (L96): machines whose `q' mod 210` lies in `S` (as used; not defined separately).

## Laws, each with its status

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

## Regularities whose mechanism is open

- `PSORD` takes "only the values 1, 2, 3, 5", "4 | none" (L42, L49; "never 4", L130). Kernel-decided by finite check (`psord_ne_four`); reason: open for the absence of 4 is stated.
- "`S` is closed under `c -> 210 - c`" (L52), kernel `S_mirror`; reason: open stated beyond the table.
- "`L` exceeds `L_bare` at m37, m41, m43, m53, exactly the `S`-machines whose record is carried by a word containing the letter `q'`" (L95-96): a measured coincidence, mechanism: open.
- "tight at m29 and m37/m41/m43" (L120): no account of where the cap is tight.

## Construction arguments

- Gears 5 and 7 forbid long bare runs: "the columns `x + o` for every offset `o` ... are openings of `M`, hence not on the teeth of gear 5 nor of gear 7" (L64-65); "Whether an offset list fits gear 5 depends only on the offsets mod 5 ... `a = aOfClass(c) (mod 70)`" (L70-75); "a realised bare legal word of length `m` forces one of the two class alternations of length `m` to fit both gears, so `m <= PSORD(c)`" (L79-80).
- A bare legal word must alternate: "these are the two nonzero legal classes, distinct residues ... So a bare word has no padded letter, and legality ... forces it to be `(a, b, a, ...)` or `(b, a, b, ...)`" (L58-62).

## Open leads

- "Nothing on record bounds `L_pad`" (L96-97); "the open requirement is exactly \"`L_pad` bounded\"" (L131-132); "reduces requirement (B) to \"`L_pad` bounded\"" (L151).
- "The assembly of steps 1-5 into the displayed inequality is written" (L116).
