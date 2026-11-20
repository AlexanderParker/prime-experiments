# Lane 26 reader report (review 2026-11-14)

Reader for lane 26. File list: `research/proof/review_2026-11-14/lists/lane_26.txt`.
Line references are written `L<n>` and refer to the document named in the section heading.

## Files and line ranges read

All paths relative to `C:/dev/primes`. Each file was read with the Read tool, in the order listed, from its first line to its last.

| # | file | lines read | lines in list |
|---|---|---|---|
| 1 | docs/novel/bare-word-uniform-cap.md | 1-261 | 1-261 |
| 2 | docs/novel/consistency-over-degree.md | 1-356 | 1-356 |
| 3 | docs/novel/corridor-eigenvalue-closed-form.md | 1-213 | 1-213 |
| 4 | docs/novel/corridor-law.md | 1-156 | 1-156 |
| 5 | docs/novel/corridor-resonance.md | 1-125 | 1-125 |
| 6 | docs/novel/cov-sat-exact-spectra.md | 1-156 | 1-156 |
| 7 | docs/novel/cover-half-counter-ladder.md | 1-188 | 1-188 |
| 8 | docs/novel/covering-hierarchy-exactness.md | 1-126 | 1-126 |
| 9 | docs/novel/covering-lp-certificates.md | 1-529 (two chunks: 1-270, 271-529) | 1-529 |
| 10 | docs/novel/deletion-spacing.md | 1-108 | 1-108 |
| 11 | docs/novel/depth-sum-identity.md | 1-142 | 1-142 |
| 12 | docs/novel/dictionary-monotonicity-onset.md | 1-365 | 1-365 |
| 13 | docs/novel/eigenvalue-statistics.md | 1-178 | 1-178 |
| 14 | docs/novel/even-j-mechanism.md | 1-385 | 1-385 |
| 15 | docs/novel/farey-chebyshev-spectrum.md | 1-280 | 1-280 |
| 16 | docs/novel/gear-cell-decomposition.md | 1-371 | 1-371 |
| 17 | docs/novel/golden-spectral-gap.md | 1-88 | 1-88 |
| 18 | docs/novel/island-witness-integers.md | 1-155 | 1-155 |
| 19 | docs/novel/j2-lower-ladder.md | 1-367 | 1-367 |

**Every line in the lane-26 list was read: YES.** Nothing in the list was left unread. Nothing outside the list was read (the list file itself excepted).

Item counts (numbered items per lettered subsection, summed over the 19 documents): a OBJECTS 186; b EXACT LAWS 243; c UNEXPLAINED REGULARITIES 76; d OWNER'S WORDS 3; e CLOSINGS 83; f LOOSE ENDS 121; g CONSTRUCTION ARGUMENTS 87.

Notes on how the brief was applied:

- d (OWNER'S WORDS): only document 9 quotes the human verbatim. Documents 13 and 15 attribute a test / hunch to "the human" without quoting the wording; they are listed with that stated. References to "the brief", "the manager" or another lane are not counted as the human's words and are noted under d as such.
- e (CLOSINGS): where a closing does not fit one of the five classes cleanly, the entry says so and gives the nearest class. Prior-art verdicts that close only a novelty claim are listed as class (iii) and marked as applying to the novelty claim.
- Statuses under b are the documents' own words (PROVED, KERNEL-CHECKED, SCRIPT-VERIFIED, MEASURED); nothing was re-checked.

---

## 1. docs/novel/bare-word-uniform-cap.md (lines 1-261, whole file)

### a. OBJECTS

1. Sieve machine `M = {5, 7, ..., y}` on the slot line: "slot `k` stands for the pair `6k-1, 6k+1`; gear `q` blocks `k` exactly when `k = +-6^{-1} mod q`" (L10-11).
2. LEGAL LETTER: for the next prime `q'`, a gap of `M` "if its size is `0` or `+-d'` mod `q'`, `d' = 2 * 6^{-1} mod q'`" (L12-13).
3. LEGAL WORD: "a run of consecutive gaps is a LEGAL WORD if every letter is legal and the two nonzero residue classes strictly alternate along it (letters that are `0 mod q'` are transparent to the alternation)" (L13-15).
4. `L(M)`: "the length of the longest legal word that actually occurs"; "`L(M) + 1` is the largest number of consecutive openings of `M` that one phase of `q'` deletes, and `L(M) + 2` is the depth at which the machine's word-legal spectrum runs out" (L15-19).
5. Bare letters `a`, `b`: "the smallest positive values in the two nonzero classes; they satisfy `a + b = q'` and `3a = q' -+ 1`" (L21-23); `a = d' = 2u'`, `b = q' - a`; `a = (q'-1)/3` if `q' = 1 mod 3`, `a = (q'+1)/3` if `q' = 2 mod 3` (L36-38).
6. BARE word: a legal word in which "every letter is `a` or `b`" (L23).
7. Teeth of gear `g`: `{+-6^{-1} mod g}`; exposed set `E_g = Z_g \ teeth`, `|E_5| = 3`, `|E_7| = 5` (L33-34).
8. CORRIDOR `E_35 = {r mod 35 : r mod 5 in E_5, r mod 7 in E_7}`, `|E_35| = 15` (L34-35).
9. `u' = round(q'/6)` "(the smaller tooth of `q'`, `6u' = q' -+ 1`)", `d' = 2u'` (L36).
10. PREFIX-SUM OFFSET SET of a word: `X(w) = {0, w_1, w_1+w_2, ..., w_1+...+w_m}`, `|X| = m+1` (L39-40).
11. ADMISSIBLE AT `{5,7}`: "some translate `t + X` lies inside `E_5` mod 5 AND some translate lies inside `E_7` mod 7 - equivalently, by CRT, some translate lies inside `E_35` mod 35" (L41-43).
12. `PSORD(c)`: "the largest `m` such that SOME bare alternation of length `m` (either phase) is admissible at `{5,7}`, when `q' = c mod 210`" (L44-45).
13. `S = { c mod 210, gcd(c,210) = 1 : PSORD(c) <= 2 }` (L46); the 28 classes listed at L95-97, the 20-class complement at L98-99.
14. `L_bare(M)`: "the length of the longest REALISED bare legal word of `M`" (L47).
15. `X_A = {0, a, q', q'+a}`, `X_B = {0, b, q', q'+b}`: prefix-sum offset sets of `(a,b,a)` and `(b,a,b)` (L52-53, L61-62).
16. `L_pad(M)`: "the longest realised legal word using at least one non-bare letter" (L221-222).

### b. EXACT LAWS

1. LEMMA (L51-54): if neither `X_A` nor `X_B` is admissible at `{5,7}`, then `M` has no realised bare legal word of length 3, hence `L_bare(M) <= 2`. Status: proved in text (L56-69); kernel `no_bare3_of_class_mem` (L198).
2. "a bare word of length `m` is one of two alternations" - "PROVED (two lines, T3)" (L172; argument L58-62).
3. "a realised word's offsets are admissible at every gear of `M`" - "PROVED (definition of an opening)" (L173; argument L64-69); kernel, over an abstract machine: `fitsB_of_open`, `open_of_gapWord`, `no_gapWord`, `no_bare_run`, `no_bare_run_ge`, "stated on the OPENING PREDICATE rather than on consecutive gaps" (L193-196).
4. THEOREM: for every machine containing 5 and 7, `L_bare(M) <= PSORD(q' mod 210) <= 5` (L76-77). Status: "PROVED" (L174).
5. PSORD table over the 48 invertible classes mod 210: value 1 on 24 classes, 2 on 4, 3 on 14, 4 on none, 5 on 6 (L80-86). Status: "SCRIPT-VERIFIED, exhaustive over the 48 classes, exact integer arithmetic" (GATE A5, L178), upgraded to KERNEL-CHECKED in `proofs/BareAlternation.lean`: `bareAdm_downward`, `psord_le_five`, `psord_ne_four`, `psord_eq_one_iff`, `psord_eq_two_iff`, `psord_eq_five_iff`, `S_iff_psord` (L183-192); "508 declarations, sorryAx 0, native_decide 0" (L185-186).
6. `a = 2*round(q'/6)`, `3a = q' -+ 1` - "PROVED, asserted at 2,258 primes" (GATE A1, L175).
7. `PSORD` depends only on `q' mod 210` - "PROVED (CRT) + asserted: constant on each class over 2,258 primes, and equal to the pure mod-210 vehicle" (GATE A2, L176; argument L90-92).
8. "`{5}`-fit AND `{7}`-fit == corridor-mod-35 fit" - "PROVED (CRT), asserted on 4,186 instances" (GATE A3, L177).
9. R74's own distribution `24 / 16 / 2 / 6` at orders `2 / 3 / 4 / 5` (order 5 on `{37,53,83,127,157,173}`, order 4 on `{23,187}`) reproduced in R74's convention - SCRIPT-VERIFIED (GATE A4, L114-116, L179).
10. Corpus table m11..m47 (L128-139): "`L_bare <= PSORD` at all 11 machines, tight at m29 (3 = 3) and at m37/m41/m43 (1 = 1); `L_bare <= 2` at all 7 machines with `q'` in `S`, and in fact `<= 1` at six of them" (L141-142). Status: SCRIPT-VERIFIED (GATES B1-B4, L180). Zero exceptions in 11 machines.
11. "Every one of the 40 realised legal words on record at m11..m37 is admissible at `{5,7}` (the proof step, checked on the data)" (L143-144).
12. Kernel: `bareAlt_inadmissible_iff` (`S` itself), `S_card = 28`, `S_mirror`, `S_half_mirror` (L188).
13. Kernel class-to-machine bridge: `aOfClass_mod_five/_seven`, `bOfClass_mod_five/_seven`, `bareAdmAB_congr` (L197-198).
14. Kernel instantiations in `proofs/BareAltInst.lean`: m23 (`L_bare(23) <= 2`), m37 (`L_bare(37) <= 1`: "no bare PAIR at all"), m41, m43 (both rotations, on the opening predicate); "NOT at m19, whose `q' = 23` is not in `S`" (L200-202).
15. `proofs/WordLegal13.lean`, `proofs/WordLegal17.lean`: `L(13) = 1`, `L(17) = 1`, `A_kill(13->17) = A_kill(17->19) = 2`, `J_max(13) = 3` (L202-205).
16. Kernel `inadmissible_iff_capC` (through R74's `ps_max_eq_capC`): "`c in S` is equivalent to `LiteralCapTable.capC c <= 3`" (L207-209).
17. `L(M) = max(L_bare(M), L_pad(M))` (L221), stated.
18. New value at m53: `PSORD(59) = 2`, so `L_bare(53) <= 2`; with "the recorded `L(53) = 3` (from `A_kill(53 -> 59) = 4`)" this "forces `L_pad(53) = 3` exactly" (L225-227).
19. "measured `L_pad(47) = 3`" (`research/lpad47_r31.py`: `(18,35,53)`, `(18,53,35)`, `(35,18,53)` and mirrors realised) (L227-229).
20. "By Dirichlet the primes `q'` with `q' mod 210 in S` have density `28/48 = 7/12`" (L101).

### c. UNEXPLAINED REGULARITIES

1. `PSORD = 4` is empty: "a class that admits a 4-letter bare alternation admits a 5-letter one" (L92-93); called "a small, checkable rigidity of the 35-state corridor walk" (L159-160). Established by enumeration / kernel (`psord_ne_four`, L190); no mechanism given.
2. `PSORD` "takes only the values 1, 2, 3, 5" with counts 24/4/14/6 (L78, L82-86): enumeration only, no mechanism for the class sets.
3. The non-bare half: "the non-bare half is 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53 - it takes every value from 0 to 3" (L230-231); "leaves the other half visibly growing" (L232). No mechanism given for the step pattern.
4. `L_bare` strictly below the cap at m19 (2 vs PSORD 3), m23 (1 vs 2), m31 (3 vs 5), m47 (4 vs 5) (table rows L132, L133, L135, L139); "in fact `<= 1` at six of them" (L142). The m37/m41/m43 cases are explained (L233-235); the others have no reason given.

### d. OWNER'S WORDS

none (the document addresses "the manager" at L253 and "Formalist" at L214; no words of the human are quoted).

### e. CLOSINGS

1. R74's `A_relax(M) <= 5` as a cap on the realised quantity: "R74 caps a proxy that need not be realised anywhere; this caps `L_bare`, a quantity in the derivation" (L118-119); "whose quantifier this corrects" (L247). Closed by a quantifier argument (min over phases / points versus max / letters, L109-112); no refuting instance quoted. Does not fit (i)-(v) cleanly; nearest (ii) (argument inside the repo).
2. The other instruments on `L`: "Every other instrument the project has on the same quantity grows: the exposure cap `EXPCAP` is 16-18 above `L` at m37/m53 (`cover-half-counter-ladder.md`), the corridor cap over the full alphabet (`CORRCAP`, R75) is INFINITE from `53 -> 59` on, and the independent-letter density model grows like `log N / log(q'/3)`" (L151-154); "`cover-half-counter-ladder.md` (R100, the instrument that does NOT bound `L`)" (L260). Class (i): refuting instances cited from the repo's own data (m37/m53; step 53 -> 59).
3. The theorem as a bound on the crux: "The honest boundary: this bounds `L_bare`, not `L`. At m37, m41 and m43 the machine's `L` is 2 while `L_bare` is 1, carried by words containing the letter `q'` itself. So the theorem is one half of a decomposition, not a bound on the crux." (L162-164). Class (i).
4. Non-bare length-4 words at m47: "every non-bare length-4 word refuted by R98" (L229). Class (i), by reference to R98 (instances not quoted here).

### f. LOOSE ENDS

1. Prior-art check: "Not yet checked (this lane has no web access). Search terms for the manager: ..." (L253-257); header: "nothing is announced as new until section 6 carries a dated prior-art verdict" (L3-4). No verdict in the document.
2. "The remaining non-kernel statements are listed for Formalist in the round-31 append to `agents-shared.md`." (L213-215).
3. "requirement (B) - `L(M)` bounded - is now EXACTLY '`L_pad(M)` bounded'. The crux has shrunk from all legal words to the words that use a letter of size `>= q'`." (L222-224). Left open.
4. Section 5: "Boundedness of `A_kill = L + 1` (the project's crux, now reduced to `L_pad`); requirement (D) and the tolerance route; Jacobsthal-type extremal problems for the two-teeth sieve" (L245-247).

### g. CONSTRUCTION ARGUMENTS

1. A bare word must alternate: "By the alternation rule a bare word is forced to be the alternation `a b a b ...` or `b a b a ...` - there is no other bare word of any length" (L24-25); because "`a` and `b` lie in the two different nonzero classes mod `q'`, and neither is `0 mod q'`, so no letter of a bare word is transparent. T3 therefore forbids two consecutive equal letters" (L58-60). Completed (PROVED, L172).
2. A realised word's offsets must avoid every gear's teeth: "`k, k+a, k+a+b, k+2a+b` are all OPENINGS of `M`, so for every gear `g` of `M` none of them is at a tooth of `g`: `k + X_A subset E_g (mod g)`. Applying this to `g = 5` and `g = 7` (both in `M`) exhibits the translate" (L65-68). Completed to `L_bare(M) <= PSORD <= 5`. Stopped at L162-164: "this bounds `L_bare`, not `L` ... carried by words containing the letter `q'` itself."
3. The cap depends on the incoming prime only: "That `PSORD` is a function of `q' mod 210` alone is the content of `3a = q' -+ 1`: `a mod 5` and `a mod 7` are determined by `q' mod 3, 5, 7`, and so are the offset sets `X` mod 5 and mod 7" (L90-92). Completed.
4. Why the bare half is boundable: "What makes the bare half different is that its alphabet has exactly TWO letters at every machine, forever, while the full legal alphabet grows like `3F(M)/q'`" (L154-156). Stopped at the non-bare half: "caps one half of `L` by a constant and leaves the other half visibly growing" (L231-232).
5. Small machines: "`F(M) < q'` there makes every legal letter bare", turning the cap into `L(13) = 1` and `L(17) = 1` (L203-205). Applies at m13 and m17 only.
6. "`L_bare` is 1 at m37, m41 and m43 - three consecutive machines - because `PSORD(41) = PSORD(43) = PSORD(47) = 1`, i.e. gear 5 alone refutes the two-letter bare alternation there" (L233-235). Completed.

---

## 2. docs/novel/consistency-over-degree.md (lines 1-356, whole file)

### a. OBJECTS

1. `F(M) - 1`: "the widest window of slots that can be fully blocked"; "'is a window of width W blockable?' is an integer program whose LP relaxations give scan-free certificates" (L19-21).
2. Relaxation of DEGREE l: "keeps, per l-subset of gears, a joint distribution over those gears' phases" (L21-22).
3. MARGINAL CONSISTENCY: the requirement that the pair block (a,b)'s "marginal on gear a equal gear a's own phase distribution" (L32-37).
4. BLOCK-INDEPENDENT degree-l relaxation: "One distribution z_S per gear subset S, |S| <= l, over the distinct sets of window positions that all of S block simultaneously. Row per (position i, cut lam): sum_S lam_S m_S(i) >= 1 - lam_0, for every polynomial cut lam of degree <= l with lam(x) >= 1 at every nonempty atom x" (L70-74).
5. CONSISTENT degree-l relaxation: "The same, but the columns are genuine PHASE TUPLES and every block of size k is forced to agree with each of its (k-1)-subsets" (L76-78).
6. `W*`: "the smallest width at which the relaxation is infeasible; the integrality gap is W*/F" (L85-86).
7. Budget `B(y) = F(prev prime) + y`: the certificate width a rung landing at machine y needs (L204-205).
8. INFEASIBLE certificate: weights `y_r >= 0` on cut rows, `mu_S` on block rows, `nu` on consistency rows; infeasible if `sum_S max_{j in S} a_j < sum_r y_r (1 - lam^r_0)` (L266-272).
9. FEASIBLE verdict: "an exact rational point whose degree-<=l moment vector at EVERY position of [0,W) extends to a distribution on {0,1}^gears with zero mass on the empty atom" (L158-160).
10. PAIR-VISIBILITY phenomenon (round 22): "q_a q_b > 4W => the pair drops out of the LP entirely, '0 of 6 pairs visible at machine 13'" (L196-197).
11. Uniform product measure: "a GLOBAL distribution, hence a feasible point of the consistent relaxation too" (L225-226).

### b. EXACT LAWS

1. `F(13) <= 20 = F(11) + 13`, "(D) AT 11 -> 13, PROVED" (L39); certificate "106 nonzero weights over a single denominator (37), verified by 2,868 rational operations" (L41-42). Document status: "SCRIPT-VERIFIED with EXACT rational arithmetic on both sides" (L3).
2. "By CRT, choosing a window position IS choosing one phase per gear independently, so max blockable width = F(M) - 1 EXACTLY" (L66-68; validity chain (a) L260-261, "Asserted against period sieves in round 22").
3. Both relaxations valid: "a blocked window gives an integral feasible point of each, so infeasibility at width W certifies F(M) <= W in both" (L80-81; chain (b) L262-265).
4. "infeasibility is monotone in W (a feasible point at W' restricts to one at every W <= W')" (L86-87).
5. Exact `W*` table (L90-94): machine 11: F 7, indep 8, cons 7; 13: F 11, indep 21, cons 14; 17: F 18, indep 30 (r24; was 31), cons 23; 19: F 25, indep 36, cons <= 33. "Both endpoints exact at every entry" (L88).
6. Round 25: consistent degree-2 relaxation INFEASIBLE at width 33 at machine 19, "lhs 57481/2048 < rhs 114989/4096, 20,919 ops, 573 rows, 17 cut iterations"; `W*_cons(19) <= 33` while `W*_indep(19) = 36` (L96-101).
7. Round-24 correction: "The true sharp block-independent degree-2 threshold at machine 17 is W* = 30, not 31: an exact certificate at width 30 ... and an exact feasible point at 29 whose completion is exhibited" (L117-120); "round 22's 8/21/31/37 are correct only as KOUNIAS-FAMILY thresholds" (L122-123).
8. "At machine 11 the consistent degree-2 relaxation is EXACT - W* = F = 7, gap 1" (L132-133).
9. Measured exact, machine 13 width 20: block-independent degree 2, 3, 4 FEASIBLE; CONSISTENT degree 2 INFEASIBLE, "sum of block maxima 660/37 < 664/37" (L144-150).
10. Measured exact, machine 17 width 28: block-independent degree 2, 3 FEASIBLE; CONSISTENT degree 2 INFEASIBLE, "2533/96 < 5081/192" (L152-156); degree 4 FEASIBLE (round 24, `decide_direct`, L293-298).
11. Consistent degree-3 LP "proves the same rungs (machine 11: 9 < 10; machine 13: 1305/128 < 1309/128)" (L164-166).
12. Rung table (L208-214): 7 -> 11 PROVED (both); 11 -> 13 PROVED (new); 13 -> 17 PROVED (new); 17 -> 19 PROVED (both) `258513/8192 < 64637/2048`; 19 -> 23 UNDECIDED; 23 -> 29 REFUTED.
13. Certificate cost table (L48-54): ops versus period slots at machines 11, 13, 17, 19 (ratios 0.8x, 1.7x, 9.4x, 63.6x; round-22 consistency-free at 19: 1,092x).
14. "CONSISTENCY BUYS WIDTH, NOT MACHINES, and the round-22 vacuity ceilings all stand unchanged for the consistent hierarchy" (L227-228; repeated L324-326).
15. Falsification test: "at width F(M) - 1 a blocked window exists, so no certificate may be produced. Machines 11, 13, 17, 19 all return 'feasible', as they must" (L279-281).
16. Budget ratio `B(y)/F(y)` a rung needs: "2.29, 1.82, 1.56, 1.48 at the steps landing on 11, 13, 17, 19"; "never exceeds 1.48 again further up the ladder and dips to 1.08 at 31 -> 37" (L135-138).

### c. UNEXPLAINED REGULARITIES

1. The consistent gap is flat: "the consistency-free gap wanders (1.14, 1.91, 1.67) while the consistent gap is flat at 1.27-1.28. That flatness is the whole story" (L133-134); machine 19 at "<= 1.320" (L103). "the flat gap is exactly the property that would have to survive" (L139-140). No mechanism given for the flatness (machines 13, 17, and a bound at 19; machine 11 is 1.000).
2. The certificate weights "snap to a single common denominator (machine 13: denominator 37)" (L273-274; also L41, L313). No mechanism given.
3. Round 22's miss "by EXACTLY ONE unit (it proved F(13) <= 21 where 20 was needed)" (L23-24): the document attributes the missing unit to consistency (L251-252); no reason is given for the size being exactly one.

### d. OWNER'S WORDS

none quoted. The document refers to "the brief" - "since the brief asked for it as a table of machines against degree" (L230-231) - without attributing it to the human; the response written is "the axis is FLAT ... it never started" (L231-234).

### e. CLOSINGS

1. The degree axis (more moment degree without consistency): "THE ANSWER IS NO" (L27); "degree 3 and degree 4 prove no rung that degree 2 does not, and at machine 13 no degree at all reaches the budget width. So there is no 'machine at which degree 3 stops': it never started" (L232-234). Class (i): exact feasible points at machine 13 width 20, degrees 2/3/4 (L144-148) and machine 17 width 28, degrees 2/3/4 (L152-154, L296-300).
2. Round 22's named next construct "build the sharp degree-3 cut": "That is now measured to be the WRONG direction - degree 3 and degree 4 both fail where consistency succeeds" (L307-309). Class (i), same instances.
3. Rounding / integrality fix: "cannot help: W* is already an integer and the thresholds are exact, so there is no fractional value to round down - the LP at width 20 is genuinely feasible, with an exhibited exact point" (L186-189). Class (i) (the exhibited point).
4. Targeted cut at that machine: "cannot help either ... the exhibited point violates NO degree-l cut, for l up to the number of gears" (L192-194). Class (i).
5. Rung 23 -> 29: "REFUTED outright, and consistency cannot help. At machine 29 the uniform product measure's degree-2 moments are completable (`moment-degree-ceiling.md`), so every degree-2 cut is satisfied at every position and every width" (L222-225). Class (ii): proved impossible for this vehicle inside the repo, citing `moment-degree-ceiling.md`.
6. Round 23's regression claim "Kounias was already family-optimal at degree 2": "FAILED its own assert on re-run" (L113-116). Class (i): exact certificate at width 30 at machine 17 (L117-120).
7. Round 22's pair-visibility phenomenon: "That degeneracy was never a fact about the machine; it was an artefact of the missing consistency" (L198-199). Closed by argument in the text (L199-200); no refuting instance quoted.
8. Novelty of the mechanism: "The mechanism ... is utterly standard - it is the defining feature of the Sherali-Adams and Lasserre hierarchies ... NOTHING in the machinery is new" (L239-243); "VERDICT: PARTIAL OVERLAP. All machinery classical" (L354-355). Class (iii): outside names, applied to the novelty claim only.

### f. LOOSE ENDS

1. `W*_cons(19)` exact value: "NOT pinned - a bisection below 33 needs an exact FEASIBLE verdict at the trial width ... rationalising the LP's own point does not reliably land exactly in the consistent polytope ... The sound route is a global point, consistent by construction; see the round-25 correction C4 in `recursion-consistency-composition.md`. Recorded as an open cell rather than guessed." (L103-111).
2. Rung 19 -> 23: "the consistent degree-2 LP at width 48 was driven to 1,607 cut rows over 3,836 columns without producing a certificate ... no EXACT global point was built either, so the honest verdict is UNDECIDED, not 'fails'. What is certain is that the vehicle does not prove it." (L216-220).
3. "The right direction is more consistency (Sherali-Adams level 2 and up), which costs columns rather than moment degree." (L310-311). Not carried out in this document.
4. Formalisation leads: "round 22's consistency-free certificate is the better object by a factor of 17 and should be the one formalised" (L56-57); "It gives the formalist a smaller certificate species ... the Lean object is a list of INTEGERS plus one denominator" (L312-314).
5. "How far up the ladder does one level of consistency reach?" (L318-319).
6. "Is there a machine at which consistency at degree 2 stops but consistency at degree 3 continues? The columns make this expensive above machine 19." (L320-321).
7. "the flat gap is exactly the property that would have to survive" (L139-140): no test of whether it survives beyond machine 19.
8. Prior-art verdict "NOT independently confirmed" (L356).

### g. CONSTRUCTION ARGUMENTS

1. "By CRT, choosing a window position IS choosing one phase per gear independently, so max blockable width = F(M) - 1 EXACTLY" (L66-68). Completed (used as validity chain (a), L260-261).
2. Why degree cannot substitute for consistency: "A degree-l cut is a statement about ONE POSITION ... Marginal consistency is a statement ACROSS BLOCKS: it forbids gear a's own phase distribution and the pair (a,b)'s phase-pair distribution from being different objects. Without it the LP can have gear a spread its phase to cover well while the pair block simultaneously pretends a and b are arranged to overlap as little as possible - and no per-position moment inequality detects that" (L173-184). An argument about the LP vehicle; completed.
3. "Under consistency no pair can leave the LP, because it cannot choose a zero-overlap phase pair unless its marginals allow it" (L199-200). Completed.
4. Where the vehicle stops: "The uniform product measure is a GLOBAL distribution, hence a feasible point of the consistent relaxation too - so CONSISTENCY BUYS WIDTH, NOT MACHINES" (L225-227). The line stopped at machine 29 (rung 23 -> 29 REFUTED, L214, L222) with 19 -> 23 UNDECIDED (L213, L216-220).

---

## 3. docs/novel/corridor-eigenvalue-closed-form.md (lines 1-213, whole file)

### a. OBJECTS

1. CORRIDOR PHASE and its chain: "the machine's extreme gaps are carried by a chain whose state is the CORRIDOR PHASE (the slot index mod 35, or mod 385)" (L11-13).
2. `m`: "a product of small gears (m = 35 = 5*7 or m = 385 = 5*7*11)"; `A_q = Z_q minus gear q's two teeth` (L21-22).
3. `E` = "the exposed phase set mod m (E = prod_{q | m} A_q under CRT)"; `e = |E| = prod_{q | m} (q - 2)` (15 for m = 35, 135 for 385); `rho = prod_{q | M, q not | m} (1 - 2/q)` (L24-26).
4. Per-slot opening hazard `h(r) = rho * [r in E]`: "constant on E, zero off it" (L30-31).
5. Phase-of-the-next-opening chain `M = (I - B)^{-1} O` with `B = S D_{1-h}`, `O = S D_h`, `(S D)[r,s] = [s = r+1] d_s` (L33-35).
6. Moebius map `mu(w) = rho w / (1 - (1-rho) w)`, `w_j = e(j/e)`, `lambda_j = mu(w_j)` (L46-47).
7. The spectral circle `|z - c| = R`, `c = (1 - rho)/(2 - rho)`, `R = 1/(2 - rho)`, `c + R = 1` (L55).
8. Resonance period: `360 / arg lambda_2` lags (L62).
9. EXPOSED-STEP LAW `q(n)`: "the distribution of the number of exposed phases mod m that one gap crosses (equivalently, how many steps the walk on E advances)" (L77-79).
10. `d(r)`: "the slot distance from an exposed phase r to the next exposed phase" (L105-106).
11. The residual / deficit: measured `|lambda_2|` minus the closed form (L71-73); "The residual IS the anti-correlation, measured as a single number per machine" (L186-187).

### b. EXACT LAWS

1. EXACT INPUT "(CRT, no measurement)": "every opening has phase in E, and the openings are exactly equidistributed over E - each r in E carries prod_{q not | m} (q-2) of them. So the per-slot opening hazard is EXACTLY h(r) = rho * [r in E]" (L28-31).
2. THEOREM: `lambda^m = lambda^{m-e} [ (1-rho) lambda + rho ]^e`; `lambda = 0` with multiplicity `m - e`, otherwise `lambda_j = mu(w_j)` (L37-47). Status: "PROVED (exact spectrum of the model, one-line determinant)" (L3); "PROVED for the model" (L166).
3. Corollaries "all exact": `lambda_1 = 1`; "THE WHOLE SPECTRUM LIES ON ONE CIRCLE"; `|lambda_2| = rho / |1 - (1-rho) e(1/e)|`, `arg lambda_2 = 360/e + |arg(1 - (1-rho) e(1/e))|` degrees (L49-62). For the model.
4. "THE RESONANCE IS NOT MOD 35 - IT IS MOD 15. The root of unity is an e-th root, e = |A_5||A_7| = 3*5 = 15, not a 35th root" (L64-65). For the model.
5. Model versus machine, table L149-158 (machines 11, 13, 17, 19, 23 at mod 35; 13-23 at mod 385): `d|l2|` +0.0076, +0.0146, +0.0192, +0.0225, +0.0245 (mod 35), +0.0001 to +0.0003 (mod 385). Status: "SCRIPT-VERIFIED as an approximation to the machine, with the residual measured and reported rather than hidden" (L166-167).
6. Circle statement: "the residual | |z - c| - R | over ALL e eigenvalues is at most 0.15 R at mod 35 and 0.10 R at mod 385" (L162-164). Measured.
7. Round-23 identity `lambda_2 = q-hat(1/e) = sum_n q(n) e(n/e)` "TO 1e-5": "|lambda_2| residual 0.000000, 0.000011, 0.000032, 0.000065 and argument residual 0.000, 0.005, 0.009, 0.012 degrees at machines 11/13/17/19 (mod 35), and 0 to 6 decimals at mod 385" (L81-85). Status: "SCRIPT-VERIFIED to 1e-5 (it is exact for a phase-independent step law, which the machine's is not quite)" (L120-122).
8. "A phase-blind chain in the EXPOSED-STEP coordinate is an exact circulant on Z_e, so its eigenvalues are exactly q-hat(j/e)" (L86-87).
9. "Under the independence hypothesis the step law is GEOMETRIC(rho), and sum_n rho(1-rho)^{n-1} w^n = rho w/(1-(1-rho)w) = mu(w). So the round-22 closed form is exactly q-hat with q geometric" (L90-92).
10. Step-law mean: "Its mean is EXACTLY 1/rho at every machine (a CRT identity ...)" (L103-104); "the mean identity is exact" (L124).
11. `q(1) = avg over r in E of prod_{q not | m} c_q(d(r))/(q-2)`, "verified against the exact law to 2.2e-16 at machines 11/13/17/19 (0.777777777778 = 7/9, 0.636363636364, 0.551515151515, 0.486631016043)" (L108-111). Status: "PROVED (CRT) and verified to machine precision" (L122-123).
12. Measured `q(n)/geometric(n)`: "n=1 SUPPRESSED (0.951, 0.919, 0.903, 0.890 at m11/13/17/19 ...) and n=2 ENHANCED (1.494, 1.378, 1.299, 1.247), then a decaying tail" (L112-115). Measured.
13. Two refined models "PRE-REGISTERED in round 23 (a 2-point conditional hazard, and the both-endpoint 3-point interior of the round-20 renewal law) both moved |lambda_2| in the WRONG DIRECTION and made the deficit 50-120% worse" (L96-99). Measured.
14. Resonance period "shortens monotonically with the machine (12.3 -> 7.8 lags measured, 6.8 predicted at y = 41)" (L183-184).

### c. UNEXPLAINED REGULARITIES

1. The residual of the round-22 formula is positive at every machine and grows with a decelerating increment: "+0.0076, +0.0146, +0.0192, +0.0225, +0.0245; increments 70, 46, 33, 20 e-4" (L176-180). Round 23 names its source ("ENTIRELY THE NON-GEOMETRICITY OF THE STEP LAW", L94) but gives no formula for the size or the deceleration.
2. Step-law shape: n=1 suppressed (0.951, 0.919, 0.903, 0.890) and n=2 enhanced (1.494, 1.378, 1.299, 1.247) at m11/13/17/19 (L112-115). Only `q(1)` and the mean are closed-form; the n=2 enhancement and the tail are measured, with the parenthetical "two-point repulsion at the corridor's own step" (L113-114) and no derivation.
3. The 1e-5 residual of `lambda_2 = q-hat(1/e)` grows 0.000000, 0.000011, 0.000032, 0.000065 over machines 11/13/17/19 (L83-84); named "the entire phase-dependence of the step law" (L87-88), not derived.
4. Circle residual "at most 0.15 R at mod 35 and 0.10 R at mod 385" (L162-164): reported, no mechanism.

### d. OWNER'S WORDS

none (the entry was made "on Constructor's R42 request", L6; no words of the human are quoted).

### e. CLOSINGS

1. The deficit as a correlation correction: "Round 23 closed it EXACTLY, and the answer was not a correlation correction - it was the choice of coordinate" (L73-75); "It is not a 2-point, 3-point or higher CRT correlation effect: two refined models built and PRE-REGISTERED in round 23 ... both moved |lambda_2| in the WRONG DIRECTION and made the deficit 50-120% worse" (L96-99). Class (i): the repo's own model runs (`research/lambda2_pair.py`, L118-119); only the 2-point and 3-point models were built, "or higher" is stated without an instance.
2. A fixed "period 8": "it is not a fixed 'period 8' phenomenon" (L184-185). Class (i): "12.3 -> 7.8 lags measured" (L184).
3. The mod-35 reading of the resonance: "THE RESONANCE IS NOT MOD 35 - IT IS MOD 15" (L64). Class (ii): from the theorem in the text (L37-47).
4. The twin route: "Twin prime route: nothing here closes anything - it prices the anti-correlation, it does not bound it." (L200-201). A one-sentence closing with no instance and no citation; nearest class (v).

### f. LOOSE ENDS

1. "Prior-art check: NOT YET CHECKED" (L6-7); "Not yet checked (agent without web access). Terms for the manager: ..." (L205-213).
2. Pre-registered prediction with no outcome recorded here: "machine 29 mod 35 should measure |lambda_2| = 0.862 +- 0.004 and arg = +49.2 +- 0.4 deg. A measured |lambda_2| BELOW the closed form at any machine refutes the direction of the residual" (L180-182).
3. Closed-form predictions at y = 29, 31, 37, 41 (L173-175), "at machines nobody can scan"; untested in the document.
4. "whether it converges (saturating near +0.027) or keeps growing decides whether the corridor chain is asymptotically renewal" (L198-200).
5. "This is a much cheaper handle on the (D) suppression than a joint census: one eigenvalue against one formula." (L187-188). Not taken further here.
6. "THE STEP LAW, PARTLY IN CLOSED FORM" (L103): mean and `q(1)` only; `q(n)` for n >= 2 has no closed form in the document (L112-116).

### g. CONSTRUCTION ARGUMENTS

1. "every opening has phase in E, and the openings are exactly equidistributed over E ... So the per-slot opening hazard is EXACTLY h(r) = rho * [r in E]" (L28-31). Exact (CRT). The exact argument stops at L33: "MODELLING STEP (the only one): slots independent given their phases."
2. "the walk never visits a blocked phase, so the resonance counts EXPOSED phases only. That is why the measured period sits near 8 rather than near 35/2." (L65-67). Completed.
3. "A phase-blind chain in the EXPOSED-STEP coordinate is an exact circulant on Z_e, so its eigenvalues are exactly q-hat(j/e); the 1e-5 residual is the entire phase-dependence of the step law." (L86-88). Stopped at L121-122: "it is exact for a phase-independent step law, which the machine's is not quite".
4. "They failed because they corrected the SLOT-LAG hazard, which double-counts the phase structure the corridor already carries." (L99-101). Stated as the reason; not tested further.
5. "Its mean is EXACTLY 1/rho at every machine (a CRT identity - the geometric model has the right mean, so the deficit is pure shape)." (L103-105). Stopped at the shape: only `q(1)` closed (L105-108); line ends at L200-201, "it prices the anti-correlation, it does not bound it."

---

## 4. docs/novel/corridor-law.md (lines 1-156, whole file)

### a. OBJECTS

1. Padded link: "a killed run whose two kills sit a multiple of q' apart (same tooth of the new gear), which costs a gap of at least q' in the old machine" (L5-7).
2. Slot and gear: "Slot k = the pair (6k-1, 6k+1); gear q >= 5 blocks k iff k = +-(6^{-1}) (mod q) (teeth +-u', u' = round(q/6))" (L13-14).
3. Corridor mod 35: "the 15-residue exposed set E = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33} left twin-eligible by gears 5 and 7" (L14-15).
4. `carrier steps`: "the set of base residues r mod 35 such that r and every partial sum r + offset lie in E" (L15-17).
5. Two adjacent equal padded links of gear q': "occupy openings at r, r + g, r + 2g with g = q' mod 35, i.e. a three-term arithmetic progression inside E" (L20-21).
6. Equal shape (1,1) and unequal shapes (1,2)/(2,1): step lists `[g, g]`, `[g, (2g) % 35]`, `[(2g) % 35, g]` (L33-37).
7. Feasible: "not corridor-obstructed; it does not mean the configuration occurs" (L41-42).

### b. EXACT LAWS

1. `no_chain_of_carrier_empty`: "if the carrier is empty the chain of openings cannot exist anywhere, at any scale" (L17-18). Kernel.
2. `equal_padding_forbidden_classes`: the g < 35 coprime to 35 with `carrier [g, g] = ∅` are `{1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}`; `equal_padding_forbidden_card` = 12 (L23-26). Status: KERNEL-CHECKED, `proofs/TierA.lean`, "kernel `decide`; no `native_decide` in the ledger" (L68-75).
3. `no_adjacent_padded_41 : carrier [41, 41] = ∅` - "at 37->41 (g = 6), r, r+6, r+12 all in E has ZERO solutions" (L30-31, L73). Kernel.
4. `padding_shape_dichotomy : ∀ g < 35, gcd g 35 = 1 → (carrier [g, g] = ∅ ↔ carrier [g, (2g) % 35] ≠ ∅ ∧ carrier [(2g) % 35, g] ≠ ∅)` (L33-34, L76). Kernel.
5. `no_adjacent_equal_padded`: "carrier [q, q] = ∅ implies no two adjacent equal padded links of gear q exist anywhere" (L71-72). Kernel.
6. Completeness "(lateral r17, script-verified)": "a shape with n openings can be blocked by gear q only if q <= 2n, so for n <= 3 openings the mod-35 test IS the entire corridor - these verdicts are complete over ALL moduli, not a mod-35 shadow" (L39-41). (L99 and L151 state the completeness as "n <= 5 openings".)
7. Related shape law: "consecutive padded links separated by j in {0,1} only, feasibility a function of q' mod 210 - is SCRIPT-VERIFIED for every prime to 4000 (lateral r16) but is a separate, weaker-status statement" (L81-83).
8. Related kernel context, `proofs/Corridor.lean`: `exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count` "(294 of the 1225 gap pairs mod 35 are jointly infeasible)", `no_chain_of_forbidden` (L84-86).
9. r16 AP lemma: "no 4 openings in AP with difference q'" (L94-95), named as seeded by this law; status not given in this document.
10. "the r14 padding lemma's spectrum threshold (2q' > F(M)) expires at 37->41" (L55-56).

### c. UNEXPLAINED REGULARITIES

1. The dichotomy: "wherever the equal shape (1,1) is infeasible, both unequal shapes (1,2)/(2,1) are feasible, and vice versa - a perfect complementary split of the 24 classes" (L36-37). Kernel-decided; the document's only account is "the proof is a finite check over 35 residues" (L62). No mechanism given for the complementarity.
2. Exactly half: "12 of the 24 residues mod 35 coprime to 35 forbid the configuration outright" (L9-10). Finite check; no reason given for the count being half.
3. Shape law "padded separations j in {0,1} only" with a `q' mod 210` criterion, zero exceptions "for every prime to 4000" (L81-83, L95); "not kernel-checked" (L112). No mechanism given in this document.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. The r14 padding lemma's spectrum threshold: "It replaced a dying quantitative bound with a permanent residue criterion: the r14 padding lemma's spectrum threshold (2q' > F(M)) expires at 37->41; the corridor law never expires" (L55-57). Class (i): the step 37->41.
2. The smooth supply model: "a smooth supply^2/gaps model predicted ~5 double-padded runs at 37->41 where the corridor forbids the adjacent shape outright (lateral, failed approach 12) - arithmetic selection beats the smooth law" (L58-60). Class (ii): kernel theorem `no_adjacent_padded_41` (L73).
3. Novelty of the technique: "Honest deflation: the proof is a finite check over 35 residues, CRT-factorisable over gears 5 and 7, and entirely elementary. What might be novel is the statement and classification, not any proof technique." (L62-64); "The underlying METHOD (CRT + finite residue check for tuple admissibility) is KNOWN and standard" (L151-152). Class (iii): a label on the technique; the classification itself is kept ("NOVEL AS FAR AS SEARCHED", L149).

### f. LOOSE ENDS

1. "It marks 41->43 as the first step with NO obstruction of any kind (with F monotone), a banked prediction (first double-padded run at 41->43)." (L96-97). No outcome recorded here.
2. "Polignac-type generality: whether the 12/24 classification transfers to general even gap d (the analogous corridor for the pair {0, d}) is open in the corpus" (L110-111).
3. "the shape law's q' mod 210 criterion is verified to 4000 but not kernel-checked" (L111-112).
4. "part of the padded-span control (C)/(E) infrastructure around the open flank bound (D)" (L108-109).
5. "Method template: state a shape as a step list, compute `carrier`, get a machine-free permanent verdict; completeness for n <= 5 openings means mod 35 suffices." (L98-99). The completeness bound is written "n <= 3" at L40 and "n <= 5" at L99 and L151; the document does not reconcile the two.

### g. CONSTRUCTION ARGUMENTS

1. "if the carrier is empty the chain of openings cannot exist anywhere, at any scale" (L17-18): openings must lie in the set left exposed by gears 5 and 7. Completed (kernel `no_chain_of_carrier_empty`).
2. "two adjacent equal padded links of gear q' occupy openings at r, r + g, r + 2g with g = q' mod 35, i.e. a three-term arithmetic progression inside E" (L20-21), hence impossible for 12 classes "by the (5,7) corridor alone, with no input from the machine's gap spectrum" (L9-10). Completed for the 12 classes; for the other 12 it stops at L41-42: "Feasible means not corridor-obstructed; it does not mean the configuration occurs."
3. "a shape with n openings can be blocked by gear q only if q <= 2n, so for n <= 3 openings the mod-35 test IS the entire corridor" (L39-41). Completed (script-verified).
4. "Padded structure is the sole escape from the literal cap (docs/novel/literal-cap.md), so laws capping padded shapes are what keeps merge runs short." (L91-92). Stopped at L96: "It marks 41->43 as the first step with NO obstruction of any kind".

---

## 5. docs/novel/corridor-resonance.md (lines 1-125, whole file)

### a. OBJECTS

1. Big-gap indicator `b_i = [d_i >= a]` for a floor `a` (L8, L20).
2. Lag-j correlation `E[b_0 b_j]/E[b]^2`, "taken in gap-count (lag) units" (L8-10, L20-21).
3. The corridor resonance: large gaps "RECUR at fixed slot distances: multiples of 35 = 5 x 7, the product of the two smallest gears" (L6-8); "corridor phase coherence" (L14-15).
4. Period: "35 divided by the machine's mean gap" in lag units (L9-10, L26).
5. Slot-separation autocorrelation "of big-gap left endpoints, ratio to flat density" (L29-30).
6. Endpoint pinning mod 35: `share_big/share_all` per residue class (L36).
7. INVARIANT CORE `{10, 12, 18}` (L43).
8. The nested chains of the round-21 addendum: state = last gap VALUE; PHASE mod 35; (PHASE mod 35, value); (PHASE mod 385, value) (L83-88).

### b. EXACT LAWS

All "MEASURED (full-period exact counts at machines 19-31 ...). Not derived." (L69-71).

1. Machine 29, floor 10, lag correlations j = 1..15: "0.801 0.684 0.510 0.800 1.112 1.257 1.204 0.995 0.781 0.717 0.848 1.082 1.254 1.250 1.094 - trough 3, peak 6, trough 10, peak 13-14; second cycle amplitude ~ first ... barely damped" (L20-25).
2. "period = 35 / mean_gap in lag units: predicted 8.2 (m19), 7.5 (m23), 7.0 (m29), 6.5 (m31); measured peak positions 8, 7-8, 6-7 [m31 pending same round]" (L26-28).
3. Slot-separation autocorrelation at sep 35 / 70 / 105: m23 (a=8) 3.22 / 3.45 / 2.63; m29 (a=10) 3.64 / 4.37 / 2.94; m31 (a=12) 3.41 / 4.20 / 2.97; "(neighbouring separations 0.17-1.3; sep 70 > sep 35 at every machine)" (L31-35).
4. Endpoint pinning table, m17 to m31 (L37-42); "INVARIANT CORE {10, 12, 18} enriched >= 1.2x at all five machines; companions drift (17 at 17-23, 7 at 23-29, 5 at 31); poorest classes {28, 30, 32, 33} at 0.12-0.46 everywhere" (L43-45).
5. "the indicator process is NOT k-step Markov for k <= 4 (total-variation of the exact conditional-independence factorisation of the 65,536 16-gram counts: 0.151, 0.134, 0.092, 0.080 at k = 1..4, machine 29 floor 10)" (L47-50).
6. "the value-level one-step chain predicts NO deficit at lags 2-5 (0.99-1.04) where the census shows 0.51-0.68" (L50-51).
7. Round-21 addendum, deep-run over-prediction by chain state: last gap value "x48.8 (machine 29, depth 3: 390.6 vs exact 8)" (L83-84); PHASE mod 35 "x3.6" with "amplitude damped ~x2-4" (L85-87); (PHASE mod 35, value) "x1.9"; (PHASE mod 385, value) "x0.86 - within 15% of exact", lag wave "near-exact at lags 2-8 (m29 V-lags 2..7: exact 1.53/0.81/1.05/1.03/1.13/1.28 vs 1.56/0.83/0.86/0.99/1.16/1.26)" (L88-91).
8. "Of the x1400 depth-3 independence deficit, small-gear phase + one gap of value memory carries all but a residual x0.86-x1.9." (L91-92).

### c. UNEXPLAINED REGULARITIES

1. "The exact ties at small machines and their breaking pattern are unexplained." (L45-46): m17 "10,12,17,18 all at 2.42 (exact four-way tie to 2 dp)", m19 "all at 2.13 (exact tie)", m23 "tie-pairs (10,18) and (12,17)" (L37-40).
2. "INVARIANT CORE {10, 12, 18} enriched >= 1.2x at all five machines" (L43): no mechanism given for which classes.
3. "poorest classes {28, 30, 32, 33} at 0.12-0.46 everywhere" (L44-45): no mechanism given.
4. "sep 70 > sep 35 at every machine" (L35): no mechanism given.
5. The wave is "barely damped" over at least three cycles (L24-25, L63-64): "Not derived" (L71).
6. "the SIZE-floor indicator at depths 5-6 keeps memory beyond even (mod 385, value) (x2.2 at m29 depth 5); and every phase chain still over-predicts lag-1 adjacency (the value-level exclusion is not phase)" (L93-95).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. Last-gap state for the transfer matrix: "Constructor's transfer-matrix formulation of p_j cannot use last-gap state; the state must carry corridor phase (mod 35 at least)" (L101-103). Class (i): "state = last gap VALUE (R36 baseline): predicts NO deficit at lags >= 3 (flat 1.00) and over-predicts deep qualifying runs x48.8 (machine 29, depth 3: 390.6 vs exact 8)" (L83-84).
2. k-step Markov description, k <= 4: "the indicator process is NOT k-step Markov for k <= 4" (L47). Class (i): total-variation 0.151, 0.134, 0.092, 0.080 at machine 29 floor 10 (L48-50).

### f. LOOSE ENDS

1. "[m31 pending same round]" (L27-28) for the measured peak position.
2. "The exact ties at small machines and their breaking pattern are unexplained." (L45-46).
3. Derivation: "The natural derivation route (Lateral's exposed-set Fourier factorisation: the machine's spectrum is largest at gear-5/7 frequencies - the golden-gap entry - so density fluctuations at wavelength 35 dominate) is stated as a conjecture only." (L71-75).
4. "Machine 31 not measured (first attempt swept by the memory-pressure process killer at 31%; not relaunched - next-round job)." (L95-97).
5. "the suppression law's lambda may be partly corridor-derivable" (L104-105).
6. The honest residual at depths 5-6 and at lag-1 adjacency (L93-95); nothing in the document picks it up.
7. "Not yet checked (agent without web access). Terms for the manager: ..." (L119-122).
8. Section 5: "Wall V / non-clustering of near-maximal gaps (the resonance says WHERE clustering pressure concentrates: same corridor class, 35k slots apart)" (L112-114).

### g. CONSTRUCTION ARGUMENTS

1. "Constructor's transfer-matrix formulation of p_j cannot use last-gap state; the state must carry corridor phase (mod 35 at least)" (L101-103), resting on the measurement "The memory the process carries is (at least) the corridor phase, not the last gap" (L51-52). Stopped at L93-95: memory "beyond even (mod 385, value)" at depths 5-6, and "every phase chain still over-predicts lag-1 adjacency".
2. The derivation route: "the machine's spectrum is largest at gear-5/7 frequencies ... so density fluctuations at wavelength 35 dominate" (L72-74). Stopped at L74-75: "is stated as a conjecture only."

---

## 6. docs/novel/cov-sat-exact-spectra.md (lines 1-156, whole file)

### a. OBJECTS

1. The phase reduction: "Slot k is blocked by gear q iff k = +-u_q (mod q), u_q = 6^{-1} mod q. Anchoring a window at position 0 and writing a_q = (u_q - k) mod q, gear q blocks exactly {a_q, a_q + s_q} (mod q) with s_q = -2u_q and a_q in Z_q free" (L17-20).
2. Gap-occurrence question: "A gap of exactly v occurs at machine M iff there exist phases (a_q) with positions 1..v-1 covered and 0, v uncovered; a j-gap window of span S with interior openings W likewise" (L20-22).
3. The CNF encoding: "one boolean per (gear, endpoint-valid phase), exactly-one per gear, one coverage clause per interior position; spared-position selectors plus an exactly-(j-1) cardinality constraint for F_j; distance clauses for the qualifying spectrum Q_j; a forced spared position for adjacent pairs" (L22-26).
4. Hole list: the gap values that do not occur below `F(M)`, "the ENDPOINT-SPARED spectrum (which gap values occur, i.e. the hole lists)" (L100-102).
5. Window spectra `F_j` "(max sum of j consecutive gaps)" and qualifying spectra `Q_j` (L103-104).
6. Fuel caps `N_4(37->41)`, `N_4(41->43)`, `k_max` (L34-35); named, not defined in this document.
7. Double-padded run: "word (43, 43) at step 41->43 ... (three openings k, k+43, k+86 sharing one residue mod 43)" (L37-39); "single-gap double padding": gap `86 = 2q'` (L40-41).
8. Exact count by projected model enumeration: "block each found phase vector, re-solve" (L61-62).
9. Loose mode: "chosen Y blocked, rest free - the ladder's own object" (L72).
10. RECORD MULTIPLICITY LADDER: the number of times the maximal gap `F(M)` occurs per period (L83-84).

### b. EXACT LAWS

Document status: "SCRIPT-VERIFIED (finite): research/cov_sat.py" (L114); "Negative answers are solver refutations (UNSAT); the solver is trusted for these" (L124-125).

1. "by CRT every choice of phases is realised by an actual position" (L9-10); "a phase vector (a_q) corresponds by CRT to exactly ONE slot k per period and vice versa, so #{ k in [0,P) : X exposed, Y blocked at k } = # models of the CNF projected to phase vars" (L55-59).
2. "F(41) = 91 with COMPLETE hole list {84, 87, 89} (tail 92..100 all refuted ...)" (L30-33).
3. "N_4(37->41) = 0 and N_4(41->43) = 0 - k_max = 3 at both steps; validated at 31->37 where SAT finds exactly the two known words" (L35-36).
4. "THE FIRST DOUBLE-PADDED RUN: word (43, 43) at step 41->43 realized at witness k = 116,431,845,582"; "also gap 86 = 2q' occurs at machine 41 (single-gap double padding), previously never observed at any censused step" (L37-42).
5. "F_2(37) = 90 exact (period 1.24e12; witness has a gap of 2 adjacent to the maximal gap 88); F_3(37) bounded to [97, 163]" (L43-45).
6. Partial rows: "F(43) >= 103 with 104 refuted (a 5,770 s refutation), tail [105,118] open; F(47) >= 118; F(53) in [136, 145], the top pinned by the independent pruned covering search F(2,53) = 435" (L46-49).
7. "adjacency of two maximal gaps refuted at machines 31, 37, 41 (previous best: y <= 23 by class arithmetic + period scan)" (L50-51).
8. Validation, "all EXACT vs full-period scans": "(8,15)@19: 31; (10,21)@23: 138; (10,21,10)@29: 4 with all four r17 addresses reproduced; (21,10,21)@29: 0; gap counts hist_23[29] = 6, holes 24@19, 24@23: 0; supply(29,31) = 2090 ...; loose mode ... 4/4 vs direct scan at machine 13" (L68-73).
9. Op-count: "(10,21,10)@29 exact count = 4 at 9,204 solver propagations vs inclusion-exclusion 2^38 terms x ~9 gears = 2.5e12 ops" (L75-77).
10. "machine 41 has EXACTLY 4 double-padded (43,43) adjacent pairs per period" with four witnesses (L80-82).
11. "RECORD MULTIPLICITY LADDER: the maximal gap F(M) occurs exactly 4, 2, 4, 2, 4 times per period at machines 23, 29, 31, 37, 41" (L83-84).
12. Validation against scans: "all 8 full-period-scanned machines (11..37) - F and the COMPLETE hole lists reproduced exactly (machine 37: 13 holes ...); machine 23 F_2..F_6 = 39, 50, 58, 65, 77 and machine 29 F_2..F_6 = 55, 65, 70, 85, 90 all exact, with witness addresses matching the round-17 census maximisers" (L116-122).
13. "Exact counting cost scales with the COUNT, not with 2^|Y|." (L92).

### c. UNEXPLAINED REGULARITIES

1. The record multiplicity alternates "4, 2, 4, 2, 4 times per period at machines 23, 29, 31, 37, 41" (L83-84); "The extreme population is O(1) per period while the period grows 6 orders of magnitude - the exact-count form of Wall V's non-clustering" (L86-89). No mechanism given.
2. "m37 witness 1,145,973,108,145 sits two slots after the F_2(37) witness" (L85-86); the `F_2(37)` witness "has a gap of 2 adjacent to the maximal gap 88" (L43-44). Reported, no mechanism.
3. "machine 41 has EXACTLY 4 double-padded (43,43) adjacent pairs per period" (L80-81). Count only.
4. `F(41)`'s hole list is exactly `{84, 87, 89}` (L30); machine 37 has 13 holes (L117). No mechanism for which values are holes.
5. "adjacency of two maximal gaps refuted at machines 31, 37, 41" (and `y <= 23` before, L50-51): zero occurrences at every machine decided, no mechanism given in this document.
6. "F(41) independently equals the merge-law record measured by the full-period machine-37 padding census - two disjoint methods agreeing" (L31-33).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. Adjacency of two maximal gaps: "refuted at machines 31, 37, 41" (L50). Class (ii): exhaustive UNSAT refutation inside the repo (solver-trusted, L124-125); per-machine, not for every machine.
2. A fourth fuel level at 37->41 and 41->43: "N_4(37->41) = 0 and N_4(41->43) = 0" (L35). Class (ii), same kind (UNSAT at full period).

### f. LOOSE ENDS

1. "F_3(37) bounded to [97, 163] with the descent checkpointed (each refutation ~15 min)" (L44-45); "(F_3(37) <= F + q' = 129 is the live one)" (L135). Not settled in the document.
2. "F(43) >= 103 with 104 refuted ..., tail [105,118] open; F(47) >= 118; F(53) in [136, 145]" (L46-49).
3. "A kernel-checkable route exists (Formalist: a finite CRT enumeration per refuted v), not yet taken." (L125-126).
4. "the first double-padded run question at 41->43 becomes attackable structurally" (L135-136).
5. "Honest limit: abundant patterns (counts >~ 1e5) stay out of enumeration reach; there the ladder's truncated-IE bounds remain the instrument." (L90-91).
6. "Polignac per-difference analogues (the same encoding with the difference's gcd classes)" (L146-148).
7. "Not yet checked (agent without web access). Terms for the manager: ..."; "SAT for covering systems (Cummings et al.?)" (L152-156).

### g. CONSTRUCTION ARGUMENTS

1. "each gear blocks two residue classes at a fixed separation with one free phase, and that by CRT every choice of phases is realised by an actual position" (L8-10), so every occurrence question is a finite CNF over phases. Completed as a method. Stopped at L124-126 (negatives rest on the solver; the kernel route is "not yet taken") and L90-91 (abundant patterns out of reach).
2. "a phase vector (a_q) corresponds by CRT to exactly ONE slot k per period and vice versa" (L55-56), so model counts are occurrence counts. Completed.

---

## 7. docs/novel/cover-half-counter-ladder.md (lines 1-188, whole file)

### a. OBJECTS

1. The split (R91): "(A) a per-letter residual and (B) `L(M)` bounded" (L10-11).
2. `L(M)`: "the length of the longest REALISED legal word - a run of consecutive gaps of `M` whose residues mod `q'` lie in `{0, +d, -d}` (`d = 2 * 6^{-1} mod q'`) with the nonzero classes alternating" (L11-13).
3. `D_{q'} - 1`: "In the anchor-2,3,5 language (anchor-235.md section 9f) the same object is `D_{q'} - 1`, one less than the longest run of consecutive lower openings whose residues mod `q'` sit in one two-class set `{r, r+d}`" (L13-16).
4. R43's pruned inclusion-exclusion counter: `N(w) = sum_{T subset Y} (-1)^|T| prod_g c_g(X u T)` (L18-19).
5. Realised word, exposure half, cover half: "A legal word is realised when some slot of the machine has the word's `m+1` prefix-sum points open AND every slot strictly between them blocked" (L22-23); first half "the points are open", second half "everything between is blocked" (L23-25).
6. `Lambda`: "the legal alphabet (residue-legal values `<= F(M)`, with or without the realised-value filter)" (L34-35).
7. `A_m`: "abstract T3-legal words over Lambda" (L37).
8. `S_m`: "those surviving phase saturation at EVERY gear of M - equivalently, by CRT, those whose prefix-sum set X has a slot with all m+1 points open - equivalently the depth-0 term E_0(w) = prod_g c_g(X) of R43's counter is >= 1 (the EXPOSURE half)" (L38-41).
9. `S_m^(s)`: "those whose depth-s Bonferroni upper bound E_s(w) = sum_{|T| <= s} (-1)^|T| N(X u T) (s even) is still >= 1" (L42-43).
10. `D_m`: "the REALISED words, N(w) > 0 (the COVER half). D_m > 0 iff L(M) >= m" (L44).
11. `EXPCAP(M) = max{ m : S_m > 0 }` "(the exposure cap on L)"; `CORRCAP` = "the same at gears {5,7} only (R75's object)" (L48-49).
12. Residue-run patterns: "point sets whose consecutive differences are `0` or `+-d mod q'`, alternating" (L51-53).
13. `p` padded letters, `l_a`, `l_b` letters of the two nonzero classes (L68).
14. `f_legal`: "the fraction of gaps that are legal letters (from the counted census)" (L110-111).

### b. EXACT LAWS

1. The ladder inequality: `A_m >= S_m = S_m^(0) >= S_m^(2) >= S_m^(4) >= ... >= D_m` (L46).
2. THEOREM 1.2: "A word of length `m` survives phase saturation at `M` iff it survives at the sub-machine `{g in M : g <= 2m+2}`. Hence `S_m(M)` and `EXPCAP(M)` depend on `M` only through the gears below `2m+3` and the alphabet `Lambda(M)`." (L57-59). Status: "PROVED, asserted at every cell" (L150); "Asserted numerically at every `(M, m)` with `m <= EXPCAP(M)+1` at m11..m53" (L63-64).
3. Closed form `A_m = sum_{k=0}^{m} C(m,k) p^k T(m-k)`, `T(0) = 1`, `T(n) = l_a^{ceil(n/2)} l_b^{floor(n/2)} + l_b^{ceil(n/2)} l_a^{floor(n/2)}` (L70-71). Status: "PROVED, asserted vs enumeration `m <= 6`" at every machine m11..m53 (L73, L151).
4. The measured ladder m11..m53 (table L82-94): `L`, `CORRCAP(5,7)`, `EXPCAP`, `S_m`, some `D_m`. Status: "SCRIPT-VERIFIED, exact (DFS over T3 words with per-gear bitmasks; CORRCAP reproduces R75 at all nine cells)" (L152).
5. "`EXPCAP - L` is not bounded along the ladder (16, 11, 8, 18 at m37, m41, m43, m53 against 0..2 below)" (L100-101). Measured.
6. "Fixed-depth Bonferroni adds nothing. At every exposure survivor of every length at m19..m31 (and `m <= 3` at m37), the depth-2 and depth-4 upper bounds ... are `>= 1`: `S^(2)_m = S^(4)_m = S_m` at all 21 cells." (L104-106). Status: "SCRIPT-VERIFIED, 21 cells, exact integers" (L153).
7. "`min E_0/N` over realised words is 6..16 at `m = 1`, 845..10,742 at `m = 2`, 145,158 (m29) and 312,151 (m31) at `m = 3`, 4,344,055 (m37, `m = 2`) - growing in both `m` and `M`" (L107-109). Measured.
8. "The first-moment threshold (observation): ... the `m` at which `N f_legal^m < 1` is 4, 5, 6, 6, 6 at m19..m37 against `L = 2, 1, 3, 3, 2`." (L110-112).
9. `E_0(w) >= prod_{g > 2m+2} (g - 2m - 2)` "for every exposure survivor" (L118-119).
10. The verdict of 1.5: "No fixed-depth truncation of the counter, and no exposure-only argument, bounds `L(M)` uniformly in `M`." (L116-117). Status: "PROVED for fixed-depth truncations given the measured `EXPCAP` growth; 'no counter of any kind' is JUDGMENT, NOT RESULT" (L155).
11. `D_m` at m11..m37: "SCRIPT-VERIFIED from the counted census (exact, cyclic, gated)" (L154).
12. Cited: "Mechanic measured `D_g = A_kill` at seven rungs and R89 proves `A_kill = L + 1`" (L16-17).

### c. UNEXPLAINED REGULARITIES

1. "the exposure half's own cap on `L` ... grows with the machine while `L` does not" (L29-30): `L` is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at m11..m53 (table L83-94). No mechanism is given for `L` staying small.
2. "The exposure half over-caps `L` by an amount that is arithmetic-selected: at m47 it is exact to one (`CORRCAP = 5`, `L = 4`), at m53 the corridor is infinite and only gears 11 and above cap it, at 21." (L101-103). `EXPCAP - L` = 0, 0, 0, 2, 1, 0, 2, 16, 11, 8, 1, 18 (table); "arithmetic-selected" is the only account given.
3. First-moment threshold 4, 5, 6, 6, 6 against `L = 2, 1, 3, 3, 2` (L110-112), marked "(observation)".
4. `min E_0/N` "growing in both `m` and `M`" (L107-109): measured ratios, no formula.

### d. OWNER'S WORDS

none (the "anchor-2,3,5 language" at L13-14 is a pointer to `anchor-235.md` section 9f; nothing is quoted).

### e. CLOSINGS

1. Fixed-depth counters and exposure-only arguments as a bound on `L`: "THE VERDICT - a gated negative. No fixed-depth truncation of the counter, and no exposure-only argument, bounds `L(M)` uniformly in `M`." (L114-117); "(B) - `L(M)` bounded - cannot be supplied by the exposure half or by any bounded-depth inclusion-exclusion" (L161-162). Class (i) for the measured part: "`S^(2)_m = S^(4)_m = S_m` at all 21 cells" (L106) and "`EXPCAP(M)`, which is 16-18 above `L` at m37 and m53" (L123). The general statement rests on the argument at L117-121 and carries the status "PROVED for fixed-depth truncations given the measured `EXPCAP` growth; 'no counter of any kind' is JUDGMENT, NOT RESULT" (L155).
2. The corridor-only cap (R75's `CORRCAP`) as a cap on `L`: table values 25 at m37 and m41 against `L = 2`, "INF" at m53 (L90-94); "at m53 the corridor is infinite" (L102-103). Class (i).

### f. LOOSE ENDS

1. "the derivation needs a statement about the cover half at full depth or a different object entirely" (L162-163).
2. "For Mechanic's residue-run form of `L`: the exposure survivors `S_m` are the candidate residue-run patterns; a run statistic on the lower period measures `D_m` directly, and the two meet in the middle exactly as `D_g` and `A_kill` did in round 29." (L164-166). Not carried further here.
3. "'no counter of any kind' is JUDGMENT, NOT RESULT" (L155).
4. The first-moment threshold, marked "(observation)" (L110-112); nothing later in the document uses it.
5. Section 5: "Boundedness of `A_kill = L + 1` (open); requirement (D) and the tolerance route (R14/R26); Jacobsthal-type extremal problems for the two-dimensional sieve; the cost of exact zero certificates for residue-run patterns (`2^{|Y|}`, R43)" (L174-176).
6. "Not yet checked (this lane has no web access). Search terms for the manager: ..." (L182-185); header L3-4 "nothing is announced as new until section 6 carries a dated prior-art verdict".

### g. CONSTRUCTION ARGUMENTS

1. The exposure half is decided by small gears: "a gear `g` has `g` translates and the `m+1` points of `X` forbid at most `2(m+1)` of them (two teeth each), so for `g > 2(m+1)` some translate always fits" (L61-62). Completed (PROVED, L150).
2. "The first half ('the points are open') is decided by the small gears alone and is what phase saturation tests; the second half ('everything between is blocked') is what makes the word rare. A counter that truncates inclusion-exclusion at a fixed depth sees the first half exactly and the second half hardly at all" (L23-27).
3. Why a fixed depth cannot reach zero: "The term that grows is the depth-0 count `E_0(w) = prod_g c_g(X)`: it is the number of slots with the pattern's points open, a `P`-scale number ..., and the higher Bonferroni terms are `P`-scale corrections of bounded ratio to it, so `E_s(w) < 1` cannot happen at a fixed `s` until `E_0(w)` itself is `O(1)` - i.e. until the exposure half already kills the word." (L117-121). The line stopped at L123-127: "A uniform bound on `L` therefore needs the cover half at FULL depth (`2^{|Y|}` per word, R43's cost curve), applied to a set of `S_m` words that is itself unbounded in `M`. ... the cover half is not merely where the bound lives, it is where ALL of it lives."

---

## 8. docs/novel/covering-hierarchy-exactness.md (lines 1-126, whole file)

### a. OBJECTS

1. The covering CSP: "slot position i of a candidate run is covered by gear q iff i = c_q +- u_q (mod q) with one free offset c_q per gear (u_q = 6^{-1} mod q), and by CRT F(M) = 1 + max{ L : [0, L) coverable }" (L11-14).
2. LEVEL 1 "(fractional cover): one distribution per gear" (L19).
3. LEVEL 2 "SA2" "(pairwise / Sherali-Adams)": "a pseudo-moment matrix Y over the offset literals (q, c), with Y[a,a] = Y[0,a], per-gear exactly-one, full marginalisation ..., and CONDITIONAL covering ... slacks t >= 0 marginalising like moments. Objective V(L) = min sum_i t[i,0]. V(L) > 0 proves RUN(L) impossible, hence F(M) <= L. Matrix size 1 + sum_q q (73 at machine 19, 193 at 37)" (L20-26).
4. LEVEL 2 + PSD "SDP2": "additionally Y >= 0, imposed soundly by eigenvector cutting planes v'Yv >= 0" (L27-28).
5. Soundness anchor `V(F-1) = 0`; `L*(y) = min{L : V(L) > 0}`, so `F <= L*` (L30-31).
6. Exactness margin `V(F)` (L59-60).
7. The machine-free max-plus system `MF_m` with its "EXACT LP formulation (longest-path LP = Kleene closure ...)" (L99-101).

### b. EXACT LAWS

1. "(a) EXACTNESS THROUGH MACHINE 17. L* = F exactly at machines 11, 13, 17 (7, 11, 18). The pairwise LP - no PSD needed - COMPUTES the Jacobsthal-type maximum of these gear systems." Certified by "exact rational dual certificates verified in integer arithmetic" (L35-38).
2. "(b) THE BREAK AT MACHINE 19 ... L*(19) = 27 against F(19) = 25: V(25) = V(26) = 0." (L40-41). Status: "The SA2 verdicts V = 0 are LP-feasibility statements (solver-exact to 1e-15 residuals)" (L51-52).
3. PSD does not repair it: "at L = 26 the cutting-plane loop CONVERGES to a V = 0 solution whose moment matrix is PSD (min eig -1.2e-14 after 39 cuts) ... and at L = 25 it stalls (187 cuts, V = 0 throughout)" (L42-45). Status: "the L = 26 SDP-feasibility is numerical (a converged interior point, not an exact rational PSD completion); the L = 25 stall is measured" (L50-51).
4. "every certificate of F(19) <= 26 must use THREE-gear (arity-3) information; no pairwise-consistent reasoning, linear or semidefinite, suffices" (L47-48). Status as items 2-3 (LP part solver-exact, SDP part numerical).
5. "(c) VACUITY GROWTH. L*/F = 1.000, 1.000, 1.000, 1.080, 1.647, >= 1.721 at machines 11..29 (m23: L* = 56 vs 34; m29: V = 0 at every tested L <= 73, so L* >= 74; run terminated at its 5400 s cap)" (L54-56).
6. "The exactness margin V(F) collapses smoothly first: 5/6, 1, 0.169, 0, ... at 11/13/17/19" (L59-60).
7. "Soundness of V(L) > 0 => F <= L: PROVED (one paragraph ...)"; "Anchored by assert V(F-1) = 0 at every machine 11..23 and by the brute-force identity maxrun + 1 = F at machines 11..19" (L77-80).
8. Exact rational dual certificates: "m11, L=7 : bound 479/1152 > 0; m13, L=11: bound 1041/2081 > 0; m17, L=18: bound 1673/19767 > 0; m19, L=27: bound 2927/270613 > 0; m23, L=56: bound 3427/746861 > 0"; "Every positive number above was re-derived in a clean process on 2026-08-28" (L85-89).
9. "LP1 (level 1): dies exactly at sigma(y) = sum 1/q >= 1/2, i.e. from machine 13 on - the same threshold as round 23's T2 Mertens no-go ... (Its m11 value L* = 8 is numerical only; the uniform-weights exact certificate fails there.)" (L92-94).
10. `MF_m`: "12/12 steps integer-equal, so every convex relaxation of it - every Lasserre level, every SDP - returns exactly the closure value: the machine-free gap is 100% edge-set (support), 0% relaxation gap" (L100-103).

### c. UNEXPLAINED REGULARITIES

1. Exactness of the pairwise LP at machines 11, 13, 17: "The exactness itself is surprising: a polynomial-size LP computing h(P(17)-ish) exactly is not implied by anything we know" (L68-69). No mechanism given.
2. The exactness margin `V(F)` = 5/6, 1, 0.169 (54752/323401 numerical), 0 at 11/13/17/19 (L59-60, L125-126): "Its collapse to 0 between 17 and 19 is the mechanism's shadow" (L126); no closed form.
3. "The pairwise hierarchy goes vacuous at the same drift-not-infeasibility rate as the round-23 potential arity ladder (1.11x, 1.63x, 2.06x) and the LP-duality thread's degree law - a THIRD independent certificate family exhibiting the project's arity law" (L56-59). Three families measured to fail along the same axis; no derivation of the common rate.

### d. OWNER'S WORDS

none quoted. The document answers "the brief": "THE BRIEF'S ANSWER: there is no small arity-independent convex statement bounding osc(h)." (L98-99); the brief is not attributed to the human and its wording is not quoted.

### e. CLOSINGS

1. Pairwise-consistent convex reasoning for `F(19)`: "no pairwise-consistent reasoning, linear or semidefinite, suffices" (L48). Class (i): "V(25) = V(26) = 0" at machine 19 (L41); the semidefinite half is "numerical, flagged" (L44, L50-51).
2. A small arity-independent convex statement: "THE BRIEF'S ANSWER: there is no small arity-independent convex statement bounding osc(h)" (L98-99); "Convexity is not the missing ingredient anywhere in the machine-free story; arity is." (L103-104). Class (i): the measured `L*/F` ladder (L54-56) and the 12/12 integer-equal `MF_m` steps (L100-102); stated generally without a proof for every machine.
3. Level 1: "dies exactly at sigma(y) = sum 1/q >= 1/2, i.e. from machine 13 on" (L92-93). Class (ii): threshold argument inside the repo, tied to "round 23's T2 Mertens no-go".
4. All fixed-arity certificate routes to (D): "The three certificate families (potentials, covering duals, moment hierarchies) now fail along the same axis, each measured. Any route to (D) must grow arity with the machine or import realised-tuple (machine) facts" (L105-107). Class (i) by the three measured families; the "any route" generalisation has no proof cited.

### f. LOOSE ENDS

1. "The construct that would make the L = 26 verdict exact: rational PSD completion / facial reduction of the converged point." (L90-91). Not built.
2. "m29: V = 0 at every tested L <= 73, so L* >= 74; run terminated at its 5400 s cap" (L55-56). `L*(29)` not determined.
3. Prior art: "2026-08-28: NOT YET CHECKED - the session's web-search budget was exhausted before the check could run; manager to run the check" (L112-113).
4. "Does partial level 3 (triple moments on selected gear triples) certify L = 25 at m19, and WHICH triple is the obstruction? (Named construct, not built this round.)" (L121-122).
5. "Is there a hierarchy-exactness law: level r exact until some threshold y_r, with y_2 between 17 and 19? Level-3 exactness death would need m19+ level-3 runs." (L123-124).
6. "Does the exactness margin V(F) admit a closed form at 11/13/17 (5/6, 1, 54752/323401 numerical)?" (L125-126).

### g. CONSTRUCTION ARGUMENTS

1. "slot position i of a candidate run is covered by gear q iff i = c_q +- u_q (mod q) with one free offset c_q per gear ..., and by CRT F(M) = 1 + max{ L : [0, L) coverable }. No period, no scan, no machine input beyond the prime list." (L11-16). Completed.
2. Soundness: "a genuine covering assignment induces a feasible point with t = 0; monotone; RUN feasibility downward closed" (L77-78). Completed (PROVED).
3. "every certificate of F(19) <= 26 must use THREE-gear (arity-3) information" (L47). Stopped at L50-52 (the SDP half is numerical) and L121-122 ("WHICH triple is the obstruction? (Named construct, not built this round.)").
4. "Any route to (D) must grow arity with the machine or import realised-tuple (machine) facts - consistent with Constructor's CEGAR sizing (6,395 facts at 29->31)." (L106-108). The line stops at this sentence.

---

## 9. docs/novel/covering-lp-certificates.md (lines 1-529, whole file)

### a. OBJECTS

1. The exact covering IP: "For gears q with tooth sets T_q = {u_q, -u_q}: width W is coverable iff there exist phases r_q in Z_q with, for every i in [0, W), some q having (r_q + i) mod q in T_q. Coverable(W) iff W <= F(M) - 1." (L33-35).
2. Level-1 LP: "Fractional phases z_{q,r} >= 0, sum_r z_{q,r} = 1, coverage constraint sum_q [z_{q,(u-i) mod q} + z_{q,(-u-i) mod q}] >= 1 per position" (L37-38).
3. Level-2 LP with the KOUNIAS CUT: "Add one joint distribution per gear PAIR and the KOUNIAS CUT ...: for every distinguished gear k, 1{covered} <= sum_j 1{A_j} - sum_{j != k} 1{A_j and A_k}" (L40-44).
4. Dual (Farkas) certificate: "finite lists of rational weights whose verification is pure linear arithmetic and which prove 'no window of width W is fully covered', i.e. F(M) <= W - with no period scan" (L29-31).
5. `W*` and integrality gap `W*/F` per machine (L55-72).
6. A (D) step and its budget: "A certificate at machine M+q' of width W = F(M) + q' proves the (D) step F(M+q') <= F(M) + q' outright, with no period of M+q' built" (L80-81).
7. Pair visibility: "q_a q_b > 4W => the pair is INVISIBLE to the level-2 LP" (L124).
8. The STAR case of marginal consistency (`k = 5`): `sum y < max over PHASE TUPLES of [ S_5(r5) + sum_j (S_j(rj) - P_j(r5,rj)) ]` (L248-251).
9. Consistency potential `nu`: "one rational per (block, sub-tuple), which shifts each column's weight before the per-block maximum is taken" (L276-278).
10. Costello-Watts objects, "in their notation": `phi(b,m,k)`, `phi_min(m,k)`, `h(k)`, the dilation lemma, the correction `E` (L339-366).
11. Self-similar pair restriction: "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a - c)/d each of them, seen by the gears below q_i, is again a TWO-TEETH MACHINE - gear q keeps a symmetric tooth pair {s_q +- v_q} with half-width v_q = (6 q_i q_j)^{-1} mod q determined and centre s_q free" (L376-380).
12. The RESTRICTED (case-split) species: "holding the phases of the smallest gears and certifying every case separately" (L443-445).
13. `pos`: "a LITERAL LIST in the Lean file", with `gb5 w (pos t) = false` for every `t` (L462-464).
14. The recursion row `frow`: "carries a coefficient `n_ab` per gear pair, defined in the LP thread's code as a MAX-COVER over the phases of the gears below `a`" (L477-479).
15. Base cut: "The coverage row is `sum_q [q blocks i] >= 1`, which is exactly the hypothesis 'the window is fully blocked'" (L470-471).

### b. EXACT LAWS

1. Kernel, machine 19: `CoveringCert.F19_le_37` and `CoveringCert.D_17_19_lp`: "`F(19) <= 37 = F(17) + 19`, axiom footprint the standard three, `cert_signs` on NO axioms" (L3-5; `proofs/CoveringCert.lean`, "zero sorries, no `native_decide`", L223-224).
2. "Because CRT realises every combination of per-gear phases, choosing the window's position IS choosing one phase per gear - so F(M) - 1 = the largest W for which the phase-covering integer program is feasible, EXACTLY (not a model)" (L25-28). Asserted: "IP width = F - 1 at machines 7..19 (period sieve)" (L200-201).
3. The Kounias cut "is a POINTWISE identity of 0/1 indicators (brute-verified over all patterns on <= 6 events)" (L41-42).
4. Result 1: "Uniform fractional phases give coverage exactly sum_q 2/q at every position of every width; sum 2/q >= 1 from machine 13 (5112/5005) onward, so the level-1 LP is feasible at EVERY width ... At machine 11 (sum = 334/385 < 1) the threshold is finite: W* = 8 exactly, so F(11) <= 8 by LP duality alone (true 7)." (L48-53).
5. Result 2, Kounias-family thresholds, "both endpoints exact": machine 11 `W* = 8` (F 7); 13: 21 (F 11); 17: 31 (F 18); 19: 37 (F 25); 23: 90 (F 34, "SOLVER-discovered + exact Farkas only") (L55-75). Round-24 relabelling: "the sharp block-independent degree-2 threshold at machine 17 is W* = 30 ...; at machine 19 it is 35 or 36 (34 feasible with completion exhibited, 36 infeasible exactly)" (L61-65).
6. Result 3, round-22 (D) table: 7->11 PROVED; 11->13 "missed by 1"; 13->17 "missed by 3"; 17->19 "(D) PROVED, EXACTLY TIGHT"; 19->23 "missed" (L83-88). "F(19) <= 37 = F(17) + 19 from 37 nonnegative rationals ... Verification cost 1,480 rational operations against a 1,616,615-slot period scan (1,092x fewer operations)" (L90-94).
7. Round-23 consistent degree-2 certificates: 7->11 `9 < 10`; 11->13 `660/37 < 664/37`; 13->17 `2533/96 < 5081/192`; 17->19 `258513/8192 < 64637/2048` (L103-107). SCRIPT-VERIFIED exact.
8. Result 4, pair-visibility theorem: `q_a q_b > 4W` implies invisibility; "Asserted exhaustively"; "at W = F the level-2 LP sees 0 of 6 pairs at machine 13, 1 of 10 at 17, 3 of 15 at 19, 6 of 21 at 23" (L116-128). "The theorem is true exactly as stated" (L132).
9. Result 5, closed-form corollary: "if for some gear k: sum_q 2*ceil(W/q) - 4*sum_{j != k} floor(W/(q_j q_k)) < W then F(M) <= W. Values: F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 285" (L142-151).
10. Result 6, the ceiling: "NO degree-2 inequality of any kind can certify anything from machine 29 on ... Degree 1 dies at 13, degree 2 at 29, degree 3 at >= 151. The degree a certificate must carry grows like 2*S1(y) ~ 4 log log y." (L160-164; details in `moment-degree-ceiling.md`).
11. Three facts from the kernel check of the machine-19 certificate (L227-238): "SUPPORTED ON A SINGLE DISTINGUISHED GEAR" (all 37 weights on rows `(i, 5)`; 6 single-gear maxima, 5 phase-pair minima; `(7,11)` and `(7,13)` get weight 0); "IT IS A PALINDROME - `y_i = y_{36-i}` exactly"; scaled to integers "denominator 1101 ... `12489 < 9757 + 2749`, margin 17 out of 12489 (0.14%)".
12. Second kernel check, `proofs/CoveringCert2.lean` (`D_11_13_lp` / `D_13_17_lp` / `lp_ladder`), star form: 11->13 width 20, "20 integers, EIGHTEEN 1s", sum 22, max over tuples 21, margin 1; 13->17 width 28, "28 integers, all in [2,5]", 94, 92, margin 2; 17->19: 9757, 9740, margin 17 (L240-258). "Both new vectors are palindromes again. So the vehicle now proves THREE CONSECUTIVE (D) RUNGS in the kernel" (L261-262).
13. Kernel cost: "the 72 single-phase and 335 phase-pair evaluations of a 37-term sum are 11 `decide +kernel` declarations that elaborate in seconds" (L266-268).
14. Consistent certificate form `theorem cert : sum_S (max over the phase tuples of S of a_j) < sum_r y_r * (1 - lam^r_0) := by decide` (L280-284); "Smallest instance: machine 11, 26 integers, 464 rational operations, proving F(11) <= 16 = F(7) + 11. Machine 13: 106 integers over denominator 37, 2,868 operations, proving the rung the (D) ladder records as TIGHT (margin 0)." (L286-288).
15. Costello-Watts transfer, "Measured, not asserted (`research/cw_transfer.py`, end-to-end soundness checked against brute force over whole periods): the transferred bound proves F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322 - ... 3.2x to 7.5x above the true F" (L387-391).
16. Self-similarity law (object a.11): "Asserted term by term" (L382).
17. "For weights 4/(q_i q_j) the maximum spanning tree is the star at the smallest gear, so Hunter-Worsley collapses to Kounias with k = 5 here." (L411-412).
18. Round 27, KERNEL-CHECKED (`proofs/CaseSplit.lean`, `proofs/CaseCert23*.lean`): `theorem CaseCert23.D_19_23_case (n : ℕ) : Machine23.g23 n ≤ 25 + 23`, with `CaseCert23.F_le : Machine23.g23 n ≤ 48` and `CaseCert23.no_run : 1 ≤ p → ∃ i < 48, Machine23.Exposed23 (p + i)`. "No census hypothesis, no period, no `native_decide`; the inputs are the seven primes 5..23 and 574 small integers per case." (L432-454).
19. LOWEST-BLOCKER LEMMA: "If position x is blocked by at least one free gear, then 1 + #{(a,b) : a < b, both block x, no gear below a blocks x} = #{a : a blocks x}"; summed, `sum_a |A_a| >= |pos| + sum_{a<b} n_ab`. In Lean `CaseSplit.lowest6`, `lowest7`, "NO AXIOMS AT ALL" (L482-492).
20. "THE CUTS ARE NEVER USED. All 75 certified cases of rungs 19->23, 23->29 and 29->31 have every coverage row equal to the base cut" (L496-498); `rows_all_base_cut` "asserted for all 75 cases" (L468-469). Zero exceptions in 75 cases.
21. "THE RECURSION ROW IS 96% A KOUNIAS ROW AT THE SMALLEST FREE GEAR. At 29->31, `n_ab = 0` for 52,173 of the 54,145 gear-index-1 columns" (L501-503).
22. Cost table: 19->23: 5 cases, 6 free gears, |pos| 28-29, 574 numerals/case, ~55 s/case; 29->31: 35 cases, 7 free gears, |pos| 30-33, 978 numerals/case, 4m10 solo; "the 35-case rung built in 47 MINUTES WALL" (L511-516).

### c. UNEXPLAINED REGULARITIES

1. The star-form certificate at 11->13 is "20 integers, EIGHTEEN 1s", margin 1; at 13->17 "28 integers, all in [2,5]", margin 2 (L256-257). No mechanism given for these shapes.
2. The consistent certificates' "weights snap to ONE COMMON DENOMINATOR" (L274); machine 13 denominator 37 (L287); machine-19 certificate denominator 1101 (L236); case certificates "denominators <= 5 bits" (L521-522). No mechanism given.
3. Round 22's `W*` at 17->19 equals the budget exactly: "(D) PROVED, EXACTLY TIGHT" (37 = 37, L87); margin "17 out of 12489 (0.14%)" (L238). No mechanism given (later relabelled "a Kounias-family statement", L66).
4. "THE CUTS ARE NEVER USED" in all 75 cases at three rungs (L496-500): "The certifying power at these widths is entirely in the recursion row plus the pairwise consistency links"; no reason given why separation adds nothing.
5. All star-form and machine-19 dual vectors are palindromes (L234-235, L261). The document attributes it to "the machine's mirror symmetry `k -> -k` appearing in the dual" (L235); stated, not derived.
6. Machine 13's rung is one "the (D) ladder records as TIGHT (margin 0)" (L288).

### d. OWNER'S WORDS

1. "Established round 21 (human matrix directive: "try different matrix shapes and operations")" (L11-13). Followed through: the round-21 origin is `research/matrix_shapes.py` SHAPE 2 (L8-9, L196-197), from which the level-1 / level-2 covering LP came; "pushed to depth round 22 (LP-duality dedicated explorer)" (L13). What happened: the vehicle reached the kernel - `F(19) <= 37` (L3-5), "THREE CONSECUTIVE (D) RUNGS in the kernel" (L262), and the case-split rung `D_19_23_case` (L449) - and was found to have a ceiling at machine 29 for the unrestricted degree-2 form (L160-162).

### e. CLOSINGS

1. Level 1: "LEVEL-1 = THE DENSITY BOUND, AND ITS INTEGRALITY GAP IS INFINITE FROM MACHINE 13 ON" (L48-49). Class (ii): the uniform fractional point with `sum 2/q >= 1` (5112/5005 at machine 13), shown in the text (L49-52).
2. Every degree-2 relaxation from machine 29: "NO degree-2 inequality of any kind can certify anything from machine 29 on" (L160-162). Class (ii), citing `moment-degree-ceiling.md`.
3. Round 22's reading of pair invisibility: "the READING round 22 gave it was wrong. Pair invisibility is an ARTEFACT OF THE MISSING MARGINAL CONSISTENCY, not a property of the machine" (L133-135). Closed by argument plus the consistent certificates at 11->13 and 13->17 (L137-138); class (i).
4. Round 22's next construct: "SUPERSEDED, and worth recording as a wrong prediction: round 22 named 'build the sharp degree-3 cut' as the next construct ... Round 23 measured degree 3 AND degree 4 at machine 13 and both fail where consistency succeeds, so degree was the wrong axis." (L319-323). Class (i).
5. Round 23's claim that Kounias and sharp degree-2 thresholds coincide: "failed its own assertion gate on re-run" (L60-61). Class (i): `W* = 30` at machine 17 (L62-63).
6. The closed-form corollary (result 5) as new: "IS a weaker case of Costello-Watts ... The round-22 downgrade STANDS and is now derived rather than inferred from an abstract" (L394-397); "NOT new" (L424-425). Class (iii) (outside paper), with the transfer computed in `research/cw_transfer.py`.
7. The Costello-Watts family as a route to a merge step: "Since a (D) rung needs a ratio tending to 1 (section 7), the Costello-Watts family CANNOT prove a merge step at any machine" (L391-393). Class (i): transferred bounds "3.2x to 7.5x above the true F" at machines 13-29 (L389-391); "at any machine" is stated beyond the five machines measured.
8. The unrestricted level-2 covering dual beyond 17->19: "That vehicle is refuted at 19->23 and beyond - a fact with exhibited exact primal witnesses (LP thread, round 25)." (L442-443). Class (i); the witnesses are not quoted in this document.
9. The star form beyond 17->19: "Being weaker than full consistency, the star form inherits 19->23's undecided status and does not extend the range." (L263-264). Closed by that sentence; no instance.
10. Novelty of the ingredients: "the ingredients (Kounias/Bonferroni inequalities, LP duality, set-cover relaxations, the Boole-Bonferroni LP) are all standard" (L184-185); "VERDICT: PARTIAL OVERLAP" (L424). Class (iii), applied to the novelty claim.

### f. LOOSE ENDS

1. Machine 23 Kounias threshold: "the feasible endpoint at 89 was not recomputed exactly in round 22" (L74-75).
2. Sharp block-independent degree-2 threshold at machine 19: "it is 35 or 36" (L64-65) in this document.
3. "The live next construct is MORE CONSISTENCY (Sherali-Adams level 2), which costs columns, not moment degree" (L323-324). Not carried out in this document.
4. "It does name the next construct: replace the LP's crude pair term by the recursive exact one - column generation by self-similarity." (L401-403). The round-27 recursion row (L476-479) is the nearest later item; the document does not say whether it is this construct.
5. "THE E-TERM IDEA: two worst cases that cannot be attained simultaneously, worth one unit each. That is exactly the species of argument our tolerance route keeps needing." (L383-385). Nothing later picks it up.
6. "A SELF-SIMILARITY LAW FOR OUR MACHINE" (L375-382): stated and asserted; no later use in the document beyond naming the next construct.
7. Kernel-checkable candidate not reported as done: "the closed-form corollary at a fixed machine (one line of integer arithmetic per W)" (L218-219).
8. Rungs 23->29 and 29->31: "All 75 certified cases of rungs 19->23, 23->29 and 29->31" exist on disk (L496-497) and 29->31 has a build time (L513-516), but the only kernel theorem displayed is `D_19_23_case` (L449); the kernel status of 23->29 and 29->31 is not stated as a theorem here.
9. Scaling: "In the kernel the case count, not the column count, is what will bite - at the measured 1.34 min/case throughput (two workers), k = 3 (385 cases) is ~8.6 h and k = 4 (5,005 cases) is ~5 days." (L527-529). The document ends there.
10. "NOT independently confirmed." (L428).
11. "Jacobsthal upper bounds: the mechanism produces certified h-type upper bounds for arbitrary gear sets (nothing here is twin-specific)." (L314-315).

### g. CONSTRUCTION ARGUMENTS

1. "Because CRT realises every combination of per-gear phases, choosing the window's position IS choosing one phase per gear - so F(M) - 1 = the largest W for which the phase-covering integer program is feasible, EXACTLY (not a model)." (L25-28). Completed.
2. Level 1 cannot bound: "Uniform fractional phases give coverage exactly sum_q 2/q at every position of every width; sum 2/q >= 1 from machine 13 (5112/5005) onward, so the level-1 LP is feasible at EVERY width" (L49-52). Completed.
3. Pair visibility: "Pair variables enter the level-2 LP only NEGATIVELY, so if some phase pair of (q_a, q_b) blocks no common position of [0,W), putting all that pair's mass there makes its contribution identically zero ... Each of the 4 tooth combinations rules out at most W phase pairs, hence q_a q_b > 4W => the pair is INVISIBLE" (L118-124). Stopped at L133-140: "an ARTEFACT OF THE MISSING MARGINAL CONSISTENCY, not a property of the machine ... Read result 4 as a statement about round 22's relaxation".
4. The palindrome: "`y_i = y_{36-i}` exactly - which is the machine's mirror symmetry `k -> -k` appearing in the dual" (L234-235). Stated.
5. The star form: "bounding `max_r S_5(r)` and `min_(r5,rj) P_j(r5,rj)` separately lets gear 5 use two different phases. Keeping the phases under ONE quantifier ... is the `k = 5` STAR case of marginal consistency, available precisely because the optimum is supported on one distinguished gear" (L244-251). Stopped at L263-264: "inherits 19->23's undecided status and does not extend the range."
6. Self-similarity: "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a - c)/d each of them, seen by the gears below q_i, is again a TWO-TEETH MACHINE ... So the twin machine is self-similar under 'restrict to a pair modulus', at the cost of a different tooth separation." (L376-382). Stopped at L389-393 (the transferred bound is "3.2x to 7.5x above the true F"; "CANNOT prove a merge step at any machine") and L401-403 (names the next construct only).
7. Lowest blocker: "only the LOWEST blocker can be the `a` of such a pair, and it pairs with each of the other blockers exactly once" (L485-486). Completed (kernel, no axioms).
8. "one gear below suffices to cover the whole two-gear overlap. Only the pairs whose lower gear is the SMALLEST free gear (which has nothing below it) carry a systematically nonzero coefficient." (L503-505). Stated as the reason for the 96%.
9. "Domains shrink only when OPEN positions are prescribed (the windowed instance); a case split prescribes none, so every gear ranges over all its phases." (L465-467). Completed.
10. Scaling of the case-split vehicle: the block maxima grow "like the sum of products of pairs of free gears: about x2 per rung, against the case count's primorial" (L524-527). The line stops at L527-529 (case count ~8.6 h at k = 3, ~5 days at k = 4).

---

## 10. docs/novel/deletion-spacing.md (lines 1-108, whole file)

### a. OBJECTS

1. Lap deletions: "When a new gear q is added to the machine, its deletions of old openings happen lap by lap (see `merge-law.md`): within one lap the deleted openings all lie in two fixed residue classes mod q" (L5-7); the classes are `{phi, phi+1} mod q` in the adjacent frame (L32, L43).
2. Adjacent frame: "every odd prime q, gear 3 included, blocks the adjacent pair {o, o+1} mod q; all machine positions and gaps live in this frame, and are exactly 3x the k-frame quantities" (L13-15).
3. k-frame: "slot k = (6k-1, 6k+1), teeth at +-6^{-1} mod q" (L21).
4. Chains: "runs of consecutive deletions (chains, up to 6 literal members)" (L33-34).

### b. EXACT LAWS

1. Lemma (deletion spacing): "Let M be a machine with exposed set E, and add gear q coprime to the period. Within one lap, any two consecutive deleted points of E are at least q - 1 apart. The bound is tight: it is attained at q = 13 and q = 19." (L17-19). Status: "PROVED (elementary, three-line case analysis); tightness SCRIPT-VERIFIED" (L40); "Not formalised in Lean" (L57).
2. Measured minimum spacings against `q - 1`: "12 vs 12 (q = 13), 18 vs 16 (q = 17), 18 vs 18 (q = 19), 24 vs 22 (q = 23)" (L50-52).
3. k-frame form: "the same argument gives the corresponding (q +- 1)/3-scale spacing (the project's law list records it as 'deletion spacing (q+-1)/3'); the adjacent-frame statement above is the proved and measured primary form" (L21-23).
4. "a stretch of length G contains at most 1 + G/(q-1) deletions, so a chain of k deletions needs span >= (k-1)(q-1)" (L61-62); span law "span >= floor((k-1)/2)*q in the k-frame law list" (L62-63).
5. "The k = 2 case of the chain condition reproduces the lemma: a single interior gap must be 0 or +-1 mod q and at least 3, hence at least q - 1" (L55-56).
6. "when q - 1 > F(M) no interior gap can qualify, so only k = 1 chains exist" (L65-66), "the k = 2 hinge of the saturation theorem (separate entry)".

### c. UNEXPLAINED REGULARITIES

1. Tightness is attained at q = 13 (12 vs 12) and q = 19 (18 vs 18) and not at q = 17 (18 vs 16) or q = 23 (24 vs 22) (L50-52). No reason given for which q attain the bound.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. A mechanical bound on chain depth k: "one half of the failed-but-instructive mechanical bound on chain depth k recorded in `docs/gear-recursion.md` section 4b" (L63-64). In this document the failure is stated without the reason; class (v) as far as this document goes (the reason is deferred to `docs/gear-recursion.md` 4b).
2. Novelty of the lemma type: "Verdict: PARTIAL OVERLAP (Holt & Rudd Lemma 3.1) ... as a lemma type it must be called an adaptation of a known one-class fact" (L102-108). Class (iii), applied to the novelty claim; the two-class `q - 1` bound itself is kept ("NOVEL AS FAR AS SEARCHED within the paired frame", L107-108).

### f. LOOSE ENDS

1. "Not formalised in Lean." (L57).
2. "The increment law F(M+q') - F(M) <= alpha*q' (open link of the project's route to the twin prime conjecture): this lemma is why the increment is q-scale at all." (L75-76).
3. The k-frame "(q+-1)/3" form is asserted from "the same argument" (L21-23); no separate proof or measurement is given here.
4. "Ziller-Morack Conjecture 6 / paired Jacobsthal growth: bounds the per-prime growth mechanism of h_2-type functions." (L77-78).

### g. CONSTRUCTION ARGUMENTS

1. The lemma's proof: "Within one lap the deleted points lie in two residue classes {phi, phi+1} mod q, so any two deleted points differ by 0 or +-1 mod q. Old gaps are at least 3, so two distinct exposed points differ by at least 3. A difference delta >= 3 with delta = 0 mod q gives delta >= q; with delta = 1 mod q gives delta >= q + 1 (delta = 1 itself is excluded); with delta = -1 mod q gives delta >= q - 1. So delta >= q - 1." (L42-46). Completed.
2. "So a stretch of length G contains at most 1 + G/(q-1) deletions, long merges are rare, and the growth of the maximum gap under one added gear is governed by q, not by the old maximum - the mechanical reason an increment law in q is possible at all." (L8-11). Stopped at L63-64 ("one half of the failed-but-instructive mechanical bound on chain depth k") and L75-76 (the increment law is the "open link").
3. "when q - 1 > F(M) no interior gap can qualify, so only k = 1 chains exist" (L65-66). Completed under that hypothesis.

---

## 11. docs/novel/depth-sum-identity.md (lines 1-142, whole file)

### a. OBJECTS

1. The machine: "gears Q = {primes 5..y}, period P = prod Q, openings = residues avoiding both teeth {u, -u} of every gear (u = 6^{-1} mod q)" (L12-14).
2. `W_j(g)`: "number of cyclic windows of j consecutive gaps whose sum is g" (L14-15).
3. `c_q(g) = #{r mod q : r and r+g both exposed to gear q}`, "(closed form, round 18: q-2 if q | g; q-3 if 3g = +-1 mod q; q-4 otherwise)" (L15-16).
4. `F_j = max{g : W_j(g) > 0}`: "the spectrum objects of Jacobsthal-type problems" (L30-32).
5. Renewal decomposition: "W_1(g) = [closed form] x [renewal factor], isolating the interior disjunction as the single unexplained object" (L93-94).
6. Holt's constellation for a twin-slot pair at lag g: "(2, 6g-2, 2), with boundary points {0, 2, 6g, 6g+2}" (L119-120).

### b. EXACT LAWS

1. The identity: "for every g >= 1: sum_{j >= 1} W_j(g) = prod_{q in Q} c_q(g)" (L16-19). Status: "PROVED (one line) + SCRIPT-VERIFIED (finite, exact) + BOTH HALVES KERNEL-CHECKED at machine 13 (round 22, proofs/DepthSum.lean); the GLUE between the halves is not" (L40-42). Script: machines 11, 13, 17, 19, 23, 29, "all g = 1..64, integer-exact, zero mismatches" (L49-51).
2. Corollary (depth-uniform bound): "W_j(g) <= prod_q c_q(g) for every j" (L21-23).
3. `c_q` closed form (round 18), "asserted against brute force at every use" (L51-52).
4. Kernel, abstract half: `DepthSum.window_depth_unique` and `DepthSum.depth_partition` "(sum_j W_j(g) = the count of starts reaching g at SOME depth; the per-depth sets are pairwise disjoint)" (L53-58).
5. Kernel, machine-13 half: `DepthSum.depth_sum_at_13`: "over the whole 5005-slot period, the lag-g opening-pair count EQUALS c_5 c_7 c_11 c_13 for every g < 40"; `DepthSum.depth_sum_hl_form` "prod_q (q - nu_q({0,2,6g,6g+2}))"; "Both depend on NO AXIOMS AT ALL" (L59-63).
6. Round 26, periodicity bridge (`proofs/Machine13Per.lean`): `Machine13.opSeq_shift (n) : opSeq (n + 1485) = opSeq n + 5005`, `Machine13.g13_shift`, `Machine13.windowSum_g13_shift`; base case `Machine13.ow13_1485 : ow13 1485 = 5005`, "NO AXIOMS" (L69-79). "`1485 = prod (q - 2)` openings per period of `5005` slots" (L77).
7. Correspondence with Holt: "Under that correspondence sum_j W_j(g) = prod_q c_q(g) IS his Corollary 1. Verified by assertion, not argued: research/holt_correspondence.py checks the correspondence exactly and confirms N2(g) equals Holt's RHS to the unit." (L121-123).
8. "at machine 17, g = 5, this project's n_g = 4,230 against Holt's n_{s,J} = 0, so the correspondence is a specialisation, not an identification of the whole framework" (L131-133).

### c. UNEXPLAINED REGULARITIES

1. "isolating the interior disjunction as the single unexplained object" (L93-94): the renewal factor of `W_1(g)` is named as unexplained.
2. "Nobody has a formula for any single depth j" (L7-8): only the sum over depths is closed.

### d. OWNER'S WORDS

none (the verdict was "recorded by the manager", L110-111; no words of the human are quoted).

### e. CLOSINGS

1. The novelty label: "VERDICT: KNOWN (published). ... This identity is Holt, arXiv:2502.20470 (February 2025), Corollary 1, specialised to one constellation." (L110-114); "The identity is TRUE and the derivation here is sound; only the novelty label was wrong." (L126-127). Class (iii) (an outside paper), with the correspondence checked in the repo by `research/holt_correspondence.py` (L122-123). The identity itself is kept in use (L128-130).

### f. LOOSE ENDS

1. "STILL NOT done, and it is now the ONLY missing step: the BIJECTION between the `N` window starts of one period and the `P` residues - i.e. that `(Finset.range 1485).filter (windowSum ... = g)` and `pairCount13 g` count the same objects. That is a `Finset` re-indexing argument, no longer a fact about the machine." (L82-86).
2. The kernel halves exist at machine 13 only, `g < 40` (L41, L59-61).
3. "the interior disjunction as the single unexplained object" (L93-94); nothing later in the document picks it up.
4. The depth-uniform bound "applies at machines far beyond any scan (the same arithmetic reaches y = 53+)" (L33-34); no such application is recorded here.
5. "STANDING LESSON ... PRIOR-ART CHECKS EXPIRE. ... Any entry in this register whose verdict predates a new arXiv listing in its area should be re-checked before publication, not before citation." (L135-142).

### g. CONSTRUCTION ARGUMENTS

1. "every ordered pair of openings (r, r+g) is the endpoint pair of exactly one window - the one spanning the j gaps between them (j <= g since gaps are >= 1); conversely every j-window with sum g is such a pair. The RHS counts the pairs by CRT." (L44-47). Completed. It gives the sum over depths only; it stops at L7-8: "Nobody has a formula for any single depth j".
2. "a window from a given start summing to g has a UNIQUE length, because a strictly increasing position sequence makes j |-> pos(a+j) - pos(a) injective" (L54-56). Completed (kernel).
3. "So the enumeration IS periodic as a kernel fact, and the depth-`j` window counts of `depth_partition` are counts over one period." (L79-81). Stopped at L82-86 (the bijection between window starts and residues is not built).

---

## 12. docs/novel/dictionary-monotonicity-onset.md (lines 1-365, whole file)

### a. OBJECTS

1. Machine `M`: "the slot sieve by all gears `5 <= q <= M`; its *openings* are the surviving slots and its *gaps* the differences of consecutive openings" (L9-10).
2. `D_m(M)`: "the set of gap `m`-tuples that actually occur at machine `M` - the machine's realised `m`-tuple dictionary" (L11-12).
3. Dictionary transfer (construct K4): "computes a certified SUPERSET of `D_4(M + q')` from `D_4(M)` alone, by taking the order-4 closure of `M`'s dictionary and running one free phase mod `q'`" (L22-24).
4. Span `|t| = g_1 + g_2 + g_3 + g_4` (L24-25).
5. Inflation onset: `onset(M -> q') = min { |t| : t in the screened superset, t not in D_4(M+q') }` (L26-28).
6. The refined law's right-hand side: "min span of [ (D_4(q'') \ D_4(q')) ∩ (emissions of the M -> q' transfer) ]", `q''` the next prime after `q'` (L35-38); the simple form drops the intersection (L45-46).
7. `nu(41 -> 43)`: "the min span of a screened `41 -> 43` transfer candidate that is not already in `D_4(41)`" (L107-108).
8. Depth of an emission: "number of interiors deleted by `q'`" (L205-206).
9. `X_5(M)` = "min span of a 5-walk both of whose 4-windows are realised at M but which is not itself realised at M" (L210-211).
10. `Y_5`: `X_5` after "Removing the saturated walks ..., a lower bound on the screened onset" (L218).
11. The WALK screen: the phase-saturation screen applied to the whole underlying walk, deleted interiors included, instead of the emitted tuple (L242-246).
12. Multiplicity residue: the factor `onset / Y_5` (L230-236).
13. `A = (u' - y_0) mod q'`, `s = 2u' mod q'`: "the point at offset `d` is deleted iff `d mod q' in {A, A - s}`" (L163-165).

### b. EXACT LAWS

1. Lemma (depth 0): "For every prime `q' > 2(m+1)`, `D_m(M) ⊆ D_m(M + q')`. In particular `D_4(M) ⊆ D_4(M + q')` for every `q' >= 11`" (L16-18). Status: "PROVED (elementary) + SCRIPT-VERIFIED at seven pairs" (L158); chain `D_4(13) ⊆ D_4(17) ⊆ ... ⊆ D_4(37)` and `D_4(37)|span<=77 ⊆` the machine-41 shard asserted (L189-192); "asserted at arities 2, 3, 4 and 5" (L89).
2. Sharpness of `q' > 2(m+1)` (L174-187): first `m` at which `D_m(M)` is not contained in `D_m(M+q')`: 7->11: 6, witness `(2,1,2,2,1,2)`; 11->13: 7, `(3,2,2,1,2,2,3)`; 13->17: 8, `(5,2,2,1,2,2,1,4)`; 17->19: 9, `(2,5,5,2,1,2,5,2,5)`. "at `q' = 17` and `q' = 19` the first failure is at exactly the first `m` the proof does not cover ... and at `q' = 11, 13` it has slack 1" (L184-186). Script-verified.
3. Measured onsets at arity 4, eight steps 11->13 ... 37->41: 13, 15, 17, 25, 31, 41, 53, 68 (L32-33). "Measured exactly at eight steps (each from two exact dictionaries)" (L30).
4. The inflation-onset law (refined form) (L35-43). Status: "MEASURED (refined form 8/8, simple form 7/8), not proved" (L194); "(b) MEASURED / CONJECTURED" (L238). Arity table: refined 25/25, simple 16/25 over output arities 2-7 (L70-78); with the walk screen "31 of 31 across six output arities (2, 3, 4, 5, 6, 7) and two screens" (L96-97). Zero exceptions.
5. "`D_3(M)` is the induced 3-tuple dictionary of `D_4(M)`, EXACTLY (every realised 3-tuple sits inside a realised 4-tuple)" (L55-57).
6. Arity-3 onsets 17, 14, 20, 25, 36, 44, 57 (L60); arity-2 onsets "-, -, -, 27, 41, 50, 66"; arity-5 onsets "13, 17, 18" (L84-85); "`onset(23 -> 29, arity 5) = 30`" (L81).
7. Arity 2: "the transfer has NO onset at all (it is exact) at `11->13`, `13->17` and `17->19`" (L66-67).
8. "The walk screen ... moves exactly one onset, `13 -> 17` from 15 to 17" (L91-92).
9. The causal version: "every tuple refuted at the onset span is realised at the next machine `q''`" - "tested separately and holds at every step" (witnesses at `11->13 ... 31->37`, L99-103); "it is 8/8" (L127).
10. Out of sample: "nu(41 -> 43) = 68, witness (5, 36, 2, 25). PREDICTED CORRECTLY." (L111), against the round-27 measured 37->41 onset 68 (L105-106).
11. "Three closed forms in the machine's own constants were PRE-REGISTERED ... and ALL THREE FAIL at every out-of-sample step" (L131-134).
12. "`X_5 = 9` at machines 13, 17, 19, 23 - the same value with the same witness `(1,2,3,2,1)` at every machine - and that witness is phase-saturated at gear 5 (`X = {0,1,3,6,8,9}`, `X mod 5 = {0,1,3,4}`, `(X-3) mod 5 = {0,1,2,3}`, union `= Z_5`), hence zero at every machine by the phase-saturation theorem. This exactly explains the UNSCREENED onset, which is 9 at all seven steps." (L213-217). (The table at L225 lists `X_5 = 9` at m13..m31.)
13. Table (L224-228): `Y_5` = 10, 17, 18, 22, 30, 38; onset = 15, 17, 25, 31, 41, 53; `onset/Y_5` = 1.50, 1.00, 1.39, 1.41, 1.37, 1.40 at m13..m31. Measured.
14. Machine 29's "exact 5-tuple dictionary, 208,668 tuples, is new, and its induced 4-tuple dictionary is EXACTLY the round-25 full-period census - two independent scans agreeing cell for cell" (L220-222).
15. The walk screen is "sound ..., strictly stronger ... and a prefix prune"; it "SUBSUMES the emission screen (identical output when both are applied, at all six steps)"; table of superset sizes at 19->23, 29->31, 31->37 (L245-255). "proved in passing" (L240).
16. "The depth-0 lemma decides 145,907 of the 874,087 reverse classes of the machine-41 arity-4 superset - 16.7%, i.e. 291,675 tuples - as YES with no solver call" (L260-262); "The walk screen removes a further 2.4-11.7% of the superset by arithmetic" (L265-266).

### c. UNEXPLAINED REGULARITIES

1. The onset law itself: 31 of 31, zero exceptions, "not proved" (L96-97, L194). A mechanism sketch is given (L119-129) but not a derivation.
2. The multiplicity residue: "at the FOUR largest machines where both quantities are known it is 1.389, 1.409, 1.367, 1.395, i.e. `onset / Y_5` sits in a band of width 0.042. ... the third factor is the only part still unexplained." (L233-237). The two smallest rows are 1.50 (m13) and 1.00 (m17) (L228).
3. Sharpness slack: the hypothesis is tight at `q' = 17, 19` and "has slack 1" at `q' = 11, 13` (L184-186). No reason given for the difference.
4. "Every witness is a dense small-gap pattern, which is what saturates the new gear's phase set." (L186-187). One-clause account.
5. Arity-3 onsets "mostly HIGHER" than arity 4 (L64) with one exception (13->17: 14 < 15, L60-61); the account given is "a shorter pattern is pinned by the same order-4 closure for more span" (L64-66).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. Three pre-registered closed forms for the onset ("`F_2` one machine back; `2F` two machines back; a constant ratio to `F(M)`"): "ALL THREE FAIL at every out-of-sample step - the third only ever 'hit' its own calibration point. The onset is not a letter combination and not a ratio to `F`; it is a recursion in the ladder." (L131-136). Class (i): the repo's own ladder measurements (the failing values are not quoted).
2. The simple form of the law: "The arity-3 test settles which form is the law: refined 6 of 6, simple 2 of 6." (L50-51). Class (i), quoted: at 11->13 "`min span of D_4(17) \ D_4(13) = 10` (witness `(2,2,1,5)`) against a measured onset of 13, because machine 11's 73-tuple dictionary has no walk that emits `(2,2,1,5)` at all" (L48-50).
3. Monotonicity beyond the hypothesis: "monotonicity holds exactly as far as the proof reaches and then breaks" (L176). Class (i): the four witnesses at L179-182; "the depth-0 lemma genuinely fails at m = 7 there" (L77).
4. Novelty of (a) at arity 1: "PARTIAL OVERLAP - the arity-1 ('gap survives') one-class case is a published 2020 proposition and the framing is de Polignac's (1849)" (L290-292). Class (iii), applied to the arity-1 case only.

### f. LOOSE ENDS

1. "Open: prove the onset law, or find its first failure. The natural next test is 41 -> 43, which needs `D_4(43)` or a further extension of the m41 shard." (L285-286).
2. "Turning it into a theorem means bounding, for the smallest over-generated span, the deletion budget of a closure walk against the deletion budget of one extra gear." (L127-129).
3. "the third factor is the only part still unexplained" (L236-237).
4. Arity 3 at 31->37: "needs `D_3(41)`, which does not exist" (L63-64).
5. "so a future superset can be split into a 'certainly exact' region and a 'must decide' region before any decision is paid for" (L270-272). No use recorded.
6. "The (D) chain: rung nine of the Constructor's certificate chain consumes the machine-41 arity-4 dictionary; both findings shrink its oracle gap directly." (L280-281).
7. Prior-art gaps: Hagedorn (2009) "NOT OBTAINED" (L351-353); de Polignac 1849 "the NUMDAM scan ... is image-only and was not read" (L317-318).

### g. CONSTRUCTION ARGUMENTS

1. The depth-0 proof: "`w` survives intact at the occurrence `y_0` iff `A` avoids the set `(X mod q') ∪ ((X + s) mod q')`, which has at most `2(m+1) < q'` elements - so an admissible `A` exists. Finally `P(M)` is invertible mod `q'`, so as `y_0` runs over the `q'` translates `y_0 + jP(M)` inside the new period, `A` runs over ALL residues mod `q'`; pick the lap with an admissible `A`. Then every point of `X` survives and the `m+1` consecutive openings are consecutive at `M + q'` too (any opening between them at `M+q'` is an opening at `M` between them, and there are none)." (L165-172). Completed. It stops exactly at the hypothesis: "monotonicity holds exactly as far as the proof reaches and then breaks" (L176).
2. The onset mechanism: "The order-4 closure admits walks the machine does not realise, and a walk with `k` kills emits a 4-tuple whose gaps are merges of `k+4` of `M`'s gaps. Gear `q'` alone can only delete along ONE phase, so the merges it can produce are constrained; the closure, by allowing an unrealised walk, effectively buys the transfer a little more deletion than one gear is entitled to - and 'a little more deletion' is precisely what the NEXT gear supplies. So the transfer's first mistake should be a tuple that becomes realisable at `q''` and not before." (L119-126). Stopped at L127-129: "Turning it into a theorem means bounding, for the smallest over-generated span, the deletion budget of a closure walk against the deletion budget of one extra gear."
3. The partial explanation: "Depth 0 emissions are realised by the lemma above, so every refutation has depth >= 1, i.e. comes from a walk of >= 5 `M`-gaps that the order-4 closure admits" (L206-208); the `X_5` witness "is phase-saturated at gear 5 ..., hence zero at every machine by the phase-saturation theorem" (L214-216). Stopped at L230-237: "closure failure plus phase saturation accounts for most of the onset and not all of it ... the third factor is the only part still unexplained."
4. The walk screen: "every point of the underlying walk - the deleted interiors included - is an `M`-opening, so the WHOLE WALK must have an admissible phase at every gear `q <= M`. Screening the walk is sound (a realised walk has an actual phase), strictly stronger (it sees obstructions the emission has forgotten) and a prefix prune (the bad-phase set only grows)." (L243-247). Completed.
5. "a walk of span `s` has every 4-window of span `<= s`" (L114-115), used to cap the out-of-sample transfer at span 75. Completed.

---

## 13. docs/novel/eigenvalue-statistics.md (lines 1-178, whole file)

### a. OBJECTS

1. The slot shift `S_P` ("a single P-cycle") and the renewal operator `R` (Constructor R35), "a single |E|-cycle permutation" (L24-26).
2. The circulant `C_M` "(symmetric, integer; matrix-formulation piece 7)": "eigenvalues lambda(j_5..j_y) = prod_q h_q(j_q), h_q(0) = q-2, h_q(j) = -2cos(2 pi j u_q/q)" (L28-30).
3. Desymmetrized spectrum: "one representative per mirror class, size prod (q+1)/2" (L36-37).
4. `<r~>`: "consecutive-spacing-ratio statistic" with reference values "Poisson 0.38629, GOE 0.53590, GUE 0.60266, clock 1.0" (L37-38).
5. The non-tensor sector: "the same B = I - (x)E_q obstruction (blocking is a complement of a product, Wall V in operator form)" (L64-65).
6. Per-gear factor set `S_q = {q-2} u {-2 cos(2 pi r / q) : r = 1..q-1}` (L139-140).
7. The per-gear sign group: the degeneracy group "exactly (Z/2)^{#gears}" (L151-152, L177-178).

### b. EXACT LAWS

1. "UNITARIES = CLOCKS (exact, no numerics): ... eigenphases are ALL n-th roots of unity, exactly equidistributed: spacing distribution delta(s-1), spacing ratio r = 1" (L24-27). Status: "Clock spectra: PROVED (permutation cycle structure)" (L83).
2. Mirror-degeneracy law: "the number of tied consecutive pairs in the full sorted spectrum equals P - prod_q (q+1)/2, EXACTLY, at machines 11/13/17 (313, 4501, 80549)" (L32-35). Round 21: "exact integer counts, asserted (11/13/17)" (L83-84). Round 27: "THEOREM (no accidental collisions, at any machine)": "lambda(j) = lambda(j') iff j'_q = +-j_q at every gear ... #distinct = prod (q+1)/2 and the tie count is P - prod (q+1)/2, AT EVERY MACHINE" (L138-155). Proved in the text (cyclotomic linear-disjointness argument, L142-150); no kernel name.
3. `<r~>` of the desymmetrized spectrum at machines 11..31: 0.3964, 0.3867, 0.3963, 0.3945, 0.3871, 0.3865, 0.3862 with levels 72 to 1.31e8 (L40-42); "Machine 31 (130,636,800 exact levels) sits at 0.3862 - Poisson to four figures" (L44-45). Float statistics on closed-form eigenvalues (L84-85).
4. "KS distance of the unfolded nearest-neighbour spacings to Poisson e^{-s}: 0.43 -> 0.0022 (m29) -> 0.039 (m31 ...); KS to the GOE Wigner surmise stays 0.19-0.59 throughout. Repulsion probe P(s < 0.1): 0.0940 at m29/31 vs Poisson 0.0952, GOE 0.0078" (L45-49).
5. "Near-collisions inside the desymmetrized list at 1e-12 relative tolerance: 0, 0, 0, 0, 0, 6, 613 (m11..31)" (L50-52).
6. "Determinant trivia (exact): prod_{k=1}^{q-1} (-2cos(2 pi k/q)) = 1 for odd q, hence det C_M = prod (q-2) = the open count." (L53-54).
7. "Pre-registered expectation (Poisson, written in the script docstring before running) CONFIRMED." (L87-88).
8. Round-22 continuation: the non-tensor sector's Hermitian operators "are disjoint unions of path graphs (one per gap), so their spectra have only O(F^2) distinct levels with P/F^2-fold ties and Farey/Hall spacings with a hard gap - <r~> = 0.703, ABOVE GUE; and the operators that carry the sector's growing Kronecker rank ... are nilpotent, spectrum {0}"; "clock 1.000 > Farey-Chebyshev 0.703 > GUE 0.603 > GOE 0.536 > Poisson 0.386" (L100-108).
9. Round 27, m29 near-collisions: "finds exactly those 6 pairs within 1e-12, and recomputes each pair at 60 decimal digits with mpmath. All six separate; the smallest 60-digit separation is 8.635e-14" (L158-161); "the median adjacent spacing of the desymmetrized spectrum is 1.30e-05, the bottom 1% of spacings are below 4.20e-08, and 19.0% of levels sit inside |lambda| < 1" (L162-164).
10. Round 27 gates: "Part A independently re-derives round 21's tie counts 313 / 4501 / 80549 at m11/13/17 by brute force over the full spectrum" (L170-172).

### c. UNEXPLAINED REGULARITIES

1. KS distance to Poisson is not monotone: "0.43 -> 0.0022 (m29) -> 0.039 (m31; the residual is unfolding-sensitive near the density singularity at 0)" (L45-47). One-clause account, not tested.
2. "19.0% of levels sit inside |lambda| < 1" (L164): the crowding is measured; no formula for it is given.

### d. OWNER'S WORDS

1. "Established round 21 (Lateral; the human's Riemann-bridge test, stated 2026-08-24)." (L5-6). The human's wording is not quoted; the document states the question as "do Jacobsthal-type operators drift toward GUE as machines grow?" (L15-17). Followed through: yes, computed on closed-form spectra to machine 31. What happened: "Answer: NO, from both sides" (L17); "The Riemann bridge fails at the level of these operators" (L58-59); the remaining sector was then tested in round 22 and "cannot carry GUE either" (L100-102).

### e. CLOSINGS

1. The Riemann bridge for the machine's tensor operators: "The Riemann bridge fails at the level of these operators, for a structural reason: GUE requires level repulsion, i.e. coupling between the gear factors, and any operator whose spectrum is a CRT product multiset is in the integrable/Berry-Tabor class (Poisson) by construction." (L58-62). Class (i) for the measurement (`<r~>` = 0.3862 at machine 31, `P(s < 0.1)` = 0.0940, L42-49); the stated reason uses an outside class name ("integrable/Berry-Tabor class"), class (iii) for that clause.
2. The non-tensor sector as a home for GUE: "the non-tensor sector named above HAS now been tested, in `farey-chebyshev-spectrum.md`, and it cannot carry GUE either" (L100-102). Class (i), citing `<r~> = 0.703` and nilpotent spectrum `{0}` (L104-106). "The reason is structural: spectral richness and failure to factorise are mutually exclusive in this machine." (L108-110).
3. Backlog item U5 (near-collisions): "It is now closed, in both halves." (L135-136). Class (ii): the theorem at L138-155 plus the 60-digit recomputation at m29 (L158-161).
4. "closes the round-21 eigenphase question honestly" (L92). Same evidence as item 1.

### f. LOOSE ENDS

1. "Prior-art check: NOT YET CHECKED" (L7-8); "Not yet checked (agent without web access). Terms for the manager: ..." (L121-127). The round-27 section adds only a "PRIOR-ART NOTE" (L174-178).
2. "m31's 613 are covered by the theorem (they cannot be exact) and were not re-measured - holding 1.3e8 labelled levels is not memory-safe in this implementation" (L164-167).
3. The m31 KS residual 0.039, "unfolding-sensitive near the density singularity at 0" (L46-47); nothing later picks it up.
4. The degeneracy theorem is proved in prose (L138-155); no Lean statement is mentioned.

### g. CONSTRUCTION ARGUMENTS

1. "The mirror symmetry k -> -k makes every nonzero local frequency doubly degenerate, so the full spectrum carries systematic 2^m-fold degeneracies." (L30-32). Completed; upgraded to "THE DEGENERACY IS EXACTLY THE PER-GEAR SIGN GROUP" (L151-152).
2. "GUE requires level repulsion, i.e. coupling between the gear factors, and any operator whose spectrum is a CRT product multiset is in the integrable/Berry-Tabor class (Poisson) by construction" (L59-62). Then: "a Hilbert-Polya-like object for the machine, if one exists, must live on the NON-tensor sector - the same B = I - (x)E_q obstruction ... that blocks per-gear factorisation of F is exactly what a GUE-bearing operator would need to couple. The two failures are one failure." (L62-67). The line stopped at L100-110: the non-tensor sector "cannot carry GUE either ... spectral richness and failure to factorise are mutually exclusive in this machine."
3. No accidental collisions (L138-155): per-gear factors lie in real cyclotomic fields `K_q` of pairwise coprime conductor, "so each K_q is linearly disjoint from the compositum of the others and meets it in Q; hence every a_q lies in Q. And a_q in Q forces f_q = f'_q". Completed.
4. "Its Hermitian operators are disjoint unions of path graphs (one per gap), so their spectra have only O(F^2) distinct levels with P/F^2-fold ties" (L102-104). Completed (in the companion entry).

---

## 14. docs/novel/even-j-mechanism.md (lines 1-385, whole file)

### a. OBJECTS

1. The per-depth inequality: "(D) at a step `M -> M + q'` decomposes, by the attainment theorem, into one inequality per depth `J`: Delta_J(M) = Q*_J(M; q') - F_2(M) <= s_min(q')", `Q*_J` "the maximum span of a *word-legal* `J`-window" (L10-15).
2. `Lambda(M)`: "the legal letters (gap values `v <= F(M)` with `v = 0` or `+-2c` mod `q'`)" (L33-34).
3. Legal word: "a run of consecutive gaps of `M`, all in `Lambda(M)`, whose nonzero T3 classes strictly alternate" (L34-35).
4. `L(M)`: "the length of the longest legal word that `M` actually realises" (L35-36); `J_max(M) = L(M) + 2`, `A_kill(M -> q') = L(M) + 1` (L40).
5. Tooth assignment: "Assign tooth `t_i in {+,-}` to the `i`-th killed opening. A middle of class `0` (padded) leaves the tooth fixed; a middle of class `+-1` flips it." (L64-65).
6. LITERAL even-`J` window: one in which "all `J-2` middles are non-padded" (L70).
7. Flank envelope `Phi(v)`: "the maximum of `g_L + g_R` over occurrences" (L81-82).
8. Par-trading residual: for `v = u.x` or `v = x.u`, `eps(v) = Phi(u) - Phi(v) - x`, "the amount by which the flank envelope FAILS to pay exactly the letter just added" (L82-87).
9. Half-split: "Writing an even-J maximiser as `h_L = g_L + w_1`, `h_R = w_{J-2} + g_R`" (L174-175).
10. `F_J - Q*_J`: "The work word-legality does ... the quantity the spectrum-plus-depth certificate discards" (L187-188).
11. Round-30 decomposition terms: `d = Phi(u) - x - g_kept`, `g_out` the outer flank on the extension side (L319-322).
12. The `F_3` wall: "`Phi(q') + q' <= F_3(M)` trivially (a window `(g, q', g')` is a 3-window)" (L350).
13. Counted census: "`occ(w)`, `Phi(w)` and the flank-sum distribution of every legal word, over the full cyclic period" (L371-372).

### b. EXACT LAWS

1. THEOREM (the word reduction): for every `J >= 3`, `Q*_J(M; q') > -inf <=> L(M) >= J - 2`, "so `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`" (L33-40). Status: "PROVED (two directions, the first Mechanic's r28 index observation)" (L232); "SCRIPT-VERIFIED 16/16 against the recorded rows" (L233). "R81 recorded `J_max = A_kill + 1` as MEASURED 8/8; it is a theorem." (L59-60).
2. THEOREM (the same-tooth lemma): "the middle span `x_{J-1} - x_1` is `= 0 mod q'` exactly when the number of NON-PADDED middles is even, and `= +-2c mod q'` otherwise" (L67-68); for a literal even-`J` window the middle span is "`>= ((J-2)/2) q'`" (L70-71). Status: "PROVED (T2/T3), SCRIPT-VERIFIED on 38 realised legal words, 0 violations" (L235; L74-77).
3. `Delta_J = Delta_{J-1} - eps`, `Delta_2 = 0` (L92-93). Status: "PROVED (definitional, from the word reduction)" (L236); "the chain form needs both to be maximisers" (L95-96).
4. `L(M)` at m11..m37: 1, 1, 1, 2, 1, 3, 3, 2; `J_max` and `A_kill` agree with the recorded rows 8/8 (L113-116); "Every `L` is CERTIFIED" (L118).
5. Beyond m37: "`A_kill(41) = 3`, `A_kill(43 -> 47) = 3`, `A_kill(47 -> 53) = 5` and `A_kill(53 -> 59) = 4` give `L = 2, 2, 4, 3`" (L121-122). `L(43) = 2` (all eight phase-saturation survivors among 31 candidate length-3 words refuted, 0 undecided) and `L(47) = 4` "in FOUR CRT calls - `(18,35,18,35)` REALISED in 4 s ..." (L124-129). Status: "SCRIPT-VERIFIED, exact, scan-free, 0 undecided" (L234).
6. "`J = 6` is empty at every machine m11..m43 for the single reason that `L <= 3` there"; "the cap is NOT monotone: `L(47) = 4` makes `J = 6` non-empty at m47" (L135-137).
7. Par trading over 30 cells: "LITERAL cells ...: 14 of 14 have |eps| <= s_min; PADDED cells ...: 10 of 16; mean |eps| = 5.60 against mean s_min/2 = 5.80" (L143-146). Status: literal "MEASURED 14/14 - NOT proved" (L237); padded "REFUTED, 10/16, all six failures carrying `q'`" (L238).
8. Along the maximising chain: "max |eps| over the twelve chain cells = 4, against s_min running 4 .. 14" (L156-159). "MEASURED, 12 cells" (L239).
9. Literal `Delta_J` table m11..m37 (L163-166), including "the m31 literal `J = 4` maximiser `(6,25,12,28)`, span 71, `Phi = 34`" (L168-169).
10. Even-J flank ceiling: "`Phi_J <= F_2(M) - b` at every non-empty literal even-J cell: margins `+5` at m19, `+10` at m29, `+9` at m31. (Predicted 5, 10, 9 before the run.)" (L171-172). "MEASURED 3/3" (L240).
11. Half-split: "The smaller half sits in `[0.338, 0.456] F_2` at every cell ... and the span sits at `1.00-1.29 F_2` against the `2 F_2` the wall permits" (L183-185). "MEASURED, 5 cells" (L241).
12. `F_J - Q*_J` table (L191-199): "J = 3 : 8 cells, 0..8, mean 4.9 | J = 4 : 4 cells, 2..15, mean 8.8 | J = 5 : 30" (L201). Measured, exact sources.
13. Gate: the script "reproduces 21 of the 22 recorded `Q*_J` cells of R68/R81, with 0 mismatches" (L107-108, L243-245).
14. 7.1 LEMMA (the decomposition): "eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0" (L318-324). Status: "PROVED, asserted 30/30" (L382). "the `v`-maximiser is a DIFFERENT occurrence at every one of the 30 cells (`d >= 2` everywhere)" (L326-327).
15. 7.3: at m31 the wall is equality: "the `F_3(31) = 85` maximisers are exactly `(18,37,30)` and `(30,37,18)` - the old machine's depth-3 record has the PADDED LETTER AS ITS MIDDLE" (L351-352); elsewhere the `F_3` maximiser's middle is not a legal letter, with slack 4, 10, 16 at m19, m23, m29 and 14 at m37 (L353-356). Status: "SCRIPT-VERIFIED, exact, gated" (L384).
16. "The excess `F_3 - (F_2 + s_min)` is `+1, +1, -3, -4, +1, 0, +5, -7` at m11..m37" (L356-357).
17. "`Phi(12,37) = 39` and `Phi(37) = 48` each rest on a SINGLE occurrence (one mirror pair; the next-largest flank sums are 16 and 40), so with that one window removed par trading holds at the padded letter too (`eps = +3`)" (L364-366).
18. 7.4 counted padded-gap census: "`occ(23; m19) = 86`, `occ(29; m23) = 6`, `occ(31; m29) = 2,090`, `occ(37; m31) = 26,366` (4.2e-6 per gap ...), `occ(41; m37) = 61,460`" (L375-378). "SCRIPT-VERIFIED, exact, five gates" (L385).
19. 7.2 scores: "C2a REFUTED (12/14), C2b REFUTED (12/14), C2c REFUTED (4 of 6 against ...), C2d half ...; C1, C3, C4 CONFIRMED" (L343-347); "MECH-A at padded cells: REFUTED (4/4 against)" (L383).

### c. UNEXPLAINED REGULARITIES

1. `|eps| <= s_min` at all 14 literal cells, "NOT proved" (L237); `max |eps| = 4` over the twelve maximising-chain cells (L159). Round 30 adds "`eps = O(1)` is a cancellation, not a smallness: at four literal cells both terms exceed `s_min`" (L327-329). No mechanism is given for the cancellation.
2. `L(M)` stays small: 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at m11..m53 (L114, L121-122); boundedness "is open in general" (L269-270).
3. The smaller half of every even-J maximiser sits in `[0.338, 0.456] F_2` (5 cells, L183); the span in `1.00-1.29 F_2` (L184-185). Measured, no mechanism.
4. `Phi_J <= F_2 - b` with margins 5, 10, 9, "Predicted 5, 10, 9 before the run" (L171-172); the basis of the prediction is not stated in this document.
5. "Legality's work grows with depth and shows NO parity effect" (L203): `F_J - Q*_J` means 4.9, 8.8, 30 at J = 3, 4, 5 (L201). Measured.
6. At literal cells "the ratio `(Phi_u - Phi_v)/ln(occ_u/occ_v)` lies in `[1.35, 3.38]`" and `Phi/ln occ` is "`2.2-3.7` for every literal word with `occ >= 10` at m11..m31" (L334-335, L343). Measured bands.
7. "the depth-3 spectrum exceeds the increment budget at FOUR machines, and only at m31 is the exceeding window word-legal, because its middle happens to be `q'`" (L357-359); described as "a residue event ... with the same base rate `3/q'`" (L361-362).

### d. OWNER'S WORDS

none (the adjacency table refers to items "of the brief" at L293 and L295; no words of the human are quoted).

### e. CLOSINGS

1. The palindrome / mirror lever at even depth: "Theorem B of round 28 proves a literal even-`J` window is *never* a palindrome, so at even `J` the lever has nothing to act on." (L18-19). Class (ii), citing round 28's Theorem B.
2. Par trading at padded cells: "REFUTED, 10/16, all six failures carrying `q'`" (L238). Class (i), quoted: "`eps = -20` twice (m31, dropping `37` from `(12,37)` and `(37,12)`), `+13` twice (m31, `(25,37)`/`(37,25)`), `+15` twice (m37, `(27,41)`/`(41,27)`)" (L148-150).
3. "`L <= 3`" as a reading of the earlier rows: "any reading of the earlier rows as '`L <= 3`' is refuted by this round's own measurement" (L138-139). Class (i): `L(47) = 4`, word `(18,35,18,35)` (L127-128).
4. The order-statistic mechanism (MECH-A): "THE ORDER-STATISTIC MECHANISM IS REFUTED AT THE PADDED CELLS" (L331). Class (i), quoted: "the `eps = -20` cells (`12 -> (12,37)`) have association ratio `f(37|12)/f(37) = 0.32` (37 is RARER after a 12, not commoner)" (L338-339).
5. The abundance reading of `Phi(37) = 48`: "REFUTED - the letter is rare and its envelope is at the `F_3` wall" (L376-377). Class (i): `occ(37; m31) = 26,366` (4.2e-6 per gap) (L376).
6. H1 (a residue event on `F(M)`): "not on `F(M)` (H1, killed in round 29)" (L361-362). No reason is given in this document; class (v) as far as this document goes.
7. The spectrum-plus-depth certificate: "The `J = 5` cell, 30, is exactly why the spectrum-plus-depth certificate fails at `29 -> 31`." (L204-205). Class (i).
8. A size-effect reading of the even/odd split: "the even/odd split is structural (palindromes, same tooth), not a size effect" (L203-204). Class (i): the `F_J - Q*_J` table (L191-201).

### f. LOOSE ENDS

1. The two lemmas: "(A) `|eps|` bounded per literal letter, and (B) `L(M)` bounded. Neither is proved; both are measured over the whole corpus" (L252-253).
2. `Q*_5(31)`: "needs a 5-tuple census of m31 that does not exist and is printed as NO DATA" (L108-109); "nd" in the table (L166).
3. "the boundedness of `A_kill`, equivalently of `L(M)`, which is open in general" (L269-270).
4. Round-30 prediction with no outcome recorded here: "`F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` all have non-legal middles, and the law holds at those steps" (L366-369), "falsifiable as the `F_3` maximisers land".
5. "so it will recur; when it does, the increment law fails at that step by `F_3 - F_2 - s_min`" (L362-363). No recurrence is located.
6. "`eps = O(1)` is a cancellation, not a smallness" (L327): the cancellation is recorded without a cause.
7. At literal cells "two cells fall outside the pre-registered bands" (L337); "C2d half" (L346). Not followed up here.
8. Hagedorn 2009 "NOT OBTAINED (two HTTP 403s, re-tried 2026-09-03)" (L297).

### g. CONSTRUCTION ARGUMENTS

1. The word reduction: "(=>) The `J-2` middles of a word-legal `J`-window are, by definition, `J-2` consecutive gaps of `M`, each a legal letter, T3-alternating ... (<=) ... the gap immediately before and the gap immediately after extend it to `J` consecutive gaps, and word-legality constrains only the middles ... a chain of `k` consecutive openings killed at one phase of `q'` has `k-1` interior gaps, which are forced legal by T2/T3, so `A_kill <= L + 1`; and conversely a realised legal word of length `k-1` is, by the attainment theorem's CRT step, killable in full at some translate" (L42-50). Completed. The line stops at `L(M)` itself: "(B) `L(M)` bounded. Neither is proved" (L252-253).
2. Same tooth: "The deleted openings sit alternately on the gear's two teeth. If the run is *even* in the right sense, the first and last deleted opening are on the SAME tooth, and the whole middle of the merged gap is then a multiple of the new gear." (L23-25); "A middle of class `0` (padded) leaves the tooth fixed; a middle of class `+-1` flips it." (L64-65). Completed (PROVED). "This is round-28's Theorem A in its even case, now with a reason rather than a count" (L72-73).
3. The derivative: "`span(v) + Phi(v) = span(u) + Phi(u) - eps(v)`, so when `u` and `v` are the maximising words at depths `J-1` and `J`, Q*_J - Q*_{J-1} = - eps(v)" (L89-92). Stopped at L99-101: "`Delta_J = O(1)` uniformly in `J` is exactly: `eps` is `O(1)` per letter, and `L(M)` is bounded", with both unproved (L252-253).
4. The decomposition: "eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0, because `(g_kept, u, x)` is an occurrence of `u` with flank sum `g_kept + x <= Phi(u)`" (L322-324). Stopped at L327: "`eps = O(1)` is a cancellation, not a smallness".
5. The `F_3` wall: "`Phi(q') + q' <= F_3(M)` trivially (a window `(g, q', g')` is a 3-window)" (L350); "It is a residue event on the middle of the `F_3` maximiser ... with the same base rate `3/q'`, so it will recur" (L361-362). Stopped at the prediction of L366-369.
6. "`J = 6` is empty at every machine m11..m43 for the single reason that `L <= 3` there - no J = 6 sweep is needed anywhere below m47." (L135-136). Completed.

---

## 15. docs/novel/farey-chebyshev-spectrum.md (lines 1-280, whole file)

### a. OBJECTS

1. The NON-TENSOR sector: "everything built from B = I - (x)_q E_q (blocking is the complement of a product, which is Wall V in operator form)" (L15-17).
2. `A = BS + (BS)^T`: "Let B = diag(blocked), S the slot shift, and A = BS + (BS)^T, the Hermitian part of the blocked walk whose nilpotency index is F(M). A is the adjacency matrix of the graph on Z_P with an edge {k, k+1} exactly when k+1 is blocked." (L28-31).
3. Path graphs `P_g`: "a gap of g slots contributing P_g" (L33-34).
4. The Farey image: distinct eigenvalues "2cos(pi a/b) over reduced fractions a/b in (0,1) with b <= F+1" (L39-40); Hall's distribution "with a HARD GAP at 3/pi^2 of the mean" (L22-23).
5. The sector's other operators: "diag(w) S^t + h.c. with w a 0/1 vector" (L72-73); "the deep window operators (BS)^n = diag(v_n) S^n" (L76-77); "The cross-machine word-level transfer matrix H ... block-triangular with an INTEGER diagonal (q' - #distinct residues)" (L78-80).
6. `Sigma(b) := sum_{g = -1 (mod b)} W_1(g)` (L177).
7. Holes: gap lengths in `1..F` that are not realised (L203-209, table L219-228).
8. The loss rule: "`b` is absent iff every multiple of `b` in `[2, F+1]` is `hole+1`" (L231-232).

### b. EXACT LAWS

1. PATH-DECOMPOSITION THEOREM: "A is the disjoint union over the machine's gaps of PATH graphs ... spec(A) = union over gaps g, with multiplicity W_1(g), of { 2 cos(pi j/(g+1)) : j = 1..g }" (L33-37). Status: PROVED "(two lines, above)" (L115); "dense `eigvalsh` at machine 11 (385 levels) agrees with the path prediction to 1.3e-15; the path/gap bookkeeping ... is asserted at machines 13/17/19/23" (L117-120).
2. COROLLARY 1 as published: "#distinct = |Farey(F+1)| - 2 = sum_{b=2}^{F+1} phi(b) ~ 3 (F+1)^2/pi^2", with a table for y = 11..37 (L39-54). CORRECTED in round 26 (L203-209): "`#distinct = sum { phi(b) : b >= 2 and b | g+1 for some REALISED gap g }`"; corrected counts 21, 41, 113, 183, 363, 549, 981, 1,813, 2,467 at y = 11..41 against published 21, 45, 119, 211, 383, 603, 1,085, 2,455, 2,595 (L219-228). "Only machine 11 (whose spectrum has no holes) was right." (L230).
3. COROLLARY 2 as published: "s_min/s_mean > 3/pi^2 = 0.30396 - a HARD GAP"; `<r~>` 0.72055 to 0.70460, "The value sits at 0.703, ABOVE GUE" (L56-70). CORRECTED in round 26 (L243-269): on the true level set `<r~>` is 0.7206, 0.6306, 0.6785, 0.6507, 0.6876, 0.6982, 0.6897, 0.6788, 0.6938 at y = 11..41; "`P(s < 0.1 mean) = 0` exactly at every machine"; "`s_min/s_mean` is not monotone and dips below the Hall constant at m37 (0.2422)". Floats, labelled.
4. COROLLARY 3: "Every operator of the form diag(w) S^t + h.c. with w a 0/1 vector has maximum degree 2, hence is a union of paths and cycles, hence has spectrum inside {2cos(pi a/b)} u {2cos(2 pi a/b)}"; the deep window operators "are NILPOTENT, spectrum {0} with multiplicity P at every depth"; `H` "has a bounded, hugely degenerate spectrum" (L72-81). Status: degree-2 argument PROVED (L116).
5. THE DICHOTOMY: "where the spectrum is RICH the operator FACTORISES (Poisson by Berry-Tabor); where the operator does NOT factorise the spectrum is either DEGENERATE (Farey-Chebyshev, or integer) or EMPTY (nilpotent)" (L83-86).
6. THEOREM (multiplicity): "mult(2 cos(pi a/b)) = Sigma(b) := sum_{g = -1 (mod b)} W_1(g), independent of `a`" (L177-178); Mobius inversion "`W_1(b-1) = sum_{t >= 1} mu(t) Sigma(tb)`"; "`F + 1 = max{ b : Sigma(b) > 0 }`" (L184-187). Status: "proved (one paragraph each) and assertion-gated" (L275-276).
7. (i) PARITY: "every eigenvalue multiplicity of `A` is EVEN, except that of the eigenvalue `0` (`b = 2`)", "Asserted exactly at m11..m29 for every `b <= F+1`"; "`A` never has a simple Perron eigenvalue, and the maximal gap never occurs exactly once" (L193-201). Rests on the cited mirror parity law ("the only gap length with an odd count is `1`", L193-194).
8. THE LOSS RULE: "exact at all nine machines ... `loss = sum over holes h of phi(h+1)`, e.g. `phi(85) + phi(88) + phi(90) = 64 + 40 + 24 = 128` at m41 - predicted before the run and matched exactly" (L230-239).
9. Hole lists: y = 13 `{9}`; 17 `{17}`; 19 `{19,24}`; 23 `{24}`; 29 `{41,42}`; 31 `{54,56,57}`; 37 "13 holes (73..87)"; 41 `{84,87,89}` (L219-228).

### c. UNEXPLAINED REGULARITIES

1. "every observed hole lies in the top half of the range (the spectrum fills monotonically from below)" (L233-234): nine machines, zero exceptions, no mechanism given.
2. "The hole list is a spectral observable: an arithmetic-selection object nobody can predict" (L239-241).
3. On the true level set `<r~>` moves between 0.6306 and 0.7206 with no trend stated (L248-257).

### d. OWNER'S WORDS

1. "Round 21 (`eigenvalue-statistics.md`) tested the human's Riemann/GUE hunch on the machine's TENSOR operators and found Poisson" (L11-12). The human's wording is not quoted. Followed through here on the non-tensor sector. What happened: "So NO operator of this machine can be GUE" (L87-88); "closes the Riemann-bridge question at finite machines completely" (L127-128); after the round-26 correction, "the round-22 conclusion (this spectrum is MORE RIGID than GUE, the Riemann bridge is closed at finite machines) is unchanged" (L261-263).

### e. CLOSINGS

1. GUE in the non-tensor sector: "So NO operator of this machine can be GUE, and GUE is now bracketed three times over" (L87-88); "closes the Riemann-bridge question at finite machines completely ... for a reason that is structural rather than numerical" (L127-130). Class (ii): the path-decomposition theorem and Corollary 3, proved in the text (L115-116), with measured `<r~>` (class (i)) as support.
2. The round-21 tensor test as a discriminating test: "that test could never have found anything else, because a CRT-product spectrum is Berry-Tabor by construction" (L12-14). Class (iii): closed by the outside label "Berry-Tabor" plus a by-construction clause.
3. A spectral attack on `F`: "its Hermitian content is exactly the gap histogram, so any spectral attack on F is circular unless it goes through the nilpotent (spectrum-free) direction" (L131-134). Class (ii): from the path-decomposition theorem.
4. Corollary 1's Farey count: "silently assumes every gap length `1..F` is realised" (L203-204); "machines with HOLES in their gap spectrum break the Farey form" (L209). Class (i): corrected table (L219-228).
5. Corollary 2's normalised hard gap: "The ABSOLUTE hard gap is intact; the ratio statement is not a law." (L269). Class (i): "dips below the Hall constant at m37 (0.2422)" (L267).

### f. LOOSE ENDS

1. "Prior-art check: NOT YET CHECKED" (L7); "Not yet checked (agent without web access)" (L152); round-26 material "not yet checked" (L277-278).
2. "any spectral attack on F is circular unless it goes through the nilpotent (spectrum-free) direction - which is precisely the arity-free/nilpotency route the round-22 spine is about" (L132-135). Pointer only.
3. "an arithmetic-selection object nobody can predict" (L240): the hole list itself has no rule in this document.
4. The observation that holes lie in the top half ("the spectrum fills monotonically from below", L233-234) is used in the loss rule but not proved.
5. Section 5's statement "the distinct-level count is an exact function of the paired Jacobsthal value, so a spectral statistic of the operator determines F and vice versa" (L146-148) predates the round-26 correction (L203-209) and is not revised in place.
6. Parity corollary asserted at m11..m29 only (L199).

### g. CONSTRUCTION ARGUMENTS

1. Path decomposition: "Between consecutive openings at slots m and m+g the vertices m..m+g-1 are chained and the edge {m+g-1, m+g} is absent, so A is the disjoint union over the machine's gaps of PATH graphs" (L31-33). Completed.
2. "Every operator of the form diag(w) S^t + h.c. with w a 0/1 vector has maximum degree 2, hence is a union of paths and cycles ...: always degenerate, never repulsive." (L72-75). Completed.
3. The dichotomy: "The growth of the non-tensor sector happens exactly in the nilpotent direction, which has no spectrum at all. So NO operator of this machine can be GUE" (L86-88). The line stopped at L131-135: "any spectral attack on F is circular unless it goes through the nilpotent (spectrum-free) direction".
4. Multiplicity: "`b | g+1`, and for a FIXED `b` the values of `a` coprime to `b` arise from exactly the gaps `g = -1 (mod b)`, each contributing once" (L174-175). Completed.
5. Parity: "By the mirror parity law ... the only gap length with an odd count is `1`, so `Sigma(b)` is odd iff `b | 2` ... `A` never has a simple Perron eigenvalue, and the maximal gap never occurs exactly once." (L193-201). Completed, resting on the cited law.
6. "deleting levels only lengthens spacings, so a subset of a set with a hard gap keeps it" (L260-261). Completed for the absolute gap; the ratio form stopped at L265-269.

---

## 16. docs/novel/gear-cell-decomposition.md (lines 1-371, whole file)

### a. OBJECTS

1. `H_5(1) = sum_g W_1(g) e(g/5)`: "the DFT of the machine's gap histogram at gear 5" (L11-12).
2. Exposed set `A_p` (`|A_p| = p-2`); "`p-2` consecutive exposed phases span exactly `p` slots" (L20-22).
3. Cell matrix `M[i][s]`: the `(p-2) x (p-2)` integer matrix indexed by "(start phase `i`, `n mod (p-2)`), where `n` = the number of exposed `p`-phases the gap crosses" (L24-28).
4. Mirror involution `k -> -k`, which "pairs cell `(i,s)` with `(-(phase_i + Delta), s)`" (L29).
5. Gear-5 tables: `A_5 = {0,2,3}`, `Delta[i][s] = [[0,2,3],[0,1,3],[0,2,4]]`, "`T[r][v]` = #gaps starting at slot residue `r` with length `v (mod 5)`" (L35-36).
6. The three integers `(e,b,c) = (T[2][0], T[0][2], T[0][3])`, `a = N/3 - b - c`, and the gap residue classes `N_r` (L41-45).
7. Pole bracket `B = H(1-omega)/omega` (L63); `D := (N_0+N_1) - (N_2+N_4)` (L71); `alpha_r = beta_r - beta_{-r}`, `beta_r = N_{r+1} - N_r` (L75-76).
8. Mean arm: `((2-phi)n_side^2 - N)/(N-1)`, the mean of `What_j(omega)` over all proper depths (L131-133).
9. Phase-blind step model: "`M[i][s]` independent of `i`" (L139).
10. Corridor-renewal ladder: "model the openings as an independent thinning, at the rate fixed by the true mean gap, of the slots exposed mod `m`, and compute `E[omega^gap]` exactly by first passage on the `m`-cycle" (L146-148).
11. Endpoint cell matrix: "`C[a][b] = #{ gaps with o = a, o' = b (mod p) }`, `a, b in A_p`" (L319).
12. Gap-length class asymmetries `alpha_v = N_v - N_{-v}` (round 28), stated to be "a different pair" from round 25's bracket asymmetries (L361-364).

### b. EXACT LAWS

1. "`zeta^{gap}` depends ONLY on the pair (start phase `i`, `n mod (p-2)`)" (L24-25). Document status: "PROVED (elementary, complete as written) + SCRIPT-VERIFIED (exact integers)" (L193).
2. "CRT fixes the row sums (`N/(p-2)` each, exactly)"; "`(p-2)^2` cells, `p-2` mirror-fixed, hence `(p-2)(p-1)/2` orbits and `(p-2)(p-3)/2` free integers after the row sums. At `p = 5` that is THREE." (L28-31).
3. Gear-5 mirror equalities "`T[0][2] = T[3][2]`, `T[0][3] = T[2][3]`, `T[2][0] = T[3][0]`"; `N_0 = a + 2e`, `N_1 = N/3 - e - c`, `N_2 = 2b`, `N_3 = 2c`, `N_4 = N/3 - e - b`; "`N_2` and `N_3` are always even" (L39-47).
4. "THE MIRROR RELATION. `2 (N_1 - N_4) = N_2 - N_3`, exactly, at every machine." (L49-50). Asserted "at m11/13/17/19 from full-period scans AND at m11/13/17/19/23/29/31 from the census histograms" (L196-198).
5. Three-integer closed form: "`Re H_5(1) = phi*N/3 + (3-phi)*e - ((3phi+1)/2)*(b+c)`; `Im H_5(1) = (2 sin36 + sin72) * (b - c)`" (L55-56).
6. THEOREM: "`D := (N_0+N_1) - (N_2+N_4)` is ODD at every machine; equivalently `(N_2+N_3) - 2 N_0 = 2 (mod 4)`. The pole phase `126 deg` is NEVER attained exactly, at any machine." (L71-73). Asserted at every full-period machine (L200-201); `spiral29.py` defects "38, 282, 2998, 37306, 634182, 13462586 - all `= 2 mod 4`" at m11..m29 (L206-208).
7. Round-26 correction: "the antipodal gap has length 1 at every machine, so `W_1(1)` is the ONLY odd entry of the gap histogram; hence for EVERY modulus `p`, `N_1^(p)` is odd and every other `N_r^(p)` is even, and alpha_1(p) = ... = ODD, so `B_p` is never exactly real. EVERY gear is parity-obstructed" (L102-110). Proved in `mirror-parity-laws.md` 7.3 (cited).
8. GF(2) table: p = 5: 9 cells, 6 orbits, 3 free, 2 pole equations, obstructed; p = 7: 25, 15, 10, 3, not; p = 11..37 not (L93-97); to be read as "cell-orbit-obstructed" (L113-114).
9. Measured ratio `alpha_1/alpha_2` at m11..m37 (exact ladder, round 27): "-0.863636, -0.839286, -0.730507, -0.640249, -0.644811, -0.623140, -0.594340, -0.577765 (-1/phi = -0.618034)" (L261-262); exact m37 row "`alpha_1 = 4,107,707,379`, `alpha_2 = -7,109,650,222`" (L258).
10. Gear 7 versus gear 5 (bracket normalisation), measured: "`max|alpha|/N` = 0.259 -> 0.168 over m11..m37, versus gear 5's 0.141 -> 0.019"; "`arg B(5,1)` converges to 0 while `arg B(7,1)` climbs `-2.4 -> +17.0`" (L122-124).
11. Exact anchor: "`sum_{j=1..N-1} What_j(omega) = (2-phi) n_side^2 - N`, real positive ... Verified over ALL `N-1` depths, exactly and real, at m11 and m13" (L130-135).
12. Phase grading, measured: "`N_2/2N_1` = 1.200, 1.126, 1.100, 1.081, 1.072, 1.065 and `N_3/2N_4` = 1.833, 1.344, 1.239, 1.177, 1.146, 1.126 at m11..m29, and the blind model recovers `|H|` to 91.5%, 93.5%, 94.5%, 95.2%, 95.5%, 95.7%" (L140-143).
13. Corridor-renewal ladder table, y = 11..29, columns m = 5 to 85085 (L152-159); gate "at `m = P` the model reproduces the machine to `1e-9` (asserted)" (L149). "NO fixed corridor depth reproduces the flat 1.015." (L161).
14. Amplitude `|H_5(1)|/N * lam` at m11..m37, exact: "1.125953, 1.036230, 1.015003, 1.013946, 1.019315, 1.016081, 1.009970, 1.014085"; "OSCILLATES inside `[1.0100, 1.0193]` from `m17` on" (L283-289).
15. Round-27 cross-gates: "the total gap count equals `prod (q-2)` and the gap sum equals `P` at all eight machines; gap 1 is the ONLY odd histogram entry at all eight ...; `alpha_1` is odd at all eight" (L296-299).
16. Round 28, endpoint mirror law: "`C[a][b] = C[-b][-a]` exactly, at every machine (asserted cell for cell at m11..m23 for both gears)"; row and column sums "exactly `N/(p-2)` by CRT" (L321-326). Status: "SCRIPT-VERIFIED, exact, m11..m23, gears 5 and 7" (L305).
17. Round 28, leading orbit (deviation from `N/(p-2)^2` as a fraction of `N`): gear 5 `(0,2)` at +0.1111, +0.0869, +0.0759, +0.0684, +0.0631 (m11..m23); gear 7 `(0,2)` +0.0637 (m11), `(0,2)` +0.0448 (m13), `(0,0)fix` -0.0371 (m17), `(4,3)fix` -0.0337 (m19), `(4,3)fix` -0.0323 (m23) (L336-339).
18. Round 28 cross-check: gear 5's gap-length class asymmetries "`alpha_2 = 2 * alpha_1` EXACTLY at all five machines (`19/38`, `165/330`, `2199/4398`, `34069/68138`, `656539/1313078`)" (L353-355).
19. Endpoint normalisation: "`max|alpha|/N` decays `0.2815 -> 0.1651` at gear 5 and `0.2519 -> 0.0715` at gear 7" (L364-366).

### c. UNEXPLAINED REGULARITIES

1. The amplitude plateau: "OSCILLATES inside `[1.0100, 1.0193]` from `m17` on, with no monotone trend ... Neither model's asymptotic direction is confirmed by the data; what is established is that the quantity is not settling and not breaking, at least to `m37`." (L288-294). Round 25 called the flatness "the cancellation of those two drifts" (L162-164); round 27's m31 -> m37 move went against one model and against prediction P8 (L289-292).
2. The ratio ladder `alpha_1/alpha_2`: monotone from -0.864 to -0.578, passing through `-1/phi`; "the convergence itself is measured, not derived" (L234-235); round 27: "The apparent golden limit was a coincidence" (L274-275). No mechanism for the ladder.
3. Gear 7's leading orbit "MIGRATES, AND FROM m17 ON IT SITS ON A MIRROR-FIXED CELL" (L341-342); gear 5's is stable. No mechanism for the migration.
4. "Gear 7's three asymmetries are in no fixed ratio and REORDER (`alpha_2` largest at m11..m17, `alpha_3` at m19..m23)" (L357-358).
5. "`arg B(7,1)` climbs `-2.4 -> +17.0`" (L124). Measured only.
6. The phase-graded part of the amplitude "is SHRINKING" (L144-145): ~8.5% to ~4.3% over m11..m29. Measured only.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. The 126-degree pin as an exact statement: "The pole phase `126 deg` is NEVER attained exactly, at any machine" (L72-73); "the PIN was already refuted by drift (Refuted 17), and it is now refuted a second, independent way - by parity, as an exact impossibility" (L216-218). Class (ii) (theorem in the text), with class (i) drift cited. Scope stated: "it kills the *pin* as an exact statement, not the empirical closeness" (L86-87).
2. "Gear 5 is the only parity-obstructed gear" (L118): "FALSE about the machine, and true only about the GF(2) test that produced it" (L100-101). Class (ii), citing `mirror-parity-laws.md` 7.3. (The sentence reappears in the round-28 text at L348, after the correction.)
3. Backlog U2, the 1.015 amplitude as an invariant: "closed as posed: the `1.015` amplitude is not an invariant, it is the scale `lam = 23.92` at which the depth-1 arm meets the mean arm, and the flatness over m17..m29 is a two-drift cancellation. No further model is needed." (L219-221). Closed by the exact anchor (L130-138) and the model ladder (class (i), table L152-159). Round 27 then records that the plateau persists to m37 and that neither model's direction is confirmed (L288-294).
4. A fixed corridor depth as the model of the plateau: "NO fixed corridor depth reproduces the flat 1.015." (L161). Class (i).
5. The golden limit: "The ratio does not converge to `-1/phi`; it CROSSES it ... THE RATIO DOES NOT HUG IT ... The apparent golden limit was a coincidence of where the two ladders happened to sit at the machines then measured." (L264-275). Class (i), quoted: "ratio `-0.577765`" at m37, "`+0.0403` past it" (L259, L266).
6. Pre-registered round-27 prediction P8 (the m31 -> m37 amplitude move is DOWN): "The `m31 -> m37` move is UP ... against this lane's own pre-registered round-27 prediction P8" (L289-292). Class (i).

### f. LOOSE ENDS

1. U7: "its 'why so much slower' half is answered only in the endpoint normalisation, and remains open in the bracket normalisation it was originally asked in" (L369-371); round 25's "gear 7's asymmetries decay far more slowly" "was NOT reproduced here" (L367-368).
2. The amplitude: "not settling and not breaking, at least to `m37`" (L293-294).
3. The ratio ladder after the crossing: increments "decaying, but the ladder is not turning round" (L267-268); no limit is identified ("no golden limit is in evidence", L280).
4. "The `(2-phi)/9` decorrelation floor is a HEURISTIC limit (asymptotic uniformity of the next opening's residue), not a theorem" (L210-211).
5. "Not yet checked (no web access in this lane). Suggested terms: ..." (L241-247).
6. "The census-file defect found by the parity law (missing wrap gap in every full-period `ghist` row) is a process finding for the whole team." (L224-225).
7. "the free-integer count `(p-2)(p-3)/2` is another 'arity' that grows with the gear" (L232-233). Not taken further.
8. Round 28 covers m11..m23 only (L305).
9. Why gear 7's drift moves onto mirror-fixed cells: not addressed (L341-349).

### g. CONSTRUCTION ARGUMENTS

1. The cell decomposition: "Openings avoid `p`'s two teeth, so they lie on the exposed set `A_p` (`|A_p| = p-2`), and `p-2` consecutive exposed phases span exactly `p` slots. Hence ... `zeta^{gap}` depends ONLY on the pair (start phase `i`, `n mod (p-2)`)" (L20-25). Completed.
2. "CRT fixes the row sums ..., and the mirror involution `k -> -k` pairs cell `(i,s)` with `(-(phase_i + Delta), s)`", leaving `(p-2)(p-3)/2` free integers (L28-31). Completed.
3. The parity theorem: "(b) reads `2 (b + c - e) = N/3`. But `N = prod (q-2)` is a product of odd numbers, so `N/3` is ODD and (b) is unsatisfiable" (L68-69); "the two sines are `Q`-independent, so realness with integer `alpha` forces `alpha_1 = alpha_2 = 0`, while `alpha_1 = -D` is odd" (L77-78). Completed. Scope line L85-87: "the parity floor forces the deviation to be nonzero but only by `~1e-6` degrees".
4. Every gear: "the antipodal gap has length 1 at every machine, so `W_1(1)` is the ONLY odd entry of the gap histogram; hence for EVERY modulus `p` ... `B_p` is never exactly real" (L103-109). Completed.
5. "What the machine does instead is drive the RATIO to the irrational golden direction" (L78-79). Stopped at L270: "THE RATIO DOES NOT HUG IT."
6. Codimension: "at `p = 5` realness is ONE ratio of two integers approaching one irrational direction; at `p = 7` THREE independent asymmetries must vanish at once" (L119-121). Stated as the structural asymmetry.
7. Endpoint mirror: "the mirror `k -> -k` sends the gap `(o, o')` to `(-o', -o)`, so `C[a][b] = C[-b][-a]` exactly" (L321-324). Completed.
8. Round-28 reading: "the mirror constrains PAIRED orbits ... and says NOTHING about the anti-diagonal. A drift that has migrated onto fixed cells is precisely a drift the parity argument cannot reach." (L344-348). Stopped at L368-371 (the bracket-normalisation half "remains open").

---

## 17. docs/novel/golden-spectral-gap.md (lines 1-88, whole file)

### a. OBJECTS

1. `A_q = Z_q - {u, -u}`, `u = 6^{-1} mod q`; per-gear DFT `hat_q(0) = q-2`, `hat_q(j) = -2 cos(2 pi j u / q)` "(j != 0, always real)" (L15-17).
2. Global transform on `Z_P`: `hat(j) = prod_q hat_q(j (P/q)^{-1} mod q)` (L19-20).
3. The golden gap: `max_{chi != trivial} |hat(chi)| / hat(trivial) = phi/3` (L22-25).
4. Tripled teeth: `{3u, -3u} = {(q+1)/2, (q-1)/2}`, "adjacent residues at the antipode" (L31-32).
5. The golden line: "the dominant oscillatory line of the log gap histogram ... at frequency 2/5" (L47-48).

### b. EXACT LAWS

1. `hat_q(j) = -2 cos(2 pi j u / q)` and the factorisation of the global transform (L15-20). Status: "PROVED (elementary, lines above) + SCRIPT-VERIFIED" (L53); "per-gear closed form vs direct DFT for gears 5..43 (max deviation 8e-14) ... global factorisation vs FFT at machine 17 over all 85085 frequencies (max deviation 4e-11)" (L58-61).
2. GOLDEN GAP: "hat_5(2) = -2 cos(4 pi/5) = phi = (1+sqrt 5)/2 exactly, and for every machine containing gear 5, max_{chi != trivial} |hat(chi)| / hat(trivial) = phi/3 = 0.53934..., attained only by gear 5's local-frequency +-2 mode" (L22-27). Proved in text; "confirmed by full character enumeration at machines 13 and 17" (L61-62).
3. T3 LAW: "6u = 1 (mod q) forces 3u = (q+1)/2 (mod q) ... hat_q(3) = -2 cos(pi/q) -> -2, near-extremal for a 2-point set, for every prime gear q >= 5" (L31-34). Status: "KERNEL-CHECKED since round 20 (`LiteralCapTable.tripled_teeth_antipode` in proofs/LiteralCapTable.lean ... for every gear forever - standard three axioms)" (L53-56); "asserted for all primes 5 <= q <= 100000" (L59).
4. "the round-19 identity 2u = 3^{-1} mod q" (L35-36), cited.
5. Measured (round 20): "the dominant oscillatory line of the log gap histogram at machines 29/31 is the golden line at frequency 2/5, and dividing by the closed-form arithmetic factor removes 99.6%+ of its power" (L46-49); "measured at machines 23/29/31" (L62).

### c. UNEXPLAINED REGULARITIES

1. "the project's repeated empirical finding that gear 5 controls all corridor phenomenology (AP lemma, adjacent-gap exclusion, address pinning)" (L43-45): the golden gap is offered as its "spectral-gap form"; no derivation of those phenomena from the gap is given here.
2. The golden-line collapse "removes 99.6%+ of its power" (L49): the remainder is not discussed.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

none.

### f. LOOSE ENDS

1. "whether a genuine large-sieve inequality on W_j (window counts) can be run from the exact spectrum is an open next construct" (L78-80).
2. "Any future large-sieve or spectral bound on window counts starts from these exact coefficients." (L68-69).
3. "the gap phi/3 bounds how fast exposure equidistributes" (L77-78): stated, not developed.
4. "Not yet checked (agent without web access). To check: ..." (L84-88).

### g. CONSTRUCTION ARGUMENTS

1. "Each gear blocks two residues (teeth) mod q, so its indicator is a two-term exponential sum, and the whole machine's Fourier transform factorises over gears." (L5-7). Completed.
2. The gap is gear 5's alone: "all other gears contribute max ratio 2 cos(pi/q)/(q-2) < phi/3, and mixing gears only shrinks the product" (L27-29). Completed.
3. "6u = 1 (mod q) forces 3u = (q+1)/2 (mod q), so the tripled teeth {3u, -3u} = {(q+1)/2, (q-1)/2} are adjacent residues at the antipode" (L31-32). Completed (kernel). The line stops at L78-80 (the large-sieve use is "an open next construct").

---

## 18. docs/novel/island-witness-integers.md (lines 1-155, whole file)

### a. OBJECTS

1. The column of `q^2`: "`q^2` sits at the top of a column `k_0 = (q^2 - 1)/6`; the column `k_0 + i` carries the pair `q^2 + 6i - 2`, `q^2 + 6i`" (L8-10).
2. Strike: "Let the machine be every prime `5 <= g <= q`; gear `g` strikes offset `i` when it divides one of the two members" (L10-11).
3. `d = 2 x 6^{-1} (mod q)`: "the distance from `q^2`'s column to the next place where `q`'s own tooth would land" (L11-12).
4. Islands (for bound 7): "Four of the offset classes modulo 35 - `i = 5, 10, 12, 17` - can be struck by neither gear 5 nor gear 7, whatever `q` is" (L14-15).
5. The island witness (parent's finding): "at least one island below `d` is struck by no gear at all" (L16-17).
6. Permanently unreachable (barred) classes of a gear: the offsets a gear "can never reach when `q` is coprime to it", decided by `g mod 8` (L22-24); parent's bar size `|Bar(g)| = (g + 1 - chi(2) - chi(-2))/4` (L86).
7. One-class witness (L43-47) and short-arc witness (L49-51).
8. Cover number `K(d)`: "Let every gear `g > 7` be free to take any nonzero quadratic residue `r` as its value of `q^2 (mod g)` ... which places its two strike classes at `(2 - r) 6^{-1}` and `-r 6^{-1}`, i.e. two classes modulo `g` at the fixed separation `2 x 6^{-1}`. Let each gear be used at one phase. Define `K(d)` as the fewest gears that can then strike every island below `d`." (L53-57).
9. Counting requirement: "how many gears it takes for the strike budget `sum 2/g` to reach 1" (L65).

### b. EXACT LAWS

1. The divisor rule: "If a gear `g` divides `q` then `q^2` is `0` modulo `g`, so the two offsets it strikes are ... `i = 0` and `i = 2 x 6^{-1} (mod g)` ... whether each is one of the gear's permanently unreachable classes is decided by `g mod 8` - 0, 1, 2, 1 of the two, for `g = 1, 3, 5, 7 (mod 8)`" (L20-24). Status: proved (L115-118); `iw_slack.py` "exhaustively over every gear `5..2000` and every offset class: 0 exceptions" (L100-101).
2. The multiple-of-five law: "If `5 | q` then gear 5 strikes every island class and the witness fails, at every size, without exception (13,333 of 13,333 multiples of 5 coprime to 6 below 200,000)" (L28-29). Status: "proved, not merely measured" (L118).
3. "If `gcd(q, 5) = 1` the witness holds for every integer `q` coprime to 6 above 2,849 - prime or composite (52,574 integers, 0 exceptions), and above 1,649 if also `7 !| q` (45,338 integers, 0 exceptions)" (L31-33). Status: MEASURED to 200,000 (L118-120).
4. "The full list of failures coprime to 35 is finite and explicit: `11, 17, 23, 29, 41, 53, 73, 113, 121, 137, 173, 197, 233, 247, 263, 341, 353, 461, 683, 1151, 1487, 1649`" (L38-41), within the sweep to 200,000.
5. One-class witness: "`i = 12 (mod 35)` from `q = 5477`, `i = 5` from 7,109, `i = 10` from 11,717, `i = 17` from 13,001 - 0 exceptions in every case up to 200,000" (L44-45). Measured (primes).
6. Short-arc witness: "for every prime in `(20000, 200000]` one sits inside `[1, 0.152 d)`, and its absolute offset never exceeds 2,392 anywhere in `1487 < q <= 200000`, against an arc `d` running to 133,331" (L49-51). Measured.
7. `K(d)` = 3, 4, 6, 9, 14, 20, "21 .. 31" at `d` = 35, 70, 140, 280, 560, 1,120, 2,240; counting requirement 2, 4, 5, 7, 9, 10, 11 (L59-63). Status: exact ILP, "certified optimal by HiGHS at `d <= 1120`" (L112-113).
8. "a failure of the witness at arc `d` forces `q` into a residue class modulo a product of at least `K(d)` gears, and the smallest such product is `1.1 x 10^32` at `d = 1120`, where `q` itself is about `3 x 10^3`" (L67-69).
9. Reproduction of the parent: "17 prime failures at `B = 7`, largest 1,487; 232 at `B = 13` with largest 18,839 inside `q <= 20000`" (L97-99).
10. Document status: "SCRIPT-VERIFIED (finite), exact - no sampling" (L94); "Everything about the *existence* of a free island above a threshold is MEASURED with the exception counts stated." (L118-120).

### c. UNEXPLAINED REGULARITIES

1. The witness holds for every integer coprime to 30 above 2,849 (52,574 integers, 0 exceptions, L31-32). Existence is "MEASURED" (L118-120); no mechanism is given.
2. A single island class suffices above its own threshold (5477, 7,109, 11,717, 13,001), "0 exceptions in every case up to 200,000" (L44-45). No mechanism.
3. The unstruck island's "absolute offset never exceeds 2,392 anywhere in `1487 < q <= 200000`, against an arc `d` running to 133,331" (L50-51). No mechanism.
4. "composites coprime to 30 satisfy the witness at exactly the primes' rate and stop failing at the same place" (L37-38).
5. `K(d)` grows (3 to 20) while the counting requirement stalls (2 to 10) (L59-67). The one-clause account given: "because the two classes a gear may place sit at a separation fixed by the modulus and cannot be tuned" (L80-82); no growth law for `K(d)` is stated.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. The free-island count: "the twin-prime singular series (the free-island *count* tracks it and is reported as a rate and stopped)" (L89-90). Class (iv) (closed as a count / rate), with an outside name attached (class (iii)).
2. Counting through islands (parent's N-R5): "(d) is precisely the statement that N-R5 does not control what the adversary must do" (L88-89); "The counting requirement ... is bounded, at about a dozen gears whatever `d`. The actual cover number is not" (L65-66). Class (i): the `K(d)` table (L59-63).
3. The witness for `q` divisible by 5: "the witness fails, at every size, without exception" (L28-29). Class (ii): proved in the text (L115-118).
4. Recorded stops of the parent branches: "the interaction that branches R2.a.i and R2.a.i.a both stop at - that the `2 pi(q)` progressions do not cover the arc `[1, d)`" (L124-125); "where every counting quantity in this line has stalled" (L128). Recorded, not classified further in this document.

### f. LOOSE ENDS

1. "The cover number is the first thing found under R2 that increases with scale while the counting margin does not, so it is where a proof of the witness would have to live." (L128-130). No proof attempted here.
2. Existence of a free island above the thresholds is measured only (L118-120), to `q <= 200000`.
3. `K(2240)` is bracketed "21 .. 31" (L62); `K(d)` certified optimal only at `d <= 1120` (L113).
4. "(b), (c) make that local statement much cheaper to aim at" (L141).
5. "NOT YET CHECKED (no web access in this lane). Searches to run: ..." (L147-150).
6. "Index line for `docs/novel/README.md` (to be added by the manager - this lane is not permitted to edit that file)" (L152-155).

### g. CONSTRUCTION ARGUMENTS

1. Where primality enters: "If a gear `g` divides `q` then `q^2` is `0` modulo `g`, so the two offsets it strikes are the ones where a member vanishes: `i = 0` and `i = 2 x 6^{-1} (mod g)`. Neither `0` nor `-2` is a *nonzero* square, so those are offsets the gear can never reach when `q` is coprime to it ... Gear 5 is `5 (mod 8)`, so both its classes are unreachable ones, and they are exactly `i = 0, 2 (mod 5)` - which is where all four islands lie" (L20-26); "a gear that divides `q` does not lose its strikes, it *relocates* them onto its own permanently unreachable classes" (L77-78). Completed for the failing direction. For `gcd(q,5) = 1` it stopped at L118-120: existence "is MEASURED".
2. The cover number: "a failure of the witness at arc `d` forces `q` into a residue class modulo a product of at least `K(d)` gears" (L67-68), because "the two classes a gear may place sit at a separation fixed by the modulus and cannot be tuned" (L80-82). Stopped at L128-130: "it is where a proof of the witness would have to live."
3. Completeness of the adversary's moves: "a covered set of size `>= 3` needs two islands in one class so `g < d`; a covered set of size 2 across the two classes needs `g | 3(i - j) - 1` so `g <= 3d`; a covered set of size 1 is available for every island at infinitely many gears above `3d`" (L107-110). Completed.

---

## 19. docs/novel/j2-lower-ladder.md (lines 1-367, whole file)

### a. OBJECTS

1. `h_2`: "Ziller-Morack's free-class paired Jacobsthal function (`A288815 = 6 A072753 + 6`), the adversary of the wall's face 5a. It is NOT the machine's real-teeth record `F(M)`: the real twin-candidate gap at `p_n#` is `6 F(M)` (12, 30, 42, 66, 108, 150, 204 for n = 3..9), strictly below `h_2` from n = 5." (L3).
2. `j_2(P(z)) - 1`: "the longest interval [1, L] such that for some even E every n in [1, L] has n or n + E divisible by a prime <= z" (L14-15); restated as "every z-ROUGH n in [1, L] has n + E divisible by some prime <= z" (L18).
3. The ordinary (one-class) Jacobsthal problem `j`: "the same statement with 'every z-rough n' replaced by 'every n'" (L20-21).
4. The construction's sets and phases: `T_0 = {1} cup {primes in (z, L]}` (L134); GREEDY PHASE over odd primes `p <= w := z^{1-eps'}` (L136-143); MATCHING PHASE giving "each surviving q in T its own unused prime p in (w, z]" (L145-146); `A(w) = prod_{3<=p<=w} (p-2)/(p-1)` (L141).
5. The extreme-value model: "survivor density V(z), largest gap ~ log(period x density)/density", giving `h_2 ~ 2.56 z (log z)^2` and `j ~ 1.78 z log z` (L52-54).
6. Covering capacity `sum_p omega(p)/p` (L78-79).
7. Paired-minus-ordinary LOCAL EXPONENT gap (L58-60).
8. `j_k`: "the k-classes-per-prime Jacobsthal function" (L213).
9. The layered construction: "class 0 on a SPLIT range `[2,P) u (z1,x/4]`" with the second class "running the identical trick on `n+2` instead of `n`, so the joint survivor set is the twin primes rather than the primes" (L219-223).
10. The named problems (P1) to (P5) (L92-107, L257-264).

### b. EXACT LAWS

1. The restatement 1a: "proved, one line, script-checked exactly at z = 3..13"; "Brute-forced against Ziller-Morack's h_2 at z = 3, 5, 7, 11, 13: exact agreement" (L12, L23-24).
2. THEOREM (P1): `h_2(P(z)) >= (1/(2 e^{-gamma} C_2) + o(1)) z log z = (1.3490 + o(1)) z log z` (L28). Status: "proved; certificates verified by independent sieve at z = 13..10^5" (L26); proof in section 3 (L128-152); certificates at z = 13, 19, 43, 73, 200, 10^3, 10^4, 10^5, "at every z with known h_2 the reached L is <= h_2. All asserted." (L154-158).
3. Certificates as run: "L/(z (log z)^2) sits near 0.7 for z = 10^3..10^5 (varying < 1.25x) while L/(z log z) climbs" (L37-38). Measured.
4. On Ziller-Morack's 21 exact values: "c z^2 and c z (log z)^2 fit EQUALLY WELL (implied-constant spread 1.87x each)"; "h_2/(z^2-z) FALLS 0.962 -> 0.499 over z = 13..73; h_2/(z log^2 z) RISES 1.754 -> 1.951" (L47-51). Measured.
5. Model comparison: "measured/model is 0.78-0.92 for h_2 (z >= 7, excluding the z = 5 outlier 1.64) and 0.34-0.47 for j" (L54-55). Measured.
6. Local exponent gap "measured on ranges 11..29 / 23..47 / 43..73 / 11..73, is 0.753 / 0.474 / 0.328 / 0.568 - always in (0.2, 0.8) ... ASSERTED in-script" (L58-62).
7. "h_2/j runs 1.33x..2.51x the density ratio W(z)/V(z) ..., drifting UP; in exponent terms h_2/j = (W/V)^t with t = 1.22..1.51" (L63-65).
8. Capacity: paired `sum_p omega(p)/p` is 2.19/2.41/3.01 at z = 13/19/73 against ordinary 1.34/1.46/1.76; "The ordinary capacity reaches those same paired values at z ~ 4e3 / 5e4 / 3e5 / 6e6 (computed exactly in-script)" (L79-83).
9. `A(w) = (2 e^{-gamma} C_2 + o(1))/log w` "(standard; in-script check: ratio 1.0000 at w = 10^6)" (L141-143).
10. Round 25 (bookkeeping): `j_k(P(x)) >> x A^(2k-1) C^k/((5k)^k B^(2k))`; `h_2(P(z)) >> z (log z)^3 (logloglog z)^2 / (100 (loglog z)^4)` (L211-217). Status then: "asymptotic bookkeeping, NOT a written-out proof. SUPERSEDED BY SECTION 8" (L226-227).
11. THEOREM (P2'), round 26: "Let pi_2(t) <= c_1 t/(log t)^2 for t >= t_1. Then h_2(P(z)) = j_2(P(z)) >= ( 1/(18 c_1) + o(1) ) z (log z)^3 (lll z)^2 / (ll z)^4"; constant "0.0127524" with Lichtman's `c_1`, "0.0052597" with Selberg's; general k form (L281-292). Status: "it is a theorem" (L227); `research/j2_layer_proof.py`, "ALL ASSERTIONS GREEN" (L278).
12. "The greedy lemma is EXACT, not approximate. Two classes mod p always capture at least `2N/p` - no `O(N/p^2)` loss (proof in the write-up, 40,000 random distributions asserted)." (L296-298).
13. "`P = A^5` is admissible only for `k <= 3`; for `k >= 4` it is too small and round 25's `(5k)^k` is too optimistic. The POWER `2k-1` ... is unaffected." (L303-305).
14. k = 1 calibration: "returns `(1+o(1)) x A C/B^2` against Rankin's proved `e^gamma = 1.781072` - ... our constant a factor 1.781 BELOW his" (L309-312).
15. "the construction does not exist at all below `log z ~ 300`, because the greedy range `[P, z1]` is empty there" (L272-274).
16. The sandwich, final form (L342-347): proved lower (P1); proved lower (P2') `(0.01275+o(1)) z (log z)^3 (lll z)^2/(ll z)^4`; heuristic `~2.56 z (log z)^2`; "proved upper p_n^8.04162 explicit / p_n^(4.266+eps) by citation". (Earlier lines give the explicit upper as "z^15", L100 and L163, and the gap as running "to `z^7.94`", L262.)

### c. UNEXPLAINED REGULARITIES

1. The greedy's measured extra logarithm: "L/(z (log z)^2) sits near 0.7 for z = 10^3..10^5 (varying < 1.25x) ... the construction as executed already tracks the one-extra-logarithm law; only its worst-case analysis loses the second log" (L37-40). Not proved ("named, not attempted this round", L174-177).
2. Opposite drifts on the 21 exact values: `h_2/(z^2-z)` falls, `h_2/(z log^2 z)` rises; "Neither settles." (L50-51).
3. `h_2/j` against the density ratio "drifting UP", `t = 1.22..1.51` (L63-65).
4. "the z = 5 outlier 1.64" in measured/model (L55).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

1. Round 23's "TRUTH: h_2 ~ (p_n^2 - p_n)/2 (measured)": "That reading is UNSUPPORTED BY ITS OWN DATA" (L44-45); "downgraded to 'one of two readings, and the less supported one'" (L72-74). Class (i), quoted: "h_2/(z^2-z) FALLS 0.962 -> 0.499 over z = 13..73" (L50-51); exponent gap "0.753 / 0.474 / 0.328 / 0.568 ... never near the +1.0 that quadratic-vs-linear separation requires" (L60-61).
2. Round 23's capacity argument: "RETRACTED: capacity is not scale-free. The ordinary capacity reaches those same paired values at z ~ 4e3 / 5e4 / 3e5 / 6e6 (computed exactly in-script), where the ordinary answer is still z^{1+o(1)}." (L81-84). Class (i) (in-script values).
3. Round 23's open problem "prove h_2 >> p_n^{1+delta}": "is, on 1c's model, asking for something FALSE, and its justification was 1d" (L89-90). Closed on a model and a retracted justification; no refuting instance. Does not fit (i)-(v) cleanly; the model it rests on is itself demoted in section 7a (L237-253).
4. The extreme-value model as truth or ceiling: "the extreme-value model is NOT a ceiling" (L237); "the word 'TRUTH' must not be attached to the model" (L252); "now PROVED not to be one" (L345-346). Class (ii): theorem (P2') (L281-284).
5. (P2): "superseded" (L257) and (P2') "DISCHARGED" (L355). Closed by proof (class (ii) in the sense of settled inside the repo).
6. (P3), the paired-Iwaniec upper question: "Price: NOT REACHABLE. `j_2 >= j` (collapse transfer), so a polylog bound for `j_2` gives one for `j`; the record there is still Iwaniec 1978's `j(P(z)) << z^2`, a full power of z, unmoved for 48 years. This lane will not attempt it." (L358-361). Class (iii): closed by an outside record, with no refuting instance.
7. Upgrading the construction to FGKT strength: "its k = 2 analogue needs many TWINS in one residue class - a lower bound for twins, i.e. the parity barrier. The construction is parity-free exactly because it stops at Rankin level. That is structural, not a gap to be closed later." (L313-317). Class (iii): closed by the label "the parity barrier".
8. Finite-z content of the layering: "There is no finite-z content. The pre-registration predicted the layering would be a LOSS at reachable z; that was wrong in mechanism - the construction does not exist at all below `log z ~ 300`" (L271-274). Class (ii): argument in the text.
9. First appearance of the order `z log z`: "(P1) is NOT the first appearance of the order `z log z` for this system" (L330), citing FKMPT Remark 7 (L321-326). Class (iii), applied to the novelty claim.
10. A draft claim "tracks W/V within 1.3x": "the assertion gate caught the overstatement and the honest numbers are these" (L67-68). Class (i).

### f. LOOSE ENDS

1. "FALSIFICATION TARGET (decidable): one exact h_2(p_n#) beyond p_n = 73 separates the models ... a dedicated run at 151+ decides." (L109-112); restated at L265-267 and L365-367. No such run is reported.
2. (P3): open (L98-101), then "PRICED ... NOT REACHABLE" (L356-361); "the sharpened conjecture `h_2 = z(log z)^{3+o(1)}`" (L362).
3. "(P5), the k-class family upper side, remains open" (L363-364; posed L263-264).
4. "whether greedy's measured extra logarithm (1b) can be proved directly (the size of the largest residue class of the primes in (z, L] mod p is a mean-value / large-sieve statement - named, not attempted this round)" (L174-177).
5. (P4), the reframe of ZM Conjecture 6 as "TRUE WITH ROOM" (L102-107), rests on 1c's model; after the model is demoted in 7a (L237-253) (P4) is not restated.
6. The header note (L3): `h_2` "is NOT the machine's real-teeth record `F(M)`"; the document does not say what its bounds imply for `F(M)`.
7. FKMPT "does not treat two free classes per prime. Flagged RELAY-SOURCED; re-verify verbatim before citing." (L195-198). Section 8-bis reads the paper first-hand and reports that Remark 7 "names our sieving system explicitly" (L321-326); the round-24 sentence is left in place.

### g. CONSTRUCTION ARGUMENTS

1. The restatement: "The n that are themselves divisible are covered for free, so the condition is exactly: every z-ROUGH n in [1, L] has n + E divisible by some prime <= z ... the paired problem covers a set THINNER BY A FACTOR ~ log z - one logarithm, not a power" (L15-23). Completed.
2. "for h_2 the free 0-classes eat every smooth number, and c z log z becomes elementary" (L124-125). Completed (as (P1)).
3. The greedy step: "every element of the current survivor set T is coprime to p, so T meets only the p - 1 nonzero classes mod p, and the largest holds at least |T|/(p-1) elements" (L137-139). Completed.
4. The layering: "class 0 on a SPLIT range ... buys a full log of thinning where its Mertens entitlement is only O(1) ... and the paired problem's SECOND class buys the same gain a second time by running the identical trick on `n+2` instead of `n` ... Only an UPPER bound on twin primes is needed (Brun/Selberg), so the construction is parity-free." (L219-224). Completed as (P2'). Stopped at L313-317: "Why the construction cannot be upgraded to FGKT strength ... a lower bound for twins, i.e. the parity barrier."
5. "the construction does not exist at all below `log z ~ 300`, because the greedy range `[P, z1]` is empty there" (L272-274). Completed.
6. The header's separation of adversary and machine: `h_2` is the "free-class" function, and "the real twin-candidate gap at `p_n#` is `6 F(M)` ..., strictly below `h_2` from n = 5" (L3). Stated as a note; the line stops there.

LANE 26 COMPLETE
