# docs/novel/bare-word-uniform-cap.md

## Objects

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

## Laws, each with its status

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

## Regularities whose mechanism is open

1. `PSORD = 4` is empty: "a class that admits a 4-letter bare alternation admits a 5-letter one" (L92-93); called "a small, checkable rigidity of the 35-state corridor walk" (L159-160). Established by enumeration / kernel (`psord_ne_four`, L190); mechanism: open.
2. `PSORD` "takes only the values 1, 2, 3, 5" with counts 24/4/14/6 (L78, L82-86): enumeration only, mechanism: open for the class sets.
3. The non-bare half: "the non-bare half is 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53 - it takes every value from 0 to 3" (L230-231); "leaves the other half visibly growing" (L232). mechanism: open for the step pattern.
4. `L_bare` strictly below the cap at m19 (2 vs PSORD 3), m23 (1 vs 2), m31 (3 vs 5), m47 (4 vs 5) (table rows L132, L133, L135, L139); "in fact `<= 1` at six of them" (L142). The m37/m41/m43 cases are explained (L233-235); the others have reason: open.

## Construction arguments

1. A bare word must alternate: "By the alternation rule a bare word is forced to be the alternation `a b a b ...` or `b a b a ...` - there is no other bare word of any length" (L24-25); because "`a` and `b` lie in the two different nonzero classes mod `q'`, and neither is `0 mod q'`, so no letter of a bare word is transparent. T3 therefore forbids two consecutive equal letters" (L58-60). Completed (PROVED, L172).
2. A realised word's offsets must avoid every gear's teeth: "`k, k+a, k+a+b, k+2a+b` are all OPENINGS of `M`, so for every gear `g` of `M` none of them is at a tooth of `g`: `k + X_A subset E_g (mod g)`. Applying this to `g = 5` and `g = 7` (both in `M`) exhibits the translate" (L65-68). Completed to `L_bare(M) <= PSORD <= 5`.
3. The cap depends on the incoming prime only: "That `PSORD` is a function of `q' mod 210` alone is the content of `3a = q' -+ 1`: `a mod 5` and `a mod 7` are determined by `q' mod 3, 5, 7`, and so are the offset sets `X` mod 5 and mod 7" (L90-92). Completed.
4. Why the bare half is boundable: "What makes the bare half different is that its alphabet has exactly TWO letters at every machine, forever, while the full legal alphabet grows like `3F(M)/q'`" (L154-156).
5. Small machines: "`F(M) < q'` there makes every legal letter bare", turning the cap into `L(13) = 1` and `L(17) = 1` (L203-205). Applies at m13 and m17 only.

## The owner's words

none (the document addresses "the manager" at L253 and "Formalist" at L214; no words of the human are quoted).

## Open leads

1. No verdict in the document.
2. "The remaining non-kernel statements are listed for Formalist in the round-31 append to `agents-shared.md`." (L213-215).
3. "requirement (B) - `L(M)` bounded - is now EXACTLY '`L_pad(M)` bounded'. The crux has shrunk from all legal words to the words that use a letter of size `>= q'`." (L222-224). Left open.
4. Section 5: "Boundedness of `A_kill = L + 1` (the project's crux, now reduced to `L_pad`); requirement (D) and the tolerance route; Jacobsthal-type extremal problems for the two-teeth sieve" (L245-247).
