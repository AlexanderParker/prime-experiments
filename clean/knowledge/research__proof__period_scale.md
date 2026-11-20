# research/proof/period_scale.md

## Objects

- a1. **Column `k`; `u_g`** (lines 105-107): "Column k is the pair (6k-1, 6k+1). Gear g (a prime >= 5) strikes column k iff k = +- 6^{-1} (mod g); write u_g = 6^{-1} mod g".
- a2. **BOTTOM machine; twin candidates** (lines 18-20, 109): "the gears {5..q}. Period P = prod_{5<=g<=q} g columns (6P consecutive numbers). Its openings over one period are the twin candidates: exactly N = prod (g-2) of them (CRT, proved)."
- a3. **TOP machine; `Z`** (lines 21-22, 110-112): "the gears above q. Only the gears up to Z = isqrt(6P+1) act on columns below P, so the top machine on this track is the primes in (q, Z]"; "built the same way, every gear starting at column 0, no exemptions."
- a4. **Home column; placed; home strike** (lines 23-26, 113-115): "the column that holds the prime g itself, h(g) = round(g/6) ... A top gear is placed on the track at its home column."; "A home strike is a top gear meeting its own home column; the member it divides there is the prime itself."
- a5. **Proper teeth; strike; kill** (lines 27-29, 33-34): "gear g kills column k iff k = +- u_g (mod g) and k != h(g)"; "'Strike' = a top gear meeting a bottom-open column; 'kill' = a strike that is not the gear's home column."
- a6. **Doubly occupied placement** (lines 30-31): "a column carrying two top gears, i.e. a twin prime pair inside the top machine's own range."
- a7. **The clutch; four cells** (lines 116-117): "every column of [0, P) classified by the pair (bottom state, top state): both open, bottom-open/top-closed, bottom-closed/top-open, both closed."
- a8. **Twisted machine `M^(g,eps)`** (lines 118-126): "the set of integers m with m != 0 (mod h) and m != -eps * 2 g^{-1} (mod h) for every bottom gear h, in the class m = -eps * g^{-1} (mod 6). Same shape as the bottom machine but with separation 2 g^{-1} instead of the machine's own 2 * 6^{-1}: the coherent family c/r of W3 ... at c = 2, r = g."
- a9. **`k_min`** (line 136): "floor((q+1)/6) + 1 is the first column both of whose members exceed q."
- a10. **Strike counts `X_g`, `X_{g,h}`** (lines 71, 74, 365): "X_g = bottom-open columns of [0,P) struck by top gear g".
- a11. **Coupling** (lines 186-194): the both-open count over "bottom density x top density x P".
- a12. **Home-only sub-cell** (lines 202-216): bottom-open / top-closed columns whose only top strikes are home strikes.
- a13. **The placement prefix** (lines 283, 307-308): "[1, ceil(Z/6)] - 2,490 columns of 37,182,145 at q = 23."
- a14. **The window (in the clutch)** (lines 254, 262-266): window top column (q^2-1)/6; "exactly the part of the period on which the clutch has no interaction".
- a15. **One-tooth machine / placement set** (lines 62-65, 319-322): "the placement set is the opening set of a ONE-TOOTH machine (dimension 1), while double occupancy is the two-tooth object (dimension 2)."
- a16. **Survivor curve `S(z)`, `s`** (lines 414-415): "S(z) = bottom-open columns in [k_min, P) that no top gear up to z strikes; s = ln(6P)/ln z".
- a18. **`E`, `D`, `Q` of the switching** (lines 505-507): "E = ordered strikes (g, m) with m prime and m <= Z, D = unordered pairs of distinct top gears whose product is a member of a bottom-open column, Q = top gears whose square is such a member."
- a19. **The twin gap / twin-free record** (line 524): "the longest twin-free stretch".
- a20. **The three statements window / placement / survivor** (lines 609-616): "window (twin in (q, q^2]) => placement (twin in (q, sqrt(6 P_q)]) => survivor (twin in (q, 6 P_q])".

## Laws, each with its status

Section 8 of the document (lines 700-721) is its own table of exceptionless statements; items b1-b17 follow it.
- b1. **Twisted-copy identity** (lines 356-361, 704): "4,676 copies, 17,035,903 cofactors", 0 mismatches. Derivation at lines 124-126.
- b2. **Twisted machine's count** (lines 357-358, 705): "each twisted machine has exactly N = prod(h-2) openings per m-period of length 6P"; 30 copies, 0 exceptions.
- b3. **First moments** (lines 365-378, 706): "|X_g - 2N/g| < 2 * 3^m", 2,338 (q, gear) cells, 0 exceptions; maxima 1.69 / 5.41 / 7.83 / 14.29 / 25.20.
- b4. **Pair moments** (lines 380-388, 707): "|X_{g,h} - 4N/(gh)| < 2 * 3^m for gh < P", 19,956 pairs, 0 exceptions.
- b5. **Triples** (lines 390-391, 708): "13 such triples out of 20,000 sampled", 0 exceptions.
- b6. **Fair share of kills** (lines 173-177, 709): "every top gear's kill count over [0,P) is within 1 of 2P/g", 2,338 gears, 0 exceptions.
- b7. **The twin identity of the period** (lines 214-221, 417-426, 710): "twins of the period = (both-open cell) + (home-only sub-cell)"; "0 column mismatches over 38,889,216 columns"; "survivors that are not twins" 0 at five q.
- b8. **The mirror** (lines 273-279, 711): "the clutch state is an even function of k", 2,853,543 columns each side, both machines, 0 mismatches.
- b9. **Column 0 open in both machines** (lines 273-274, 712): 5 machines.
- b10. **Own-side rule** (lines 318-320, 713): "a top gear's home column is never struck by a bottom gear on the gear's own side", 15,549 checks, 0 violations.
- b11. **THE PLACEMENT RESIDUE LAW** (lines 323-333, 714): "the home column k = (r -+ 1)/6 mod h takes each of the h-2 non-tooth classes of gear h exactly twice and each of gear h's own two tooth classes exactly once. One-line proof: for r = 5 (mod 6), k = (r+1) u_h omits only u_h; for r = 1 (mod 6), k = (r-1) u_h omits only -u_h." "exact, new"; "Verified exhaustively over all residues for all 25 (machine, bottom gear) pairs, 0 exceptions". "not in the project's register" (line 642).
- b12. **Home-only = doubly occupied = twin pairs in (q, Z]** (lines 214-216, 334-336, 715): 3, 9, 26, 78, 268; 5 machines, 384 placements, 0 exceptions; "every doubly occupied placement is bottom-open" (line 716).
- b13. **No placement carries three top gears** (lines 336-337, 717): "a prime triple g, g+2, g+4 above 3 is impossible".
- b14. **The first proper kill lies above the window** (lines 250-260, 718): argued at lines 250-252; measured 28, 60, 60, 140, 140 against window tops 20, 28, 48, 60, 88.
- b15. **The switching identity** (lines 505-509, 719): "E = 2D + Q: (60; 26; 8), (595; 286; 23), (6,958; 3,444; 70), (86,438; 43,091; 256), (1,317,795; 658,435; 925). Every one an exact equality."
- b16. **`m = 1` count** (lines 502-503, 720): "The m = 1 count (6, 18, 56, 192, 762) is exactly the number of bottom-open placements of 3.5, at every q."
- b17. **The origin law** (lines 294-297, 721): "the longest both-open stretch of the entire period is the one that starts at the origin"; "2 machines (q = 19, 23) | 0 above q = 17; false at q = 11, 13, 17".
- b18. **`N = prod(g-2)` openings per period** (lines 19-20): "(CRT, proved)".
- b19. **P10 / 4.4, the equivalence** (lines 600-607): "'For every q the top machine has a doubly occupied placement' is EQUIVALENT to the infinitude of twin primes." Proof given, "QED"; scorecard "PROVED in 4.4" (line 95).
- b20. **The ordering of the three statements** (lines 609-616): "each implication strict in range, all three equivalent to the conjecture when quantified over all q."
- b21. **The clutch's couplings** (lines 186-200): both-open coupling 1.0197, 0.9455, 0.8659, 0.8451, 0.8300; the other three cells "all within 5% of 1". Measured, full periods.
- b22. **Stride constant** (lines 375-378): "the measured maximum grows like 2^m, not 3^m - max / 2^m is 0.21, 0.34, 0.24, 0.22, 0.20". Measured, five machines.
- b24. Measured at q = 23. P6 "PARTLY CONFIRMED".
- b26. **Top machine's own pattern** (lines 150-182): density ratio to the independent-gear product 1.0655, 1.0590, 1.0928, 1.0921, 1.0754; "a 41% fall from the first block to the last"; agreement with its translate by a bottom subperiod "exactly chance"; open-run spectrum at q = 23 with "longest run 8"; longest closed run 1,376 inside the prefix, 104 above it.
- b27. **Longest run 2** (lines 235-236): "Both cells that need the bottom machine open have longest run exactly 2 at every q - gear 5 alone forces it."
- b28. **Placement table** (lines 310-322): bottom-open fraction of home columns 0.600, 0.529, 0.467, 0.441, 0.438 against prod(1 - 1/(h-1)) = 0.5625, 0.5156, 0.4834, 0.4565, 0.4358 ("within 6.7%, 2.7%, 3.4%, 3.3%, 0.6%").
- b29. **Kill share** (lines 268-269): "over the whole period it kills 0.5075, 0.6867, 0.7920, 0.8483, 0.8873 of them."
- b30. **The record as a joint object** (lines 536-549): longest twin-free run "1.85, 2.41, 3.26, 3.10, 3.66 times the SUM of the two"; bottom-closed ratio in the record stretches "1.212, 1.072, 1.021, 1.010, 1.005 - monotone to 1".
- b31. **"Exactness and s = 2 are the same fact"** (lines 569-571): "because Z is the square root of the range only because the range is the period."
- b32. **Relative-error crossing** (lines 403-405): "at gh = 4N = 1.403 P, 1.187 P, 1.047 P, 0.937 P, 0.855 P ... it is not at gh = P."

## Regularities whose mechanism is open

- c1. Lines 375-377, 657-658: the first-moment deviation "grows like 2^m, not 3^m" (max / 2^m = 0.21, 0.34, 0.24, 0.22, 0.20). mechanism: open; "even the 3^m bound is loose by (3/2)^m" (lines 568-569).
- c2. Lines 173-175: "|kills - 2P/g| < 1 at every gear and every q (maxima 0.62, 0.66, 0.67, 0.67, 0.68 over 2,338 gears)". reason: open written at that line.
- c4. Line 452: the fitted `c` in ratio = 0.79305 (1 + c / ln Z) is "1.39, 1.34, 1.27, 1.32, 1.21 - flat".
- c5. Lines 195-200: "All the coupling of the clutch is in the both-open cell, and it is negative and strengthening" (1.02 to 0.83) while the other three cells stay within 5 % of 1.
- c6. Lines 169-172: top-open density "exceeds the independent-gear product by 6-9% at every q". Described as "a one-dimensional-looking object with a Buchstab excess"; no derivation of the 6-9 %.
- c7. Lines 160-164: the top pattern's density "falls monotonically across the period ... a 41% fall from the first block to the last" at q = 23. mechanism: open for the fall.
- c8. Lines 294-297, 721: "the longest both-open stretch of the entire period is the one that starts at the origin" from q = 19 (2 machines); false at q = 11, 13, 17. The prefix being shut has a stated reason (lines 291-294); that the origin stretch is the longest of the whole period has none.
- c9. Lines 536-540: the longest twin-free run is "1.85, 2.41, 3.26, 3.10, 3.66 times the SUM" of the two machines' own longest closed runs. mechanism: open for the multiple.
- c10. Lines 541-549: in the record stretches the bottom machine is closed at "1.212, 1.072, 1.021, 1.010, 1.005" times its average rate, "monotone to 1". mechanism: open.
- c11. Lines 551-553: "the max twin gap per block is flat across the period (287, 365, 472, ..., 483)" while the top machine's density falls 41 % across the same blocks (line 163).
- c12. Lines 236-238: "The both-closed cell reaches the bottom machine's own record run (10, 17, 24 at q = 13, 17, 19) and falls short at q = 23 (29 against 33): from q = 23 the top machine leaves an opening inside the bottom machine's record stretch."
- c13. Lines 178-180: the top machine's open-run spectrum at q = 23 shows "geometric decay by about 7.5 per step, longest run 8".
- c14. Line 474: "the order-2 error tracks the order-3 term at 100%, 94.1%, 89.4%, 82.2%, 77.7%".
- c15. Lines 338-340: of the 537 bottom-open prefix columns at q = 23, "268 carry two top gears, 226 carry one, and 43 carry none".

## Construction arguments

- g1. Lines 250-252 (3.3): "A proper strike of a top gear g on a bottom-OPEN column has member g m with m q-rough and m > 1, hence m >= the least prime above q, hence the member exceeds q * q' > q^2. So the top machine cannot kill anything in the window."
- g2. Lines 273-279 (3.4): "Column 0 is open in both at every q (its members are -1 and 1; every gear's teeth are at +-u_g, never at 0), and both are built from the same origin, so both are mirror-symmetric about it".
- g3. Lines 291-299 (3.4): "Inside the placement prefix every top gear sits on its own home column and strikes it, so a column of the prefix is top-open only if BOTH members are q-smooth. The top machine is therefore almost completely shut at the origin".
- g4. Lines 318-322 (3.5): "A home column is never struck on the gear's own side (the member there is the prime g and no bottom gear divides it) ... So the placement condition is a ONE-TOOTH condition - one forbidden class per bottom gear, not two".
- g5. Lines 323-333 (the placement residue law): "for r = 5 (mod 6), k = (r+1) u_h omits only u_h; for r = 1 (mod 6), k = (r-1) u_h omits only -u_h ... The law is exactly why the placement density is prod(1 - 1/(h-1))".
- g6. Lines 336-337: "No column ever carries three gears (a prime triple g, g+2, g+4 above 3 is impossible)."
- g7. Lines 124-126 and 575-582 (the twisted copies): "If g | 6k-1 write 6k-1 = g m; then h | g m iff m = 0 (mod h) and h | g m + 2 iff m = -2 g^{-1} (mod h)."; "Dividing the struck member by g turns the two bottom teeth into {0, -+2 g^{-1}} at every bottom gear".
- g8. Lines 564-571 (4.1): "The bottom machine's opening set is periodic mod P; a top gear's two teeth are two classes mod g with g coprime to P; so a strike count is a count of openings in classes of a modulus coprime to the period ... The cost is that the arena is 6P ~ e^q numbers wide, so the sifting parameter s = ln(6P)/ln Z is pinned at exactly 2 by construction: exactness and s = 2 are the same fact". Stopped there.
- g9. Lines 214-218 (3.2): "a column whose only top strikes are home strikes has BOTH members prime and both below Z. So twins of the period = (both-open cell) + (home-only sub-cell)".
- g10. Lines 235-236: "Both cells that need the bottom machine open have longest run exactly 2 at every q - gear 5 alone forces it."
- g11. Lines 478-484 (3.9): "its error is a sum of EXACT terms of the next order, and those terms grow before they shrink, because sum_{q<g<=Z} 2/g = 2(ln ln Z - ln ln q) = 2.24 at q = 23, so the first-order term alone already exceeds the whole count."
- g12. Lines 499-501 and 516-520 (3.10): "the twisted tooth m != -eps 2 g^{-1} (mod h) removes one class out of the h-1 nonzero ones, so it costs primes and q-rough numbers the SAME factor and cancels in the ratio."; "Both sides count the same number, so the switching gives an identity, not an inequality."
- g13. Lines 603-607 (4.4): "A doubly occupied placement is a column carrying two top gears, i.e. a pair of primes g, g+2 both in (q, Z_q] ... (=>) Given any bound B take q > B ... (<=) If twins are infinite then for every q the interval (q, Z_q] with Z_q ~ e^{q/2} eventually contains one".
- g14. Lines 169-172: "A column is top-open iff neither member has a prime factor in (q, Z], and since the range is Z^2 each member is then q-smooth times at most one prime above Z".
- g15. Lines 111-112 and 301-303: the top machine's "own period is the product of its gears, which is astronomically beyond the range, so over [0, P) it is not periodic at all"; "The bottom machine returns to its origin phase at every multiple of P; the top machine never does within any computable range."
- g16. Lines 262-263: in the window "the bottom-open/top-closed cell contains only home strikes, so bottom-open = twin."
---

## The owner's words

- d1. Lines 3-6: "Parent: R4 (the owner's reframing, 2026-09-06). Spawned by the observation that the machine {5..q} opens exactly prod(g-2) twin slots per period P and that a twin is exactly one of those openings that also survives the primes above q. The window is dropped; the whole period is the arena."
- d2. Lines 13-34: "Vocabulary (the owner's, 2026-09-06). There are TWO MACHINES on the same track, built the same way: a gear per prime, teeth at k = +- 6^{-1} (mod g)." with BOTTOM machine, TOP machine, home column, "placed", proper teeth, doubly occupied placement.
- d3. Line 80 and lines 617-618: "The owner's question, stated exactly: 'the top machine has a doubly occupied placement for every q'";

## Open leads

- f1. "the clutch is the part worth keeping." No next step is written.
- f2. Lines 534-549: the twin-free record as "a joint object", called "the branch's answer to where the solution space lives". Nothing later in the document works on the joint object.
- f3. Lines 375-378, 657-658: the 2^m stride constant is "New, and sharper than the stride bound"; measured only, no proof.
- f5. Lines 237-238: "from q = 23 the top machine leaves an opening inside the bottom machine's record stretch." Not followed.
- f6. Lines 338-340: the 43 bottom-open prefix columns at q = 23 carrying no top gear ("both of whose members are products of two primes above q, the first at column 140"). Not followed.
- f7. Line 642: the placement residue law is "exact and not in the project's register". No registration or kernel statement is recorded here.
- f8. Lines 454-457: "the period scale reproduces the direction and the rate but cannot reach the constant."
- f9. Lines 387-391, 708: pairs at q = 19, 23 are 15,000 measured (not all); triples are "4,000 sampled per machine", "13 such triples out of 20,000 sampled" with ghr < P.
- f11. Lines 442-444: the minimum's position as "a function of s alone" rests on two machines (q = 19, 23).
