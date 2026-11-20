# research/proof/field_proof_draft.md

## Objects

- [3.a.1] Column, gear, machine: "Column n >= 1 holds the pair (6n - 1, 6n + 1). Gear g: a prime g >= 5. Machine q: the gears 5..q (q prime)" (L26-27).
- [3.a.2] Window of q: "the columns n with q < 6n - 1 and 6n + 1 <= q^2, i.e. n from (q + 7)/6 to (q^2 - 1)/6, about q^2/6 columns" (L27-28).
- [3.a.3] Strike and twin slot: "gear g strikes column n when g | 6n - 1 or g | 6n + 1. Twin slot of machine q: a column of the window that no gear of the machine strikes" (L29-30).
- [3.a.4] Fields by the explorer's ids: "`multiples` (row g marks every multiple of g), `squares` (row g marks g^2), `products:j` (members with exactly j prime factors, marked in the row of each factor), `higher:g` (composite members whose smallest gear factor is g), `lower:g` (composite members whose largest gear factor is g)" (L31-34).
- [3.a.5] Painted set: "The painted set of the window is the union of the `multiples` rows; `squares`, `products:j`, `higher:g`, `lower:g` are relabellings of that paint by the shape of the member" (L34-36).
- [3.a.6] Record F(q): "the longest run the machine q can paint anywhere in its period" (L132-133).
- [3.a.7] Holes: "holes of the old machine filled by the new gear's teeth" (L134); "the holes of machine q (its twin candidates)" (L143).
- [3.a.8] MaxGapHyp and CoveringHyp: "`MaxGapHyp` ... 'the longest run of struck columns anywhere in the pattern of the gears 5..q is shorter than the window' ... `CoveringHyp` ... 'no choice of two classes per gear covers the window'" (L109-112).
- [3.a.9] Base, top band, h_B(L): "Split the gears into a base 5..B, whose pattern is held exactly, and a top band (B, q]. Let h_B(L) be the least number of base holes in any window of length L (from one base period)" (L166-168).
- [3.a.10] Residue-collapse census: C_{q'}(L) "the number ... of covered windows of length L of machine q'" (L209); "W_1 the number of windows of q with exactly one hole, N_alt the number whose holes form two interleaved sub-progressions of difference q' at offset 3^{-1} mod q'" (L220-221); alternating window (L222).
- [3.a.11] Twisted machine T and F_T: "along each class c the machine q appears as one two-class pattern T (the twisted machine, same gears, tooth distances (3q')^{-1} mod g) translated by c times q'^{-1} mod the period" (L238-240); "F_T the record of the twisted machine" (L244-245).
- [3.a.12] T(q) and N: "T(q) for the number of twin slots of machine q (twin pairs with lower member in (q, q^2])"; "N the number of twin pairs with lower member in (q^2, q'^2]" (L273-278).
- [3.a.13] Twin stretch: "the stretch of the twin centre s = q + 1: columns 6c^2 + j, |j| <= 2c - 1, members s^2 + 6j -+ 1, 4c - 1 columns at height s^2" (L298-299).
- [3.a.14] Base-open, plugged: "Fix a base level B (here B = floor(sqrt(2s))). A column is base-open when both members are B-rough"; "base-open = twins + plugged, plugged = columns with a P_2 or P_3 member and a B-rough partner" (L304-309). Plug: "a pair (h p, h p -+ 2) with h p a product of two primes above B and the partner B-rough" (L318-319).
- [3.a.15] Region lemma: "The region lemma (a rung exists) is: the plugs do not exhaust the base-open columns" (L311); in field terms L329-331.
- [3.a.17] share(B): "share(B) = 1 - T/U(B) ~ 1 - 0.79 ln^2 B / ln^2 s" (L376); U(B) the base-open columns (L373-374, L384).
- [3.a.18] G_k: "G_k(B) is the longest window of machine B with at most k holes" (L411-412); "G_0 = F(q); G_1 the largest run-hole-run" (L537).
- [3.a.19] (U'): "every window of (q'^2 - q')/6 columns of machine q holds more than 2 ceil(q'/6) holes ==> E4(q') ==> the window statement for q'" (L460-461); h_q(L) "the least number of holes of machine q in ANY window of length L over its whole period" (L457).
- [3.a.20] Alignable chain: "every maximal chain of consecutive holes of machine q that all lie in the two tooth classes of q'" (L527-528).
- [3.a.21] S_t(q): "the longest stretch of machine q whose interior consecutive hole gaps are all at least t" (L575); t* = ceil((q'-1)/3) (L576).

## Laws, each with its status

- [3.b.1] Lemma A "A twin slot of machine q is a twin prime pair": PROVED, kernel `prime_of_unstruck_member`, `window_twin_of_maxGap` (proofs/LadderMaxGap.lean, LadderCovering.lean) (L38-45).
- [3.b.2] Lemma B (widening rule): PROVED, kernel proofs/LadderWidening.lean `widening`, `twin_slot_persists` (L47-55); consequence "A twin slot of machine q is a twin slot of every larger machine" (L57).
- [3.b.3] Lemma C1 (multiples): "In every run of g consecutive columns, row g marks exactly two columns ... and it never marks two adjacent columns"; kernel `two_strike_classes` (proofs/TwinLadder.lean), `struck_classes` (LadderCovering.lean) (L63-68).
- [3.b.4] Lemma C2 (squares): "Row g marks the column of g^2 exactly once in the window, at n = (g^2 - 1)/6" (L70-72). PROVED (elementary) (L61, L508).
- [3.b.5] Lemma C3 (products): "g^2 <= g r <= r^2: the product of an odd pair strikes between the squares of the pair"; j >= 3 factors "adds no new paint" (L74-78). PROVED (elementary).
- [3.b.6] Lemma C4 (higher and lower): "Their unions over g are each the whole painted set. They add no paint" (L80-83). PROVED (elementary).
- [3.b.7] Lemma C5 (no blind gears): "Every gear g >= 5 acts on the window"; kernel `invSix_spec` (L85-86).
- [3.b.8] Lemma D1 (no blocking cycle): "each period contains exactly prod_{g in G} (g - 2) unstruck columns, at least one"; PROVED (CRT); kernel `window_realises_shift` (proofs/RigidShift.lean) "for the phase statement" (L90-96, L509).
- [3.b.9] Lemma E "the window is never painted over": LEMMA (L104-107, L520). "Measured: E holds for every prime q up to 10^8 by the twin-gap tables (largest maximal twin gap 35,640 near 7 x 10^16 against a window of q^2/6 columns), and the stronger MaxGapHyp holds with the machine's exact record F(q) = 34, 88, 91, 103, 118, 145, 160, 179, 213 at q = 23..67 against windows of 84..737 columns" (L113-116).
- [3.b.10] E1 (one row): PROVED, kernel `no_adjacent` (L120-121, L510).
- [3.b.11] E2 (two rows): "the longest run both rows together can paint is exactly 4 if {g, h} = {5, 7}, 3 if exactly one of g, h is 5 or 7, and 2 otherwise"; "PROVED (exact by exhaustion for all 300 pairs of gears up to 101 ...; kernel entry to add)" (L122-131); later "PROVED (kernel `five_consecutive`, `four_consecutive`)" (L484-485, L511).
- [3.b.12] E3: "F(q') <= (h + 1) F(q) + h, with h <= 2 ceil(F(q')/q') and the h teeth at mutual distances 0 or +-3^{-1} modulo q'": PROVED (elementary) (L132-137); "PROVED (2026-09-20)" (L512). Measured exact scans 5..23 (L137-139).
- [3.b.13] E4 "F(q) < (q^2 - q)/6 for every prime q": LEMMA, "This is `MaxGapHyp`" (L142-143). Measured "F = 1, 4, 6, 10, 17, 24, 33, 42, 57 (run convention, q = 5..31), then 88, 91, 103, 118, 145, 160, 179, 213 (gap convention, q = 37..67), about 0.17 q ln^2 q" (L145-147).
- [3.b.14] Self-similarity "(exact)": "`higher:g` ... is exactly g times the set of numbers in [g, q^2/g] coprime to 6 and to every gear below g" (L158-161).
- [3.b.15] Thin-band bound: "F(q) <= max{ L : 2 sum_{B < g <= q} ceil(L/g) >= h_B(L) }", "PROVED from the shapes" (L166-171); kernel `thin_band` (E4e) (L484, L516). Evaluated: "base 17, top {19}: F(19) <= 42 (true 24), and 42 < 57 ...; base 23, top {29}: F(29) <= 89 (true 42), 89 < 135" (L173-175).
- [3.b.16] "F({5,7,g}) = 6 for every g" (L195).
- [3.b.17] Residue-collapse census: "the number of translates in which q' paints every hole of W is exactly: q' if W has no hole; 2 if all holes of W are congruent mod q'; 1 if the holes occupy exactly two residues at difference +-3^{-1} mod q'; 0 otherwise" (L206-208); "F(q') = max{ L : C_{q'}(L) > 0 }" (L211); "Verified exactly ... at q = 11 -> 13 and 13 -> 17 for L = 6..20" (L213-214).
- [3.b.18] "C_{q'}(L) = 2 W_1(q, L) + N_alt(q, q', L) (L > F(q))"; "F(q') = max(G_1(q), largest alternating window)" (L218-222).
- [3.b.19] Twisted translates: "A covered window of q' of length L is therefore: T fully painted on about L/q' consecutive terms at q' - 2 of q' translates, the translates forming an arithmetic progression of shifts with difference q'^{-1} (exact, by CRT)" (L240-242).
- [3.b.20] E4f: "Each non-tooth class alone gives F(q') <= q' (F_T(q; q') + 1)", "Proved consequence" (L244); "PROVED (2026-09-20)" (L517). Measured "F_T = 3, 7, 10, 16, 28 against F(q) = 4, 6, 10, 17, 24 for q = 7..19" (L245-246).
- [3.b.21] "The shifts are equidistributed modulo every gear (as c runs over q' consecutive values, c q'^{-1} mod g covers each residue floor(q'/g) or ceil(q'/g) times)" (L247-249).
- [3.b.22] Lemma E5 (origin square lemma): "PROVED, elementary" (L264); "The new gear q' therefore fills at most ONE hole of machine q inside the window of q', and that hole was never a twin slot. Verified for all 75 consecutive prime pairs to q' = 400 ...: 0 violations, 26 square columns present, no other extra hole" (L268-271); standing "PROVED (elementary; kernel entry to add)" (L518).
- [3.b.23] Window count law "(exact)": "T(q') = T(q) - [q' + 2 prime] + N(q^2, q'^2]" (L273-276).
- [3.b.25] Base and plugs "(exact)": "base-open = twins + plugged" (L304-309). Measured, twin centres 102..2970: "plugged share 0.63, 0.72, 0.71, 0.73, 0.76, 0.70, 0.76, 0.71, 0.76, 0.75, 0.77, 0.81, 0.77 - rising slowly; plug members almost all P_2 (P_3 a few percent), never P_4" (L311-314).
- [3.b.26] "the products field lands h p at one column between h^2 and p^2 (the owner's law)" (L319-320).
- [3.b.28] Top band: "The two-prime members with m = s are exactly the partitions 2s = (s - d) + (s + d) with 1 <= d < sqrt(2s) ... Verified exactly at every one of the 74 twin centres: the set of such members equals the set of such partitions, 0 violations; per centre 2 to 4 short partitions of 2s and 0 to 2 of 2s + 2" (L344-352).
- [3.b.29] Level law: "share(B) = 1 - T/U(B) ~ 1 - 0.79 ln^2 B / ln^2 s, verified (..., three twin centres near 1300-3000): B = s^0.234: measured 0.94-0.95, law 0.96; s^0.5: 0.78-0.80, law 0.80; s^0.8: 0.46-0.56, law 0.49-0.51" (L376-380).
- [3.b.30] "U >= k whenever G_{k-1}(B) < 4c - 1" stated as exact (L409-412).
- [3.b.31] G_k law: "Measured on the machines 5..23, G_k grows linearly in k at the mean hole spacing (slope 4-5 at q = 19, mean spacing 4.27): G_k(B) ~ F(B) + k x ln^2 B / 2.5" (L413-414). MEASURED.
- [3.b.32] Statement (a) measured, machines 11..23: "At L = B^2: 0.92, 0.88, 0.89, 0.88, 0.87 ... At L = B^2/3 ...: 0.86, 0.72, 0.72, 0.71, 0.69 ... At L = B^2/6 (the E4 scale): 0.57, 0.60, 0.64, 0.50, 0.43 in ratio, but 4, 5, 8, 7, 8 in holes against means 7, 8, 13, 14, 19" (L429-434).
- [3.b.33] (U') chain from kernel `thin_band`: "(U') ... ==> E4(q') ==> the window statement for q'" (L453-461); "Verified at every computable consecutive pair ...: F(19) <= 42 < 57, F(23) <= 57 < 84, F(29) <= 89 < 135 (true records 24, 33, 42)" (L464-466).
- [3.b.34] "The record alone gives h_q(L) >= L/(F(q)+1)" (L469).
- [3.b.35] Kernel status, proofs/LadderFields.lean: "`StrikesBy p n`; `no_adjacent` (E1); `strike_distance`, `strike_distance_ge` (E4c ...); `class_count`, `gear_count`, `gear_count_prime` ...; `holes_in_covered_run` (E3' upper half ...); `thin_band` (E4e); `five_consecutive`, `four_consecutive` (E2, with the {5, 7} exception). `struck_periodic`, `tooth_of_class`, `align_single_hole`, `not_maxGapBelow_of_single_hole`" (L486-488); "Every proved line of this draft is now kernel-checked; the only lemma outside the kernel is E4" (L489-490).
- [3.b.36] Theorem "(conditional on Lemma E)": "For every prime q >= 5 the window of q holds a twin prime pair; hence there are twin primes above every bound"; kernel `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp` "give this from the stronger form E4" (L494-500).
- [3.b.37] Three gears "(exact, first eight gears): 6 with both 5 and 7; 5 with one of them and two gears of tooth distance 4 (11, 13); 4 with one of them and gears of distance 6 or more; 3 with neither" (L522-524); "Initial segments 5..p (run convention): 1, 4, 6, 10, 17, 24, 33 for p = 5, 7, 11, 13, 17, 19, 23" (L525).
- [3.b.38] Exact recursion for the record: "F(q') is the larger of F(q) and, over every maximal chain of consecutive holes of machine q that all lie in the two tooth classes of q', the span from the hole before the chain to the hole after it, less one"; "verified for every step 7..23 over the joint period" (L526-529); restated L544-546 "verified at all six steps".
- [3.b.39] Sandwich E3': "G_1(q) <= F(q') <= G_k(q), k = 2 ceil(F(q')/q')", PROVED (kernel: upper `holes_in_covered_run`, lower `align_single_hole`) (L513, L536-540). "Exact at every step 7..23: G_1 = 3, 6, 10, 15, 24, 30 against F(q') = 4, 6, 10, 17, 24, 33, with equality at 11, 13, 19" (L542-543).
- [3.b.40] E4c: "in a window fully painted by machine q', every interior gap between consecutive holes of machine q is at least (q'-1)/3, every interior run of machine q is at least (q'-4)/3 long, and the holes inside number at most 3L/(q'-1) + 1"; PROVED (kernel `strike_distance`, `strike_distance_ge`) (L514, L558-564).
- [3.b.41] E4d: "F(q') <= S_t*(q) with t* = ceil((q'-1)/3)", "PROVED (2026-09-20)" (L515, L575-576). Measured: "S_t*(q) = 5, 7, 19, 22, 33, 37 against windows 7, 18, 26, 45, 57, 84 (ratios 0.71, 0.39, 0.73, 0.49, 0.58, 0.44)" (L577-578).
- [3.b.42] E4 with its number: "S_ceil((q'-1)/3)(q) < (q'^2 - q')/6 for every pair of consecutive primes q < q' >= 7": LEMMA (L519, L582).

## Regularities whose mechanism is open

- [3.c.1] "from 17 on the record is assembled from several medium runs, not from the old record extended" (L139-140); exact scans 5..23.
- [3.c.2] F(q) "about 0.17 q ln^2 q, against a window of q^2/6; the ratio falls as 1/q" (L147); measured q = 5..67.
- [3.c.3] "F_T = 3, 7, 10, 16, 28 against F(q) = 4, 6, 10, 17, 24 for q = 7..19 - the twisted record is the ordinary record's size" (L245-246).
- [3.c.5] "G_k grows linearly in k at the mean hole spacing (slope 4-5 at q = 19, mean spacing 4.27)" (L413-414); measured on machines 5..23, mechanism: open ("If that law held as a theorem", L414).
- [3.c.6] Worst window against the mean: "At L = B^2: 0.92, 0.88, 0.89, 0.88, 0.87 - the worst window holds seven eighths of the mean, stable in B" (L430-431); "the worst window at the E4 scale keeps a nearly flat handful of holes while the mean grows" (L434-435).
- [3.c.7] "Measured to q = 23 the worst window at scale q^2/6 holds 4 to 8 holes against the needed 2 ceil(q'/6) = 4 to 10 - the margin is real but thin at these sizes" (L472-474).
- [3.c.8] "aligned consecutive pairs are 0.1 to 0.3 percent of the holes at q' = 13..23, three to five times rarer than independence would give; chains of at most 3 holes" (L532-534).
- [3.c.9] Sandwich "with equality at 11, 13, 19 - the next record is often just the largest run-hole-run of the current machine" (L543-544).
- [3.c.10] "The S_t table falls fast to t about 6 and then sits on a plateau near F(q) plus one or two isolated flanks" (L578-580).
- [3.c.11] "the record of a small set is a function of the multiset of tooth distances" (L524); stated from the exact three-gear values, first eight gears.

## Construction arguments

- [3.g.1] Plain words (L16-22): "Below the square of a gear, the only columns it can strike are ones a smaller gear already struck, or its own home column. So once a column has survived every gear below the square root of its members, it is a twin pair and stays one forever: later gears widen the machine but cannot reach back."
- [3.g.2] Lemma A (L42-44): "If m were composite, its least prime factor f would satisfy f^2 <= m <= q^2, so f <= q ... then f is a gear of the machine dividing m, so the column is struck." Completed (kernel).
- [3.g.3] Lemma B (L49-59): "If g strikes column n, then either 6n - 1 = g or 6n + 1 = g (the gear's home column), or a gear h < g already strikes column n"; "no gear added later can strike it". Completed (kernel).
- [3.g.4] Lemma C1 (L63-65): "it never marks two adjacent columns: adjacency would need 3^{-1} = +-1 mod g, i.e. g | 2 or g | 4". Completed.
- [3.g.5] Lemma D1 (L90-94): "no set of gears blocks every column, and no joint period is congruent to 0 mod 2 or mod 3: the only gears whose period aligns with the column lattice are 2 and 3, which are not gears."
- [3.g.6] E2 (L123-130): "A run of 4 needs the two gears' tooth pairs interleaved as {n, n+2} and {n+1, n+3}, so both distances are 2 ... a run of 5 or more would need a gear to paint 3 columns within 5, impossible below its period". Completed.
- [3.g.7] E3 (L133-136): "A record run of machine q' consists of runs of machine q joined at columns painted only by q' (holes of the old machine filled by the new gear's teeth)".
- [3.g.8] E4 as a chain statement (L143-145): "the gear q' can join old runs only at holes spaced 0 or +-3^{-1} mod q' apart; E4 says no chain of such joins reaches the window's length." Stops there (LEMMA).
- [3.g.9] Thin band (L168-169): "A covered stretch of length L must have every base hole inside it painted by a top gear, and a top gear g paints at most 2 ceil(L/g) columns of the stretch."
- [3.g.10] Residue collapse (L204-208, L226-230): "nothing about q' enters except its teeth, and everything else is a census of machine q's windows by the residues of their holes. Each row of machine q constrains those residues not at all (a row leaves g - 2 free classes whose differences cover every residue), so the alternating windows are governed by the joint pattern only."
- [3.g.11] Twisted translates (L237-242): "Gear g strikes it iff k lies in two classes mod g at distance (3q')^{-1} mod g".
- [3.g.12] Origin square lemma (L264-269, L278-283): "a product of two primes above q is at least q'^2, with equality only for q' x q' ... The new gear q' therefore fills at most ONE hole of machine q inside the window of q', and that hole was never a twin slot"; "the only slot a machine can lose is the pair (q', q'+2) at the bottom boundary, and every slot gained is a new twin at the top".
- [3.g.13] Base and plugs (L304-307): "A base-open column is a twin unless a member is a product of primes above B - a P_2 = h p with B < h <= p, or a P_3 (no P_4 fits below (s+1)^2 with all factors above sqrt(2s))."
- [3.g.15] Base-open count as machine B at a generic phase (L406-408): "the stretch sits at height s^2 ~ B^4/4, far from machine B's origin, so no square-lemma simplification applies".
- [3.g.16] Whole range (L450-461): "Beyond q^2/6 an unstruck column of machine q is a twin candidate, not a twin ...; the window is where the machine's verdict is final"; "for consecutive primes q < q' the new band is one gear".
- [3.g.17] Sandwich (L537-538): "A single hole can always be aligned with the next gear q', and q' fills at most 2 ceil(L/q') columns of any run of length L".
- [3.g.18] E4c (L558-564): "the two gaps at which consecutive holes can both be filled by q' are {(q'+1)/3, (2q'-1)/3} or {(q'-1)/3, (2q'+1)/3}, up to multiples of q', and along a chain they alternate".
- [3.g.19] Theorem (L497-498): "By E the window has an unstruck column; by A its members are prime; by B nothing later changes that; the windows of the primes q are unbounded (Euclid)". Conditional on Lemma E (L494).
---

## The owner's words

- [3.d.1] L3-6: "Owner's direction (2026-09-20): the machine always produces twin slots; no future state can prevent them, because every field of residues has a fixed shape and phase that can never enter a permanent covering state, and no set of gears creates a cycle that always blocks. Write the proof as if these facts hold, as a draft hypothesis, then solidify each lemma one at a time."
- [3.d.2] L118: "Sub-lemmas proposed for E, one field at a time (the owner's programme)".
- [3.d.3] L153: heading "The numerator from the shapes (owner's direction, 2026-09-20 16:30)", with L155-156: "The stretch is built from the rows, whose shapes we know; this section derives what can be derived from the shapes alone, verifying only endpoints by table."
- [3.d.4] L258: heading "The structure at the origin: squares are the only new kills (owner's 'find the structure', 2026-09-20 19:20)".
- [3.d.5] L319-320: "the products field lands h p at one column between h^2 and p^2 (the owner's law)". Used as Lemma C3 (L74-76) and in the plug definition (L318-320).
- [3.d.6] L448-452: heading "The whole-range form (owner's direction, 2026-09-20 22:10)"; "the owner's instinct to use the whole period is right in this form".

## Open leads

- [3.f.1] E5 standing (L518): "PROVED (elementary; kernel entry to add)". L489-490 says "Every proved line of this draft is now kernel-checked" (dated 18:20, before section 5e at 19:20) and L439 says "Every proved line of the draft is in the kernel"; no kernel name for E5 or the window count law appears in the document.
- [3.f.2] E3 (L512), E4d (L515), E4f (L517): standing "PROVED (2026-09-20)" with no kernel name given.
- [3.f.3] L365-368: "Relationship to establish (the lemma, third field form).
- [3.f.4] L400-402: "the twin conjecture would follow from a lower bound for U(sqrt(2s)) that beats 1.98 s/(0.79 ln^2 s) x (1 - 1/1.02) - a non-sieve lower bound for pairs of numbers both prime-or-P_2 in the stretch - together with an EH-level bound for the plugs." Nothing later.
- [3.f.5] L414-416: "If that law held as a theorem up to k ~ B^2 / ln^2 B, it would give U >= (B^2/3 - F(B)) x 2.5 / ln^2 B ~ 6.6 s / ln^2 s". The G_k law is measured on machines 5..23 only; nothing later proves or extends it.
- [3.f.6] L444-446: "What would finish the proof is either a lower bound for the holes of machine B in every window of length B^2/3 proportional to the mean, or a direct argument for a hole in the window of length B^2/6 - the same statement at two strengths."
- [3.f.7] L470-476: "(U') is therefore the statement that record-sized gaps do not cluster ... leaves a statement about how the machine's long gaps space themselves over its period." Left as stated.
- [3.f.8] L571-573: "the field form asks why the small gaps 1, 2, 3, 5 of machine q - the most common gaps it has - can never all be absent from a stretch of q'^2/6 columns." Left as a question.
- [3.f.9] L586-588: "The data instrument is the fields explorer and `rigid_record_bisect.py`; the exact rule is W88's loaded record rule.
- [3.f.10] L596-598: "The draft's wager is that the shapes and phases of the actual pattern (not free classes) carry it; E2 and E3 are the places to test that wager, exactly, one gear at a time."
- [3.f.11] L531-534: "the record is decided by the hole-gap spectrum of machine q at two specific gap values and by the runs flanking those gaps ... the hole-gap spectrum is the project's wheel gap census (docs/novel, W11, W22-W26, W45)". No further step from the census to E4 in this document.
