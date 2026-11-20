# docs/proof-search/word-tree.md

## Objects

- a1. The word tree in the window (l.11-17): "Root: the machine's word restricted to the reduction window (q/6, W], W = (q_next^2 - 2)/6 ... A blocked run [a, b] at level p splits into the runs of the sub-machine m_p inside [a, b] (its n-tuple); those split at the next gear down; the leaves are single kills labelled by their gear. Openings inside the window are exactly the twin prime pairs."
- a2. Death rung (l.12-14): "DEATH RUNG r(k) = the smallest prime p >= 5 dividing 6k-1 or 6k+1".
- a3. G_W, #seal, last (l.31-32): "G_W = largest gap between consecutive openings inside the window, #seal = number of distinct death rungs inside the maximal run, last = the largest".
- a4. The fusion tree of the maximal run, in three zones BOTTOM / MIDDLE / TOP (l.46-62).
- a5. Near-twin (l.64-66): "a slot with death rung p > q/10 has both 6k-1 and 6k+1 free of factors below p, so it is a near-twin (a prime beside a product of two primes >= p, cofactor < 6W/p < 60 q)."
- a6. The path to a twin (l.129-136): "at level p it is the boundary between two runs of the sub-machine m_p, and its path is the pair of flank chains L_p(k), R_p(k) (distance to the nearest opening of m_p on each side), non-decreasing in p"; events = the levels where the flank changes.
- a7. The iid-records model (l.161-163): "draw death rungs independently with the observed frequencies, count strict prefix maxima over the observed flank length".
- a8. The section of a rung (l.205-206): "Section of the rung p -> q: the slots k with p^2 < 6k+1 < q^2. The sections partition the slots from k = 5 on."
- a9. The first sections as words (l.221-227): "(T = twin, number = death rung)", e.g. "5 -> 7 (25, 49) slots 5..7 T 5 T".
- a10. G_S (l.243-244): "largest gap between twins in the section or from an edge to the nearest twin".
- a11. Section-tree shape measures (l.292-295): "depth = number of distinct death rungs in the run; single/depth = fraction of levels that kill exactly one slot; top chain = number of consecutive single-kill levels from the top; top balance = shorter/longer piece at the final merge".
- a12. The tuple side (l.320-323): "a kill joins the piece of length a on its left and b on its right into a + 1 + b (an 'extension' when a or b is 0, a 'join' when both are positive)."
- a13. Provenance of a new twin (l.361-366, 373-374): "take each NEW twin ..., and trace the words it lives in - at level r it is an opening of the sub-machine m_r, sitting at position k mod r of gear r's own word and inside a local word of m_r; going up, that word is absorbed into a larger word whenever a gear kills the opening bounding it"; "Word at level r = (L_r, R_r), the gaps to the nearest openings of m_r; the letter string is m_r on k-8..k+8." With it: interacting gears and framing pair (l.381, 401).
- a14. Odometer order (l.459-460): "The section's twins listed by digit vector (k mod 5, k mod 7, ..., k mod p) in lex order and in reverse lex."
- a15. Kill lists and the stitched blocked word (l.478-491): "K_s(p -> q) = s x { m in (p^2/s, q^2/s) : no prime factor below s }"; "blocked(p -> q) = union over s of s * open_{<s}( (p^2/s, q^2/s) )"; the feeder table.
- a16. The tooth counterfactual on the section and the cofactor model (l.509-511, 522): "Gear s*'s teeth {+-u} moved to {+-v}, every other gear real"; "the cofactor model ln n / ln(n/s*)".

## Laws, each with its status

Sections 1-5 (window tree):
- b1. Forced fact (i), l.21-23: "the window word is the twin-prime indicator, so a node 'allows twins' iff it is an opening, and a node 'kills' iff it is a composite with a small factor - there is no third kind of node, and no node kills beyond its own length". Status: "forced before any computation" (l.19).
- b2. Forced fact (ii), l.24-27: "adding a gear never changes a letter inside the old window (the new gear's first in-window kill is at 6k+-1 = q'^2, i.e. the old window's end). So across machines the tree is ONE fixed infinite tree seen through a growing window". Status: forced.
- b3. l.13-14, 17: "inside the window every composite 6k+-1 has such a factor <= q, so the label is always a gear of the machine"; "Openings inside the window are exactly the twin prime pairs." Status: stated in the construction.
- b4. Per-machine table (l.34-44): q, W, #open, G_W, G_W/W, F(M), #seal, last, last/q, G_W/ln^2(6W) at ten machines q = 13..4999. Status: measured, from the log.
- b5. BOTTOM (l.49-53): "Gear 5 kills 40% of the run (146 of 364 at m4999), every kill isolated ... Gear 7 kills 2/7 of what is left (61 of 218). After gears 5 and 7 the sub-runs are still tiny (lengths 1, 2, 4 only)". Status: measured at the drawn machines.
- b7. TOP (l.59-62): "EVERY gear kills EXACTLY ONE slot in the run (36 of the 37 gears >= 97 at m4999; 22 of 22 gears >= 137 at m997; 9 of 9 gears >= 53 at m199)." Status: measured; exception count 1 of 37 at m4999.
- b9. T2' (l.78): "The record never lives in the window (T2', q >= 11): G_W = 28 against F = 145 at m53". Status: measured gate.
- b12. l.116-118: "the uniform-order theorem (A_kill <= 5 dead interior openings per rung): here it is <= 2 for every gear above q/20 in the maximal run, at every machine drawn." Status: measured at the drawn machines; the theorem is cited by name. Section 6 (twin paths):
- b13. l.133-136: "the LEFT PATH IS THE PREFIX-MAXIMUM STRUCTURE of that sequence: the gears that touch the flank are its running records, and the number of old openings a gear fuses is the number of slots equal to it before the next record. This is exact and needs no computation".
- b14. Table l.142-146: mean flank, events/twin, iid-records, max events, arity max, flank max gear > q/2 at q = 53, 199, 997, 4999.
- b15. U1 (l.148-151): "At m997 the distribution of L_p over the 8,276 twins matches the exact cyclic gap distribution of m_p (period scan) to total variation 0.003-0.009 for p = 5..19, and the means agree to three figures". Status: measured.
- b16. l.156-159: "The immediate neighbour is killed by 5 two-thirds of the time (0.706, 0.668, 0.664, 0.666 at the four machines) ... the residue argument ... predicts exactly 2/3." Status: argument plus measured.
- b17. l.161-166: "the iid-records model ... predicts the mean to 2-6%"; "Mean events 2.0 -> 3.6 from m53 to m4999 while the mean flank goes 6.7 -> 32". Status: measured.
- b18. l.168-173: "Every event is a binary merge, and the median merge DOUBLES the flank. For gears >= 11 the fused count is 1 in 99.4% of events (arity 2 in 0.6%, arity 3 four times in 346,031 events at m4999; the theorem allows 5) ... The median ratio new/old flank is 2.00 at every machine". Status: measured.
- b19. l.173-176: the twin (851801, 851803) bounding the maximal m997 run "reaches its 242-slot flank in five events - gears 5, 19, 37, 137, 877 - with the tuples below [1], [1,1], [3,7], [11,26], [38,202]". Status: exact instance.
- b20. U5 (l.178-180): "left and right flank statistics are identical (TV 0.0001 at m997, 0.0000 at m4999 ...)". Status: measured.
- b21. U4 (l.182-184): "Largest gear on the flank exceeds q/2 for 25%, 20%, 14%, 12% of twins (U4: band [0.25, 0.55] missed by 0.003 at m53; [0.05, 0.20] held at m4999)". Status: measured; "19 of 20 gates green" (l.124). Section 7 (sections):
- b22. l.213-219: "Every composite below q^2 has a prime factor <= p. So inside the section p -> q the gears 5..p are exact ... and the new gear q does nothing in its own section (its first kill is q^2, the far edge) ... The previous gear p enters only through p*m with m a prime in (p, q^2/p)". Status: "What is forced" (l.211).
- b23. Table l.231-236 by q band (sections, min twins, max G_S/|S|, twins/H-L, gear-p kills = 0, last sealer > p/2).
- b24. S1 (l.238-241): "No dead section (S1): every one of the 667 sections holds a twin; the minimum count rises 2, 6, 10, 21, 51 across the bands, and the minimum is always at a gap-2 rung ..., whose section is the shortest: |S| = (4q - 4)/6 slots." Status: measured, 0 exceptions in 667.
- b25. S2 (l.243-246): "G_S/|S| ... is below 1 everywhere, maximum 0.684 at 29 -> 31 (19 slots, 2 twins, gap 13), then 0.352, 0.221, 0.177, 0.092 by band." Status: measured.
- b26. S3 (l.248-250): "summed over the sections with 1000 <= q <= 5003 the observed/predicted ratio is 1.0028 (band 3%), and 0.98-1.01 in every band". Status: measured.
Last sealer of the maximal run > p/2 at 88% of sections (S5 held)". Status: measured.
- b29. Section-tree shape (l.297-313): table by band; "Pooled over the 502 sections with q >= 1000, the top five levels are single-kill in 100% of the trees, level 6-8 in 98-99%, level 12 in 91%"; "the top single-kill chain is 46-48% of the depth and the single-kill levels are 58-63% of the depth in every band". Status: measured; "exploratory, not pre-registered" (l.279).
- b30. Tuple side (l.326-357): "60% of all merges are extensions ..., 40% are joins, in every band"; "The median join ratio is exactly 1/2 through the whole middle of the tree, in every band and at every stage up to the 8th tenth"; "149 distinct patterns in 640 sections; the most common, (0.2, 0.3, 0.5), occurs 18 times (2.8%)"; last merges "in ratio about 1:3 (median 0.35-0.44)". Status: measured; "exploratory, not pre-registered" (l.318). Section 8 (provenance):
- b31. l.391-393: "Gear 31 (resp. 53, 997) appears in no provenance: the section's own gear kills nothing in its section (7.1), so a new twin's provenance ends at gear p." Status: forced (7.1) and observed.
- b32. V1 (l.397-400): "Over the 122,546 new twins with q >= 1000, the residue classes are uniform over the tooth-avoiding classes to total variation 0.0026 (mod 5: 0.331 / 0.335 / 0.334 at k = 0, 2, 3), 0.0033 (mod 35 ...) and 0.0097 (mod 385, 135 classes)." Status: measured.
- b33. V2 (l.401-403): "Joint within TV 0.024 of the product of its marginals; left marginal 5: 0.665, 7: 0.134, 11: 0.045, 13: 0.028, 17: 0.017, right the same to three figures; (5,5) alone 44%." Status: measured.
- b34. V3 (l.404-411): interacting gears per new twin, mean left/right 2.20/2.14 .. 3.69/3.69 against the iid-records model 2.17 .. 3.47. Status: measured.
- b36. A1 (l.465-470): "the carry-position multiset over the sections q >= 1000 is within TV 0.043 of the iid-uniform model of the open vectors. The one deviation, a deficit of pairs with identical vector mod 5.7.11.13 (9853 against 15031 in the model), is the interval". Status: gate held.
- b37. B1 (l.475-478): "For every gear s <= p the kills in the section are (B1 gate, 666 sections, and the bands of gear s over consecutive sections are contiguous) K_s(p -> q) = s x { m in (p^2/s, q^2/s) : no prime factor below s }." Status: gate, 666 sections.
- b38. l.485: "blocked(p -> q) = union over s of s * open_{<s}( (p^2/s, q^2/s) )". Status: stated as a consequence of B1.
- b39. Feeder table (l.488-491): "gear s consumes the numbers of the section at scale p/sqrt(s) - the feeder table for 991 -> 997 runs from gear 5 eating 795 numbers of the section 443 -> 449 down to the gears near 991 eating a handful of primes each from the sections 31 -> 37 and 37 -> 41, and every section between is a feeder of exactly one or two gears." Status: read from the listing.
- b41. C, the instance (l.511-514): "For 47 -> 53 and s* = 13 the gained slots are k = 375 (2249 = 13 x 173 | 2251), 392 (2351 | 2353 = 13 x 181) and 457 (2741 | 2743 = 13 x 211) - three near-twins whose cofactors 173, 181, 211 are the primes of the section 13 -> 17 - against one to three twins lost per v." Status: exact listing.
- b42. C, pooled (l.518-523): "pooled over the sections q >= 1000, moving gear 13's teeth to any v leaves 3.6-3.8% more survivors than the real teeth, gear 7's 6.4%, and all moved positions agree with each other - the real class is the odd one out. Post hoc, parameter-free: among the slots no gear but s* touches, the tooth class is richer than every other class by 1.160 (s* = 7), 1.202 (13), 1.273 (31), and the cofactor model ln n / ln(n/s*) gives 1.138, 1.190, 1.271." Status: measured; the model is labelled "Post hoc".

## Regularities whose mechanism is open

- c1. Scale-free tree shape (l.307-310): "the top single-kill chain is 46-48% of the depth and the single-kill levels are 58-63% of the depth in every band from q = 5 to q = 5003, while the run length grows 13x." The near-twin mechanism is named for the single-kill top; the constant fractions are not derived.
- c2. Unbalanced top (l.297-302, 312-313, 354-357): top balance 0.36-0.45 by band; "the final merge is not balanced (the last gear joins pieces of ratio about 2:5 on average)"; "the last merges join pieces in ratio about 1:3 (median 0.35-0.44), not halves." No derivation of the ratio.
- c3. Exactly-one-kill at the top (l.59-60; 304-305): "36 of the 37 gears >= 97 at m4999; 22 of 22 gears >= 137 at m997; 9 of 9 gears >= 53 at m199"; "the top five levels are single-kill in 100% of the trees". The reason given is a density estimate (l.64-68), not a derivation.
- c4. Doubling per event (l.165-166, 171-173): "about one event per doubling of the flank"; "The median ratio new/old flank is 2.00 at every machine"; "the absorbed run is at least as long as the flank it joins in 49-55% of events". Section 7.5(c) (l.349-354) attributes the 1/2 join ratio and the doubling to "the 5,7 comb"; the 49-55% is not addressed.
- c5. G_W on the ln^2 scale (l.75): "G_W / ln^2(6W) sits at 0.4-1.3."
- c6. No dead section, 0 of 667 (l.238), with G_S/|S| falling "like ln^2 q / q" (l.246, 270-271).
- c7. "<= 2 for every gear above q/20 in the maximal run, at every machine drawn" (l.117-118) against a theorem bound of 5; and "arity 3 four times in 346,031 events at m4999; the theorem allows 5" (l.169-170). mechanism: open for the gap between observed and allowed.
- c8. The two sides of a new twin are independent (V2, l.401-403, 430-431): "Joint within TV 0.024 of the product of its marginals". Stated as drawn separately; mechanism: open beyond that.
- c9. "every section between is a feeder of exactly one or two gears" (l.491). Stated from the feeder table; no derivation.
- c10. iid-records model residual (l.163-165, 406-411): the model is low by 2-6% everywhere, "the excess growing slowly with q"; a one-line reason is given ("adjacent slots cannot both be killed by 5").
- c11. Tooth-class excess against the cofactor model (l.520-523): measured 1.160 / 1.202 / 1.273 against model 1.138 / 1.190 / 1.271. A mechanism is given (g22); the residual between the two rows is not discussed.

## Construction arguments

- g1. l.12-14: "inside the window every composite 6k+-1 has such a factor <= q, so the label is always a gear of the machine." Runs to completion.
- g2. l.21-23 (fact (i)): "there is no third kind of node, and no node kills beyond its own length". Runs to completion.
- g3. l.24-27 (fact (ii)): "adding a gear never changes a letter inside the old window (the new gear's first in-window kill is at 6k+-1 = q'^2, i.e. the old window's end). So across machines the tree is ONE fixed infinite tree seen through a growing window; gear p's branch is its comb of kills at the odd multiples 5p, 7p, 11p, ... of p that are not already dead." Runs to completion.
- g4. l.49-50: gear 5's kills are isolated because "the teeth +-1 mod 5 are never adjacent".
- g5. l.64-70, why the top is single-kill: "a slot with death rung p > q/10 has both 6k-1 and 6k+1 free of factors below p, so it is a near-twin ... Such slots have density ~ (twin density) x (ln q / ln p)^2 - (twin density), a few per mille of slots at q ~ 5000 - so a run of length ~400 holds about two of them, and each big gear can own at most one."
- g7. l.129-136: "A twin is an opening at every level, so it is never inside a run: at level p it is the boundary between two runs ... So the LEFT PATH IS THE PREFIX-MAXIMUM STRUCTURE of that sequence ... This is exact and needs no computation". Runs to completion as a description; what follows is "what it looks like in bulk".
- g8. l.151-154: "A twin's residues modulo the small gears are CRT-independent of its survival at the large ones, so its low-level flank is an unbiased sample of the generic word."
- g9. l.157-159: "a twin sits at k = 0, 2 or 3 mod 5, and two of those three put a tooth next door" so the neighbour is killed by 5 with probability "exactly 2/3". Runs to completion.
- g10. l.163-165: "adjacent slots cannot both be killed by 5, which makes the true sequence slightly more varied than iid". Offered as the reason for the model's 2-6% shortfall; not carried further.
- g11. l.196-198: "a twin's gap grows at rung q' by (one dead opening + one neighbouring run), and only when q' is a new prefix maximum of its flank."
- g12. l.213-219: "Every composite below q^2 has a prime factor <= p. So inside the section p -> q the gears 5..p are exact ... and the new gear q does nothing in its own section (its first kill is q^2, the far edge). In this numbering the section attributed to machine q is the last stretch where the PREVIOUS machine is still telling the truth, just before it starts lying at q^2. The previous gear p enters only through p*m with m a prime in (p, q^2/p)". Runs to completion.
- g13. l.268-274: "A dead section p -> q would be a twin-free stretch of 2q(q - p) integers ending at q^2, i.e. a twin gap >= 4 sqrt(x) at x = q^2 for a gap-2 rung ... Killing twins for ever means every section dead from some rung on, and the section framing shows the first obstacle is already a sqrt(x)-size twin gap."
- g15. l.349-357: "This is the 5,7 comb: after gears 5 and 7 the pieces have lengths 1, 2, 4 only (section 2), and the middle gears join them in the pairs (1,2), (1,1), (1,4), (2,4), ... so the typical join is 'a piece plus one of half its length'"; "The run is sealed when a near-twin slot (one single-kill gear) closes the gap between a large piece and a piece a third its size". Stops there.
- g16. l.392-393: "the section's own gear kills nothing in its section (7.1), so a new twin's provenance ends at gear p." Runs to completion.
- g18. l.444-448: "Killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and (a) says the vectors that land are the generic ones with no preference - the kill would have to remove every class at once, not a pattern." Stops there (end of section 8).
- g19. l.460-470: in lex order "the k-differences between lex-consecutive twins are +-35, +-70, +-55, ... - multiples of the moduli below the carry, as CRT dictates, and otherwise arbitrary; in reverse lex the carry is at the top gear for almost every pair (k mod p runs through only a few cycles in a section)"; the deficit "is the interval: two such twins must be a multiple of 5005 slots apart, and a section is only ~ p(q - p)/3 slots long".
- g20. l.475-487: "The set on the right is the OPEN WORD of the sub-machine with gears below s, read at the numbers (p^2/s, q^2/s) - not in slots but in numbers, since m need not be +-1 mod 6. So the new section's blocked word is stitched from the open words of every smaller machine, each scaled by its next gear ... and a new twin is a slot that no such scaled open word reaches on either side."
- g21. l.509-511: "on the section the counterfactual machine loses the real twins in the class +-v and gains the slots that only gear s* touched (composites s* x m beside a prime) outside +-v." Runs to completion as the set-up of 9.3.
- g22. l.523-530: "The mechanism: a number s* x m in the tooth class is clean iff its cofactor m, smaller by the factor s*, is prime - likelier than for a full-size number - so the real teeth of every gear sit exactly on the residue class where the relaxed machine's survivors are densest, and the real machine removes more of them than any counterfactual teeth would, in every section, by the factor ln n / ln(n/s*)."

## The owner's words

All of these are the manager's reports of the human's words, not verbatim quotations, except where the document itself uses quotation marks.
- d1. l.3: "Human's construction." (the word tree inside the window, section 1).
- d3. l.122-123: "Human's follow-up: look at the whole path from the root to each twin, not only the root and the leaves."
- d4. l.204-205: "Human's framing: machine 5 has window 25, machine 7 has window 49; look only at the new section 26..48 that machine 7 adds, and likewise for every machine."
- d5. l.359-366: "Provenance of the new twins (the object the human asked for; same day)"; "the human's question was the opposite object: take each NEW twin (a twin in the section p -> q, the part of the window that machine q adds), and trace the words it lives in ... The old window is ignored (already checked by the smaller machine)."
- d6. l.454-455: "Human's direction: rerun the historical checks (the sort step, the matrix delete step) on the new section only and read the objects, not the counts."

## Open leads

- f1. l.516-530: the tooth-counterfactual finding ("the real teeth are not a generic choice of classes, they are the classes with the small cofactors, and that shows on the new section directly, as a listing of which near-twins each gear owns"). The document ends here; no next step is written.
- f2. l.436-443: "(d) The one new thing: the top of a new twin's provenance is a big gear (> p/2) about half the time ... the new twins are the ones framed by the newest gears, and the old window is not representative of them." Nothing later in the document takes this further.
- f3. l.487-491: "Read as provenance across sections" - the feeder table and "every section between is a feeder of exactly one or two gears". Reported once; not followed.
- f4. l.116-118: "(c) The single-kill-at-the-top pattern is the in-window face of the uniform-order theorem (A_kill <= 5 dead interior openings per rung): here it is <= 2". Stated; not followed.
- f5. l.279, 318: sections 7.4 and 7.5 are "exploratory, not pre-registered"; no later pre-registered pass on the tree shape or the tuple merges is recorded (the scale-free fractions of c1, the 1:3 top of c2).
- f6. l.446-448: "Killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section ... the kill would have to remove every class at once, not a pattern." Stated as the proof-side reading; not followed.
