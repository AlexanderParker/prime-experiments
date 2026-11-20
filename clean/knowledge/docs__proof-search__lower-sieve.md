# docs/proof-search/lower-sieve.md

## Objects

2. Section of the rung q -> q_next (L19-21): "slots q^2 < 6k+1 < q_next^2, numbers 6k_lo-1 .. 6k_hi+1.
3. Bite, masked product, death rung (L27-35): "the slots whose death rung is q"; "Most are masked: by a smaller gear on the same side when m is composite ..., or on the other side"; "A bite - a lower-sieve twin spot actually removed by gear q - is q x prime beside a prime."
4. Lift (L64-65): "adding gear q lifts the period-P word to q copies and deletes the class +-u_q."
5. Copy j and the residue histogram n(r) (L96-107): "in copy j (slots jP .. jP+P-1) a hit lands on an already-blocked slot (nothing) or on an old opening (a new block)"; "Let n(r) be the number of old openings a in [0, P) with a = r mod q."
6. Stride pattern / copy profile (L106-109): "The whole stride pattern is the residue histogram n(r) of the old openings mod q read through the pairing j -> +-u - jP."
7. Wasted-stride fraction (L110-112): "the fraction of gear q's strides wasted on already-blocked slots is 1 - prod (1 - 2/g)".
8. Untouched copy (L115-122): a copy in which every hit of the new gear lands on an already-blocked slot.
9. Pair weight (L149-151): "c_g(D) = g-2 if g | D, g-3 if D = +-2u mod g, g-4 otherwise; pairs of openings at spacing D carry the weight prod_g c_g(D)."

## Laws, each with its status

1. Section decomposition (L25-30). 666 rungs, q_next <= 5000.
2. Where gear q lands (L31-33). Forced: "Gear q's class +-u_q meets the section at the numbers q x m, m = +-1 mod 6 in (q, q_next^2/q) ... one to six slots, at least (q-1)/3 slots apart."
3. Bite counts (L46-47, gate L4). Measured over 666 rungs: "gear q bites 0 spots at 502 rungs, 1 at 146, 2 at 15, 3 at 3, never more; the bitten fraction of the section's spots is below 0.047 at every q >= 300."
4. Twin between kills (L47-48, gate L5). Measured: "at every rung q >= 300 there is a new twin between any two consecutive kills of gear q."
5. Two lifts deleted (L64-67, gate L3, "printed for q = 7, 11, 13"). Forced: "Every opening of the old word is deleted in exactly 2 of its q lifts - never in all of them, never in none"; "it thins every spot by the same factor (q-2)/q."
6. One lift per window (L67-69). "the lifts of one old opening that land there number at most one once P > W (q >= 11)".
7. Copy formula (L101-106). "Forced (S1, S2, checked by direct enumeration to q = 17)": "new blocks in copy j = n(u - jP mod q) + n(-u - jP mod q), summing to 2N over the q copies".
8. Palindromic copy profile (L108-109). "n(r) = n(P - r) up to the slot a = 0, and the copy profile is palindromic: copy j and copy q-1-j get the same number of new blocks up to 1."
9. Wasted fraction (L110-112). "0.40, 0.57, 0.65, 0.70, 0.74, 0.77, 0.79 at q = 7 .. 29, rising to 1."
10. Untouched copies (L119-122, gate S3). "Only at that first step. ... From {5, 7, 11} + 13 on every residue mod q holds an old opening and no copy is ever untouched again". Lower sieves {5} to {5..23}, new gear 7 to 29 (L93-94).
11. Flat profile (L124-127, gates S4, S5). Measured: new blocks per copy "20-23 (q = 13), 169-178 (17), 2340-2351 (19), 32923-32935 (23), 548402-548442 (29)"; spread/sqrt(mean) "0.66, 0.68, 0.23, 0.07, 0.05".
12. Bounded equidistribution (L127-133). Stated as forced: "|n(r) - N/q| < 3^m whatever q is (measured at most 2, 3.4, 4, 6, 17 for q = 13 .. 29)."
13. Pair-weight factors (L149-154). "Forced mechanism": "x 3 for 5 | D, x 5/3 for 7 | D, x 9/7 for 11 | D: 30 -> 3, 210 -> 5, 2310 -> 6.43 from the first three gears alone".
14. Spacing measurement (L156-160). 501 sections, 1000 <= q <= 5000, D <= 450: "Over all 450 spacings observed / predicted averages 0.991 (min 0.924, max 1.105)"; "The most frequent spacing below 2700 is 2310 (9759 pairs), then 420, 2550, 1890, 210."

## Regularities whose mechanism is open

1. At most three bites (L46-47): "3 at 3, never more" over 666 rungs. The candidate slots number "one to six" (L32); reason: open for the cap of three is given, and the Q1 answer uses "at most three isolated near-twins" (L50).
2. Bitten fraction "below 0.047 at every q >= 300" (L47).
3. Gate L5 (L47-48): "at every rung q >= 300 there is a new twin between any two consecutive kills of gear q" - measured; mechanism: open.
4. Cited from other documents (L57): "F/W measured near 1/4 and not rising"; and (L59-60) "every measurement says the window outruns it (W ~ q^2 while the gaps inside the window are ~ ln^2 q)".

## Construction arguments

2. Where its class lands (L31-35): "at the numbers q x m, m = +-1 mod 6 in (q, q_next^2/q) ... one to six slots, at least (q-1)/3 slots apart. Most are masked".
3. A permanent blocking condition inside a window cannot come from the new gear.
4. Lifts (L64-71): "adding gear q lifts the period-P word to q copies and deletes the class +-u_q.
5. Stride formula (L101-109): "Gear q hits jP + a iff a = +-u - jP (mod q), so new blocks in copy j = n(u - jP mod q) + n(-u - jP mod q)"; "The old word is a mirror, so n(r) = n(P - r) up to the slot a = 0, and the copy profile is palindromic".
6. Bounded spread (L127-133): "The reason is forced once seen: n(r) counts the t < P/q with r + qt open, a two-forbidden-residues-per-gear condition on t, and inclusion-exclusion over the m gears has 3^m terms each with error below 1, so |n(r) - N/q| < 3^m whatever q is".
9. Pair weight (L149-154, L160-162): "pairs of openings at spacing D carry the weight prod_g c_g(D) ... 2520 = 2310 + 210 gets only 210's factor (11 does not divide it)."

## The owner's words

3. "the human's "2, 3, 5, length 30" is gear 5 alone, five slots; 7 x 30 = 210 numbers is 35 slots; gear 7 hits 10 of them."
4. The human's example (L114-117): "{5} + 7 (35 slots, 7 copies of 5): copy 0 one hit ... UNTOUCHED; copy 1 two hits, one new block; copies 2, 3 one hit each, new; copy 4 two hits, both new; copy 5 two hits, one new; copy 6 one hit ... UNTOUCHED. The mirror pair 0, 6."
5. Corrections to the human's reading (L139-141): "Two corrections to the human's reading of the copy tables, for the record. Untouched copies exist only at {5} + 7."
6. Spacing follow-up (L143): "Twin-twin spacings on the section (human's follow-up: 210, 2310, 2520)".

## Open leads

2. Which copies of a spot survive in a given window (L75-76) - pointed to "the provenance pass"; not continued here.
3. The cap of three bites (L46-47) and gate L5 (L47-48) are measured statements; the document gives no statement for q < 300 in L5 and no argument for "never more".
4. "the old openings' residues mod 11 miss {4, 9}" (L119-120) - noted, nothing further.
5. 2310 measured 6.55 against predicted 6.92, and 2520 measured 5.32 against 5.56 (L158) - the differences are not discussed.
