# research/proof/valves_reconcile.md

## Objects

2. The reconcile rule: "found by both = solid; scratch-only = new; review-only = suspect until reproduced in the charge picture; disagreements = predictions on record and a separating test" (L6-8).
3. IMPRINT (valve timing): "a family occupies exactly the residues mod q# with n = 0 (p divides s), n = -2 (p divides s'), n not in {0, -2} (other p <= q); size prod over odd p <= q not dividing ss' of (p - 2)" (L14).
4. EMBER: "a q-smooth number above Q" (L16).
5. PORT: "a family's class mod 6 is fixed by its air: column port iff gcd(ss', 6) = 1, port 3 iff 3 divides s, port 1 iff 3 divides s', even iff 2 divides s" (L21-22).
6. TURN and ONSET: "turn m = (mQ, (m + 1)Q]"; "a family (s, s') has no member before turn max(s, s')" (L25-26).
7. INVENTORY: "(s, s') exists iff q-smooth, gcd dividing 2, same parity, and 4 divides exactly one of an even pair" (L31-32).
8. YIELD: "N(s, s') equals the imprint's local density integrated, (1/phi(b)) C(s, s') integral dP / (log P log((sP + 2)/s'))" (L36-37).
9. SPOKE: "the columns of mQ are always engine-open when q# divides Q (mQ +- 1 coprime to q#)" (L41).
10. The first pure charge t_1 and p_1: "t_1 >= p_1 is the only exact relation" (L46).
12. A valve, as assembled in the verdict: "every family is a valve with an imprint ..., an onset ..., a port ..., and a yield" (L62-64).
13. The turn ledger (proposed): "Per turn m, the total charges T_m, the burnt charges B_m as the sum of the open valves' yields, and the pure charge P_m = T_m - B_m" (L72-73).

## Laws, each with its status

1. Imprint: "0 exceptions in 45,358 families and 3,486,234 column charges; CRT proof"; status "PROOF, both coordinates" (L14).
2. The pure charge's independence of q: "the count identity charges = sum of N(s, s'), engine-and-manifold-open = N(1, 1) = the twins as sets, 9 of 9 runs; 440,107 at Q = 10^4"; review side "spot-checked 8,134 twins at q = 5 and 7, 831 families unchanged"; status "EXACT" (L15).
3. Ember / the record is a twin gap: "every burnt charge in turns 1 and 2 has an ember member ...;
4. The red flag: "no manifold metric law survives into the valves' open set"; status "consistent" (L17).
5. PORT: "0 exceptions in 23,969,812 pairs; one-line proof" (L22-23).
6. TURN and ONSET: "the air of any fuelled member in turn m is at most m; turns 1 and 2 carry no fuelled family but (1, 1). 0 exceptions; proof n = sP > sQ" (L26-27). Measured part: "every family with max(s, s') <= 25 fires exactly at its turn (Q = 10^4: 25 of 25 at q = 5, 24 at q = 7, 21 at q = 11), and the families present in turn m are exactly the admissible pairs with max <= m for m = 1..12 at all three q" (L27-30).
7. INVENTORY: "Realised is a subset of admissible with 0 exceptions (9 runs); every admissible pair with max(s, s') <= 1,500 realised at q = 5, Q = 10^4. Proof: local solvability of s'P' - sP = 2 in units" (L32-34).
8. YIELD: "within 2% over 310 families at q = 11, Q = 10^4 (mean ratio 0.9986). Measured only" (L37-38).
9. SPOKE: "twin at 11 / 37 / 248 / 2,097 / 10,303 spokes at 5# .. 17#" (L42). Status: stated with the one-line reason "(mQ +- 1 coprime to q#)" (L41); counts measured.
10. Neighbour facts (measured): "the nearest burnt charge to a twin is at distance 2 for 37% of twins and those are always the families (3a, 1) / (1, 3a')" (L43-44).
11. First pure charge: "t_1 >= p_1 is the only exact relation; P(t_1 = p_1) falls 0.138 to 0.093 from Q = 10^4 to 10^7, tracking 2 C_2 / log Q; correlation with p_1 - Q is 0.04 to 0.08" (L46-47).

## Regularities whose mechanism is open

1. Onset exact as measured: "every family with max(s, s') <= 25 fires exactly at its turn" and "the families present in turn m are exactly the admissible pairs with max <= m for m = 1..12 at all three q" (L27-30). The verdict says the onset is "proved as a bound and exact as measured" (L63); the exactness has no proof here.
2. Realisation of the inventory: "every admissible pair with max(s, s') <= 1,500 realised at q = 5, Q = 10^4" (L33). Only "realised is a subset of admissible" is proved (L32-34).
3. Yield "within 2% over 310 families ... (mean ratio 0.9986). Measured only" (L37-38).
4. The distance-2 neighbours of twins "are always the families (3a, 1) / (1, 3a')" (L44). mechanism: open.
5. "the burnt count between consecutive twins is not a function of the gap (its mean is linear in the gap with a density rising by turn)" (L44-45).
6. "P(t_1 = p_1) falls 0.138 to 0.093 from Q = 10^4 to 10^7, tracking 2 C_2 / log Q" (L46-47).

## Construction arguments

1. Imprint: "in columns every burning gear pins the family to one tooth; ... CRT proof" (L14).
2. Port: "a family's class mod 6 is fixed by its air" (L21), "one-line proof" (L23). Carried to proof.
3. Onset: "a family (s, s') has no member before turn max(s, s') ... proof n = sP > sQ" (L25-27); "THE VALVES OPEN IN ORDER OF THEIR AIR." (L30). Carried to proof as a bound; exactness
4. Ember: "every burnt charge in turns 1 and 2 has an ember member ...; so the manifold's record in the first two turns is a twin gap unless an ember with a prime neighbour splits it; ... proof by the air cap plus parity" (L16).
5. Inventory: "(s, s') exists iff q-smooth, gcd dividing 2, same parity, and 4 divides exactly one of an even pair ... Proof: local solvability of s'P' - sP = 2 in units" (L31-34). Proved in the direction realised-implies-admissible.
6. Spoke: "the columns of mQ are always engine-open when q# divides Q (mQ +- 1 coprime to q#)" (L41). Ends with spoke-twin counts (L42).
7. The pure charge as a valve: "The pure charge is the one valve with no air: it has no onset, it is in every turn, and its count is the same for every engine."

## The owner's words

1. "The owner's hybrid first step" (L3): a scratch lane from the definitions alone plus a review lane sorting recorded facts, then reconciled by the rule at L6-8 (paraphrased by the document, not a direct quote).

## Open leads

1. "Next: the turn ledger. Picked up outside this lane: valve_existence.md (document 1) L10 lists "turn_ledger.md (V1, V2)" as a source. The ledger itself was not read.
2. The review-only objects are "suspect until reproduced in the charge picture" (L49); no reproduction is reported in this document.
3. The rule names "disagreements = predictions on record and a separating test" (L7-8); the document has no disagreements section and reports no separating test.
4. Onset exactness and inventory realisation are measured, open (L27-30, L33); no next step named.
5. YIELD is "Measured only" (L38); no next step named.
