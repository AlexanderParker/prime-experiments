# research/proof/valves_scratch.md

## Objects

1. Quiet zone and manifold-open: "Quiet zone (Q, Q^2]. A number there is manifold-open iff it has no prime factor in (q, Q], iff it is s x P with s q-smooth and P = 1 or a prime above Q (the charge: air s, fuel P)" (L11-13).
2. Charge pair and family: "A charge pair is a manifold-open pair (n, n+2), labelled by its family (s, s')" (L13).
3. The engine's action: "The engine strikes a number iff a prime <= q divides it, iff its air is > 1" (L14); "a member burns iff its air exceeds 1" (L75).
4. TURN m: "the engine's m-th period above Q, the numbers (mQ, (m + 1)Q] (identical to the stratum when Q = q#; for Q = 10^k the same intervals are used and called turns loosely)" (L81-82).
5. EMBER: "a q-smooth number above Q - air with no fuel, a byproduct that reached the quiet zone. A family with max(s, s') > Q is an ember family (its ember is its own label)" (L83-84).
6. PORT: "the class of a family by n mod 6 (0 = even, 1, 3, 5 = column)" (L85).
7. IMPRINT: "the residue set a family occupies modulo q# (raw line) or modulo q#/6 (columns)" (L86); R(s, s') defined at L134-136.
8. INVENTORY: "the list of labels (s, s') that can exist at all" (L87).
9. ONSET: "the first member of a family, and the turn it falls in" (L88); "delay = onset turn - max(s, s')" (L162).
10. YIELD: "the count N(s, s') of a family in (Q, Q^2]" (L89); predicted form N_pred at L252-255.
11. SPOKE: "the column of mQ, the pair (mQ - 1, mQ + 1), m = 1 .. Q - 1" (L90).
12. The tooth pin: "if g | s then k = 6^-1 (mod g), the tooth the engine strikes on 6k - 1; if g | s' then k = -6^-1 (mod g); if g divides neither, k is on neither tooth" (L144-145).
13. t_1(Q), p_1: "t_1(Q) = first twin above Q, p_1 = nextprime(Q)" (L221).
14. Fuelled family against ember family: "fuelled families 1,510 at q = 5, Q = 10^4 ...; with the 449 ember families the total is 1,959" (L53).

## Laws, each with its status

1. Count identity (P1): "EXACT. 9 of 9 runs: pure charges = twin pairs as sets; N(1, 1) = 440,107 at Q = 10^4 for q = 5, 7, 11 and 8,134 at Q = 10^3" (L53); "charges = sum over families of N(s, s'); engine-and-manifold-open = N(1, 1) = the twin pairs with lower member in (Q, Q^2 - 2], checked as sets (not just counts) in all nine runs" (L108-109); table L96-106.
2. Whole-family burn (P7): "EXACT (definitional): 0 survivors outside (1, 1) in 9 runs" (L59).
3. Fuel is 1 or a prime above Q: "0 failures in 23,969,812 pairs" (L73-74).
4. Family shape: "gcd(s, s') divides 2 and s = s' (mod 2) in every family (0 exceptions, 45,358 families)" (L128).
5. Port law: "n = 5 (mod 6) iff gcd(s s', 6) = 1; n = 3 (mod 6) iff 3 | s; n = 1 (mod 6) iff 3 | s'; n even iff 2 | s. 0 exceptions in 23,969,812 pairs. Proof: ..." (L129-132). Corollary: "the column coordinate sees exactly the families with air coprime to 6 (11 / 74 / 302 fuelled families ...)" (L275-276).
6. Imprint containment: "Every member of the family lies in R(s, s'): 0 exceptions, 45,358 families. |R(s, s')| = product over odd p <= q not dividing s s' of (p - 2)" (L136-137); "Proof: CRT, one line per prime" (L281). Attainment measured: "1,877 of 1,959 families at q = 5, Q = 10^4; 6,057 of 7,336 at q = 7; 10,734 of 18,746 at q = 11" (L139-140).
7. Tooth pin: "0 exceptions in 771,713 + 1,125,185 + 1,415,169 column charges at Q = 10^4 and in the six smaller runs" (L145-146); scorecard "EXACT (0 exceptions in 3,486,234 column charges, 9 runs)" (L55).
8. The mirror on imprints: "The mirror n -> -n - 2 carries R(s, s') to R(s', s)" (L281); "It is exact only on imprints" (L346).
9. Onset lower bound: "the family (s, s') has no member below max(sQ, s'Q - 2), i.e. it is silent before turn max(s, s'). Exact: 0 negative delays in 9 runs" (L160-162); "Proof: n = sP > sQ" (L285).
10. Stratum / air cap (P4): "EXACT, 0 exceptions (9 runs); the ember law extends to the SECOND turn by the same proof, 0 exceptions" (L56); "the air of any fuelled member in turn m is at most m" (L284).
11. Onset equality, measured: "all families with max(s, s') <= 25 have delay 0 at q = 5, Q = 10^4 (<= 24 at q = 7, <= 21 at q = 11; <= 10 at Q = 2310, <= 8 at Q = 10^3, <= 6 at Q = 210, <= 3 at Q = 30)" (L163-165); delay histogram "210 at 0, 78 at 1, 58 at 2, 42 at 3, 40 at 4, 25 at 5, then a long tail" (L170-171).
13. A twin's neighbours: "A twin t = 6j - 1 has the pair at t - 2 equal to (3(2j - 1), t), family (3a, 1), and at t + 2 equal to (t + 2, 3(2j + 1)), family (1, 3a') ... Exact by the port law" (L183-185).
14. No burnt charge at distance 4: "Distance 4 never occurs: if t and t + 4 are open pairs then t + 2 is one (the manifold's no-gap-4 rule, which the engine cannot undo since it only removes)" (L191-193); "No gap of 4 in any run" (L115).
15. Ember law, turns 1 and 2: "Every burnt charge there has an ember member (proof: air <= 2 by the cap; air pairs (1, 2), (2, 1) break parity, (2, 2) needs P' = P + 1; ...). Count: burnt charges in turn 1 are at most 2 x embers in (Q, 2Q]" (L207-210); "0 exceptions, 9 runs" (L290).
16. Record in turns 1 and 2: "the manifold's record in turns 1 and 2 is a twin gap unless an ember with a prime neighbour lands inside it (the census's W103, rederived from the definitions)" (L216-217).
17. First pure charge: "Exact: t_1 >= p_1 (a twin's lower member is prime)" (L221-222). Scorecard P6: "MEASURED only" (L58).
18. INVENTORY: "Necessary and sufficient: gcd(s, s') | 2, s = s' (mod 2), and if both are even then s/2 + s'/2 is odd (4 divides exactly one of them). Proof: ..." (L238-243). "realised fuelled families are all admissible (0 exceptions in 9 runs), and every admissible pair with max(s, s') <= 1,500 is realised at q = 5, Q = 10^4 (<= 1,350 at q = 7, <= 1,200 at q = 11 ...)" (L243-246). "Exact in both directions only up to a height that grows with Q; the 'all realised' half is a measurement" (L296-297).
19. YIELD: "ratio measured / predicted has mean 0.9986, min 0.980, max 1.020" over "the 310 fuelled families with N >= 5,000" at q = 11, Q = 10^4 (L255-257); "Measured, no proof" (L299).
20. SPOKE: "When q# | Q the numbers mQ +- 1 are coprime to q#, so the column of mQ is engine-open for every m" (L263-264); twin spokes "11 at 5# (... 12.1), 37 at 7# (42.7), 248 at 11# (252.8), 2,097 at 13# (2,102.1), 10,303 at 17# for m <= 200,000 (10,266.6)" (L265-267).
21. The other view: "The manifold strikes 95.6%, 93.8%, 92.5% of the engine's openings; the struck ones are exactly the columns with a q-rough composite member" (L123-124).
24. Embers: "The number of embers in (Q, 2Q] is at least 1 (the power of 2 there) and grows like (log Q)^{pi(q) - 1}" (L291-292). Stated; no count given for the growth.

## Regularities whose mechanism is open

1. YIELD: every one of 310 families within 2% of the integrated local density (min 0.980, max 1.020) (L256-257). "Measured, no proof" (L299).
3. First pure charge: "P(t_1 = p_1) = 0.138, 0.126, 0.114, 0.093 at 10^4, 10^5, 10^6, 10^7 (2 C_2 / log Q = 0.143, 0.115, 0.096, 0.082); mean (t_1 - Q) / log^2 Q = 0.93, 0.73, 0.63, 0.68; variance / mean^2 = 0.93, 1.07, 0.85, 0.96 (memoryless to first order)" (L229-232). Measurement only.
4. "In every one of these 33 cases the first charge above Q is the pure one, except Q = 210 where the charges (223, 225) and (225, 227) precede the twin (227, 229): the ember 225 = 15^2 sits between two primes" (L227-229). One exception with its cause; mechanism: open for the rule.
5. Per turn, the fraction of twin gaps with no burnt charge inside: "0.978, 0.904, 0.290, 0.219, 0.198, 0.128, 0.167, 0.101, 0.148, 0.094, 0.163, 0.097" at turns 1..12 (L203-204). The document explains only the jump between turns 2 and 3: "the onset of (3, 1) and (1, 3)" (L204-205).
6. Nearest burnt charge distances: "distance 1: 35,472 twins; 2: 161,552; 3: 17,294; 4: 0; 5: 21,999; 6: 11,225; 7: 24,813; 8: 12,737; 9: 15,300; 10: 9,499; 11: 14,127; 12: 3,323" (L190-191). Only the zero at 4 has a reason given.
7. "The two 3-ports are mirror images and agree to 66 in 852,000" (L118-119); mirror pairs "differ by square-root amounts (313,608 vs 312,952)" (L260-261).
8. Delay 0 up to a height: "all families with max(s, s') <= 25 have delay 0" (L163).
9. Embers carrying a charge: "3 of 37, 11 of 89, 27 of 160 embers carry a charge at Q = 10^4" (L290-291).
10. Primorial cuts: "Only at 47# is the first prime the first twin. The primorial column (Q - 1, Q + 1) is twin at 5# and 11# only" (L224-225).

## Construction arguments

1. The engine burns whole families: "a family is one air label, every member of it has that air, so 'some member has air' and 'every member has air' coincide" (L110-111). Complete (definitional).
2. Port: "3 | n iff 3 | s (the fuel is coprime to 6); 3 | n + 2 iff 3 | s'; otherwise n and n + 2 are both nonzero mod 3, which forces n = 2 (mod 3), and with n odd, n = 5 (mod 6)" (L130-132). Complete.
3. Tooth pin: "a burnt column charge sits exactly on the teeth of the gears that burn it, one tooth per gear, the side decided by which member carries the gear; the gears that do not burn it see it as an ordinary opening" (L146-149). Complete.
4. Onset: "A fuelled member n = sP has P > Q, so n > sQ: the family (s, s') has no member below max(sQ, s'Q - 2), i.e. it is silent before turn max(s, s')" (L160-161). The equality half
5. No gap of 4 among charges: "if t and t + 4 are open pairs then t + 2 is one (the manifold's no-gap-4 rule, which the engine cannot undo since it only removes)" (L192-193). Complete.
6. Ember law: "air <= 2 by the cap; air pairs (1, 2), (2, 1) break parity, (2, 2) needs P' = P + 1; so a burnt pair has a member with fuel 1, which is q-smooth and above Q" (L207-209).
7. First two turns: "in the engine's first two turns above Q, the only fuelled family is the pure one, so the manifold's record there is a twin gap, shortened only by embers" (L335-337). Stops there ("The one exact interface statement with content beyond congruences is negative", L334-335).
8. Inventory by local solvability: "for odd p <= q, if p | s then P' = 2/s' (mod p) is a unit, if p | s' then P = -2/s is a unit, if p divides neither then two choices of P give two residues of P' of which at most one is 0; if p | both, no solution. For p = 2: ... a + b is odd" (L239-243). Complete in the necessary direction; realisation
9. Spokes: "When q# | Q the numbers mQ +- 1 are coprime to q#, so the column of mQ is engine-open for every m: an always-present engine object in the quiet zone (Q copies of the engine's column 0)" (L263-264).
10. First pure charge: "t_1 >= p_1 (a twin's lower member is prime)" (L221-222).
11. "What would have to break each" (L305-319): PORT, IMPRINT, tooth pin need "a fuel prime sharing a factor with the engine - impossible by the definition of fuel"; TURN/ONSET lower bound needs "a fuel prime at or below Q. Impossible by definition"; the count identity, "nothing; it is the exhaust cap read family by family".
12. The overall stop: "Everything exact here is a congruence or an inequality of size; nothing exact says the family (1, 1) has a member in a given turn" (L329-330).
---

## The owner's words

1. The verdict uses a quoted phrase without naming its source: "The objects 'always in the window because the machine works this way' that this lane can point at are the SPOKE (engine-open, Q copies of column 0 in the quiet zone) and the EMBER (a byproduct in every (Q, 2Q])" (L330-333).

## Open leads

1. YIELD: "Measured, no proof; the closed form is the product C(s, s') / phi(b) above" (L299-300). No next step in this document.
2. INVENTORY, the "all realised" half "is a measurement" (L297); no next step.
4. The ember count in (Q, 2Q] "grows like (log Q)^{pi(q) - 1}" (L292): stated without a count or proof here.
5. The nearest-burnt-charge distance table (L190-191) and the per-turn series (L201-204) are given without a continuation. Note: the document has no "next" section; valves_reconcile.md (document 2) L72-75 names the next step (the turn ledger).
