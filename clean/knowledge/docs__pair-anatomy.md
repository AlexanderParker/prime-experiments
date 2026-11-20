# docs/pair-anatomy.md

## Objects

- Slot and joint machine: "Slot k = pair `(6k-1, 6k+1)`. For a pair of gears (q, r) the joint machine has period qr and every slot carries a role-pair." (L3-4).
- Map symbols: "`O` = open to both, `5`/`7` = blocked by that gear only, `X` = blocked by both" (L8).
- Role-pair census: per gear, kills (2), shields (1), misses (the rest); joint counts by product (L21-26).
- Double-kill / coincidence: a slot blocked by both gears (L28).
- The four kinds of double-kill: own-pair share (slot 1 = (5,7)), both-left product block (slot 6, 35 = 5*7), both-right product block (slot 29, 175 = 5^2*7), crossed (slot 34, "7 kills the left ... 5 kills the right") (L33-38).
- Composite gear qr: "The pair's same-side kills ARE the composite gear qr" (L107).
- Family and low tooth: "qr mod 6 = product of the factors' +-1; family 5 -> both-left low, family 1 -> both-right low"; "low tooth = round(qr/6) = the slot whose pair contains qr" (L109-111).
- Crossed pair: "one member killed by each gear, mirror-summing to qr, positions governed by the slip inverse (X_crossed = 1 + q((-2q^{-1}) mod r), twin-prime-program.md section 28b)" (L111-113).
- Coincidence hubs / deep slots: "Many-factor slots are the coincidence hubs." (L130).
- Mirror at pair level: "fold at 17.5 and the map matches itself" (L18).

## Laws, each with its status

- 5 x 7: "15 openings = (5-2)(7-2). Gap word (cyclic): 2,1,2,2,3,2,5,1,5,2,3,2,2,1,2 - max gap 5 = F_k(7)." (L16).
- Mirror: openings pair 2<->33, 3<->32, 5<->30, 7<->28, 10<->25, 12<->23, 17<->18; X slots pair 1<->34, 6<->29 (L18-19). "exact mirror symmetry" for every pair (L87).
- Role-pair census: "exact, product rule by CRT" (L21); "Open-to-both = (1+2)(1+4) = 15. Double-kills = 2x2 = 4 - the 'pairwise coincidence is always exactly 4' law (twin-prime-program.md section 31b)." (L28-29).
- Four coincidences = "the four sign choices (+-u_q, +-u_r), which is the `2^n` law of the threat lattice (section 32b) at n = 2" (L42-43).
- 5 x 11: "27 openings = 3*9, max gap 4, mirror-symmetric" (L47). 7 x 11: "45 openings = 5*9, max gap 4" (L57). 11 x 13: "99 openings = 9*11, max gap 3" (L69).
- Taxonomy law: "every pair has exactly 1 both-left + 1 both-right + 2 crossed coincidences, and one *crossed* slot lands on the pair (q,r) itself precisely when q and r are twin gears" (L77-79). Status: stated as corrected; pair table L96-103 for six pairs.
- "Invariant for every pair: openings (q-2)(r-2); exactly 4 double-kills = the CRT lifts of the sign choices (+-u_q, +-u_r); exact mirror symmetry." (L86-87). "Counts are pair-independent theorems; placement is slip arithmetic" (L91).
- Lifted laws: "both-left tooth = 6^{-1} mod qr and both-right = its mirror, summing to qr; the family law extends by sign multiplication ...; self-blocking extends ...; joint shield at 0." (L108-111).
- Max gap by pair: "5, 4, 4, 4, 4, 3" (L114); by triple: "7,7,6,6" (L132).
- Triples: "All four triples from {5,7,11,13} have exactly 2^3 = 8 coincidence slots: 2 all-same-side teeth ... plus 6 mixed lifts" (L118-121); listings L123-126.
- "slot 141 = (845,847) = (5*13^2, 7*11^2) has teeth of 5, 7, 11 and 13 all present, so every triple drawn from them coincides there; likewise slots 24 and 596." (L128-129).
- "**The accumulation model, verified to n = 3**" (L135).
- "The {5,7} window is slots <= 8 (6k+1 <= 49). Openings there: 2, 3, 5, 7 -> (11,13), (17,19), (29,31), (41,43) - every twin in the window" (L142-143).

## Regularities whose mechanism is open

- "5x7 has max gap 5 while 5x11 and 7x11 both max at 4 - same tooth inventory, different bunching." (L90-91). Assigned to the slip ("What the slip controls is the interleaving only"); no rule for the bunching.
- "Max gap falls as the pair grows: 5 (5x7) -> 4 (5x11, 7x11) -> 3 (11x13)" (L81) and then "resumes growing under accumulation: pairs 5,4,4,4,4,3 but triples 7,7,6,6" (L132). A reason is stated for the first half (L81-82); none for the triple values.
- Deep slots 24 and 596 recur across triples (L129). Slot 141 is explained by its factorisation; 24 and 596 are listed with "likewise".

## Construction arguments

- Counts by product rule: "Role-pair census (exact, product rule by CRT) ... Double-kills = 2x2 = 4" (L21-29). Complete.
- Four coincidences from sign choices: "the four sign choices (+-u_q, +-u_r)" (L42). Complete.
- "A lone pair of bigger gears covers less; gaps grow only through accumulation of gears, never through the size of one pair." (L81-82). Stated from six pairs.
- Lifting: "The pair's same-side kills ARE the composite gear qr, so every single-gear law lifts verbatim" (L107).
- Deep slots: slot 141 "has teeth of 5, 7, 11 and 13 all present, so every triple drawn from them coincides there" (L128-129). Complete.
- Accumulation model: "a machine of n gears = one composite gear ... + a crossed cloud of 2^n - 2 mixed lifts" (L135-136).

## The owner's words

No statement is attributed to the human by name. Two section titles record predictions being confirmed, source not stated:

## Open leads

- "its placement is the programme's single open question" (L137). Nothing later in this document.
- "same tooth inventory, different bunching" (L90-91). No rule is given for max gap as a function of the slip.
- The accumulation model is "verified to n = 3" (L135); n = 4 is not reported here.
- Two descriptions of the twin-gear own pair stand side by side: a "(+,+) lift" that "collapses onto their own shared pair" (L88-89) and a "*crossed* slot" (L78-79, L105).
- "Many-factor slots are the coincidence hubs." (L130). Picked up in docs/state-walk.md L51-53.
