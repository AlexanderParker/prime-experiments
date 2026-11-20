# docs/umbrellas-and-shields.md

## Objects

- Slot (3): "Slot k is the candidate pair `(6k-1, 6k+1)`."
- Teeth (6-8): "(2 residues) - the kills. The *left-kill tooth* at `k = u` (where `u = 6^{-1} mod q`) kills the left member: `q | 6k-1`. The *right-kill tooth* at `k = q-u` kills the right member: `q | 6k+1`."
- Umbrellas (11-14): "(q-3 residues in two runs) - the open runs between the teeth. The *short umbrella* (length `2u'-1`, with `u' = min(u, q-u)`) has the shield at its exact centre; the *long umbrella* (length `q-2u'-1`) is pure misses."
- The table (18-25): per gear 5..19, left-kill tooth, right-kill tooth, shield, short umbrella, long umbrella, short/long.
- Lap (41-44): "of every six rotations exactly two land on candidate members (one left, one right), one lands on a midpoint (shield), three land on ground gears 2 and 3 own (misses)."
- Low tooth (55): "`u' = round(q/6)` = the slot of the gear's own pair".
- Extended table (72-86): gears 5..47 with family, left tooth, right tooth, low u', diff.
- The u' column as a sequence (91): "1,1,2,2,3,3,4,5,5,6,7,7,8".
- Machine statement (121-122): "A twin slot is a slot standing under every relevant gear's umbrella at once (shield-centre or plain miss)."
- Reduction A in umbrella language (125-126): "whether an all-umbrella slot always occurs inside the certification window `6k+1 <= y^2`".

## Laws, each with its status

No kernel names are given in this document; laws are stated as identities with table checks.
- 3-4: "Per gear q >= 5, every residue of k mod q has exactly one role". Stated.
- 13-14: umbrella "Lengths tend to q/3 and 2q/3, since the tooth separation is `3^{-1} mod q`." Stated.
- 32-33: teeth sum to q: "The teeth are `+-u` ... negating one solution gives the other. So right tooth `= q - u` and the sum is q". Derived in text.
- 34-37: mirror: "`6(-k) + 1 = -(6k - 1)` ... The same single symmetry yields: teeth summing to q, the shield centred in the short umbrella, the whole pattern symmetric about slot 0, and the mirror axis at half of every machine's period." Stated.
- 44-47: "Gears = 1 mod 6 (7, 13, 19) walk the six slots in the opposite direction, so they kill right-then-left; gears = 5 mod 6 kill left-then-right. The kills are spaced 4-then-2 rotations (or 2-then-4)". Stated.
- 55-56: "**the low tooth is u' = round(q/6) = the slot of the gear's own pair** (the self-blocking law, twin-prime-program.md section 17c)". Stated with reference.
- 58-60: (a) "q = 5 mod 6 puts the *left*-kill tooth low, q = 1 mod 6 puts the *right*-kill tooth low."
- 61-62: (b) "difference = (2q -+ 1)/3 ... the long-way tooth separation, = long umbrella length + 1."
- 64-65: (c) "u' and u' - 1 by the mirror".
- 66-68: tooth-sharing law: "twin gears share their low tooth (29 and 31 both have min tooth 5 = their own pair (29,31))".
- 88-89: "The breaks fall exactly at prime gaps of 6 (23->29, 31->37)". Table check, gears to 47.
- 91-94: "**The u' column is the twin sequence.** ... a value appears twice exactly when slot u' is a twin pair (both 6u' +- 1 prime): doubles at 1 (5,7), 2 (11,13), 3 (17,19), 5 (29,31), 7 (41,43); singles at 4 (25 = 5^2), 6 (35 = 5*7), 8 (49 = 7^2)." Table check, gears to 47.
- 100-108: umbrella growth: "Both umbrellas grow linearly, ratio locked at 1:2"; values for gears 5, 11, 17, 23, 29, 41, 101, 1009 (short 1, 3, 5, 7, 9, 13, 33, 335; long 2, 6, 10, 14, 18, 26, 66, 672).
- 110-111: "2 kills per q slots, kill density 2/q -> 0."
- 123-125: "The umbrellas provably overlap somewhere in every period (the alignment law: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do)."

## Regularities whose mechanism is open

- 111-113: "Large gears are almost pure umbrella, and their rare teeth are precisely the fresh semiprime kills that the band-attribution matrix shows doing the deciding work at the twin margin." mechanism: open here; the band-attribution matrix is not in this document.
- The three tooth patterns (51-53) are each given a mechanism (55-68), so they are not listed as unexplained.

## Construction arguments

- 32-37: "the left tooth solves `6k = +1 mod q`, the right solves `6k = -1`, and negating one solution gives the other ... killing lefts and killing rights are one event seen in a mirror held at the shield."
- 41-47: "In n-space a gear blocks once per rotation ... then the same score forever, advanced by q slots per lap."
- 100-104: "Two teeth cut the gear's circle into exactly two arcs ... the arc holding residue 0 wraps the ends - and it is always the *small* one, because it is the shield-centred arc with teeth at +-u' around it."
- 110-111: "every gear is always exactly one-third-plus-two-thirds umbrella, while its teeth thin out in absolute terms".
- 121-126: "The umbrellas provably overlap somewhere in every period (the alignment law: the smallest gear's long umbrella survives intact at some phase, whatever the other gears do)."

## The owner's words

No sentence is attributed to the owner by name. The document is headed "Session vocabulary, 2026-08-17" (3), and the words teeth / shield / umbrellas are that vocabulary. The observations at 51-53 are recorded as "Observed from the table: (a) the left/right teeth switch between low and high on successive gears; (b) the absolute tooth difference runs 3, 5, 7, 9, 11, 13; (c) the min tooth runs 1, 1, 2, 2, 3, 3 and the max tooth's distance from the last residue runs 0, 0, 1, 1, 2, 2."

## Open leads

- 94-96: "The machine's own tooth-index list duplicates precisely at the twin slots - the self-reference of section 17d ... visible in one column." Nothing later in the document uses it.
- 111-113: the "fresh semiprime kills ... doing the deciding work at the twin margin". Not followed here.
- 115-117: "a shield-effect whose neighbourhood extends like q/3." Not followed.
- 125-126: "The single open question of the programme is *where*: whether an all-umbrella slot always occurs inside the certification window `6k+1 <= y^2` - Reduction A in umbrella language." The document ends here.
