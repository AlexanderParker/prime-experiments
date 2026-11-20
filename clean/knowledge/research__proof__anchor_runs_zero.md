# research/proof/anchor_runs_zero.md

## Objects

- D06.a.1 **Record stretch** (L11-13): "F(M) is the longest gap between consecutive openings (max-gap convention, wrap included), and the record STRETCH is the F-1 blocked columns between them."
- D06.a.2 **Window at level Q** (L13-14): "the numbers (Q, Q'^2], Q' the next prime, i.e. the columns (Q/6, W] with W = (Q'^2-1)/6."
- D06.a.3 **Run of a gear over the anchor** (L14-15): "A run of gear g over the anchor 2,3,5 is 30g numbers = 5g columns = g cycles, with six anchor-open hits per run".
- D06.a.4 **Clean end zone** (L15-18): "gear g's clean end zone is the set of columns within h_g of a multiple of 5g, where h_g is the column distance from the multiple to g's first anchor-open strike (h = 8, 2, 2, 3, 3, 27 for g = 7, 11, 13, 17, 19, 23; the wide zone at 23 is the class +-7 mod 30, whose first anchor-open hit is 7g)."
- D06.a.5 **d_0(M)** (L18-19): "d_0(M) is the first opening past column 0."
- D06.a.6 **Hit, exclusive kill** (L73-75): "hits = strikes on anchor-open columns (k mod 5 in {0, 2, 3}); exclusive kills = hits on columns struck by no other gear".
- D06.a.7 **Square gate** (L76-77): "(column W holds (Q'^2-2, Q'^2), open iff Q'^2-2 is prime)".
- D06.a.8 **Mirror partner** (L37, L81): "the mirror x -> P - x - F"; "the mirror partner P - x - L".
- D06.a.9 **F(M minus g)** (L83): the record of the machine with gear g removed, "by a separate full period".
- D06.a.10 **Kill map** (L84-85): "which relative columns each gear strikes, exclusive kills starred".
- D06.a.11 **Effective machine** at a column (L93-94, L277-279): "the effective-machine prediction sum over k of prod_{5 <= g <= sqrt(6k+1)} (1-2/g)"; "the openings of M in (0, k] are the openings of {5..sqrt(6k+1)}".
- D06.a.12 **Shield** (L93, L229-231): "the shield (Q-1)//6"; "every column k <= (q-1)/6 has 6k+1 <= q, so its numbers are gears or gear multiples".
- D06.a.13 **Zero stretch** (L55-58): the stretch `(0, W]` compared with "typical stretches of length W".
- D06.a.14 **Zero-exclusive / droppable gear** (L128-131): "a gear with no exclusive kill can be dropped without changing the window's openings, and the gears that cannot be dropped are those owning a column g x m beside a prime with m prime in (Q, Q'^2/g] or m = g".
- D06.a.15 **Record-stretch set and its phase classes** (L183-203): record stretches grouped by the phase of the start mod each gear; "same anchor phase, same top-gear phase, free middle".

## Laws, each with its status

- D06.b.1 **Clean-zone theorem** (L32-34): "inside gear g's clean end zone the openings of M and of M minus g coincide, so a record stretch of M inside g's zone is a blocked stretch of M minus g, impossible when F(M minus g) < F(M)". Status: stated as "Theorem" / "the one-line theorem" (L158); "the scan confirms zero containments in all 6 levels x 3 gap values x every gear" (L159-160).
- D06.b.2 **Every gear needed for the record** (L39-40, L157-158, table L145-151): "F(M minus g) < F(M) for EVERY gear g at EVERY level m7..m23". Measured, full periods {5..7} .. {5..23}, 0 exceptions.
- D06.b.3 **Record stretches mirror-closed** (L142-143): "all mirror-closed (partner P - x - F present in every case; no self-mirror stretch at any level, as the mirror theorem requires for F > d_0)". Measured at 6 levels; the symmetry group "is Z/2, proved on record (alignment-rules 3.12)" (L45-46).
- D06.b.4 **Record table** (L145-151): F = 5, 7, 11, 18, 25, 34 with 2, 4, 12, 20, 20, 4 stretches at {5..7} .. {5..23}; runner-ups (L153-155).
- D06.b.5 **d_0 = first twin above q** (L223-225): "d_0 is the column of the first twin prime pair above q at every level, and d_0 <= q' (hence d_0 in the window by a factor W/d_0 = 10 .. 58) for all 3,564 primes to 33,317, maximum d_0/q' = 0.2857 at q = 5". Measured, 0 exceptions.
- D06.b.6 **When d_0 is in the window** (L227-229): "d_0 lies in (q/6, W] iff there is a twin prime pair in (q, q'^2), and then d_0 is the column of the first one." Argued in text.
- D06.b.7 **Shield lower edge** (L229-231): "The lower edge d_0 > (q-1)/6 is forced by the shield". Argued in text.
- D06.b.8 **Mirror floor** (L233-235): "the two gaps at column 0 are (d_0, d_0), so F_2(M) >= 2 d_0, and by the deletion ladder F(M+q') >= F_2(M) >= 2 d_0 ... a FLOOR on the next record from the first twin above q". Slack measured (L238): "F_2 / 2 d_0 = 1.8, 2.7, 2.5, 3.1, 3.9, 3.9, 4.9, 6.4, 5.2, 5.8, 8.0 at m11..m53."
- D06.b.9 **First exclusive kill at the square** (L272-277): "g's first EXCLUSIVE kill is at its own square, column (g^2-1)/6, when g^2 - 2 is prime (45 of 166 gears at Q = 997; the only gear with an earlier exclusive kill is the top gear's self-pair (Q, Q+2) at the bottom edge, seen at Q = 59)." Argued + measured at Q = 59, 173, 499, 997.
- D06.b.10 **Effective-machine identity** (L277-280): "the openings of M in (0, k] are the openings of {5..sqrt(6k+1)} -- which is the statement \"6k -+ 1 are prime iff they have no factor up to their square root\"."
- D06.b.11 **Kernel identity** (L312-314): "by the kernel identity (alignment-rules 4.1, both boundary riders gated here at the 165 levels of q4 and the 4 of q1) that pattern IS the set of twin prime pairs in (Q, Q'^2) plus the square gate."
- D06.b.12 **Zero mirror count** (L304-306): "the stretch [-W, W] centred on zero has exactly 2 x open(0, W] + 1 openings".
- D06.b.13 **Zero-exclusive gears** (L118): "{53} at Q = 59, {167} at 173, {487, 499} at 499, none at 997." Measured at four Q.
- D06.b.14 **Form of a top gear's exclusive kills** (L118-120): "Every exclusive kill of a top gear g is g x (a prime in (Q, Q'^2/g]) beside a prime, or g^2 beside a prime (the square gate)".
- D06.b.15 **Exclusive shares** (L123-126): at Q = 997 "0.110 for g < 0.1 Q, 0.054 for g in (0.5, 0.75) Q, 0.010 for g > 0.9 Q"; "Exclusive kills as a share of all blocked window columns: 0.370, 0.285, 0.224, 0.195 at Q = 59, 173, 499, 997." Measured.
- D06.b.16 **Zero stretch vs period** (L242-259): ratio open/mean table; "The zero stretch has fewer openings than the period mean at 139 of 165 levels, and from Q = 401 on fewer than every one of 1,000 random stretches of its length." Measured, Q = 7..997.
- D06.b.17 **Ratio to the effective machine** (L261-262): "0.79 +- 0.01 at every level from Q = 100 to 997 (0.785 at 173, 0.795 at 499, 0.795 at 997) and 0.72-0.82 below." Measured.
- D06.b.18 **Record-set phase coincidences** (L183-196): m19 "all 20 record stretches have the SAME phase mod 35"; m17 "4 classes mod 35 (sizes 4, 4, 6, 6), and 10 non-mirror pairs agree at (5, 7, 11, 17)"; m23 "the two non-mirror pairs agree at (5, 7, 23)"; m13 "6 pairs agree at (5, 7, 11) and 4 at (5, 7, 13)". Measured on full periods.
- D06.b.19 **d_0 table** (L207-221): d_0 = 2, 3, 3, 5, 5, 5, 7, 7, 7, 10, 10, 10, 10, 12 at q = 7..59.
- D06.b.20 **Zone intersections** (L164-167): gear 7's zone "0 of 2, 0 of 4, 0 of 12, 8 of 20, 20 of 20, 4 of 4 record stretches intersect it at m7..m23"; top gear's zone "2 of 4 (m11), 6 of 12 (m13), 12 of 20 (m17), 4 of 20 (m19), 0 of 4 (m23)". Measured.

## Regularities whose mechanism is open

- D06.c.1 (L39-40) "F(M minus g) < F(M) for EVERY gear g at EVERY level m7..m23". 0 exceptions over the F table; mechanism: open for why every gear is needed.
- D06.c.2 (L183-187) m19: "all 20 record stretches have the SAME phase mod 35 ... one mod-35 corridor phase carries every record". Named "the corridor law ... in record-set form"; no derivation of why one phase.
- D06.c.3 (L196-203) "the record-set statement \"same anchor phase, same top-gear phase, free middle\" ... holds at every level from m17 on where it can be tested (m17, m23 ...)". Far above chance (L43-45: "m17: 42 pairs agree mod 35 against 5.4 expected; 10 pairs agree at (5, 7, 11, 17) against 0.03 expected"). Assigned to "the \"made at the top\" picture of theory_tree.md branch 5" (L199-200); mechanism: open here.
- D06.c.4 (L153-155) Spectrum holes: "gap F-1 is realised at m11 (4), m13 (12), m23 (2 ...) and NOT at m7, m17, m19 (spectrum holes at F-1); gap F-2 ... not at m13." mechanism: open.
- D06.c.5 (L223-225) "d_0 <= q' ... for all 3,564 primes to 33,317". 0 exceptions; the upper edge is called "twin-Bertrand at scale q'^2, open" (L231).
- D06.c.6 (L261-262) "0.79 +- 0.01 at every level from Q = 100 to 997" against the effective machine.
- D06.c.7 (L27-29) Zero-exclusive gears "all above 0.89 Q, counts 1, 1, 2, none below Q/2". Held at the four Q tested; reason given is primality of specific numbers (L133-134).
- D06.c.8 (L148-150) Record positions at the period's ends: {5..17} "0.0014 .. 0.9984", {5..19} "0.0001 .. 0.9999 (2 of 20 in 0.3-0.7)". Observed; mechanism: open.
- D06.c.9 (L172-173) "the top gear's kill count in the record (1, 2, 1, 3 at m13..m23, anchor-235.md section 8)". Used as an input; mechanism: open for the counts.

## Construction arguments

- D06.g.1 Clean zone (L32-34): "inside gear g's clean end zone the openings of M and of M minus g coincide, so a record stretch of M inside g's zone is a blocked stretch of M minus g, impossible when F(M minus g) < F(M)".
- D06.g.2 Away from the zone at m23 (L169-175): "because the m23 record needs three kills by gear 23 at relative columns 4, 12, 27 or 7, 22, 30 (q2b), i.e. the stretch straddles the teeth +-4 mod 23 twice, which puts it far from the phase where 23's teeth fall on 5-struck columns ... the top gear's kill count in the record ... sets how many of its teeth the stretch must cover, and the zone is where those teeth are wasted. With one top-gear kill (m13, m19) the stretch can and does sit next to a zone." Stops there (L175); the kill counts themselves are taken from anchor-235.md section 8.
- D06.g.3 d_0 in the window (L227-231): "column d_0 has 6 d_0 -+ 1 both free of prime factors <= q; such a number below q'^2 is prime unless it is q'^2 itself ... The lower edge d_0 > (q-1)/6 is forced by the shield".
- D06.g.4 Mirror at zero (L233-237): "the two gaps at column 0 are (d_0, d_0), so F_2(M) >= 2 d_0".
- D06.g.5 Exclusive kills start at the square (L272-280): "while g x m < g^2 the cofactor m < g has all its prime factors below g, so the column is already struck by those factors -- g's first EXCLUSIVE kill is at its own square ... So at column k only the gears with g^2 <= 6k+1 have done anything a smaller gear had not already done".
- D06.g.6 Droppability (L128-136): "a gear with no exclusive kill can be dropped without changing the window's openings ... whether a given top gear is droppable is decided by the primality of one or two specific numbers (g^2 - 2, g Q' +- 2), which is why droppability is transient."
- D06.g.7 Zero vs zone (L293-296): "the zones (where g's teeth fall on 5-struck columns) are a property of the (5, g) phase, and the same zones recur every 5g columns throughout the period; what is special about zero is that ALL cofactors are small there, which is the square, not the zone." Stops there.
- D06.g.9 The degeneration (L310-316): "A statement about columns (0, W] that is provable from \"gear g's first tooth is at u_g\" together with the CRT is a statement about the residue pattern of {5..Q} on (0, W]; by the kernel identity ... that pattern IS the set of twin prime pairs in (Q, Q'^2) plus the square gate."
- D06.g.10 Middle-gear degeneracy (L196-203): "the anchor-plus-7 phase and (from m17 on) the top gear's phase are fixed up to mirror, and the middle gears have two or more completions ... at m19 the top gear 19 has 20 distinct phases because its single kill has 20 places to be".

## The owner's words

Nothing is attributed to "the owner". Attributed to "the caller", and quoted hypotheses whose source is not named:

## Open leads

- D06.f.1 (L231) "The upper edge d_0 <= W is twin-Bertrand at scale q'^2, open."
- D06.f.2 (L343-345) "what it yields is the exact form of two period-scale facts (every gear needed; anchor and top-gear phases fixed in the record set) that belong to branch 5 of the tree." Not picked up in this document.
- D06.f.3 (L153-155) "spectrum holes at F-1" at m7, m17, m19 and F-2 not at m13. Not picked up.
- D06.f.4 (L201-203) Record-set statement tested only at m17 and m23 ("at every level from m17 on where it can be tested").
- D06.f.5 (L39-42) "the two cells where the theorem does not bite (F-2 at m11 with gear 11, F-2 at m17 with gear 13) also show zero containment." No explanation of those two cells.
- D06.f.6 (L7) "Nothing is committed."
