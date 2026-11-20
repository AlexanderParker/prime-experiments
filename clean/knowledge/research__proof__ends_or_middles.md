# research/proof/ends_or_middles.md

## Objects

- 7.a1 Record stretch, record interval, ends, interior (L19-21): "A record stretch of machine M = {5..q} is the blocked run between two consecutive openings x < y = x + F. The **record interval** is the closed interval [x, y]; its **ends** are the two openings x and y; its **interior** is x+1 .. y-1."
- 7.a2 Kill layer (L21-22): "The **kill layer** of an interior column k is the smallest gear of M that strikes k (every interior column has one; the two ends have none)."
- 7.a3 Layer decomposition (L23): "The **layer decomposition** of the interval is the word of kill layers."
- 7.a4 Survivors S_g (L23-25): "S_g := { k in [x, y] : kill layer of k is > g } - the **survivors** at layer g, i.e. the openings of the lower machine {5..g} inside the record interval, always including the two ends."
- 7.a5 Gap word at layer g (L25-27): "the sequence of differences of consecutive elements of S_g; it sums to F."
- 7.a6 k_g (L27): "k_g := |S_g| - 1 is the number of lower gaps the gears above g **fuse** into the record."
- 7.a7 maxgap_g, mx (L28, L146-147): "maxgap_g is the largest letter of the gap word at layer g"; "mx = the largest piece".
- 7.a8 F_g (L28-29): "F_g := F({5..g}) is the lower machine's own record (2, 5, 7, 11, 18, 25, 34, 43, 58 at g = 5, 7, 11, 13, 17, 19, 23, 29, 31)."
- 7.a9 Meta sieves (L6-7): "The meta sieves are the lower machines {5..7}, {5..11}, ... seen as periodic patterns inside the record stretch."
- 7.a10 The MIDDLES reading (L33-35): "The record is long because some lower machine already has a long gap there and the top gears extend it a little. Signature: maxgap_g is close to F at some layer g well below the top, and maxgap_g is at or near that layer's own record F_g."
- 7.a11 The ENDS reading (L36-39): "The record is long because several *ordinary* lower gaps sit end to end and the top gears strike exactly the openings between them, fusing them."
- 7.a12 frac_g (L54): "frac_g := maxgap_g / F".
- 7.a13 Fusion count (L75-77, L311-313): "1 + the number of interior survivors removed by the largest gear that removes any (the number of lower pieces that gear joins)"; "one more than the number of survivors its closing gear removes".
- 7.a14 Corridor count (L64-66, L264-265): "|E_35 intersect [r, r+F]| over the 35 rotations r"; "The layer-7 interior of a stretch is fixed by x mod 35 and the length. Counting the exposed columns |E_35 cap [x, x+F]| against the 35 rotations of the same length".
- 7.a15 The window part (L134-137): "every prime rung q = 23..997 (160 rungs) over the columns lo = q//6 + 1 .. hi = (q'^2-1)//6, where an opening of {5..q} is a twin pair"; part C "**every** blocked stretch of every window (1.3 million stretches in all)".
- 7.a16 g*, nq, npart (L291-293): "g* is the largest gear that removes an interior survivor (the gear that finishes the stretch); nq the columns of the stretch struck by the top gear q; npart the gears that remove at least one survivor."
- 7.a17 Flanks, interior pieces, letters (L231-234): "F = left flank + interior pieces + right flank, the interior pieces being the distances between the top gear's strikes on the survivors"; column "letters {a, b} of q".
- 7.a18 Chain (L154, L182-183, L355-357): "two chains of 2"; "one chain of three, teeth alternating"; "Where two junctions taken by one gear were adjacent survivors it is the chain law's double hop that does it".
- 7.a19 Junction (L44, L345-346): the opening between two consecutive pieces of a layer word; "eight ordinary pieces with seven junctions between them".
- 7.a20 Y (L323, L332): "pieces they fuse (Y)", for the three top fusing gears.
- 7.a21 Depth below the top gear, d1..d5 (L212-215).
- 7.a22 Runner-up stretches (table L118-127): the stretches at the second-largest gap value (33, 40, 55 at m23, m29, m31).
- 7.a23 Removal notation (L151): "removed by g (offset : residue, tooth)".

## Laws, each with its status

- 7.b1 Setup table (L116-127), "Full-period residue sieves, no sampling anywhere": F = 5, 7, 11, 18, 25, 34, 43, 58 at {5..7} .. {5..31}; runner-up 3, 6, 10, 16, 23, 33, 40, 55; record stretches 2, 4, 12, 20, 20, 4, 2, 4; runner-up stretches 2, 8, 34 at m23, m29, m31. "both reproduce the corpus F and the record starts of research/anchor235/r35" (L129-130).
- 7.b2 Isolation (L130-131): "The gap spectra near the top confirm the isolation already on record (no 41 or 42 below 43; no 56 or 57 below 58)."
- 7.b3 Layer decompositions, exact (tables L151-160 m29, x = 200906185; L167-177 m31, x = 1468940242; L179-183 m23, x = 12694428): gap word, k_g, mx, removals with offsets and teeth at every layer.
- 7.b4 Survivors removed per layer (table L188-194): "the same information as the counts in anchor-235 section 9d, now with positions and teeth; the counts agree" (L185-186).
- 7.b5 Fraction curve (table L200-206; L208-210): "At m29 and m31 no single gap of any machine up to {5..17} is more than 31% of the record; the whole length is made by the last three gears."
- 7.b6 No lower record at the top three depths (table L215-224; L226-229): "At the three machines whose record set has collapsed (m23, m29, m31) no lower record sits inside at any of the top three depths; the closest approach is 0.920". Measured over every record and runner-up stretch; "Lower records do sit inside at the bottom -- gears 5 and 7 always, gears 13 and 17 inside the m31 record".
- 7.b7 The top gear's own fusion (table L234-243; L245-247): "Every interior piece of every record is one of the top gear's two letters, and where a gear takes two junctions its two strikes are on opposite teeth. No record uses a full period q as a strike distance; one runner-up class at m29 does (its interior piece is 29)." Status of the spacing (L357-359): "the kill-spacing and chain laws, already kernel-checked".
- 7.b8 The ends (L249-254): "The column immediately outside the record ... is struck by gear 5 at both ends at every record of m13, m17, m19, m29 and m31, and at every runner-up class of m23, m29 and m31. At the four m23 records it is struck by 11, 13 or 23 instead, and in two of them it is not struck at all".
- 7.b9 Where the removals sit (L256-257): "more than half of the removals made by the top three gears fall in the middle three-fifths of the interval: 48 of 48."
- 7.b10 Corridor (table L267-277; L279-280): "**No record is corridor-extremal**: 0 of 44 non-degenerate stretches sit at the minimum, and the direction is not even consistent."
- 7.b11 The m23 record against the corridor (L282-284): "The m23 record is exactly 35 columns long, so gears 5 and 7 leave 15 survivors whatever the phase".
- 7.b12 Window, top gear (L306-309): "Over all 160 rungs the top gear q **never** removes an interior survivor (g* = q at 0 of 160); g*/q has median 0.618, F_W/q median 0.292, npart/ngears median 0.299. The top gear does strike a column of the stretch at 98 of 160 rungs, and two columns at 8 rungs (23, 29, 31, 41, 59, 83, 113, 179) -- but always a column some smaller gear had already taken."
- 7.b13 Fusion depth over every stretch of every window (L315-319): "the window's **longest** stretch has fusion count exactly 2 at **160 of 160** rungs"; "a fusion of 3 occurs somewhere in every window (3 to 132 stretches per window), but the longest stretch carrying one is 0.200 to 0.920 of F_W, median 0.338"; "a fusion of **4 or more occurs nowhere**: 0 of 160 windows, 0 of 1.3 million stretches"; "the deepest fusion of a window never sits on its longest stretch: 0 of 160 rungs".
- 7.b14 Assembly (table L323-330; L332-336): period records use gears (17, 19, 23), (19, 23, 29), (23, 29, 31) with removals (3, 2, 3), (3, 2, 2), (3, 2, 2), Y = 9, 8, 8; window stretches at q = 113, 433, 997 have removals 1, 1, 1 and Y = 4; "Over all 160 rungs ... Y = 4, 5 or 6 pieces (4 at most rungs)".
- 7.b15 W1-W4 (L421-428), "Measured at 160 rungs over 1.3 million stretches" (L419).
- 7.b16 The record length formula (L362-370): "F = left flank + (interior pieces, each a letter of the top gear) + right flank"; "m23's 34 = 4 + (8 + 15) + 7 with 8 + 15 = 23 = q exactly; m29's 43 = 10 + 10 + 23 ...; m31's 58 = 23 + 10 + 25".
- 7.b17 Interior sum by fusion depth (L401-403): "the k - 2 interior pieces alternate strictly between the two letters a and b (the merge law's grammar), so their sum is fixed by the gear: nothing at k = 2, one letter at k = 3, exactly q' at k = 4, q' plus a letter at k = 5."
- 7.b18 Flank form of the budget inequality (L403-415): "(left flank) + (right flank) <= F(M^-) + q' - (interior sum)"; "Measured: 33 <= 34 + 19 at m29 (slack 20), 48 <= 43 + 21 at m31 (slack 16), 11 <= 25 at m23 (slack 14), 25 <= 18 + 19 at m19 (slack 12)". Status: "This is a reformulation of two known laws, not a new theorem, and is recorded as such."
- 7.b19 The statement in its measured form (L430-431): "*a fusion of four ordinary lower pieces by one gear never occurs inside a window*, exact at 160 rungs."
"the proved gear-5 lock of node 5g".
- 7.b22 Position of the largest piece (L257-260): "The largest piece is an interior letter of the gap word at the bottom layers and an end letter at the top: at the m29 record the argmax position moves 1/26, 12/19, 11/15, 10/11, 7/8, 5/5, 3/3, 1/1 as the layer rises."

## Regularities whose mechanism is open

- 7.c1 (L315, L423) The window's longest stretch has fusion count exactly 2 at 160 of 160 rungs. mechanism: open; L417-419 says the window denies the record's configuration "not by forbidding any one gear's strike but by never assembling the joint configuration".
- 7.c2 (L318, L425-426) A fusion of four or more pieces by one gear occurs in 0 of 160 windows, 0 of 1.3 million stretches.
- 7.c3 (L306, L309, L421) The top gear q removes a survivor from the window's longest stretch at 0 of 160 rungs; where it strikes, it is "always a column some smaller gear had already taken".
- 7.c4 (L319) "the deepest fusion of a window never sits on its longest stretch: 0 of 160 rungs."
- 7.c5 (L316-317) A fusion of 3 occurs in every window, and "the longest stretch carrying one is 0.200 to 0.920 of F_W, median 0.338".
- 7.c6 (L256-257) 48 of 48 decomposed stretches have more than half of the top three gears' removals in the middle three-fifths.
- 7.c7 (L249-253) The column just outside the record is struck by gear 5 at both ends at every record of m13, m17, m19, m29, m31 and every runner-up class of m23, m29, m31; the four m23 records are the exceptions. "The ends of a record are made at the bottom of the machine; the interior joints are made at the top." mechanism: open at this place (the gear-5 lock is cited at L285-287 for the corridor).
- 7.c8 (L226-228) No lower record inside at any of the top three depths at m23, m29, m31; closest 0.920.
- 7.c9 (L345-349, table L325-327) The three top gears close every junction of the word three layers down, taking 3, 2, 2 of seven junctions at m29 and m31 and 3, 2, 3 of eight at m23. "The same shape" at three machines.
- 7.c10 (L351-353, L366-368) The middle piece is the letter 10 at both m29 ("10 = 2u_29") and m31 ("10 = 31 - 2u_31").
- 7.c11 (L280-282) Corridor rank: "m13, m19 and m31 sit at the second-lowest attainable count (2, 2 and 3 of the 35 rotations strictly below), m17 in the lower fifth, while m29 sits high -- 24 of 35 rotations carry fewer exposed columns".
- 7.c12 (L373-374, L334-335) At q = 997 "above the eighth-from-last of them every fusing gear removes exactly one survivor"; "86 at q = 997, of which only 8 actually fuse".
- 7.c13 (L335-336) "the largest gear that removes two or more survivors from the window's longest stretch sits at 0.047 to 0.872 of q, median 0.216, above q/2 at only 19 of 160 rungs."
- 7.c14 (L307, L376) g*/q median 0.618 ("0.62 q"); F_W/q median 0.292; npart/ngears median 0.299.
- 7.c15 (L409-411) Flank slack 20, 16, 14, 12 at m29, m31, m23, m19.
- 7.c16 (L162-165) At m31 "the second class ... is the reverse word through layer 23 and differs only at layer 29, where its word is 18 10 30 rather than the reverse 25 10 23 -- the two classes hand different junctions to gears 29 and 31".
- 7.c17 (L245-247) "No record uses a full period q as a strike distance; one runner-up class at m29 does".

## Construction arguments

- 7.g1 (L400-409) "If the top gear fuses k pieces, the k - 2 interior pieces alternate strictly between the two letters a and b (the merge law's grammar), so their sum is fixed by the gear: nothing at k = 2, one letter at k = 3, exactly q' at k = 4, q' plus a letter at k = 5. Then F(M) <= F(M^-) + q' is exactly (left flank) + (right flank) <= F(M^-) + q' - (interior sum)".
- 7.g2 (L411-413) "Each extra pair of letters costs a whole q' of interior while the budget grants only q', so a deeper fusion demands strictly shorter flanks; that is why the fusion depth does not grow with the machine".
- 7.g3 (L349-360) "The junctions each gear takes sit at the distances its two teeth allow, 0 or +-d_g modulo g: at the TOP gear of every record the strikes are on opposite teeth at exactly a letter's distance ... while a middle gear may use the same tooth a full period apart instead".
- 7.g4 (L362-370) "the interior sum being decided by the gear alone ... Only the two flanks are free, and they are ordinary gaps of the lower machine".
- 7.g5 (L421-422) "the top gear q never removes a survivor from the window's longest stretch (0 of 160), whereas in a period record it necessarily does, since F(M) > F(M^-)". The period half is argued; the window half is the measurement.
- 7.g6 (L417-419, L431-433) "Everything the record needs from its top three gears, the window denies -- not by forbidding any one gear's strike but by never assembling the joint configuration."
- 7.g7 (L45-47, L433-437) "what the record needs is a coincidence in the top gears' phases, and the window is exactly where the top gears' phases each occur a bounded number of times"; "the top three gears' joint phase has period about q^3 against a window of q^2/6 columns, so a record-shaped configuration is expected about once in 6q windows".
- 7.g8 (L264, L282-284) "The layer-7 interior of a stretch is fixed by x mod 35 and the length"; "The m23 record is exactly 35 columns long, so gears 5 and 7 leave 15 survivors whatever the phase and the corridor has no say there at all." Stops there.
- 7.g9 (L77-78) "Deep fusions do occur in a window - any gear striking two adjacent survivors gives one". Used to word E9;
- 7.g10 (L479-481) "The ranks disagree in direction between m29 and m31, so no rule of the shape \"records sit at a distinguished phase mod 35\" can exist."
- 7.g11 (L284-285) "The record does not economise at the corridor: it takes an ordinary or survivor-rich phase mod 35 and pays for the extra survivors with the higher gears." Stops there. LANE 07 COMPLETE

## The owner's words

- 7.d1 (L4-6) "The branch is opened by the human's question of 2026-09-04, restated: *what is the longest open stretch made from - is it alignment of the ends, or the middle parts of the meta sieves?*" (given as a restatement).
- 7.d2 (L31) "Two readings of the human's question, made exact" - the MIDDLES and ENDS readings (L33-39) are the lane's, written from the question.

## Open leads

- 7.f1 (L413-414, L464) "it puts the surviving question exactly on node 2g's three-gap repulsion -- with the middle gap now known to be a letter of the new gear rather than free"; "localises the remaining freedom in the two flanks, which is node 2g". No next step is written in this document.
- 7.f2 (L411-413) "Each extra pair of letters costs a whole q' of interior while the budget grants only q', so a deeper fusion demands strictly shorter flanks; that is why the fusion depth does not grow with the machine". The flank inequality itself is measured at four machines (L409-411).
- 7.f3 (L430-431, L425) "*a fusion of four ordinary lower pieces by one gear never occurs inside a window*, exact at 160 rungs": measured; no proof is attempted and no next step attached.
- 7.f4 (L315, L423-424) The window's longest stretch is a two-piece fusion at every rung: measured; nothing later picks it up.
- 7.f5 (L421-422) W1's window half (0 of 160): measured only.
- 7.f6 (L131-132) "Six stretches per set are decomposed in full; the summary tables cover all 48 decomposed stretches." The remaining record and runner-up stretches of the setup table (L118-127) are not decomposed.
- 7.f7 (L99, L246-247, L241) "one m29 runner-up class uses a same-tooth strike distance q rather than a letter": recorded as the one exception, not followed.
- 7.f8 (L251-253) The four m23 records whose outside column "is struck by 11, 13 or 23 instead, and in two of them it is not struck at all": recorded, not followed.
- 7.f9 (L72-74 against L98) E7's second half ("the period records at m23, m29 and m31 contain at least two") is not scored separately; the scorecard row gives only the window half.
- 7.f10 (L109-112) The decomposition is of "the EXACT records at m29 and m31"; nothing above m31 is decomposed.
- 7.f11 (L11-13) "Results in research/anchor235/r37/results/ (untracked)".
- 7.f12 (L332-333) Y = "4, 5 or 6 pieces (4 at most rungs)": the rungs with 5 or 6 are not listed.
- 7.f13 (L162-165) The two m31 classes that "hand different junctions to gears 29 and 31": recorded, nothing further.
