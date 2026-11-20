# research/proof/proof_skeleton.md

## Objects

- a2. The line and a gear (L15): "The line is 1, 2, 3, ... A gear of size g strikes g, 2g, 3g, ... and nothing else."
- a3. Column (L15-16): "Gears 2 and 3 leave, in every strip of six, only 6j - 1 and 6j + 1: pair them as the column j."
- a4. Teeth (L16-18): "A gear g >= 5 strikes column j iff g divides 6j - 1 or 6j + 1, two residues of j per gear (the teeth, j = -+6^-1 mod g)."
- a5. Twin prime pair (L18): "a column with both members prime".
- a6. Machine and window (L28): "Machine q (q prime): the gears 5 .. q. Its window: the numbers in (q, q^2]."
- a7. The window statement (L36-37): "for every prime q the machine 5 .. q leaves a column of (q, q^2] unstruck."
- a8. Composite of order j (L43): "j prime factors with multiplicity".
- a9. The smooth field (L44-45): "orders 4 and up are the smooth field (rows 5 and 7 nearly alone)".
- a10. The fields (L47-48): "the strikes split by which gears take part".
- a11. Mirror axes (L55-57): "For a set S of gears containing 2 and 3, with product M, the pattern of the gears of S repeats every M and is symmetric about 0, hence about every multiple of M: these multiples are the mirror axes of S."
- a12. Flip (L57): "A flip about the axis a sends the column (n, n+2) to (2a - n - 2, 2a - n)."
- a13. Walk and `A` (L64-65): "A walk of flips about a_1, a_2, ... ends at 2A - n - 2 after an odd number of flips and at n + 2A after an even number, A the alternating sum of the axes (last positive)."
- a14. Home (L72): "Home is the column (-1, 1), open to every gear."
- a15. Landing and the m-line (L72-75): "Every walk from home ends on (2A - 1, 2A + 1), A a multiple of 6 ... Writing 2A = 12m: the landing is column 2m of the line, the m-line; a gear h strikes it iff m = -+12^-1 (mod h), two classes of m per gear."
- a16. `R(q)` (L87-88): "the m-line record of machine q: the longest run of consecutive m, all struck by some gear up to q."
- a17. Window length on the m-line (L88): "(q^2 - q)/12".
- a18. The locator rule (L96-97): "axis A = k M with M = 6 (or 30); k the smallest value with 2kM in the window whose class mod every remaining gear avoids the two teeth. One flip from home."
- a19. The walk at the square (L106-111): "Let g be the first prime above sqrt q"; columns in "(g^2, g g'), g' the next prime"; "Taking i as the smallest offset the law allows".
- a20. Zone start `k_0` (L130-131): "the first k with 12k - 1 > q"; the landing zone.
- a21. Multiples rows (L132-133): "one per gear (two teeth per period h; row h leaves h - 2 of every h consecutive k)".
- a22. `L(q)` (L136-138): "the painted run at k_0"; "the distance from q to the first twin above q with midpoint a multiple of 12, in m-line columns".
- a23. The one-flip family (L160-165): "flip about the mirror {2, 3, ...g} with period k in either direction. The flip sends the home pair to (12 g k d - 1, 12 g k d + 1), column m = 2 g k d, k = 1..K, d = +1 or -1, and carries the phases of exactly the gears dividing the mirror."
- a24. `OneFlipOpen G g K P` (L167-168): "says one of those columns lies in the window (q, q^2] and is struck by no gear of G."
- a25. The settle walk (L205-206): "visit the gears q down to 7, at gear g flip about {2, 3, g}, choose the period that keeps every gear visited so far off its two teeth".
- a26. The cut (L218-219): "the steps where the visited gears all exceed twice their number".
- a27. `StepOpen G c s K P` (L231-232): "The general step form ... (any column c, any stride s)".
- a28. Band of a landing (L239-244): "The pair (t - 1, t + 1) lies inside the window (q, q^2] of EVERY machine q with sqrt(t) <= q < t - 1, a band from the landing's square root up to the landing itself."
- a29. Chain condition (L245-250): "each landing below the square of the one before"; "t(n+1) + 1 < (t n - 1)^2".
- a30. Primorial mirror (L253-255): "With the mirror {2, 3, ...B} the product is M = B#, the flip from home at period k lands on 2 M k +- 1".
- a31. The certificate chain (L278-282): "Taking each landing as large as the chain condition allows - the largest twin centre below the square of the one before".
- a32. The multiplicative chain (L314-316): "From a landing t (a twin centre), flip about the mirror whose product is t / 2 - the landing's own gear set ... the candidates are the centres t * j."
- a33. The greedy form (L339-342): "at each step multiply by the smallest gear the landing does not carry, times a small factor ... This is the primorial spiral in its working form."

## Laws, each with its status

- b1. Section 1 (L13-18). PROVED. "[kernel TopMachine.strikesR_iff]".
- b2. Section 2, the square-root rule (L20-24). PROVED: "A number below P^2 that no prime below P divides is prime." "[kernel OneStepE.blocked_iff_sqrt, CoreLeftover.twin_of_rough, SquareColumn.section_twin_of_unstruck]".
- b3. Section 3 (L26-31). PROVED: "Inside the window the machine is complete". "[kernel as in 2]".
- b4. Section 4 (L33-37). "PROVED reduction": "If every window (q, q^2], q prime, holds a twin prime pair, then twin prime pairs are infinite".
- b5. Section 5 (L39-49). EXACT: "No gear above q"; "Squares: one per gear, g^2 for g <= q, each the right member of its column (g^2 = 1 mod 6)"; "Composites of order j ... exist in the window iff 5^j <= q^2, so the order is at most floor(2 log_5 q) (exact at 18 machines to 401)"; fields "each field's rows and periodicity are exact (kernel Fields, FieldsB, FieldsC)".
- b6. Section 5 share (L45-46): "orders 2 and 3 hold 90 to 99 percent of the kills, and the order-2 kills are mostly a gear times a prime of the window itself." Under the EXACT heading; no range given for this clause.
- b7. Section 6, the axis rule (L53-60). PROVED: "a gear dividing 2a divides a member of the column iff it divides a member of its image". "[kernel MirrorWalk.flip_carries, openTo_flip_iff]".
- b8. Section 7, composition (L62-68). PROVED: "The end of the walk is open to every gear dividing 2A, whatever the intermediate landings were". "[kernel MirrorWalk.walk_eq, openTo_walk_iff]".
- b9. Section 8, the landing family (L70-76). PROVED. "[kernel MirrorWalk.walk_home_odd, walk_home_even, home_open, landing_open_of_dvd, struckBy_mline]".
- b10. Section 9, the landing lemma (L78-83). PROVED: "If 12m + 1 < P^2, the gear set holds every prime of [5, P), and every gear not dividing 12m misses 12m - 1 and 12m + 1, then (12m - 1, 12m + 1) is a twin prime pair." "[kernel MirrorWalk.landing_twin, not_dvd_landing_of_dvd_axis]".
- b11. Section 10 (L85-90). "PROVED implication": "If R(q) is below the window length (q^2 - q)/12, some m with 12m in the window is unstruck, and by 9 the walk lands on a twin." "[kernel MirrorWalk.walk_lands_of_record; the same shape as SquareColumn.section_twin_of_record]".
- b12. Section 11, the locator (L94-102). "MEASURED to 20000": "Every machine from 11 to 20000 lands on a twin prime pair (2258 of 2258 for each M)".
- b13. Section 12 lemma (L106-108). EXACT: "Every column in (g^2, g g'), g' the next prime, missed by the gears below g and by g is a twin ...; 8194 such columns to g = 1500, 0 exceptions."
- b14. Section 12 strike law (L109-110). EXACT: "with r = g mod h, gear h strikes the column i places after g^2 iff h divides r^2 + 6i - 2 or r^2 + 6i (45,150 checks, 0 violations)".
- b15. Section 12 existence (L111-112). MEASURED: "lands on a twin at every machine to 20000, offset at most 27 columns."
- b16. Section 13 (L117-126). OPEN: "For every prime q, the m-line record R(q) of the machine 5 .. q is below (q^2 - q)/12." "Measured exactly on the m-line to q = 3001: R(q) = 4, 13, 43, 80, 191, 278 at q = 11, 31, 101, 401, 1009, 3001 against window lengths 9, 77, 841, 13366, 84756, 750250".
- b17. Section 13 implication (L121-122): "the record form of the earlier document (F(q) < q^2/6 on all columns) implies it; the run form (no run of struck columns covers the window) is it."
- b18. Section 14 (L128-140). "EXACT where stated": "It is stopped only by a painted run anchored at k_0 spanning the whole zone; nothing else can stop it. On the landing zone the only fields that paint are the multiples rows ... The rows are independent modulo the product of the gears (exactly prod (h - 2) unpainted k per full period)". Cited `research/proof/walk_fields.md`.
- b19. Section 14 `L(q)` (L138-139). Measured: "machines 11 to 20000: mean 8.7, median 6, largest 55 (q = 13007, zone 14,097,420 long)."
- b20. Section 14 remark (L144): "every number in (q, 2q) is prime or has a factor below q".
- b21. Part IV b trade (L149-152): "candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M), so carried gears and candidates divide the same window (`mirror_times_candidates`, round 56)." Listed at L347 as EXACT ("the trade of Part IV b").
- b22. Part IV b measurement (L152-155): "at the last step of the settle walk the open candidates number 4.92 with the full proved prefix and 7.31 with no prefix at all when the stride is chosen from eight; ... the gears above the cut still strike 22.5 of 75.8 candidates at the handover." Measured (entry 63).
- b23. Section 15 implications (L170-174): "`oneflip_twin`", "`window_statement_of_oneflip`". "[proofs/OneFlipLocator.lean, rounds 60-62; 0 sorries ...]".
- b24. Section 15 teeth law (L176-183), "it is proved": "`mirror_gear_never_strikes`", "`oneflip_teeth`, from `strike_iff_scaled`", "`oneFlip_members`".
- b25. Section 15 measurements (L187-197), round 62: mirror choice at q = 20011 ("72 for {2, 3, 5}, 67 for {2, 3, 7}, 59 for {2, 3, 11}, 41 for the mirror at the first gear above sqrt(q), 0 for {2, 3}"); "margin: 22 to 72 open columns at every machine 11 to 20011, none without one"; "the first open period sits 0 to 34 past the window's start at every machine measured to 2000003 ... and 23 to 58 of the first 400 periods are open."
- b26. Section 16(a) (L210-213). PROVED: "`in_range_move`", "`window_move`", "`base_fits`", "`stays_in_range`". "[proofs/MirrorWalkInWindow.lean, round 56]".
- b27. Section 16(b) (L214-218). PROVED: "`strikes_iff_offA`", "`resA_card_le`", "`keeping_move_free`". "[proofs/MirrorWalkSettleFree.lean, round 57]".
- b28. Section 16(b) cut sizes (L218-221): "70.5% of the steps at q = 1000, 76.6% at 10^4, 84.3% at 10^6. The lemma is maximal: no stride count, visiting order, carrying, inheritance or residue choice moves the cut (round 57)."
- b29. Section 17 (L231-235): "`walk_twin_of_stepOpen` [proofs/MirrorWalkConditional.lean, round 58]".
- b30. Section 18 (L237-251). "PROVED reduction": "`chain_covers` and `window_statement_of_chain` [proofs/MirrorWalkChain.lean, round 63 ...]": "t(n+1) + 1 < (t n - 1)^2 for every n, each t n a twin pair on a column => every machine from t 0 - 1 onward has a twin pair inside its window."
- b31. Section 18 measurement (L257-268), round 63: "For every primorial mirror from B = 5 to B = 127 the first period whose landing is a twin is small" (table of k, L260-261); "The chain condition holds at all 28 consecutive pairs, so these 29 landings alone cover every machine from 8 to 4.8 x 10^49."
- b32. Section 19 (L276-293). PROVED, "with no hypotheses": "`window_statement_below` [proofs/MirrorWalkCertificate.lean, rounds 65 and 69 ...]": "every machine q with 11 <= q <= 275595263287044304869593048464768 has a twin prime pair inside (q, q^2]." Kernel pieces "`chain_covers_upto`", "`window_statement_upto`" (L308-310); Lucas certificates in `proofs/PrattTools.lean`, `proofs/PrattCertificates.lean` (L297-301).
- b33. Section 19 chain values (L282-286): "12, 108, 11352, 128845110, 2.76 x 10^32, 7.60 x 10^64, 5.77 x 10^129, 3.33 x 10^259 and the chain condition holds at every step"; "the number of landings needed to settle everything below X grows like log log X."
- b34. Section 20 (L312-321). "PROVED reduction": "`mult_chain_window` [proofs/MirrorWalkChain.lean, round 66]. A sequence of twin centres with t(n+1) = t n * j n, 2 <= j n and j n + 3 <= t n, starting at a multiple of 6 at least 12, gives the window statement for every machine from t 0 - 1 onward."
- b35. Section 20 kernel lemmas (L334-336): "`landing_gear_never_strikes`", "`mult_carried_monotone`".
- b36. Section 20 measurements (L327-331, L336-342): "over every twin centre from 12 to 20000 the smallest such j is 2 to 96, mean 15.2, and at most 30 in 89% of cases"; "of 400 landings near 10^6, those carrying gear 5 need a mean multiplier of 20.6 against 37.7 for those carrying none, and those carrying 5 and 7 need 15.1"; greedy form "runs from 12 to a 62-digit landing carrying 24 gears in 21 steps, with the extra factor never above 700".

## Regularities whose mechanism is open

- c1. The locator lands at every machine (L97-99): "2258 of 2258 for each M", "the landing a fraction of a percent into the window". MEASURED, no proof.
- c2. The square form (L111-112): "lands on a twin at every machine to 20000, offset at most 27 columns."
- c3. The m-line record against the window (L123-126): "the record's share of the window falls from 0.40 to 0.0004."
- c4. `L(q)` (L138-139): "mean 8.7, median 6, largest 55 (q = 13007, zone 14,097,420 long)."
- c5. One-flip margin (L194): "22 to 72 open columns at every machine 11 to 20011, none without one."
- c6. Periods needed (L195-197): "the first open period sits 0 to 34 past the window's start at every machine measured to 2000003 ... and 23 to 58 of the first 400 periods are open."
- c7. Primorial chain periods (L257-268): the first twin period `k` is at most 130 for every primorial mirror `B = 5..127`; "the room is not tight: ... B = 113: 1 of 6.3 x 10^46."
- c8. Multiplicative chain (L327-331): "the smallest such j is 2 to 96, mean 15.2, and at most 30 in 89% of cases - 0.66% of the allowance at the worst"; "the mean multiplier runs 11.8 (t near 10^3), 17.2, 19.5, 27.9, 23.4, 92.2 (t near 10^8)".
- c9. Greedy chain (L339-342): "the extra factor never above 700".
- c10. Order shares (L45-46): "orders 2 and 3 hold 90 to 99 percent of the kills".
- c11. Mirror choice (L189-193): "{2, 3, 5} is the best at every machine tested." A reason is given: "A larger mirror carries more gear phases but spaces its candidates further apart, so they land past the twins".
- c12. Enriching (L336-339): mean multiplier 20.6 (carrying 5) against 37.7 (carrying none), 15.1 (carrying 5 and 7). A reason is given: "A gear dividing the landing can never strike its multiples".

## Construction arguments

- g1. Section 3 (L28-31): "Inside the window the machine is complete: every composite there has a gear factor at most q (by 2), so no gear above q acts below q^2, and a column of the window that the machine does not strike is a twin. The machine is used at cycle 1 only; to go higher, add gears." PROVED; not stopped.
- g2. Section 4 (L35-37): "a largest pair T would leave the window of any prime above T empty. The whole proof is therefore the window statement". The chain
- g3. Section 5 (L41-42): "No gear above q (3). Nothing above q^2 enters. Squares: one per gear, g^2 for g <= q, each the right member of its column (g^2 = 1 mod 6)."
- g4. Section 6 (L55-60): "the pattern of the gears of S repeats every M and is symmetric about 0, hence about every multiple of M ... so the flip carries the openness of every gear dividing the axis product." PROVED.
- g5. Section 7 (L66-67): "The end of the walk is open to every gear dividing 2A, whatever the intermediate landings were". PROVED.
- g6. Section 9 (L81-82): "The gears dividing 12m need no check: the mirror carries them." PROVED.
- g7. Section 10 (L88-89): "If R(q) is below the window length (q^2 - q)/12, some m with 12m in the window is unstruck, and by 9 the walk lands on a twin."
- g9. Section 12 (L107-111): "(a composite there would need two factors of at least g)"; "so the gears just below g (small r) cannot strike near g^2."
- g10. Section 14 (L130-137): "It is stopped only by a painted run anchored at k_0 spanning the whole zone; nothing else can stop it. On the landing zone the only fields that paint are the multiples rows, one per gear ... the walk lands iff L(q) is below the zone length."
- g11. Part IV b (L149-156): "Every walk of more than one step spends room in the window on the mirrors it carries, and the trade is exact: candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M), so carried gears and candidates divide the same window ... So the construction is one flip."
- g12. Section 15 teeth law (L178-183): "a gear dividing the mirror never strikes the family at all - it would have to divide 1"; "every other gear h strikes at exactly two periods, k = v and k = -v modulo h, where v inverts the stride 12 g ...: a symmetric pair about k = 0, which is home itself". PROVED.
- g13. Section 15 mirror choice (L192-193): "A larger mirror carries more gear phases but spaces its candidates further apart, so they land past the twins: the trade lemma read on the mirror instead of the walk."
- g14. Section 16(a) (L210-213): "an in-range move exists at every step whose mirror fits ..., a move into the window exists at the last step ..., the spiral base fits for every gear with 2g + 3 <= q ..., and the induction is immediate". PROVED.
- g15. Section 16(b) (L214-217): "a gear coprime to the stride strikes the candidates in two classes of the period ..., n gears strike at most 2n classes ..., so with every visited gear above 2n some period at most 2n gives a candidate open to all of them".
- g16. Section 17 (L229-231): "Nothing in the sixty-four rounds removed it, and the trade above says why: room in the window buys either carried gears or candidates, never both."
- g17. Section 18 (L239-246, L253-255): "So the construction does not need a flip per machine: it needs a sequence of landings whose bands overlap"; "no gear up to B can strike it (`mirror_gear_never_strikes`) - only the gears above B can."
- g18. Section 19 (L302-304): "a landing built as t = previous times multiplier is factored by construction and certifies the upper member t + 1 at once."
- g19. Section 20 (L314-317): "flip about the mirror whose product is t / 2 - the landing's own gear set, every one of them open at t and none able to strike ... A landing t * j with j + 3 <= t meets the chain condition automatically, because t j + 1 < (t - 1)^2 whenever j <= t - 3."
- g20. Section 20, self-improving (L334-336): "A gear dividing the landing can never strike its multiples (`landing_gear_never_strikes`), and along a multiplicative chain every gear of a landing divides every later one (`mult_carried_monotone`), so the carried set only grows."
---

## The owner's words

None. No words in this document are attributed to the owner / the human.

## Open leads

- f1. Section 13 (L117-119), OPEN: "For every prime q, the m-line record R(q) of the machine 5 .. q is below (q^2 - q)/12."
- f2. Section 14 (L142-144): "for every prime q, the first twin above q with midpoint a multiple of 12 lies below q^2. What decides it is the paint just above q, laid by the small composites there (every number in (q, 2q) is prime or has a factor below q)." The "what decides it" sentence is not picked up later in this document.
- f3. Section 17 (L227-235), "OPEN, named": `OneFlipOpen` / `StepOpen`.
- f4. Section 18 (L270-274): "the statement each primorial has to meet is: a twin somewhere on the progression 2 B# k +- 1 with k up to about the square of the previous landing divided by 2 B#."
- f5. Section 20 (L323-325): "for every twin centre t, some j <= t - 3 has t * j a twin centre."
- f7. EXACT items "not yet in the kernel" (L5-7, L347): "5, the lemma and the strike law of 12, the blind-gear laws (locator.md), the field facts of 14, the trade of Part IV b."
- f8. Section 19 wording (L282-288): eight values are listed, the text says "Nine landings settle every machine from 11 to 10^259", and "The first six are in the kernel."
- f9. Section 12 (L113): "kept as the second form"; not used again in this document.
- f10. The greedy form (L339-342): "This is the primorial spiral in its working form." Measured run only; nothing later.
- f11. "the blind-gear laws (locator.md)" appear only in the standing list (L347); section 14 says "no gear is blind on the m-line" (L134-135).
- f12. Measured ranges left as ranges (L348): "11 to 20000; 12 to 20000; 13 to 3001; L(q) of 14 to 20000; 15 to 20011 (margin) and to 2000003 (periods needed); the settle walk of 16 to 2000."
