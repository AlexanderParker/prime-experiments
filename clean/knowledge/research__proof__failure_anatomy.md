# research/proof/failure_anatomy.md

## Objects

1. **Mirror, carrying** (L9-13): "A mirror switches off exactly the gears dividing its product"; "the mirror carries at most log2(q^2) gears".
2. **Landing** (L13, L72-73): "A landing inside the window obeys 2 M k <= q^2"; "The pair at the landing N is the factorisation N^2 - 1 = (N - 1)(N + 1)".
3. **Walk over several mirrors** (L17-19): "lands on the multiples of their greatest common divisor, and is open exactly to the gears of that gcd".
4. **Flip** (L19-21): "a flip preserves the phase of a gear only if the gear divides the axis modulus".
5. **Candidates / candidate line** (L23-24): "Candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q)/(2M)".
6. **Free regime / the step lemma's hypothesis** (L28-29): "The step lemma needs every live gear above twice their number".
7. **Live gear and silent gear** (L41-43): "A gear is either a factor of the landing, in which case it is silent forever, or it is live, in which case it strikes two classes of every candidate line."
8. **Two teeth** (L33-34): "each gear has exactly two teeth on any candidate line - one per member of the pair".
9. **The window statement** (L73-74): "for every q some N in (q, q^2] has N^2 - 1 a product of exactly two primes."
10. **Structured landings and control** (L47-49): "Landings of the form 2^a 3^b - maximal algebraic structure, two gears carried - against the next twin centre above each, whatever its shape".
11. **The chain** (L86-88): "a landing serves every machine from its square root up to itself, so the whole range below 2.76 x 10^32 is settled by six twin pairs".
12. **The Lucas certificate machinery** (L89-90): "certify a prime in the logarithm rather than the square root of its size".
13. **Run bound / paired Jacobsthal function j2** (L121-125): "a bound on the paired Jacobsthal function j2 names an open column in every run of that length"; "a run bound J with 6(q + J) + 1 < q^2 gives the window statement."
14. **A named residue class** (L143-144): "carrying names the mirror's multiples, the period rule names a class modulo the product of the gears it dodges, a walk names the gcd's multiples."
15. **The alignment** (L158-160): "at 0 every gear sits at residue 0 and the neighbours are unreachable - a gear striking them would divide 1. The same alignment recurs at every multiple of a primorial, which is what the mirror buys."
16. **Free configuration and the adversaries** (L248-250, L264, L275): "could the teeth be CHOSEN to cover a window?"; "a greedy adversary"; "simulated annealing over the free configuration"; "the free configuration - two classes per gear, chosen at will".
17. **Rigid (real) configuration** (L256-257): "In the real configuration every gear reads the same consecutive line, so its two classes are tied to every other gear's".
18. **The machine's worst stretches** (L279-281): "the longest struck runs of the gears to P with their real teeth".
19. **The cut and the ratio to independence** (L287-291): "Split the gears at a cut. A failure needs the gears above the cut to strike every survivor of the gears below it"; "the actual ratio to independence".
20. **Block** (L301): "A block is the union over g of the kills of higher:g covering every column".
21. **The fields** (L302-308): "multiples is a rigid lattice at share 2/g with a bounded stray. squares is one column per gear, always the upper member ... lower:g reaches the survivors of the smaller gears only at the powers of g ... products:j is a relabelling of the higher fields. higher:g takes its lattice share of the survivors of the gears below g".
22. **The five interactions** (L349-355): member coprimality; stacking bounded by size; joint strikes are one class modulo the product; truncation; the cofactor recursion.
23. **The adversarial residue vector / shift vector** (L364-366): "one free entry per gear - the shift of the window's start against the gear's first tooth - and the tooth pair is rigid: three times its separation is -1 modulo the gear".
24. **Stretch** (L376, L389): "For consecutive gears p < q", the range `(p^2, q^2]`.
25. **Square-residue vector, killer configuration, the realisable vector** (L389-393): "At a stretch (p^2, q^2] the adversary's shift at gear h is a square residue, fixed by p mod h"; "each stretch has one realisable vector, p's own, since p is the only prime with that gear set".
26. **Prime-compatible killers** (L402-403): killers with no zero residue ("A prime's residues are never zero below itself").
27. **The six rules** (L418-419): "rigid pair, coprimality, size, one-class joint strikes, the stretch rule, the location law."
28. **Dead stretch, dead run, infinite dead run** (L428-435): "A dead stretch is finite by definition, about p x gap / 3 columns"; "An infinite dead run is not a run of any gear set but an unending sequence of stretch-to-stretch handovers".
29. **Plug** (L452-454): "in the stretch above p_2^2 the newly established gear plugs the base's holes only at p_2 times a prime at least p_3".
30. **The four requirements** (L60-75): not silence its way out; not count strikes; name a candidate, not a population; face the pair as one object.

## Laws, each with its status

Kernel-named (status as the document gives it: kernel statement, with file where stated):
1. `landing_gear_never_strikes`, `mirror_gear_never_strikes` (L10): a mirror switches off exactly the gears dividing its product.
2. `silence_costs_primorial`, `primorial_le_of_silence` (round 73, L12): no live gear at or below X needs the product divisible by X#.
3. `carried_le_log` (round 64, L13): the mirror carries at most log2(q^2) gears.
4. `gcdL_dvd_combo`, `landing_open_of_dvd_combo` (round 55, L19): a walk lands on multiples of the gcd and is open exactly to its gears.
5. `mirror_times_candidates` (round 56, L24): candidates number at most (q^2 - q)/(2M).
6. `keeping_move_free` (round 57, L29); `small_gear_uncarried` (L30); `free_regime_unreachable` (round 71, L31); `keeping_move_free_sharp` (L32-33): "gears 5, 7, 11 and the start 370 leave every candidate of a seven-long run struck".
7. `chain_covers`, `chain_covers_upto`, `mult_chain_window`, `window_statement_below` (L86-88): the range below 2.76 x 10^32 settled by six twin pairs.
8. `oneflip_teeth` (L91): the teeth law.
9. `perfect_power_landing` [proofs/LandingForms.lean] (L103-104): "the only landing that is a perfect power is 4."
10. `openness_periodic` (round 74, L111-112): "openness to a gear set depends only on the column modulo the product of that set".
11. `window_of_column_gap`, `window_statement_of_gap_law` [proofs/JacobsthalWindow.lean] (L124).
12. `class_has_closed_column` [proofs/ClassIndistinguishable.lean] (L145-146): "every class, of every modulus, contains columns whose lower member is composite - as far out as one likes."
13. `open_columns_for_any_gears`, `no_column_open_to_all_gears` [proofs/AlignmentLimit.lean] (L163-168).
14. `aligned_neighbour_factor` (L187-188): "if no gear up to B divides n and n > 1 then n has a prime factor above B."
15. `gears_above_every_bound` [proofs/AlignmentLimit.lean] (L203-204).
16. `zero_not_invertible` [proofs/AlignmentLimit.lean] (L219-220).
17. `window_has_prime` [proofs/AlignmentLimit.lean] (L229-230): "every window holds a prime, by Bertrand".
18. `top_gear_cofactor` [proofs/FailureConditions.lean] (L293-295): "a gear in (q/2, q] strikes a survivor only through a member that is the gear itself or the gear times one prime in (q/2, 2q)"; extended at L307-308 "for g above q^(2/3) its members are g^2 and g times a prime".
19. `square_is_upper_member` [proofs/FieldBlocking.lean] (L303-304); `lower_on_survivor_is_power` (L305).
20. `square_lone_killer_iff` (L321-322): squares "combines on the square's column exactly when g^2 - 2 is composite".
21. `no_gear_both_members`, `no_three_large_on_member`, `joint_strike_class` (L350-352).
22. `teeth_separation` (L365-366): "three times its separation is -1 modulo the gear".
23. `new_gear_only_square` [proofs/StretchRule.lean] (L376-377): "a member in (p^2, q^2] divisible by q is the square q^2 or already divisible by a gear at most p".
24. `strike_after_square_isSquare` [proofs/KillPositions.lean] (L414-415): "A gear strikes p^2 + a only if -a is a square modulo it".
25. `open_at_multiple_of_product` (L429-430): "every multiple of the product is an open column".
26. `rough_member_form` [proofs/StretchRule.lean] (L440-441).
27. `plug_law` [proofs/StretchRule.lean] (L451-454).
28. `kill_needs_run` [proofs/StretchRule.lean] (L474-475): "a dead stretch is a struck run from the square at least as long as the stretch."
Measured (range and exception count as written):
29. Landing structure (L51-52): "smallest multiplier reaching the next landing: structured 38.4, control 15.2 / gears carried: structured 2.00, control 4.00". Range not stated in this document.
30. Exponent table (L129-133): "needed exponent 2 in q"; "proved by the ladder exponent 4.266 (fundamental lemma, docs/novel j2-upper-bound)"; "sifting floor exponent 4"; "truth, measured (ln q)^2 (longest run 34 to 251 for q = 101 to 2003, against windows of 1,684 to 668,335 columns)".
31. Greedy adversary (L250-252): "leaves 5 to 9 percent of the window uncovered at every size tested, while the configuration the residues actually take leaves about twice that."
32. Annealing adversary (L264-266): "still never reaches zero at any size tested (8 of 135 at q = 29, 86 of 1683 at q = 101), although the sum of 2/h exceeds 1 throughout."
33. Closest real calls to 10^7 (L267-269): "the largest distance from a machine to its first twin is 1722, at q = 9923987, which is 6.6 (ln q)^2 and 1.75 x 10^-11 of the window; the largest share of a window ever needed is 0.0545, at q = 11."
34. Exhaustive free configuration (L275-278): "NO configuration covers the window for any machine up to 19"; later "exact and negative to q = 23" (L358-359). The sentence at L276 is run together as written: "(and no free configuration covers   5   634,932,505 (708 s) at 23, still running in the background; the search grows about a hundredfold per gear, so this one is near a day in Python and is left to finish on its own at 29)".
35. Machines just below primorial multiples (L278-279): "ordinary (worst 1.85 (ln q)^2 against the record 6.6)".
36. Worst stretches (L279-282): "4, 6, 10, 17, 24, 33 columns for P = 7 to 23, and a machine placed at each reaches its first twin within 2.42 (ln q)^2."
37. Ratio to independence at q = 5003 (L291-292): "0.81 at the cut q/2 (needed 6.4), 1.11 at q^0.75 (needed 2.3), 1.03 at q^0.5 (needed 1.35)".
38. higher:g share (L306-307): "measured at 1.000 to three decimals below sqrt q and a band mean of 1.00 above".
39. Pairs (L315-317): "pairs with at least one gear below sqrt q overlap on the survivors exactly as independence says, ratio 1.000 to four decimals over tens of thousands of coincidences; pairs of two large gears overlap 11 percent less, flat from q = 1009 to 2003."
40. Triples (L327-331): 20,000 stratified triples per machine; "all three gears below sqrt q both ratios are 1.000; with one large gear 0.998 and 0.997; with two large gears 1.03 ...; with three large gears 0.72 to 0.85 against independence but 0.90 to 0.97 against the pairs, on counts of 42 and 31."
41. Quadruples (L337-341): 4000 per stratum; "zero, one or two large gears both ratios are 1.00 within 0.05"; "three large gears 0.88 and 0.82 against independence"; "four large gears one coincidence at q = 1009 and none at 2003".
42. Shift-vector search (L368-370): "no residue vector kills any window for machines 11 to 37, and the fewest uncovered columns any vector reaches grows with the machine - 6, 3, 7, 6, 8, 14, 14, 21."
43. Stretches (L383-384): "Across all 666 consecutive-gear stretches below q = 5000, none is twin-free; the fewest twins in a stretch is 2." (L395-396): "Over all 2260 stretches to 20000 none is twin-free; fewest twins 2 at the narrowest, 147 at the fewest above p = 10000."
44. Killer configurations (L390-395): "EXIST in the residue space from p = 17 on, at every stretch tested from p = 37"; "376 of 85,085 at 17-19; 1.7 million of 1.08 billion at 29-31; none at 19-23, 23-29, 31-37"; "p's own vector is never among them."
45. Prime-compatible killers (L402-406): "at 17..19 every killer needs a zero"; "at 29..31 48,896 prime-compatible killers exist and 29's own vector is two residues away from one"; fraction "falls like exp(-c p / ln^2 p) with c near 2.3 (2.7 x 10^-3 at p = 29, 5 x 10^-6 at p = 107, none in 200,000 samples from 137 on)".
46. Location law read on real machines (L416-418): "about half the gears are eligible at each position and every actual killer lies in its class."
47. Paired Jacobsthal lengths (L430-431): "33 columns for the gears to 23".
48. Short kill by a small lift (L455-456): "the square of the prime 26987 starts a run of 40 columns fully struck by the gears up to 59 alone (its own stretch is 53,980 columns)."
49. Plug position identity (L462): "p_2 p_3 - p_1^2 = p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2)". Measured (L464-466): "over 2260 triples below 20000: the consecutive product sits on a base-open column 12.4 percent of the time, a non-consecutive product 15.5 to 16.6 percent, free residues would give 19.7."
50. Runs above a square (L475-478): "Measured to 200,000: the record run above a square is 703 columns at p = 171233 against a stretch of 1,027,452; the largest share of a stretch ever covered from its square is 0.32 at p = 19 and never a tenth above p = 1000; the records sit at 2 to 5 times (ln p)^2 while the stretch grows like p."

## Regularities whose mechanism is open

1. No free configuration covers the window for any machine up to 19 (exhaustive, L275-278), to 23 (L358-359); annealing never reaches zero (L264-266). "Counting permits a cover; no configuration found delivers one." (L266-267). mechanism: open.
2. No shift (residue) vector kills any window for machines 11 to 37, and the fewest uncovered columns grows "6, 3, 7, 6, 8, 14, 14, 21" (L368-371). mechanism: open.
3. No stretch twin-free: 666 stretches below q = 5000 (L383-384), 2260 stretches to 20000 (L395), fewest twins 2. mechanism: open.
4. "p's own vector is never among them" (the killers) (L394-395); "What keeps the machine alive is that its configuration at each stretch is p's own residue vector, and no rule ties that vector away from the killers." (L420-422)
5. Killers exist at 17-19 and 29-31 and "at every stretch tested from p = 37", but "none at 19-23, 23-29, 31-37" (L390-394). mechanism: open for which stretches have killers.
6. Records on the (ln q)^2 scale: longest run "34 to 251 for q = 101 to 2003" (L132-133); first-twin distance "6.6 (ln q)^2" (L268); runs above a square "2 to 5 times (ln p)^2" (L477-478); worst stretches "within 2.42 (ln q)^2" (L281-282). Measured; mechanism: open.
7. The real configuration leaves "about twice" what the greedy adversary leaves (L250-252); "the rigid configuration kills about half as well" (L258). A description (rigidity against independence) is given, no derivation of the factor.
8. Pairs of two large gears overlap "11 percent less, flat from q = 1009 to 2003" (L317). A cause is named (the cofactor constraint, L318-319); the value 11 percent is not derived.
9. Triples with two large gears "1.03, a slight excess of overlap" (L329); quadruples with three large gears show "less avoidance than the three large pairs alone would give (about 0.70)" (L339-340). mechanism: open.
11. Consecutive product on a base-open column 12.4 percent, non-consecutive 15.5 to 16.6, free residues 19.7 (L464-466). Causes named: "size" and "the Lemke Oliver and Soundararajan bias" (L466-468), an outside object.
12. "the runs a square can start grow polylogarithmically" (L457). Measured statement, mechanism: open.

## Construction arguments

1. **Silencing** (L9-15): "A mirror switches off exactly the gears dividing its product ..., so to leave no live gear at or below X the product must be divisible by every prime up to X, hence by X# ... A landing inside the window obeys 2 M k <= q^2, so the mirror carries at most log2(q^2) gears".
2. **Composition** (L17-21): "a flip preserves the phase of a gear only if the gear divides the axis modulus, so two flips preserve only what both preserve."
3. **The trade** (L23-26): "the mirror's product is both the price of carrying and the spacing of the candidates. One object does both jobs, so the two can never be bought together."
4. **Two teeth and pigeonhole** (L28-35): "each gear has exactly two teeth on any candidate line - one per member of the pair - so n gears cover at most 2n positions while they stay large, and more as soon as one is small."
5. **The single lever** (L41-43): "the machine's only lever on a gear is divisibility. A gear is either a factor of the landing, in which case it is silent forever, or it is live, in which case it strikes two classes of every candidate line. Nothing in between, and nothing else."
6. **Requirement 1** (L62-64): "Silencing the gears below X costs X#, and the window affords q^2. So at most about 2 log2 q gears can ever be switched off, out of pi(q)."
7. **Requirement 2** (L65-67): "The live gears have divergent reciprocal sum, so the strikes on any candidate line outnumber the candidates by a factor that grows like log log."
8. **Requirement 3** (L68-71): "Such a reason cannot come from the gear set - it has to come from the candidate's own arithmetic."
9. **Requirement 4** (L72-75): "Every mechanism the machine has treats the two members separately, as two teeth; the statement is about them jointly."
10. **The chain** (L86-88): "a landing serves every machine from its square root up to itself, so the whole range below 2.76 x 10^32 is settled by six twin pairs".
11. **Naming closed is free** (L104-106): "x - 1 divides x^k - 1, so the lower member is composite unless x = 2; then k must be prime, and for odd k the upper member is divisible by 3. Identities of this kind are plentiful and all negative."
12. **Naming open by congruence** (L110-113): "openness to a gear set depends only on the column modulo the product of that set ..., so a congruence choice over the gears up to X names a class of period X# and needs X# <= q^2 - q to meet the window."
13. **Run bound gives the window** (L122-125): "a run bound J with 6(q + J) + 1 < q^2 gives the window statement."
14. **The machine can only name a class** (L143-153): "Every mechanism names a residue class ... every class, of every modulus, contains columns whose lower member is composite ... The witness is explicit: solve 6m = 1 mod p together with m = r mod M, which is possible for any gear p outside 6M, then push past any bound with multiples of M p."
15. **Alignment at the origin** (L158-173): "at 0 every gear sits at residue 0 and the neighbours are unreachable - a gear striking them would divide 1. The same alignment recurs at every multiple of a primorial"; "no column is open to every gear, since the member above 1 has a prime factor."
16. **Alignment pushes the factor up** (L187-190): "Alignment never removes the factor; it pushes it above the aligned set. Only the square-root rule turns that into primality, and only below B squared."
17. **No top number in a ring** (L203-206, L218-220): "above every bound there is another gear. A framework with a largest number is not the framework that has the primes"; "in any ring with 1 different from 0, no element satisfies 0 * x = 1."
18. **One class against two** (L232-236): "A gear strikes one class of a single number and two classes of a pair. From that follows the free-regime cut at n against 2n, a reciprocal-sum deficit of log against log squared, and sifting dimension 1 against 2 - and parity bites only at dimension 2."
20. **Rigid against free** (L255-258): "In the real configuration every gear reads the same consecutive line, so its two classes are tied to every other gear's; in the adversarial one each gear's classes are chosen independently."
21. **What a failure needs at a cut** (L287-295): "A failure needs the gears above the cut to strike every survivor of the gears below it ... So a failure needs the large gears' teeth to fall on the small gears' survivors far more often than their share, by a factor that grows without bound as the cut rises"; "The top cut runs the other way for a proved reason: a gear in (q/2, q] strikes a survivor only through a member that is the gear itself or the gear times one prime in (q/2, 2q)".
22. **Field by field** (L301-310): "A block is the union over g of the kills of higher:g covering every column, so the question of a blocking member is a question about higher:g, and the other fields feed it."
23. **Pair avoidance** (L318-320): "a column both large gears strike has members g1 p and g2 p' with p, p' prime, a solution of g2 p' - g1 p = 2 - and it acts on an overlap term of about 4/(g1 g2) of the survivors, negligible against them."
24. **The five interactions** (L349-359): "None can coordinate gears across a window. A block needs a relation among the residues of one integer, q, modulo different gears, and there is none beyond size".
25. **The rigid tooth pair** (L364-368): "the tooth pair is rigid: three times its separation is -1 modulo the gear ...
26. **What a gear to come can do** (L376-382): "a member in (p^2, q^2] divisible by q is the square q^2 or already divisible by a gear at most p ... So the arriving gear closes only its own square's column, every other column the gears up to p left open in that stretch is a twin of the machine q, and a slot near N is decided by the gears up to sqrt N with nothing later touching it. A kill therefore requires a specific configuration of present gears - their rigid tooth pairs covering a stretch of about p x gap / 3 columns just above p^2 except at the next square - and a permanent kill requires it at every consecutive pair beyond some point."
27. **One realisable vector per stretch** (L389-393): "the adversary's shift at gear h is a square residue, fixed by p mod h ... each stretch has one realisable vector, p's own, since p is the only prime with that gear set".
28. **A prime's residues are never zero** (L402-403): "A prime's residues are never zero below itself, and at 17..19 every killer needs a zero, so no prime could have killed that stretch".
29. **The location law** (L414-416): "A gear strikes p^2 + a only if -a is a square modulo it ...: the square's neighbour p^2 - 2 admits only gears 1 or 7 mod 8, the next lower member p^2 + 4 only gears 1 mod 4, and so on, one class condition per position."
30. **A dead run is finite; position protects** (L428-433): "every multiple of the product is an open column ..., so no run spans a period"; "the run would have to begin at p^2, a point square modulo every gear."
31. **Later gears never kill singly** (L440-445): "Above p^2 and below p^3 a member no gear up to p strikes is a prime, a prime square, or a product of two primes above p ... So later gears never kill singly: a dead run across adjacent stretches is the base pattern's struck run with its holes plugged by squares and two-prime products of later primes, and the interleave is multiplicative".
32. **The plug law** (L452-457): "the newly established gear plugs the base's holes only at p_2 times a prime at least p_3, so across stretches the plugs are exactly the squares and products of near-consecutive primes".
33. **The plug's position** (L462-464): "The plug's position is fixed by the gaps - p_2 p_3 - p_1^2 = p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2) - and its column is base-open when the partner p_2 p_3 -+ 2 is rough, a quadratic in the base's residue with no factorisation."
34. **A kill needs a run** (L474-475): "a dead stretch is a struck run from the square at least as long as the stretch."

## The owner's words

The document does not name the owner. It records questions as "Asked ..." and answers ideas put to it without naming the asker; they are listed here as written.

## Open leads

1. "every gear from there up to sqrt(N) - all but logarithmically many of them - has no naming mechanism in this machine, and a proof needs one." (L115-116)
2. Requirement 4, "Face the pair as one object" (L72-75): "Every mechanism the machine has treats the two members separately, as two teeth; the statement is about them jointly." No later section builds the joint object; section 12 restates the 1-against-2 difference (L232-236).
3. The exhaustive free-configuration search at 29: "left to finish on its own at 29" (L276). No result at 29 is recorded in this document; the result at 23 is ("exact and negative to q = 23, open beyond as exponent 2", L358-359).
4. "Whether a freer arrangement could ever close a window is the same exponent-2 knife edge as before." (L259)
5. "the question is whether a small integer can carry an adversarial residue vector" (L357-358).
6. "The question is whether a prime is ever congruent, modulo every gear up to itself at once, to a killer vector of its own stretch." (L396-397). Section 25 takes it up and ends: "A proof would need a property separating the class of a prime of the gear set's own size from the killer classes, and the machine supplies only that the class's lift is small." (L407-409)
7. "at 29..31 48,896 prime-compatible killers exist and 29's own vector is two residues away from one" (L403-404). Not followed further.
8. Killers "none at 19-23, 23-29, 31-37" (L394). Not followed further.
9. "An impossibility proof would be a seventh rule - a relation among one prime's residues against its own gears" (L422-423). None supplied.
10. "An infinite dead run is ... an unending sequence of stretch-to-stretch handovers, each a finite event; the rules bound each link and do not forbid the sequence." (L433-435)
11. The multiplicative interleave: "the product of two later primes' residues against the base must hit the residue of each open column's member, in every period, using primes that exist at the right sizes. No rule on record forces or forbids that covering." (L443-446)
12. The plug's column condition: "a quadratic in the base's residue with no factorisation" (L463-464). Not followed further.
13. The fewest-uncovered sequence "6, 3, 7, 6, 8, 14, 14, 21" (L370). Not followed further.
14. The run-bound gap: needed exponent 2, proved 4.266, measured (ln q)^2 (L129-133).
