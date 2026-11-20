# research/proof/proof_skeleton_history.md

## Objects

- a1. Labels (L4-6): "PROVED (the construction below, or a kernel proof on record), MEASURED (no exceptions over a stated range, no proof), THEORISED (open; if true it closes the conjecture)."
- a2. The line and a gear (L10-11): "A gear of size g is the rule "strike every g-th number": it strikes g, 2g, 3g, ... and nothing else."
- a3. Slots (L19-20): "Pair the survivors as slots (6j - 1, 6j + 1): two numbers at distance 2."
- a4. Cuts, sections, machines (L31-34): "Set c_1 = 3. Let p_k be the smallest prime at or above c_k, and set c_{k+1} = p_k^2. ... Section k is the numbers from c_k up to but not including c_{k+1}. Machine k is the set of gears whose sizes are the primes in section k".
- a5. Home strike (L44): "n is the gear's own size. Call that a home strike: the gear striking itself."
- a6. Echo (L45-46): "Call that an echo: a strike on a number a lower machine already struck."
- a7. The hand-up (L53-56): "machine k+1 is BUILT from the survivors of machines 1 .. k".
- a8. The step 8 (L69-71): "For every k: the gears of machines 1 .. k leave at least one slot in section k+1 unstruck."
- a9. Shifted gears (L83-84): "each gear of machines 1 .. k were allowed to strike a shifted progression (a + g, a + 2g, ...) instead of its multiples."
- a10. The divisor property (L89-91): "if n is struck, every multiple of n is struck; if n is unstruck, every divisor of n is unstruck [PROVED, V14: this is the whole content of phase zero]".
- a11. The V17 machine (L91-93): "the machine whose gears are all primes below p_{k+1} together with the twin primes of section k+1 themselves."
- a12. What is missing (L101-102): "A property of the survivor set of a section that (a) is carried to the next section when the cut is squared, (b) is not a count, and (c) forces two survivors at distance 2."
- a13. 11a, the twin-gear collision (L107-109): "Two gears at distance 2 strike the same slot earlier than any other pair (at (g + 4)/3 in the folded coordinate; deficit growing by exactly 4 per common period; PROVED, ArcFloor)."
- a14. 11b, the invariant (L113-116): "The property that separates a generated survivor set from an arbitrary set of primes with the divisor property, on one section, is the invariant."
- a15. The parity-defined set (L116-117): "(numbers with an even number of prime factors)".
- a16. The core's leftover and `K_L` (L128-133): "over every stretch of the section's record length, the core's leftover"; "min K_L".
- a17. The exact finish (L134-135): "among the core's leftover slots on a stretch, at least one is a twin."
- a18. The record `F(p)` (L147-148): "the machine {5..p} has a certified longest fully struck run F(p) somewhere in its period."
- a19. A word's realisation (L174-176): "a word is realised exactly on a set of residue classes of the column modulo the gears it uses, and its first realisation is the least column in that set."
- a20. `L_a(p)`, `l_p`, `L_1(p)` (L180-181, L195): "the fully struck run THROUGH the square column p^2 / 6 is shorter than the section, L_a(p) < l_p"; "L_1(p), the run through the square column".
- a21. The tooth family (L189-190): "keep the gears of machine k and change only their teeth (the two residues each gear strikes)."
- a22. The offset strike at the square (L200-204): "A gear g strikes the column a + i, at offset i from the square, iff ... p^2 = -6i (mod g) or p^2 = 2 - 6i (mod g)."
- a23. Blind classes (L206-208): "g can strike offset i for SOME prime p only if -6i or 2 - 6i is a square mod g (the blind classes of R4.d.i.a)".
- a24. `K_p` (L215-217): "the set of residue vectors (p mod g)_{g <= p} that cover every offset; step 8 at the cut p says the prime p's own vector is not in K_p."
- a25. The finer statement (L231-232): "a twin between every pair of consecutive prime squares".
- a26. The three faces (L266-268): "length (the record below the square ...), count (the leftover; the parity object), and, for the finer statement only, position (the run through the square column; the teeth)."

## Laws, each with its status

- b1. Section 2 (L17-21): the fold. "[PROVED by the check]".
- b2. Section 3 (L25-27): the square-root rule. "[PROVED]".
- b3. Section 5 (L47-49): "[PROVED here; also kernel-checked as OneStepE.new_iff and MachineStack.exhaust_home_or_echo]".
- b4. Section 6 (L53-57): "[PROVED, an identity of the construction; verified with 0 mismatches at 16 sections to q = 23]".
- b5. Section 7 (L61-65): "[PROVED for machine 1 by inspection; MEASURED beyond]": "Every section computed along this chain (to c_5 = 260,467,321) and along every chain from every base to q = 23 holds at least one."
- b6. Section 8 (L67-71): THEORISED.
- b7. Section 9 (L75-78): "[PROVED given 8]".
- b8. V12 (L83-87): "776 of the 1,226 gears below 10^4 suffice for the first 60 cycles of a section at q = 5 [PROVED by construction, V12]".
- b9. V14 (L89-91): the divisor property. "[PROVED, V14: this is the whole content of phase zero]".
- b10. V17 (L91-94): "[PROVED by construction, V17]".
- b12. ArcFloor (L107-109): "at (g + 4)/3 in the folded coordinate; deficit growing by exactly 4 per common period; PROVED, ArcFloor".
- b13. Signed census (L117-118): "the signed slot census is 0.1% of the slots against an 8% twin share, MEASURED".
- b14. 11a measured (L126-127): "twin-gear collisions waste 0.6 to 11% of a pair's strikes, mostly in (5, 7)".
- b15. Core leftover (L128-131): "the core's leftover behaves like an extreme value of a count (z about -4.5), the same for the real phases, random phases and integer gear sets; ... supply never binds." Measured.
- b16. S12 (L133): "min K_L = 0 exactly while the core's own longest fully-covered run reaches L (S12, exact)."
- b17. Section against record (L151-161): table at cuts 17, 29, 37, 41, 43, 47, 53 (section / record 0.67, 0.47, 0.59, 0.31, 0.58, 0.85, 0.77); "At 7 of the 11 cuts from 13 to 53 the machine CAN strike a run longer than the whole section".
- b18. Longest twin gap inside (L162-164): "28 slots on the window to 59^2 at p = 53, engine_laws_m37.md U5; the ratio section / longest gap inside stays above 4.6 to 10^7, frontier_floor_1e7.md".
- b19. Position form (L180-184): "8 holds at the cut p iff the fully struck run THROUGH the square column p^2 / 6 is shorter than the section, L_a(p) < l_p. ... (... 0 exceptions to 10^7; ratio L_a / l_p between 0.05 and 0.375 at p = 11..53). [PROVED equivalence; the inequality MEASURED]".
- b20. No floor (L185-187): "at p = 29 the machine's first run of the section's length lies below the square (columns 111..134; the square column is 140)".
- b21. Tooth family (L189-191, L217): "At p = 17, 29 and every cut from 37 to 53 some such machine strikes the whole section; at 7, 11, 13, 19, 23, 31 none does."; "The family fractions of section 14 (1% at 17, 0.3% at 29)".
- b22. Offset-strike law (L200-209): "it strikes offset i for THIS p iff p lies in one of at most four classes mod g, p = +-sqrt(-6i) or +-sqrt(2 - 6i)." Status: "Formalisation of this section is in progress (proofs/SquareColumn.lean ...)" (L220-222).
- b23. Exact form of step 8 at the square (L214-215): "the section is fully struck iff for every offset 0 <= i < l_p some gear g <= p has p^2 in {-6i, 2 - 6i} mod g."
- b24. Record table (L241-252): q = 13, 23, 31, 41, 47, 53, 59 with 6F/q^2 = 0.39, 0.39, 0.36, 0.33, 0.32, 0.31, 0.28..0.31; "This proves 8 at three links (base 3, 5, 7, link 1: q = 7, 23, 47), and at no other".
- b25. Two-tooth reach (L260-262): "the two-tooth families killed 60 to 112 columns with the gears up to 53; the section at q = 53 has 468."

## Regularities whose mechanism is open

- c1. (L63-65) Every section computed "(to c_5 = 260,467,321) and along every chain from every base to q = 23 holds at least one."
- c2. (L161-162) "At 7 of the 11 cuts from 13 to 53 the machine CAN strike a run longer than the whole section; it does so elsewhere in its period, never inside the section."
- c3. (L163-164) "the ratio section / longest gap inside stays above 4.6 to 10^7".
- c4. (L182-183) `L_a < l_p`: "0 exceptions to 10^7; ratio L_a / l_p between 0.05 and 0.375 at p = 11..53".
- c5. (L190-191) Which cuts a two-tooth machine can cover: "At p = 17, 29 and every cut from 37 to 53 ...; at 7, 11, 13, 19, 23, 31 none does."
- c6. (L218-220) "the question is whether a prime's vector can ever lie in K_p, and nothing on the record says why not beyond the count (0 exceptions to 10^7)."
- c7. (L241-251) 6F/q^2 "falling with q".
- c8. (L128-131) Leftover "z about -4.5", "the same for the real phases, random phases and integer gear sets".
- c9. (L130-131) "the twin-free stretch is not the minimum leftover but the one the tail finishes exactly".
- c10. (L131-132) "The recursion's only trace is the density deficit next to the origin, which lowers the leftover and never raises it."
- c11. (L117-118) "the signed slot census is 0.1% of the slots against an 8% twin share".

## Construction arguments

- g1. Sections 1-6 (L12-13, L17-20, L26-27, L35-36, L42-48, L53-56): the same construction as document 4 sections 1-6 (prime struck only by its own gear; the fold; the square-root rule; the sections tile the line; home strike and echo; "machine k+1 is BUILT from the survivors of machines 1 .. k"). Each PROVED.
- g2. Sections 7-9 (L61-78). The chain
- g3. The real gears strike multiples; that is the only difference, and it must be used."
- g4. Multiples alone (L94-95): "What excludes that machine from the construction is only 4: a machine's gears are the primes of ITS OWN section, the survivors of the machines below."
- g5. The recursion (L96-97): "So 8 must use the recursion of 6 ... Every argument so far treated the gears as given."
- g6. 11a (L109-112): "So a machine whose gears include twin pairs strikes the start of the next section less than its gear count predicts. If that shortfall is large enough, at the start of the section, to leave one slot open before the machine's smallest gear has engaged (height c x g), then 8 holds and the twin pairs propagate themselves."
- g7. 11b (L113-119): "The survivor set of section k+1 is what the construction itself generates from the survivors below. The machine of 10's second bullet is not generated that way. ... so the invariant is finer than anything a signed count can see. Not identified."
- g8. Section 12 (L131-132): "The recursion's only trace is the density deficit next to the origin, which lowers the leftover and never raises it."
- g9. Section 13 (L148-149, L165-168): "If the section were longer than the record, 8 would follow from the record alone. It is not"; "So 8 is a statement about WHERE the machine's long runs sit, not how long they are". Overturned at L224-237 (section 16).
- g11. Section 14, the teeth (L191-193): "So 8 is not a property of "primes up to p as gears" - it is a property of the actual teeth, the columns k = +-6^-1 mod g, which is where the primes' own arithmetic enters. Any proof must use the teeth." Limited at L260-262.
- g12. Section 15 (L206-212): "So the offsets a gear can strike near a square are fixed by quadratic residues ... This is the whole content of "the real teeth": the tooth family of section 14 replaces these four classes by two arbitrary residues per gear, and then the square is nothing; with the real teeth every strike near the square is a statement about p^2 mod g."
- g13. Section 16 (L237-239): "the machine {5..q} cannot strike more than F(q) consecutive columns anywhere. So 8 at link k follows from F(q) < (p_{k+1}^2 - p_k^2)/6".

## The owner's words

None attributed to the owner / the human. Sections 15 and 16 are attributed to "manager" (L198, L224).

## Open leads

- f1. 11b (L113-119): "Not identified." Section 12 says only "11b is not in the leftover's size" (L134).
- f2. (L135-138) "The next pass looks at what the leftover slots are (their members are core-free: primes of the tail range, or products of two large primes) and at the exact finish as a property of the primes' pairing at distance 2, one level down." Not picked up in this document.
- f3. (L173-176) "The one new instrument that speaks about positions is the covering-problem decision of a word's realisation (order_law_37_41.md)". Not used later in this document.
- f4. (L218-220) "the question is whether a prime's vector can ever lie in K_p, and nothing on the record says why not beyond the count (0 exceptions to 10^7)." Not picked up; section 16 follows with the reclassification.
- f5. (L220-222) "Formalisation of this section is in progress (proofs/SquareColumn.lean ...)".
- f6. (L169-170) The order law past 41, "closed as FACT when its document lands"; not revisited after the correction of section 16.
- f7. (L262-264) "Whether any two-tooth choice of the gears 5..q can cover q^2 / 6 columns is the free-phase question above (h_2 against the square), measured false to p_n = 73 by the Ziller-Morack table and open."
- f8. (L237, L253) "The record route is OPEN for 8."; "What a proof of 8 by the record needs: F(q) < q^2 / 6 for every q".
- f9. (L96-97) "So 8 must use the recursion of 6: the gears of machine k+1 are the survivors of machines 1 .. k, not an arbitrary set of primes. Every argument so far treated the gears as given."
- f10. (L121-122) "The gap is one sentence about what the survivors of a section do to the section above it."
- f11. (L232-233) The finer statement: "its wall (position; the teeth) is real for it, and those sections stand as the map of THAT statement."
- f12. (L252) "no record is certified past 59".
- Picked up inside the document (not counted): 11a "Not measured." (L112) is measured at L126-127; "The remaining object is L_1(p) ... and what the teeth 6^-1 mod g do to it" (L195-196) is taken up in section 15; "What a proof of 8 must produce: a lower bound on the first column ..." (L172-173) is answered at L185-188.
