# Lane 07 reader report (review 2026-11-14)

Files and line ranges read (list: research/proof/review_2026-11-14/lists/lane_07.txt):

1. research/proof/core_leftover.md : lines 1-488 (whole file)
2. research/proof/cov_spectrum.md : lines 1-505 (whole file)
3. research/proof/cover_number.md : lines 1-892 (whole file)
4. research/proof/deletion_profile.md : lines 1-421 (whole file)
5. research/proof/derived_machine_2026-09-24.md : lines 1-642 (whole file)
6. research/proof/distortion_method.md : lines 1-634 (whole file)
7. research/proof/ends_or_middles.md : lines 1-481 (whole file)

READ STATUS: every line of every file in the list was read. Nothing in the list was left unread. Sections 1 to 5 (core_leftover.md, cov_spectrum.md, cover_number.md, deletion_profile.md, derived_machine_2026-09-24.md) were written by the first reader of this lane, who was cut off by an outage after section 5; their coverage is as stated in their section headings. Sections 6 and 7 (distortion_method.md lines 1-634, ends_or_middles.md lines 1-481) were read in full and written by the resuming reader, who also read sections 1 to 5 of this report in full before continuing and did not rewrite them.

Item ids: each item is numbered within its document and letter (for example 1.b3 = document 1, letter b, item 3). Line numbers are the source file's own line numbers.

---

## 1. research/proof/core_leftover.md (lines 1-488 read)

Header of the document: "The core's real-phase leftover (branch R4.d.i, continued)", "Prover, round 5 of the stack line, 2026-09-09" (L1-3).

### a. OBJECTS

- 1.a1 SLOT (L15-16): "a SLOT is (n, n + 2) with n = 5 mod 6, indexed by j with n = n0 + 6j from the section's first slot n0".
- 1.a2 SECTION and the chain (L16-17, L131-132): "a section is [c, c') with c' the square of the first prime at or above c"; "the chain from a base: c_1 = base, c_{k+1} = p_k^2 with p_k the first prime at or above c_k". Three sections used (table L136-140): base 3 [16129, 260,467,321), base 7 [2809, 7,946,761), base 23 [529, 292,681).
- 1.a3 STRETCH and RUN (L17): "a STRETCH of L slots is L consecutive slots, and a RUN is a maximal stretch of struck slots".
- 1.a4 CORE and TAIL for a length L (L17-20): "the CORE for a length L is the set of gears (primes) in [5, 6L + 1] and the TAIL the primes in (6L + 1, c) (a tail gear has at most one multiple among the 6L numbers a stretch spans, so strikes at most one of its slots)".
- 1.a5 LEFTOVER K_L(x) (L20-22): "The core's LEFTOVER on the stretch starting at slot x is K_L(x) = the number of its L slots struck by no core gear. K_L is periodic in x with period the product of the core gears."
- 1.a6 m[j] (L142-146): "For every slot j the smallest gear striking it, m[j] = min{p prime >= 5, p < cut : p | n or p | n + 2}, sentinel if none (then both members are prime: the slot is a twin...)"; "slot j is core-unstruck iff m[j] > 6L + 1".
- 1.a7 R(t), the core's own real-phase RECORD at threshold t (L146-148): "R(t) = the longest run of consecutive slots with m <= t (the longest stretch the primes <= t strike entirely)".
- 1.a8 L0 (L36-38, L80-82, L247): "the length L0 at which the core alone stops covering a stretch (the core's own real-phase record on the section)"; "The largest L with min K_L = 0".
- 1.a9 P_core and phase vector (L47-49): "A free phase vector of the core is, by CRT, one residue of x modulo the core period P_core = prod(core gears). The real phases (every gear strikes its multiples) are the phase vector of x = 0".
- 1.a10 FREE record / free-phase minimum (L58-60): "the core's FREE record (the longest stretch some phasing of the core covers alone)".
- 1.a11 Quiet part and generic part (L55-56, L199-200, L254-255): "below (6L + 1)^2 every core-unstruck slot is a twin prime ..., above it the core-unstruck slots are the (6L + 1)-rough pairs"; "the generic part (above 3475^2 = 12,075,625; the quiet part below it, where every leftover is a twin...)".
- 1.a12 Core density p(L) (L67): "the core's density p(L) = prod over the core of (1 - 2/g)".
- 1.a13 Counterfactual machines (L151-158): "(a) Random phases: each gear g keeps its two teeth (n = a and n = a - 2 mod g) and takes a uniformly random a"; "(b) Random integers: each prime gear p is replaced by a uniformly random integer coprime to 6 in [p - max(2, p/20), p + max(2, p/20)], distinct, NOT required to be pairwise coprime ..., striking its multiples"; the greedy phasing "(each gear in turn, ascending or descending, takes the residue that strikes the most still-open slots of [0, L))".
- 1.a14 Count models (L160-164): "The binomial model: K_L is a sum of L independent indicators of probability p = (measured mean)/L ... its predicted minimum is the smallest k at which the predicted count of starts with K <= k reaches 1. The normal model: the same with a normal of the measured variance. z-score of the minimum: (min - mean)/sd."
- 1.a15 u (L293, L310): "u = ln n / ln 3475", "u = ln n / ln(6L + 1)".

### b. EXACT LAWS (with stated status)

- 1.b1 S10 ONE PHASING IS ONE POSITION; "proved" (L362-370). "the leftover of the machine at phases (a_g) on the stretch [y, y + L) equals the leftover of the real machine (all phases 0) on [y - x, y - x + L) with x the CRT lift of (a_g)". "Proof. CRT." Measured with it: "random-phase density equals the CRT product to five digits (0.037441 against 0.037439, base 3, t = 3475), the real section's is 0.035158".
- 1.b2 S11 RIGIDITY OF THE CORE; "proved" (L372-381). "Let G be pairwise coprime integers, each >= 5 and coprime to 6, each <= X. Then |G| <= pi(X) - 2, and if |G| = pi(X) - 2 every member of G is a power of a distinct prime in [5, X]." Status note: "Kernel-ready; a Formalist's item." (L381).
- 1.b3 S12 THE CROSSING; "proved, and exact on the data" (L383-389). "min over x of K_L(x) = 0 iff R(6L + 1) >= L". Measured: "On the base-3 section L0 = 278 with R(1669) = 278; random-phase seeds 254, 296, 272; the non-coprime integer set 135."
- 1.b4 S13 THE MINIMUM IS AN EXTREME VALUE OF A COUNT; "measured, 0 exceptions on 5 machines x 3 sections and 31 lengths" (L391-399). "the minimum satisfies m_L - z s_L with z between sqrt(2 ln(N/L)) and sqrt(2 ln N)".
- 1.b5 S14 THE DEFICIT NEXT TO THE ORIGIN; "measured, mechanism known" (L401-409). "the density of core-unstruck slots is below the CRT product by 6.1% at t = 3475 (0.035158 against 0.037439) and by 14% at t = 12,001 (0.0243 against 0.0283), rising monotonically with position".
- 1.b6 Periodicity of K_L (L22): "K_L is periodic in x with period the product of the core gears." Stated in the vocabulary, no status word.
- 1.b7 Loaded record rule (cited, L10-11, L30-31): "kernel TopMachine.loaded_record_rule", "on record as an iff over FREE core phasings (kernel)"; this document: "the loaded record rule's bound (min over phasings of the cost <= tail count) is slack by the whole tail at L*" (L210-211).
- 1.b8 Exhaust cap X6 (cited, L55-56): "below (6L + 1)^2 every core-unstruck slot is a twin prime (the exhaust cap X6, proof_skeleton section 5)".
- 1.b9 Slot-twin check (L143-145): sentinel slots are twins, "checked slot by slot against the sieve on all three sections, 0 mismatches once the square slot is excluded".
- 1.b10 Free-phase greedy cover (measured, L205-211; scorecard P1 L415 "held"): greedy covers [0, L*) with core(L*) "leftover 0 ascending and descending on all three sections"; largest stretch covered "25,267 slots on base 3 (43.6 L*), 10,347 on base 7 (40.7 L*), 3,282 on base 23 (21.5 L*)".
- 1.b11 Real-phase minimum at L* (measured exactly, table L175-179): base 3 min K = 3 at 64 starts (1 cluster); base 7 min 1 at 179 starts (7 clusters); base 23 min 0 at 1 start.
- 1.b12 Scorecard verdicts (L413-425): P1 held; P2 "held on value and record ... missed on count: 64 starts, but one cluster"; P3 held (0.831); P4 held for the binomial threshold on the real section and two seeds, "missed on seed 0 (2 against 5) and by the normal model (0 against 3)"; P5 "refuted: L0 = 278"; P6 "held at the edge: 20"; P7 held (897,507); P8 "held to L = 1000; from L = 1200 the real minimum is below every seed"; P9 held; P10 held; P11 "held at L* = 579 ...; at other L the minimum alternates between the parts".

### c. UNEXPLAINED REGULARITIES

- 1.c1 (L200-203) The record stretch on base 3 "has K = 12, and every sub-stretch of it of length 540 or more has exactly 12: all twelve leftovers lie in its middle 501 slots, its first and last 39 slots are core-covered runs." No mechanism given.
- 1.c2 (L248) "R(6L + 1) = 278 for every L in 275 .. 281" and L0 = 278 with "R(6 x 278 + 1 = 1669) = 278 exactly". The iff is S12; why the run equals its own threshold length exactly at the crossing is not discussed.
- 1.c3 (L251-252) "Near the record, for every L from 540 to 595 the section minimum is 3 (the same cluster; 98 starts at L = 545 shrinking to 48 at L = 595)."
- 1.c4 (L257-260) From L = 250 "the minimum alternates between the generic part ... and the quiet part"; positions listed, no mechanism.
- 1.c5 (L275-276) The binomial threshold "under-reads the minimum by 1-3 up to L = 1000 and reads it exactly at 1500 (16 = 16)".
- 1.c6 (L278-281, S13 L391-399) z-score of the minimum lies "in each section between sqrt(2 ln(N/L)) and sqrt(2 ln N)" for all machines, 0 exceptions; filed at L479-480 as "Measurement with no structural content ... (an extreme-value constant of N and the tail shape)".
- 1.c7 (table L179) Base 23 variance ratio "9.95 / 8.61 = 1.156" (above 1, where base 3 gives 0.831 and base 7 0.878); T3 had "Refuted if ... the variance ratio is above 1" (L76-77); the base-23 value is not commented on.
- 1.c8 (L346-347) "On base 7 the record IS a minimum stretch (K = 1, one of 179 starts, the only one whose single leftover the tail strikes)".
- 1.c9 (L424) Growth of the real minimum over the grid "non-decreasing except 4 -> 3 at 525 -> 550".
- 1.c10 (table L221-243, column "integers ... R") The non-coprime integer set's run R reads 135 at L = 50-150 and 211 at every L from 550 to 2000; its variance ratio falls 0.69 to 0.56. Not commented on in the text.

### d. OWNER'S WORDS

No direct quotation of the human appears in this document. Attributed statements:

- 1.d1 (L8-12) "The manager's reading: supply against demand cannot close the step; what would have to be bounded is the core's minimum leftover over positions, the real-phase record of the core, which the loaded record rule ... bounds only with free phases." Followed through: this branch computes that minimum; result S12-S14 and the verdict L429-443.
- 1.d2 (L109-111) "T7 (the brief's prediction, put on the scorecard as the owner's/manager's). The real minimum over a section is far above the free-phase minimum, and it grows with L while the section samples many periods of the small gears but a vanishing fraction of the core's period." Followed through as P10; verdict (L424): "held: 3 against 0 at L* (base 3), 1 against 0 (base 7), 0 = 0 (base 23, no tail); growth 0 -> 20 over the grid, non-decreasing except 4 -> 3 at 525 -> 550".
- 1.d3 (L352-353) "the 'different gear set of the same size and count' the brief asked for does not exist inside the loaded record rule's hypothesis (pairwise coprimality, needed for CRT)". What happened: S11 proved; the counterfactual run instead "drops coprimality" (L353-356).
- 1.d4 (L24-26) "the brief said S8 onward, but stacked_squares.md section 6 already issues S8 ... and S9 ...; the register must not carry two S8s." The numbering instruction was changed to S10 onward.

### e. CLOSINGS

- 1.e1 (L8-9, opening) "supply exceeds demand in 100% of stretches and exactly one stretch is twin-free. The manager's reading: supply against demand cannot close the step". Class (i): the instance quoted is the supply/demand data of step_evidence.md section 6 as restated here.
- 1.e2 (L315-316) "This is the Buchstab deficit (prior art: Buchstab's function for rough numbers, its two-dimensional analogue for rough pairs; noted, not pursued)." Also L406 "(Buchstab; prior art, one line)" and L443 "is a known density correction". Class (iii) closed by a label.
- 1.e3 (L356-358; T6 title L95 "the recursion's content in the minimum: none"; L442-443) "The recursion (gears = the survivors of the sections below = the primes) is, within the wheel framework, forced by count and range, and it leaves no property in the minimum that is not the mean." Class (ii) for the gear-set part (S11, L372-381) and (iv) for "no property ... that is not the mean" (supported by the three seeds, L438-440).
- 1.e4 (L429-433, Verdict) "it is the extreme value, over the section's N starts, of a count whose mean is the sieve density of (6L + 1)-rough pairs". Class (iv) closed as a count.
- 1.e5 (L445-448, ROOT mark i) "'min K_L(x) > 0 for every L above L0' is S12's R(6L + 1) < L ...: in the quiet part that is the longest twin gap, the root question; in the generic part the same statement for rough pairs, which is the root question's sieve shadow." Class (iii).
- 1.e6 (L448-451, ROOT mark ii) "'The tail cannot finish the leftover on any stretch as long as the section' needs the minimum of K_L at L = the section's length ...: a count, with a margin that is the count's own." Class (iv).
- 1.e7 (L451-454, ROOT mark iii) "K at the record is not even the minimum (12 against 3, the 2nd percentile), so no bound on the minimum alone decides the record." Class (i).
- 1.e8 (L456-457) "For the tree: R4.d.i's child 'the core's real-phase leftover' FACT ... with a ROOT mark on the minimum; no CANDIDATE." Class (iii).
- 1.e9 (L464-466, dead end) "'The real phases cannot cover, the free phases can' as a lever: the real phases DO cover every stretch to L0 = 278 (0 leftover, the core's own record), and above it the shortfall is 1-20 against tails of 1,390 gears; nothing in the shortfall is phase-specific (three seeds agree)." Class (i).
- 1.e10 (L467-468, dead end) "The minimum as the record's location: on base 3 the record's K = 12 is the 2.07th percentile, 897,507 starts lie at or below it and the minimum stretch (K = 3) is not twin-free." Class (i).
- 1.e11 (L469-470, dead end) "A same-size pairwise-coprime counterfactual: does not exist (S11); every attempted draw shares factors (158,927 pairs of 1,875)." Class (ii), cited S11.
- 1.e12 (L471-472, dead end) "The binomial model as the exact form of the minimum: under-reads by 1-3 (the low tail is 2.5-3 times lighter at k = 4 .. 8); the normal model with the measured variance under-reads by 3-5." Class (i).
- 1.e13 (L479-481) "Measurement with no structural content: the z-score band [4.2, 4.7] at L = 579 ...; the variance ratio by threshold (which gears carry the variance); the exact bin profile of the deficit." Class (iv).
- 1.e14 (L482-483) "Root question in disguise: R(t) < t/6 for every t on the section (the quiet-part half is the longest twin gap); the minimum of K at L = the section length." Class (iii).
- 1.e15 (L484-488) "Genuinely open on the part alone: none that is not a count. The two-dimensional Buchstab profile of the deficit ... has a closed form in the literature's terms and was not computed here ...: a formula for a count, not a route." Class (iv), with a label (iii) for the profile.
- 1.e16 (L419) Prediction P5 (L0 in [300, 450]) "refuted: L0 = 278 (the core's run at t = 1669 is 278, below my estimate)". Class (i), a prediction.

### f. LOOSE ENDS

- 1.f1 (L381, L458-459) S11 "Kernel-ready; a Formalist's item"; "the rigidity law S11 ... as a Formalist item". No kernel name is given in this document.
- 1.f2 (L316) Buchstab deficit "noted, not pursued".
- 1.f3 (L484-488) "The two-dimensional Buchstab profile of the deficit (density of t-rough pairs at 1 < u < 3 as a function of u) ... was not computed here; it would give m_L on the section without measurement, and with the variance-by-threshold law the extreme value, i.e. the whole minimum as a formula in L, N and the section's position".
- 1.f4 (L482-483) "R(t) < t/6 for every t on the section" and "the minimum of K at L = the section length" listed as "Root question in disguise"; neither is computed or taken further.
- 1.f5 (L339-341) The generic-part half of S12: "in the generic part the longest run of slots with a (6L + 1)-smooth member on each side"; stated, nothing further done with it.
- 1.f6 (L378-380) Prime-power substitutions "(5 -> 25, 125, 625, 3125; 7 -> 49, 343, 2401; ... only for p <= 58)" are named as the only counterfactual inside the loaded record rule's hypothesis; no run with them is reported.
- 1.f7 (L459-460) "the crossing law S12 as the exact form of 'the core alone covers a stretch'; the deficit S14 as the one measurable trace of the real phases" listed as "What survived"; no next step attached.

### g. CONSTRUCTION ARGUMENTS

- 1.g1 (L19-20) A tail gear "has at most one multiple among the 6L numbers a stretch spans, so strikes at most one of its slots". Used as the definition of the tail; the supply/demand line built on it stops at L8-9 ("supply against demand cannot close the step") and at L451-452 ("the tail's finish is a coincidence of K placements").
- 1.g2 (L47-56, L305-318; law S10) "The real phases are one point of the core's period ... the real machine (every gear striking its multiples) is x = 0, and the section [c, c') is the stretch of positions [c, c') of that period. Everything the real-phase leftover does that a random phasing does not is therefore a property of the stretch next to the origin, and there is exactly one such property visible in the data". Stopped at L315-316: "This is the Buchstab deficit (prior art ...; noted, not pursued)."
- 1.g3 (L55-56, L311-314, L404-406) "below (6L + 1)^2 every core-unstruck slot is a twin prime"; "below t^3 a t-rough number is a prime or a product of two primes above t, so the pairs the CRT product counts mostly do not exist yet". Stopped at L406: "(Buchstab; prior art, one line)".
- 1.g4 (L69-71, L328-333) "gear 5 strikes exactly 2 of every 5 consecutive slots, so contributes no variance at all to a count over a stretch of length a multiple of 5"; "a gear that strikes a stretch a few times or once behaves like a Bernoulli indicator, a gear that strikes it many times behaves like a constant". Stopped at L332-333: "The low tail is therefore lighter than binomial, and the minimum lies 1-3 above the binomial threshold."
- 1.g5 (L75-76, L84-85) Minimum 0 at L* is "impossible: a K = 0 stretch of 579 is twin-free and would be the record, which has K = 12"; L0 > 579 "is impossible by the argument in T3". Used only to bound the pre-registered ranges.
- 1.g6 (L335-341; law S12) "min K_L = 0 iff the section holds a run of L consecutive slots each struck by a prime <= 6L + 1 ... So 'min K_L >= 1 for all L > L0' is the statement that the composite machine of the primes <= t has record below t/6 on the section, for every t". Stopped at L339-341 and L445-448: "in the quiet part that is the longest twin gap, the root question".
- 1.g7 (L350-358; law S11) "A pairwise coprime set of integers >= 5, coprime to 6 and at most X, has at most pi(X) - 2 members, and with that many members every member is a prime power". Stopped at L356-358: "The recursion ... is, within the wheel framework, forced by count and range, and it leaves no property in the minimum that is not the mean."
- 1.g8 (L343-348) The record stretch "is twin-free because its 12 leftovers are each struck by one of the 181 tail gears that strike it, and the minimum stretch (K = 3, 64 starts) is not twin-free because the tail strikes 1 of its 3"; "on base 23 the tail is empty and the record is the unique K = 0 stretch, the core's own record". Stopped at L451-454: "the tail's finish is a coincidence of K placements ..., so no bound on the minimum alone decides the record."
- 1.g9 (L132-134) "the slot (c' - 2, c') holds the next cut itself, a square by S1, and is left out". Setup only.

---

## 2. research/proof/cov_spectrum.md (lines 1-505 read)

Header of the document: "The coverability spectrum `COV(M)` by SAT -- second build" (L1). Instrument `research/cov_sat_r32.py`, solver CaDiCaL 1.9.5 (L3-4).

### a. OBJECTS

- 2.a1 Gear strike rule and machine (L73-74): "Gear `q >= 5` strikes column `k` iff `k = +-u_q (mod q)`, `u_q = round(q/6)`. Machine `M = {5..p}`."
- 2.a2 Phase s_q and offset t (L76-81): "Anchor a candidate stretch at an unknown column `c`, write `t = 0..L+1` for the offsets, and put `s_q = -c mod q`. Then gear q strikes offset t <=> s_q = t -+ u_q (mod q) -- exactly two phase values of gear `q` strike a given offset."
- 2.a3 COV(M) as a SAT instance (L1, L83-94): "This is section 2.8's realisability CSP posed as a covering problem"; variables `y_{q,s}` exactly-one, flank unit clauses, one interior clause per `t`; for `J > 1` "one selector `o_t` per interior column, an at-most-`(J-1)` cardinality constraint".
- 2.a4 F_J(M) as the instrument reads it (L111-112): a both-flanks SAT at `L` "exhibits an actual run of at most `J` gaps summing to `L+1`, so `F_J >= L+1`".
- 2.a5 Both-flanks form and left-flank form; the monotone predicate C_J(L) (L98-109): "C_J(L) = 'some run of L columns with at most J-1 of them open has an open column immediately to its left'".
- 2.a6 Witness phase vector and its column (L123-128): "Every SAT answer carries the witness phase vector `(s_q)` ... `column_of` then gives the witness's actual column `c mod P` by CRT, so each witness has an address in the period even though no period was built."
- 2.a7 Spared interiors (table L143-154; L168-172): the interior open offsets of a `J = 2` witness, e.g. "spared [34]".
- 2.a8 Holes of COV(M) (L59-61): "`COV(M)` genuinely has holes (m37 misses `v = 73,74,75,76,78..84,86,87` and then realises 88)".
- 2.a9 Q_j, the word-free spectrum (L44-46): "Round 20 built `Q_j`, the word-free one, whose middles satisfy the size shadow `>= a` (`min_middle` in `solve_window`)."
- 2.a10 Q*_J(M; q'), the word-legal spectrum (L46-49, L327-329): "`Q*_J(M; q')` is `F_J` with the `J-1` interior spared columns required to be word-legal: every middle in `V = {0, +a, -a} mod q'` and the letter word T3-alternating."
- 2.a11 a and b (L284): "`b = q' - a`, `a = 2 round(q'/6)`".
- 2.a12 Pair excess (L282-285): "`F_2 - F`".
- 2.a13 Free bound (L249-250): "'free bound' is `F` non-decreasing in the machine".
- 2.a14 Cost unit (L430-433): "Cost is reported as solver conflicts (the op-count proxy)".

### b. EXACT LAWS (with stated status)

- 2.b1 A phase vector is a column (L81-83): "The moduli are distinct primes, so by CRT the phase vector `(s_q)` ranges over all of `prod Z_q` as `c` ranges over the period: a phase vector IS a column." Status: stated by CRT, no kernel name.
- 2.b2 Left-flank monotonicity (L106-109): "A sub-run has no more openings than the run, so `C_J(L) => C_J(L-1)`; and `max { L : C_J(L) } = F_J(M) - 1` exactly". Status: argued in the text.
- 2.b3 Both-flanks form is not downward closed (L98-100): "That is unsound: 'both flanks spared' is not downward closed in `L`". Instance: m37 holes (L59-61), "'climb until the first UNSAT' in that form returns 72, not 88".
- 2.b4 Status of every UNSAT (L129-132): "solver-certified, not proved ... The claim is that no covering has been found, never that none exists. No DRAT proof was checked".
- 2.b5 GATE (a) (L139-157): ten two-sided decisions F(m11..m23) = 7, 11, 18, 25, 34 and F_2(m11..m23) = 11, 16, 25, 31, 39; "ALL ASSERTIONS GREEN"; "Every value equals the scanned corpus value."
- 2.b6 Corpus across the scan wall (L186-205): two-sided F(m29) = 43, F(m31) = 58, F(m37) = 88, F_2(m29) = 55, F_2(m31) = 68; lower bounds only at F(m41) >= 91, F(m43) >= 103, F(m47) >= 118, F_2(m37) >= 90, F_2(m41) >= 103, F_2(m47) >= 134. "Every SAT witness reproduced the corpus lower bound exactly, and every UNSAT that finished reproduced the corpus upper bound exactly -- with no period."
- 2.b7 Ladder total (L404-406): "Fifteen `(M, J)` values decided exactly, all fifteen equal to the corpus. Ten more lower bounds, every one equal to or beyond the corpus where a corpus value exists. Three new rows past the wall, all one-sided."
- 2.b8 New lower bounds (L245-247): "`F(m61) >= 171`", "`F(m67) >= 175`", "`F(m71) >= 185`"; witnesses re-verified by residue arithmetic (L238-239), columns 8.077e21, 8.914e23, 1.699e25.
- 2.b9 Monotone free bound (L249-250): "`F` non-decreasing in the machine -- adding a gear only strikes more columns, so every struck run survives."
- 2.b10 Pair excess against b (L287-301): "Seven machines decided two-sidedly by SAT, all seven satisfy `F_2 - F <= b`." Measured, m11..m31, 0 exceptions; "not new evidence about the inequality: these are the same seven machines the period already covers".
- 2.b11 Counting bound vacuous (L317-321): "`sum_{q = 5}^{37} 2/q = 1.518 > 1`, so capacity exceeds `L` at every `L` for every machine from m37 on and the pigeonhole gives nothing."
- 2.b12 Word-legal = one phase of q' (L329-333): "a set of points has legal middles and alternates iff the points all lie on one phase of gear `q'`"; `verify_witness` "checks both formulations independently and asserts they agree, on every witness" (L336-337).
- 2.b13 Q*_J is not monotone in L (L339-340).
- 2.b14 GATE `max_J Q*_J(M; q') = F(M + q')` (L342-349): m23 (q' = 29): 43 = 43; m29 (q' = 31): 58 = 58. "Both agree." Measured at two machines.
- 2.b15 `Q*_2 = F_2` at m23 and m29 (L351-352), measured at two machines.
- 2.b16 `Q*_J(23)` empty for every `J >= 4` (L357-358), "consistent with the record's 'emptiness is upward closed' and with `A_kill` at m23".
- 2.b17 Budget inequality status (L133): "The budget inequality `F(M+q') <= F(M) + q'` is the target, never a law."
- 2.b18 Cost shape (L116-117, L445-446): the left-flank correction "costs 6-20x in solver conflicts"; UNSAT cost "Roughly 6-11x per rung on the `F` ladder". Measured on five decisions (table L437-443).
- 2.b19 Reflection (L500-501): "the reflection `s_q -> L+1-s_q` is a global involution". Stated, not used.
- 2.b20 Round-20 results restated (L21-27): exact gap spectra with complete hole lists at m11..m37, "machine 41 complete (`F(41) = 91` and its hole list)", "BOUNDARY-REFUTATION CLIFF at m43 tails, m47 `v >= 119`".

### c. UNEXPLAINED REGULARITIES

- 2.c1 (L287-299) `F_2 - F <= b` at all seven two-sided machines, margins 5, 6, 6, 9, 14, 9, 15. No mechanism given.
- 2.c2 (L175-177) "`F(m23)` and `F_2(m23)` return the same phase vector: the depth-2 record at m23 is the depth-1 record stretch extended by one further gap of 5, the interior opening sitting at offset 34 = `F(m23)`." Described, no mechanism.
- 2.c3 (L351-352) "`Q*_2 = F_2` at both machines (39 at m23, 55 at m29): the depth-2 record stretch's interior opening is word-legal at both."
- 2.c4 (L353-356) The `Q*_5(m29)` witness gives "the gap word `(7, 10, 21, 10, 7)` -- exactly the self-reverse `J = 5` maximiser `alignment-rules.md` 3.7 records at m29, found here by a completely different vehicle".
- 2.c5 (table L347) `Q*_2(m29) = Q*_4(m29) = Q*_5(m29) = 55` and `Q*_3(m29) = 58`; the equal values are not remarked on.
- 2.c6 (L448-454) The lower-bound cost "is cheap until `L` approaches `F`, then climbs steeply -- `m71` at `L = 176` cost 164,825 conflicts (2.9 s) and at `L = 180` cost 13,334,483 (1167 s), a 81x jump for four columns"; "it saturates well before the pre-registered `F` estimate. Whether that means the estimates are too high or merely that CDCL struggles in the last stretch is not decided by anything measured here."
- 2.c7 (L456-460) "the expensive instance is the tight one, not the large one. `m41` is the tightest step on the corpus (`dF = 3` against `q' = 41`) and it is by far the dearest rung".
- 2.c8 (L445) UNSAT cost "Roughly 6-11x per rung on the `F` ladder".

### d. OWNER'S WORDS

No direct quotation of the human appears. Statements attributed to the commission or the brief:

- 2.d1 (L14-16) "This work was commissioned on the premise that `COV(M)` is 'the one size instrument the record names and never built'. That premise is false, and the sentence it rests on is stale." What happened: round 20's `research/cov_sat.py` was found to be COV(M); this build overwrote it, was restored and renamed (L29-34).
- 2.d2 (L284) "The brief asks for `F_2 - F` against `b = q' - a`". What happened: table for seven machines (L287-296); "Beyond the wall the pair-excess column is EMPTY" (L303).
- 2.d3 (L408-410) "The `F_2(m59) <= 173` entry the brief flagged as 'conditional on record' is still conditional: it was not attempted".
- 2.d4 (L475-476) "`F_3` at m47..m61 (brief item d, first half) | not attempted"; "`Q*_J` at m59, m61 (brief item d, second half) | not attempted | gated at m23 and m29 only".
- 2.d5 (L133) "The budget inequality `F(M+q') <= F(M) + q'` is the target, never a law." Written as a rule of the report, unattributed.

### e. CLOSINGS

- 2.e1 (L14-27) The premise "never built" closed: "`research/cov_sat.py` -- committed at `fe4c390` ... is `COV(M)`". Class (i), instance in the repo.
- 2.e2 (L98-100, L59-61) Both-flanks climb closed as unsound: "m37 misses `v = 73,74,75,76,78..84,86,87` and then realises 88 ... returns 72, not 88". Class (i).
- 2.e3 (L62-67) Left-flank form as the better form: "it is not cheaper: at m37 this build paid 3,990,129 conflicts / 276 s for the one left-flank UNSAT, while round 20 got `F` and the complete hole list in 123 s." Class (i).
- 2.e4 (L312-315) The budget inequality at 59->61 as a direct UNSAT: "that decision did not finish in ~50 minutes and was abandoned". Class (v), with a stated cost reason and no refuting instance.
- 2.e5 (L317-321) The counting fallback: "the counting bound is vacuous from m37 up ... the pigeonhole gives nothing." Class (ii), the arithmetic is in the text.
- 2.e6 (L471) "`F(m47..m59)`, both directions | not attempted | - | out of reach of this encoding". Class (v), cost reason.
- 2.e7 (L494-498) Upper bounds past the wall by this encoding: "The construct is right; a plain CDCL encoding of it is not enough." Class (v), cost reason (rows L466-472).
- 2.e8 (L269-273) Scoring of P1: "The predictions are NOT scored, because only lower bounds were purchased ... P1 is undecided, not hit and not missed". Left open, not closed.
- 2.e9 (L221-230) The `alignment-rules.md` 3.7 row for m41: "The row is not wrong, it is mislabelled". Class (i): `mechanic.md:620` carries it as `j = 3..8`.

### f. LOOSE ENDS

- 2.f1 (L34-36) "Recommend `alignment-rules.md` 6.5 be corrected: `COV(M)` is BUILT".
- 2.f2 (L230) "Recommend 3.7 label the m41 row `(j = 3..8)`."
- 2.f3 (L268-273) Pre-registered bands `F(m61) in 172..196`, `F(m67) in 196..223`, `F(m71) in 223..251`: "stays on the record as an open bet for the next run at this".
- 2.f4 (L303-308, L473) "The pair statement therefore has not been tested past the wall"; "`F_2(m61+)` ... no witness found | two starts".
- 2.f5 (L312-315, L472) "`F(m61) <= 222` (the budget inequality at 59->61) | did not finish | ~50 min, abandoned | unknown; no counting fallback exists".
- 2.f6 (L466-470) Did not finish: `F(m41) <= 91`, `F_2(m37) <= 90`, `F_2(m41) <= 103`, `F(m43) <= 103`, `F_2(m43) <= 116`, each with an estimated price.
- 2.f7 (L398-399, L471) m53, m59 "not attempted"; `F(m47..m59)` both directions "not attempted".
- 2.f8 (L474) "`F(m73..m97)` | not attempted | - | the round ran out before the cores did".
- 2.f9 (L475) `F_3` at m47..m61 not attempted.
- 2.f10 (L476) `Q*_J` at m59, m61 not attempted.
- 2.f11 (L477, L129-132) "a DRAT proof for any UNSAT | not attempted | - | this is the standing caveat on every UNSAT here".
- 2.f12 (L408-410) `F_2(m59) <= 173` "still conditional".
- 2.f13 (L499-505) "The obvious next moves, none taken: a DRAT-checked UNSAT ...; symmetry breaking ...; and -- the one that might actually matter -- a cube-and-conquer split on the small gears' phases, since gears 5, 7, 11 have tiny domains after the flank units and 5x7x11 = 385 cubes would parallelise the UNSAT side".
- 2.f14 (L452-454) Whether the lower-bound saturation means "the estimates are too high or merely that CDCL struggles in the last stretch is not decided by anything measured here".
- 2.f15 (L198 against L396) Section 2's table gives `F_2(m43)` no finished SAT decision ("(below)", "--"); the ladder table of section 4b lists `F_2(m43)` as "`>= 116`". The document does not reconcile the two rows.

### g. CONSTRUCTION ARGUMENTS

- 2.g1 (L79-85) "exactly two phase values of gear `q` strike a given offset. The moduli are distinct primes, so by CRT the phase vector `(s_q)` ranges over all of `prod Z_q` as `c` ranges over the period: a phase vector IS a column." Stopped at L92-94: "At `m97` the whole instance is ~1,100 variables: the difficulty is combinatorial, not size."
- 2.g2 (L106-109) "A sub-run has no more openings than the run, so `C_J(L) => C_J(L-1)` ... (one way is the maximal gap-run itself; the other slides the window right of the nearest open column at or below its left end, which can only remove interior openings)." Stopped at L111-114 (the lower/upper bound protocol).
- 2.g3 (L59-61) "`COV(M)` genuinely has holes ... so 'climb until the first UNSAT' in that form returns 72, not 88." Stopped there; the left-flank form is adopted.
- 2.g4 (L249-250) "adding a gear only strikes more columns, so every struck run survives. Each row beats it." Stopped there.
- 2.g5 (L317-321) "A window of `L` columns can be struck by gear `q` at up to `2 ceil(L/q)` offsets, and `sum_{q = 5}^{37} 2/q = 1.518 > 1`, so capacity exceeds `L` ... and the pigeonhole gives nothing." Stopped at L321: "Every upper bound on `F` past m37 has to be bought from the solver."
- 2.g6 (L329-335) "a set of points has legal middles and alternates iff the points all lie on one phase of gear `q'` -- the differences of two elements of `{s+u', s-u'}` are `0` and `+-2u' = +-a`, and the alternation is exactly the two-tooth bookkeeping. So `q'` is added as one more phase variable required to strike every spared interior". Stopped at the encoding and its gate (L342-349).
- 2.g7 (L371-375) "the m29 record stretch is literally the m23 word-legal depth-3 run with gear 29 slotted in to kill both of its interior openings. That is the merge law happening in front of the solver". Stopped at L375: "the instrument recovers it without a period."

---

## 3. research/proof/cover_number.md (lines 1-892 read)

Header of the document: "Branch R2.a.i.a.1.a - THE COVER NUMBER K(d)", parent "node R2.a.i.a.1 (the island witness under pressure, `research/proof/island_witness.md`)" (L1-3).

### a. OBJECTS

- 3.a1 Islands of [1, d) (L21-23): "the offsets `i` with `1 <= i < d` and `i mod 35 in {5, 10, 12, 17}` (the `B = 7` island classes, R2.a.i.a item (ii)); write `m = m(d)` for their number."
- 3.a2 Gear, phase, strike classes, fixed separation (L23-32): "A gear is a prime `g > 7`. Gear `g` at phase `r` (any nonzero quadratic residue mod `g`; that is exactly the freedom a real `q` has, since `r = q^2 mod g`) strikes the offsets i = (2 - r) u_g (mod g) and i = -r u_g (mod g), u_g = 6^{-1} (mod g), two classes mod `g` at the fixed separation `d_g = 2 u_g` ... Each gear may be used at one phase."
- 3.a3 K(d) (L34): "`K(d)` = the fewest gears that, at phases of their choosing, strike every island of `[1, d)`." "`K(d)` is `q`-free" (L36).
- 3.a4 Counting requirement (L7, L321): "the smallest `K` with `sum 2/g >= 1` over the `K` cheapest gears"; in the table "`K` largest achievable set sizes summing to `>= m`".
- 3.a5 Record ladder F_K (L76-78, L315-316): "`K(d) = min{K : F_K >= d}` where `F_K` is the longest run of offsets, starting at 1, whose islands are all struck by the best `K`-gear machine".
- 3.a6 Tooth-counterfactual family (L79-83, L348-350): "the family fixes the gear set `{5..y}` and lets the tooth position `v_g` range over `1..(g-1)/2`, so its two classes `+-v_g` have a free separation `2 v_g`".
- 3.a7 K_free(d) (L84, L197): "the same with the separation FREE (any two classes per gear)".
- 3.a8 K_multi(d) (L198): "the same with the one-phase-per-gear rule DROPPED".
- 3.a9 Budget of a cover (L98): "The total budget `sum_j |S_j|` of an optimal cover".
- 3.a10 Prefix and tail of a cover (L93-94, L306-307): "a consecutive prefix `11..G(d)` of the gears plus a short tail of larger gears".
- 3.a11 R(q) (L414-416): "the exact minimum number of gears of the real machine, at the real phases `r_g = q^2 (mod g)`, that cover every island of `[1, d)`. It exists only at a failing `q`."
- 3.a12 K_B(d), K_7, K_11, K_13 (L203, L416, L472-476): the cover number at bar B (at `B = 11` the adversary "must start at 13; at `B = 13` at 17", L480).
- 3.a13 MBS(q) (L488-489): "the minimum blocking set `MBS(q)` of the struck islands (the parent's 4.2)".
- 3.a14 First-moment model (L512-520): "p(i) = prod_{7 < g <= q} (1 - 2 chi_g(i)/(g - 1)) island i free; E(q) = sum p(i) expected free islands; P_fail = prod_i (1 - p(i))".
- 3.a15 Depth function lambda (L575-578): "lambda(i) = sum_{7 < g <= q} 2 chi_g(i)/(g-1)", "the depth function of R2.a.i".
- 3.a16 Cover modulus P (L143, L600-601): "`P = prod g_j`".
- 3.a17 Statement (S) (L659-660): "For every integer `q` coprime to 30 above some bound, no cover of the islands of `[1, 2 u_q)` by gears of `(7, q]` has its CRT lift equal to `q^2`."
- 3.a18 Failing q and its arc (L36-38, L415, L615): a real machine `{5..q}` "that defeats the island witness"; arc `d`; "`q` taken at the short arc, `q = 3d`".

### b. EXACT LAWS (with stated status)

- 3.b1 K(d) is a lower bound on the real cost (L36-39; L416; table L666 "proved (real phases are a legal play)"): "`K(d) <= (the real minimum cover at any q with arc d)`". Measured: "`R(q) >= K_B(d)` at all 197 failures, 0 exceptions" (L465).
- 3.b2 Enumeration bounds (L207-212): "a gear covers `>= 3` islands only if `g < d`; it covers two islands `i, j` only if `g | 3(i-j) - 1`, so `g <= 3d`; a singleton is available above `3d`"; "only a phase `r` with `r = -6i` or `r = 2 - 6i` for some island `i` can strike an island at all". Status: "The parent's exact-enumeration argument is reused unchanged ... It reproduces every previously computed `K(d)` and every candidate count exactly."
- 3.b3 The ladder (L218-244): K(d) exact at 23 arcs `d = 35 .. 1,330`, "Every row is HiGHS-certified optimal"; values 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 22 (L828).
- 3.b4 N-C8 growth law (L260-264, L810-815): "`K (ln d)^3 / d` is flat at 6.15 +- 0.20 over every `d` from 315 to 1,330 (16 values, no drift)". Status: measured; "no lower bound proved for any `d` not computed" (L667). Upper bounds `K(2240) <= 32`, `K(3360) <= 40`, `K(4480) <= 46` (L280-283).
- 3.b5 N-C1 (L330-337): "with a free separation the cover is a PERFECT PACKING and covering IS counting ... at `d = 35, 70, 140, 280` (4 arcs, 0 exceptions). The perfect packing breaks first at `d = 560`".
- 3.b6 N-C2 (L339-345): "`K/K_free = 1.5, 1.33, 1.5, 1.5, 1.556` at `d = 35, 70, 140, 280, 560`. Dropping the one-phase-per-gear rule instead collapses `K` from 20 to 12 at `d = 1,120`". Measured.
- 3.b7 N-C3 (L360-366): "The optimal cover returned at every arc `d >= 385` contains all of 11, 13, 17, 19, 23, 29, 31 - 16 arcs, 0 exceptions"; at `d = 560` "11, 13, 17, 19, 23, 29 are in every one of twelve, and 31 in ten of them".
- 3.b8 N-C4 (L375-378): "In every optimal cover from `d = 70` on, every gear takes at least two islands: 20 of 22 covers have minimum set size 2, one has 3 (`d = 105`), and only `d = 35` uses a singleton."
- 3.b9 Budget (L388, L757): "the budget excess is 0-30%, never above 30%"; "at most `1.31 m` | all 23 covers | 0".
- 3.b10 N-C5 (L468-484): "the cover number is a function of the ISLAND COUNT and of the smallest gear left, not of the arc ... At every one of the eleven comparisons the three agree to within 1, and the sign is systematic: the higher bound is never cheaper." Measured, 11 comparisons, 0 exceptions.
- 3.b11 Failure lists (L420-421, L449): B = 7, `q` coprime to 30 in [5, 3000]: "31 failures, largest 2,849"; B = 11, [5, 9500]: "175 failures, largest 9,443".
- 3.b12 R/K (L443-445, L463-464): B = 7 "min 1.00, median 1.50, max 2.25"; B = 11 "min 1.00, median 1.60, max 2.64, again not monotone".
- 3.b13 Non-failing q (L505-508): "`MBS > K(d)` at every sampled `q` from 199 on (10 of 10; the single exception `q = 101` is below the threshold I named, 200)".
- 3.b14 Doubling law N-R6 (cited, L512-513): "Gear `g` strikes offset `i` for exactly `2 chi_g(i)` of the `g - 1` residues of `q` mod `g` (the doubling law N-R6; exact, not modelled)."
- 3.b15 First moment (heuristic, L525-546): expected failures above 2,849 = 0.00122; "Largest `q` with `P_fail > 10^-3`: 1,589; above `10^-4`: 2,339"; "under-predicts by a factor of about 2 in the three low bands and by a factor of 14 in `[1000, 3000)`" (L548-549).
- 3.b16 Cover-side first moment (L571-579, L587-589): "sum over covers = prod_{i island} lambda(i)"; "exceeds 1 by `10^19` at the last coprime-to-35 failure and by `10^39` at the last failure"; "`sum 2/g > 1` from `q = 53`".
- 3.b17 N-C6 the cover class count (L597-602; table L664 "proved (N-C6; doubling law once per gear), brute-force verified on 324 million residues"): "the (cover, phase vector) pair is realised by exactly `2^K` residue classes of `q` modulo `P = prod g_j`, and distinct phase vectors give disjoint class sets." "324 million residues checked, 0 exceptions" (L611).
- 3.b18 N-C7 the square pin (L628-638; table L665 "proved for each cover found ... 21 of the 22 optimal covers, all `d >= 70`"): "When `P > q^2` the residue vector `(r_1, ..., r_K)` determines `q^2` as an integer"; "for a fixed cover and phase vector there is at most one `q` in the whole range `q^2 < P` that realises it".
- 3.b19 Number of covers (L642-647, table L668): "`prod lambda(i) ~ 2.7^m` ..., which at `d = 1,120` is `10^54`"; "measured, and it is the obstruction".
- 3.b20 Small-gear take at failures (L704-708): "The nine failures sit at percentiles 0.34-0.96 (median 0.61) of their own small-gear coverage distribution, and the seven non-failures at 0.07-0.93 (median 0.68)."
- 3.b21 Section 9 table of exception-free statements (L748-762), thirteen rows, each with range and "0" exceptions; includes "`K(d)` non-decreasing in `d` | 23 arcs | 0" and "no island struck three times in an optimal cover | `d = 35 .. 280` | 0 (one island at `d = 560`, four at `d = 1,120`)".
- 3.b22 Scorecard (L169-185): C1 "CONFIRMED on the exact ladder; the point values not settled"; C2 "CONFIRMED ... the numeric range is refuted"; C3 CONFIRMED; C4 "SPLIT ... '70% of the cover' REFUTED (47-73%, mean 0.62)"; C5 CONFIRMED; C6 "CONFIRMED and exceeded"; C7 CONFIRMED; C8 "SPLIT ... monotonicity REFUTED"; C9 CONFIRMED; C10 "CONFIRMED ... Qualified"; C11 CONFIRMED; C12 "CONFIRMED by exhaustive brute force"; C13 "CONFIRMED in substance, REFUTED on the constant"; C14 "AS PREDICTED"; C15 "eleven, listed in section 9".

### c. UNEXPLAINED REGULARITIES

- 3.c1 (L360-366, L753-754) N-C3: all of 11..31 in the optimal cover at 16 arcs, 0 exceptions; six gears in every one of twelve optimal sets at d = 560. The document says "Compulsory gears appear as the arc grows" (L409); no mechanism for which gears or from which arc.
- 3.c2 (L375-378, L755) N-C4: every gear takes at least two islands, 22 covers, 0 exceptions. No mechanism beyond "The adversary never spends a gear on one island once it has more than four to cover."
- 3.c3 (L330-337, L758, L760) N-C1: free-separation optimum is a perfect partition and equals the counting requirement at d = 35, 70, 140, 280, failing first at 560. Why a partition exists up to 280 and not at 560 is not given.
- 3.c4 (L341) `K/K_free = 1.5, 1.33, 1.5, 1.5, 1.556`; "the second is worth a factor 1.5" (L345). No mechanism for the factor.
- 3.c5 (L388-389, L756-757) Budget between 1.000 m and 1.295 m at all covers; "Triple coverage is essentially absent".
- 3.c6 (L391-396) The optimum spends 30 repeat strikes against a CRT-independent expectation of 50: "the deviation it buys is a factor 1.7 in repeats, not an order of magnitude". The factor is stated, not derived.
- 3.c7 (L370-371) Prefix top "`G ~ 1.7 sqrt d` (1.76 at `d = 1,120`)".
- 3.c8 (L443-445, L463-464, L816-817) `R/K` between 1.00 and 2.64 at all 197 failures, medians 1.50 and 1.60, "not monotone in `q`"; "Filed, not claimed".
- 3.c9 (L505-508) `MBS/K` "climbs from 1.45 to 2.00 across the sample".
- 3.c10 (L173) "the counting requirement ... was stuck at 10 from `d = 770` to `d = 1,330`".
- 3.c11 (L248-250) "One extra gear buys the adversary about 87 more columns - ten more islands - at `d ~ 1000` ..., against 6.4 islands per gear at `d ~ 300`: the marginal value of a gear rises, slowly."
- 3.c12 (table L689-702) The real take by 11..31 is 0.46-0.63 m at every row, failing or not (L706-707). In the same table the failures at q = 1,151, 1,649, 2,849 stand at percentiles 0.897, 0.961, 0.939 and the non-failing q = 5,003 at 0.070; the text reads the table as "A failure does not require the small gears to do anything unusual" and does not comment on those rows separately.
- 3.c13 (L548-552) The first moment "under-predicts by a factor of about 2 in the three low bands and by a factor of 14 in `[1000, 3000)`"; attributed to "the positive correlation between neighbouring islands (they share their small strikers)", with no measurement of that correlation reported.
- 3.c14 (table L472-476, L481-484) "Losing 11 and 13 costs exactly one extra gear all the way to `m = 96`"; a reason is given (the bar removes gears), the "exactly one" is measured at eleven comparisons.

### d. OWNER'S WORDS

No direct quotation of the human appears. Items attributed to "the brief":

- 3.d1 (L53-54) "The brief offers `K ~ pi(c sqrt d)`." Followed through: tested against the exact ladder; "`K ~ pi(c sqrt d)` is refuted on the exact ladder and badly out of line at the large arcs" (L302-304); listed in dead ends (L869-873).
- 3.d2 (L75-76, L347-348) "the answer to 'is it the counterfactual family's record ladder'"; "That answers the brief's structural question in the negative and in one line: `K(d)` is not the counterfactual family's record ladder restricted to islands."
- 3.d3 (L130-131, L571) "The alternative form the brief names - sum over covers of size `>= K(d)` of the product of the gears' rates". Followed through: C11 confirmed; "this line stops here" (L579).
- 3.d4 (L146, L635) "the square pin - the structural statement the brief asks for"; "That is the exact statement the brief asked for, and it does not go through counting the islands". Result: N-C6, N-C7.
- 3.d5 (L43-47) The rule on what counts: "A fitted curve, a density, or a restatement of the doubling law, N-R5 ..., the tooth rule or the bar is not a finding. Any sub-question that reduces to Mertens' theorem, to the Erdos-Rankin covering construction, or to the Jacobsthal function is named in one line as classical and stopped." Stated "As the parent", unattributed. Applied at L578-579 and L774-778.
- 3.d6 (L163-165) "Item 7. C15. Report everything that holds without exception over the computed range, with counts." Done in section 9 (L746-762).

### e. CLOSINGS

- 3.e1 (L302-304, L869-873) "`K ~ pi(c sqrt d)`": "the fit that is exact at `d = 70, 560, 1,120` falls behind by 1 at `d = 1,190` and by 2 at `d = 1,260`". Class (i).
- 3.e2 (L347-354, L874-878) "`K(d)` as the tooth-counterfactual family's record ladder restricted to islands. False by construction and by measurement": `K_free = 2, 3, 4, 6, 9` against `K = 3, 4, 6, 9, 14`. Class (i).
- 3.e3 (L774-778, L842-844) The free-separation problem: "Prior art, named once and stopped ... exactly the project's own `jk-family` covering restatement of the two-class Jacobsthal function `j_2 = h_2` (Ziller-Morack) ... That is why `K_free` behaves like a counting problem, and it is why nothing below is claimed about it." Class (iii).
- 3.e4 (L879-881) "The counting/coverage budget as the cause of `K`'s growth. Refuted at `d = 1,120`: with the one-phase-per-gear rule dropped the cover number is 12 against a counting requirement of 10 and a true `K` of 20." Class (i).
- 3.e5 (L578-579, L587-591, L882-885) The cover-side first moment: "`lambda` is the depth function of R2.a.i, whose mean over the islands is the Mertens sum `sum 2/g` - a rate already on record, so this line stops here"; "it is the parent's counting wall in another costume"; "Stopped in one line." Class (iv), with a label (Mertens) and measured values `10^19`, `10^39`.
- 3.e6 (L642-647) Turning N-C7 into a bound: "the union bound over covers is vacuous by 24 orders of magnitude even with the exact class count in hand. The class count is exact and the cover count is the obstruction". Class (iv).
- 3.e7 (L653-657, L684-708, L886-889) "The compulsory-prefix lever is dead": "The nine failures sit at percentiles 0.34-0.96 (median 0.61) ... and the seven non-failures at 0.07-0.93 (median 0.68) ... The failure is decided above 31, so no condition modulo `9.55 x 10^8` can capture it. Dead end, recorded." Class (i). (The table at L691-702 prints 7 FAIL rows and 5 non-failing rows.)
- 3.e8 (L890-892) "The plain set-cover relaxation as a lower bound on `K(d)` ... far too weak: 3, 4, 5, 7, 11, 12 against 3, 4, 6, 9, 14, 20". Class (i).
- 3.e9 (L669, L671-674, L853-856) Statement (S), last part: "the CRT lift is not a square | open, and it is the '+1 per class' problem in its sharpest form"; "stops at exactly the place every density argument in this project stops ... because the number of admissible covers outgrows the modulus by `10^24`". Class (iii) (the "+1 per class" name) together with (iv) (the cover count).
- 3.e10 (L372-373, L730-731) The tail gears: "wildly variable ... and carry no pattern"; "follow no pattern at all, they are whichever primes happen to divide `3(i - j) - 1` for a surviving pair". Closed with that sentence; no test of the tail is reported. Class (v).
- 3.e11 (L590-591, L554-567) The per-island first moment: "The only first moment that says anything is the per-island one above, and it is not a bound." Class (iv).
- 3.e12 (L450-451) "`B = 13` is not attempted: its threshold is `q = 33,623`, an arc of 11,208, and the adversarial ILP there is out of reach at this lane's compute." Class (v), cost reason.
- 3.e13 (L197) "`d = 1,120` abandoned (memory)" for `K_free`. Class (v), cost reason.
- 3.e14 (L368-370) Prediction C4's "at least 70%": "refuted; the shape is right, the fraction is not" (47-73%, mean 0.62, minimum 0.47 at `d = 700`). Class (i), a prediction.
- 3.e15 (L443-445) Prediction C8's monotonicity: "it peaks at `q = 683` and falls to 1.44 at the last failure ... refuted". Class (i), a prediction.
- 3.e16 (L816-821) "Filed, not claimed": the R/K factor, the per-island first moment, the cover-side first moment "(the parent's counting wall in another costume, stopped)". Class (iv) for the last; the first two filed without a next step.

### f. LOOSE ENDS

- 3.f1 (L676-682, L861-865) "The lowest-order interaction not yet proved, named for the next child: bound the number of covers the REAL machine can produce ... A bound on the number of covers reachable from a single `q^2` - rather than over all phase vectors - is the object that would close (S), and it is not attempted here." "nothing here bounds it."
- 3.f2 (L669) "the CRT lift is not a square | open".
- 3.f3 (L667) "`K(d)` grows, and how fast | measured ...; no lower bound proved for any `d` not computed".
- 3.f4 (L171, L290-292) Point values `K(2240)`, `K(4480)` "not settled"; "A 3-hour exact ILP at `d = 2,240` was still running when this document was closed"; its outcome is not recorded here.
- 3.f5 (L268-269) "The ILP closes at `d = 1,330` and stops closing at `d = 1,400` (incumbent 23, dual bound 21 after 900 s) and `d = 1,470` (24 against 20)."
- 3.f6 (L197, L322-324) `K_free(1,120)` abandoned; the `K_free` rows are blank at 1,120.
- 3.f7 (L450-451) `B = 13` failures not attempted.
- 3.f8 (L449-450) Of the 175 `B = 11` failures "the 168 with `d <= 3200` are taken apart"; the remaining seven are not.
- 3.f9 (L402, L177) Optimal gear sets at `d = 140` "`>= 40` (cap)" and at `d = 560` "`>= 12`": enumeration capped.
- 3.f10 (L554-567) "Where this is not a proof, exactly. Four places, all of them live": dependence between the gears; the number of covering classes; the "+1 per class" problem; the sum over covers.
- 3.f11 (L549-552) The 14x under-prediction is assigned to "the positive correlation between neighbouring islands"; nothing later measures it.
- 3.f12 (L360-366, L409) N-C3's compulsory gears: used only for the lever of 7.1-7.2; no explanation or proof of the compulsion is attempted after the lever is closed.
- 3.f13 (L185 against L748-762) The scorecard says "eleven, listed in section 9"; the section 9 table has thirteen rows.

### g. CONSTRUCTION ARGUMENTS

- 3.g1 (L24-32) "the phase moves the pair, the separation is arithmetic and cannot be chosen. Each gear may be used at one phase." Carried to L343-345 and L720-722: "the growth of `K(d)` is caused by (i) each gear having exactly one phase and (ii) the two classes of a gear sitting at a separation the gear cannot choose - and by nothing about how many strikes the machine has." Stopped at L667: "no lower bound proved for any `d` not computed".
- 3.g2 (L36-39, L416) "A real machine `{5..q}` that defeats the island witness supplies a legal adversarial cover (each gear `g` not dividing `q` has `q^2 mod g` a nonzero QR), so `K(d) <= (the real minimum cover at any q with arc d)`". Stopped at L465-466: "as it must be, and it is the check that the two computations agree."
- 3.g3 (L61-66, L306-311, L733-737) "an optimal cover spends its cheap gears on a prefix `11..G` and then pays one gear per leftover island. The overlap between two gears' strike sets is forced by CRT (`|A ∩ B| ≈ |A||B|/m`, phases cannot change it beyond fluctuations), so the leftover after the prefix is ..." giving `K ≍ d/(ln d)^3`. Stopped at L304 ("survives every arc computed") and L667 (measured only). L391-396 reports the optimum beating the CRT-independent overlap "by a factor 1.7".
- 3.g4 (L207-212) "a gear covers `>= 3` islands only if `g < d`; it covers two islands `i, j` only if `g | 3(i-j) - 1`, so `g <= 3d`; a singleton is available above `3d`"; "only a phase `r` with `r = -6i` or `r = 2 - 6i` for some island `i` can strike an island at all". Used to make the candidate list complete; stops there.
- 3.g5 (L141-145, L597-602) "A cover ... forces `q^2 = r_j (mod g_j)` for each `j`. Each such congruence has exactly two solutions `q` mod `g_j` ..., so the cover is realised by exactly `2^K` residue classes of `q` modulo `P = prod g_j` - no island counting anywhere." Proved (N-C6).
- 3.g6 (L146-151, L628-638) "Because `q^2` is determined modulo `P` and lies in `[0, q^2]`, if `P > q^2` the cover determines `q^2` as an integer: at most one `q` in the whole range realises a given (cover, phase) pair." Stopped at L642-643: "Turning N-C7 into a bound needs the number of (cover, phase vector) pairs, and that is where the handle stops."
- 3.g7 (L79-83, L347-354) "the family's ... two classes `+-v_g` have a free separation `2 v_g`; here the separation `d_g = 2 x 6^{-1}` is fixed by arithmetic and only the phase is free". Stopped at L351-354: "the family's known record values, its budget inequality ... and its spectrum bounds do not transfer".
- 3.g8 (L479-484) "The reason is not the arc but the gears the bar removes. At `B = 7` the adversary may start at gear 11; at `B = 11` it must start at 13; at `B = 13` at 17." Stopped at L483-484: "what the adversary faces is `m` and the size of its cheapest gear, and nothing else".
- 3.g9 (L556-559) "The events `q^2 = r (mod g)` are independent across `g` by CRT, but a single gear's condition at two different islands is the SAME event (one phase strikes two classes), so the island events are not independent even for one gear". Stopped at L558-559: "the model's product over islands is wrong in a direction the data shows (factor 14 at the last band)."
- 3.g10 (L563-566) "When `P > X` a residue class modulo `P` contains 0 or 1 integers below `X`, and density says nothing about which." Stopped at L565-566: "expectation over an empty-or-singleton class is not a proof that the class is empty."
- 3.g11 (L653-657) "at a real `q` the phases of 11, 13, 17, 19, 23, 29, 31 are fixed by `q^2` modulo their product, 955,049,953, so if a failure forced those seven gears near their best joint coverage, the failure condition would be a condition on `q` modulo `9.55 x 10^8` - finite, `q`-free, exhaustively checkable, and containing no density." Stopped at L657 "Tested and refuted (7.2)" and L705-708.
- 3.g12 (L677-682) "The adversary chooses phases freely; the machine has one phase vector, and its covers are not free choices but consequences of `q^2`." Stopped at L681-682: "is the object that would close (S), and it is not attempted here."

---

## 4. research/proof/deletion_profile.md (lines 1-421 read)

Header of the document: "Branch 5d.ii: what each gear holds up, in the period and in the window", "Prover, round 35 (2026-09-05). Parent: node 5d" (L1-4).

### a. OBJECTS

- 4.a1 Column, strike rule, machine, period, opening (L8-10): "Column k = (6k-1, 6k+1); gear g strikes k iff k = +-u_g (mod g), u_g = 6^{-1} mod g; machine M = {5..q}; period P = prod g; an opening is a column no gear strikes".
- 4.a2 F(M) (L10-11): "the longest gap between consecutive openings (max-gap convention, wrap included)".
- 4.a3 Window at rung q; stretch (L11-12): "The window at rung q is the columns (q/6, W], W = (q'^2-1)/6, q' the next prime. Window = the certified range, never a sliding run; a stretch is a sliding run."
- 4.a4 Deletion profile and deletion lattice (L16-17): "drop(g) = F(M) - F(M minus g), and more generally the deletion lattice F(M minus S) over every subset S of gears".
- 4.a5 F_W(q) (L18-19): "the longest opening-free stretch that lies inside the window at rung q, measured in the same max-gap convention between consecutive openings both of which lie in the window".
- 4.a6 drop_W(g) (L20, L22): "drop_W(g) = F_W(M) - F_W(M minus g) taken on the same column range"; "A gear with drop 0 is one the record does not need".
- 4.a7 Sole column / sole striker (L91-95, L131): "a column with count 1 names its sole gear"; "removing g re-opens exactly g's SOLE columns of the record stretch".
- 4.a8 Holder set N and zero set Z (L96, L178): "|N|, the count of gears with a non-zero drop"; "the zero set Z, the joint deletion F_W(M minus Z)".
- 4.a9 Sole-column density (L139): "sole columns / interior columns".
- 4.a10 Minimum blocking set / MIN COVER (L101-102): "its exact MINIMUM BLOCKING SET (branch and bound set cover, columns as bitmasks)".
- 4.a11 Square gate and square-gate set (L47-50, L263): "gear g's first exclusive kill in the window is at its own square, column (g^2-1)/6, because below g^2 every cofactor is smaller than g and already strikes"; "the square-gate set {g : g^2 > 6*top + 1}"; "top the last column of the window's record stretch".
- 4.a12 Effective machine (L51-52, L277-278): "{5..sqrt(6*top+1)}"; "the machine {5..z}, z = sqrt(6x+1)".
- 4.a13 (5,7) phase (L67, L232): "the pair ((x+1) mod 5, (x+1) mod 7)".
- 4.a14 Smallest initial segment that blocks the record (L266-267): "The smallest INITIAL SEGMENT {5..y} that blocks the window record".

### b. EXACT LAWS (with stated status)

- 4.b1 Period drop table at m7..m23 (L117-123), exact on full periods; "The g >= 7 columns are arithmetic on node 5d's F(M minus g) table and are not a new measurement; the gear-5 column and the shape are" (L113-115).
- 4.b2 Shape of the period profile (L125-129): "The profile FALLS with g. Gear 5 is the argmax at every level (tied with gear 7 at m7, m11, m13, m23); the TOP gear is at or near the minimum from m13 on." Measured at six levels.
- 4.b3 Sole counts (L133-137): "Every gear owns at least TWO sole columns except one gear per level -- sole-count multisets [2,2], [2,2,1], [4,2,2,1], [5,4,2,2,1], [6,5,2,2,2,1], [6,4,3,3,3,2,2] at m7..m23. That every gear owns at least one is not new: it is node 5d's F(M minus g) < F(M) restated, and L4's sole-striker corollary".
- 4.b4 Sole-column density of the period record (L139-140): "1.00, 0.83, 0.90, 0.82, 0.75, 0.70 at m7..m23".
- 4.b5 Deletion lattice subadditive (L143-147): "F(M minus S) over all 127 subsets at m23 (and all subsets at the smaller levels): NO subadditivity violation anywhere"; tightest pairs "(13,19) and (19,23) 16 against 18 (... slack 2)". Measured, 0 exceptions.
- 4.b6 F_W inherited (L159-162): "Over the 165 rungs there are only THIRTEEN distinct stretches (x = 12, 52, 58, 110, 397, 980, 2233, 3090, 4070, 10383, 31318, 114742, 141725 with F_W = 5, 6, 12, 25, 28, 35, 47, 62, 83, 105, 154, 168, 242)".
- 4.b7 F_W as a twin gap (L162-163): "F_W is exactly the largest gap between consecutive twin prime pairs in (q, q'^2), which is what node 7d's kernel identity says it must be". Status: node 7d's kernel identity, cited.
- 4.b8 F_W against F (L166-168): "F_W < F(M) at 13 of the 14 rungs where F is on record, the exception being equality at q = 7 (both 5)"; ratio falls 1.00 to 0.17 at q = 7..59; "the upper half of the window at 101 of 165 rungs".
- 4.b9 Square gate (L192-198; scorecard L388 "HELD, and it is a theorem"): "a gear with g^2 > 6*top + 1 can be the sole striker of no column of the stretch, so drop_W(g) = 0. Measured: max(N) <= sqrt(6*top+1) at every one of the 165 rungs, no exception."
- 4.b10 Minimum blocking sets (L202-215): window MIN COVER 2, 6, 10, 14, 20, 22, 27, 34, 32 at the listed stretches; "the period record ... min cover = the WHOLE machine at every level (2, 3, 4, 5, 6, 7 gears at m7..m23) and sole density 0.70-1.00"; "the period record needs every gear; the window record needs a fifth of them."
- 4.b11 Window profile not ordered by size (L184-190): "Gear 61 drops 49 at rung 499 while gear 23 drops 4; gear 269 drops 74 at rung 997 while gear 29 drops 22"; "in the window most holders own EXACTLY ONE sole column (15 of 22, 21 of 27, 18 of 26 ...; 15 of 23 ...)".
- 4.b12 Holder set nested-decreasing (L242-245; L343 "one-line proof, measured at every rung"): "Within one stretch the holder set is NESTED-DECREASING in the machine at every one of the 165 rungs".
- 4.b13 Gear 5 (L250-254): "a holder of all 13 distinct window record stretches; it has a non-zero drop at 164 of the 165 rungs (the exception is rung 13 ...); and it is the largest drop at 151 of the 165 rungs. Gear 7 is next at 157 of 165." Status: "measured, not forced".
- 4.b14 Never set (L255-258): "No fixed gear is never needed: 55 distinct gears (max 877) hold up one of the 13 stretches."
- 4.b15 Joint redundancy (L259-265): "Removing the whole zero set Z at once destroys the record stretch at 157 of the 165 rungs"; "The one set that IS jointly droppable is the square-gate set ... verified at all four focus rungs, and a theorem, since every blocked window column has a prime factor at most its own square root."
- 4.b16 Two reductions (L266-272): smallest initial segment "y = 43, 151, 311, 877 at rungs 59, 173, 499, 997 -- close to the square gate (50, 157, 434, 922)"; "The smallest ARBITRARY subset is 32 of 166 gears."
- 4.b17 Effective-machine bound (L276-278): "a window stretch ending at column x is a blocked stretch of the machine {5..z}, z = sqrt(6x+1), and F_W <= F({5..z}) exactly"; attained at the first stretch (table L280-285).
- 4.b18 (5,7) phases (L232-237): window record "7 distinct ... values over the 13 stretches"; period record "8 values over the six levels, and at m19 all 20 record stretches share the single phase (1,6) (node 5d)".
- 4.b19 Scorecard (L377-405): P1(a) SPLIT; P1(b) HELD; P1(c) HELD; P1(d) "HELD, sharper"; P1(e) HELD; P2(a) "HELD with one equality"; P2(b) REFUTED; P2(c) HELD; P3(a) "HELD, and it is a theorem"; P3(b) "REFUTED badly"; P3(c) "HELD in form"; P4(a) HELD; P4(b) HELD; P4(c) HELD; P4(d) REFUTED; P5(a) HELD; P5(b) SPLIT; P6 HELD; and "'F_W minus the window's runner-up gap is a ceiling on every drop' is FALSE" (rung 433).

### c. UNEXPLAINED REGULARITIES

- 4.c1 (L250-254, L321-326) Gear 5 holds all 13 distinct window records and has a non-zero drop at 164 of 165 rungs, largest at 151 of 165; "a strong measured regularity, not a forced object".
- 4.c2 (L253) "Gear 7 is next at 157 of 165."
- 4.c3 (L133-135) "Every gear owns at least TWO sole columns except one gear per level"; the "one gear per level" is not explained.
- 4.c4 (L125-126) Gear 5 "tied with gear 7 at m7, m11, m13, m23".
- 4.c5 (L128-129) "The profile is not monotone: gear 17 beats gear 13 at m17 (7 against 2) and at m23 (11 against 9)." No mechanism.
- 4.c6 (table L117-123, L147) drop(5) = 9 of F = 18 at m17 and 17 of F = 34 at m23 ("removing only gear 5 leaves 17"); the halving is in the table and is not remarked on.
- 4.c7 (L213-215) Period record's minimum cover is the whole machine at every level m7..m23; attributed to L4 (L75, L351-352) for "every gear is a holder", the set-cover result itself is measured.
- 4.c8 (L185-190) In the window most holders own exactly one sole column; in the period "at most one gear per level owns a single sole column. That is the sharpest single contrast this branch found."
- 4.c9 (L202-211) Window sole density falls 1.00, 0.75, 0.59, 0.41, 0.37, 0.32, 0.25, 0.23, 0.22 and MIN COVER is about a fifth of the machine.
- 4.c10 (L234-235) "at m19 all 20 record stretches share the single phase (1,6)"; explained only as "a property of extremal phase selection" (L237-238).
- 4.c11 (L166-168) "The ratio F_W/F falls: 1.00, 0.71, 0.45, 0.33, 0.48, 0.74, 0.58, 0.43, 0.28, 0.27, 0.24, 0.24, 0.19, 0.17".
- 4.c12 (L266-270) The smallest blocking initial segment is "close to the square gate ... because the stretch always contains one column whose two numbers both have a large smallest prime factor"; the "always" is illustrated at rung 997 only.
- 4.c13 (L257-258) "gear 31 is needed at rungs up to 827 and never after; gear 43 up to 431."
- 4.c14 (L168) "Position: the upper half of the window at 101 of 165 rungs"; the four focus stretches sit at fractions 0.636, 0.761, 0.742, 0.835 (L154-157).

### d. OWNER'S WORDS

No direct quotation of the human appears. Statements attributed to "the caller":

- 4.d1 (L30-31) "The caller's prediction -- 'largest for the top two or three gears and for gear 5, smallest for the middle'". Followed through in R1; result (L126-128): "The caller's pre-registered shape -- largest at the top two or three gears -- is refuted in that half: at m23 the top gear's drop is 9, the smallest value in the row, against 17 for gear 5."
- 4.d2 (L54-55) "The caller's 'the gears with zero drop are the large ones, above some fraction of q''". Result (L391-392): "HELD in form: the threshold is sqrt(6*top+1)/q', not a fraction of q'; measured 0.82, 0.88, 0.86, 0.91 at the four focus rungs".
- 4.d3 (L179-182) "The caller's 'the window's longest stretch is held up by FEWER gears than the period record, and the gears with zero drop are the large ones' is half right: the zero set is overwhelming (143 of 166 gears at rung 997) but the count of holders is not small".
- 4.d4 (L253-254) "the answer to 'a gear whose sole strikes are always present' is gear 5, measured, not forced -- and it already fails once."
- 4.d5 (L3-4) Parent's statement: "'every gear is needed for the record', F(M minus g) < F(M) for every gear g, exact to m23." Extended here by the gear-5 column and the minimum cover (L213-215).

### e. CLOSINGS

- 4.e1 (L360-368, Verdict) "WEAK, and closed as a route ... every window-side quantity is contingent on the primes and none of it is forced ... the best candidate, gear 5, ... already fails once (rung 13), so it is a regularity, not a law." Class (i): rung 13, "two stretches tie at F_W = 5 so no single gear can split both" (L251-252).
- 4.e2 (L288-291, L420-421) The effective-machine bound: "That is R2 at the next level, so the 1/6 in the root is this argument's fixed point and it cannot be iterated. Stopped there."; "DEAD (one line, not pursued)". Class (iii).
- 4.e3 (L72-78, L402) P6: "the window profile is a statement about twin primes (node 7d proved that any window statement provable from tooth positions is one), so no object found here can be a route on its own"; "P6 HELD: the contrast is exact and there is no new route." Class (iii), with a citation to node 7d.
- 4.e4 (L409-411) "DEAD: 'the window's longest stretch is held up by few gears, and the zero-drop gears are jointly droppable' -- rung 997, removing the 143 zero-drop gears at once takes F_W from 242 to 53; 157 of 165 rungs behave the same way." Class (i).
- 4.e5 (L412-414) "DEAD: 'the drop profile in the window is ordered by gear size, as the period's is' -- rung 997, gear 269 drops 74 and gear 29 drops 22". Class (i).
- 4.e6 (L415-417) "DEAD: 'the window's record stretch reduces the machine to a small initial segment' -- rung 997, the smallest initial segment that blocks it is {5..877}, 149 of 166 gears, forced by the single column (851567, 851569)." Class (i).
- 4.e7 (L418-419, L403-405) "DEAD: 'the window's runner-up stretch is a ceiling on the drops' -- rung 433, largest drop 89 against ceiling 49." Class (i).
- 4.e8 (L355-356) "the capacity and overlap counting dead end, which is why no count of kills in the stretch was pursued as a bound." Class (iv).
- 4.e9 (L245-246) "Its limit is the set of gears owning a column (g^a, prime) -- alignment-rules 4.1's pseudo-twin condition, noted and not re-derived." Class (v), closed by reference to an existing rule of the project.
- 4.e10 (L237-238) "the window's stretch does not sit in the period record's corridor: the corridor pinning is a property of extremal phase selection and the window has no phase selection." Class (i): seven distinct phases over the 13 stretches (L232-234).
- 4.e11 (L196-198) "The gate is exact and it is not what makes the profile thin": "accounts for 11 of the 143 zero drops; the other 132 are zero by arithmetic accident (no sole column), not by the gate." Class (i) for the gate as the explanation; the 132 are closed as "arithmetic accident", class (v).
- 4.e12 (L240-241) Stability of N: "that is inheritance, not stability of a rule". Class (i): the same stretch is the record at many rungs.
- 4.e13 (L386, L390, L397) Predictions refuted: P2(b) "F_W/F falls to 0.17 at q = 59"; P3(b) "|N| reaches 27, mean 17.8, against the predicted <= 8"; P4(d) "Z is jointly droppable at only 8 of 165 rungs". Class (i), predictions.

### f. LOOSE ENDS

- 4.f1 (L370-373) "What survives for the tree: the redundancy contrast as a FACT under node 5d ..., the nested-decreasing holder law, and the negative that the zero-drop gears are jointly essential." No next step attached.
- 4.f2 (L245-246) The limit of the holder sets, "the set of gears owning a column (g^a, prime)", "noted and not re-derived".
- 4.f3 (L196-198) The 132 zero drops "by arithmetic accident (no sole column)": not examined further.
- 4.f4 (L189-190) "That is the sharpest single contrast this branch found" (one sole column per window holder against at most one such gear per level in the period): nothing later uses it.
- 4.f5 (L321-326) What would make gear 5 stop being the always-gear is stated; "it is only unlikely at length 242"; left there.
- 4.f6 (L397) The 8 of 165 rungs at which Z is jointly droppable are not identified in the text.
- 4.f7 (L268-270) "the stretch always contains one column whose two numbers both have a large smallest prime factor": stated with one example (column 141928).
- 4.f8 (L128-129) The non-monotone step (gear 17 above gear 13): recorded, not followed.
- 4.f9 (L287) "the measured F ~ y^2/24": used once, not sourced or continued here.
- 4.f10 (L6) "Nothing committed"; the full per-gear table "is in the results file" (L170).

### g. CONSTRUCTION ARGUMENTS

- 4.g1 (L47-52, L192-198, L315-319) The square gate: "Gear g's strikes in the window are the columns of g*m; while m < g every prime factor of m is below g and strikes the column already, so g can be nobody's sole striker below g^2. Hence the support of the window profile lies in {5..sqrt(6*top+1)} at every rung". Stopped at L318-319: "It is exact, and it is not the reason the profile is thin: at rung 997 it explains 11 of the 143 zero drops."
- 4.g2 (L276-291) "A blocked column k of the window has 6k-1 or 6k+1 composite and below q'^2, hence with a prime factor at most sqrt(6k+1). So a window stretch ending at column x is a blocked stretch of the machine {5..z} ... the window is entirely blocked only if F({5..q'}) >= W - q/6". Stopped at L290-291: "That is R2 at the next level, so the 1/6 in the root is this argument's fixed point and it cannot be iterated. Stopped there."
- 4.g3 (L242-246) "adding a gear can give a sole column a second striker but can never take one away, so holders only shrink." Stopped at L245-246: "Its limit is the set of gears owning a column (g^a, prime) ... noted and not re-derived."
- 4.g4 (L131-133, L300-304) "removing g re-opens exactly g's SOLE columns of the record stretch, so F(M minus g) is the longest surviving piece, and the small gears own more sole columns"; "gear g owns about 2F/g columns"; "two gears' sole columns are different columns, so removing both cuts the stretch at the union of two cut sets". Stopped at the end of that paragraph (L304).
- 4.g5 (L93-95, L251-252) "it can be non-zero only for a gear that is the sole striker of an interior column of EVERY record stretch (removing g must split all of them)"; at rung 13 "two stretches tie at F_W = 5 so no single gear can split both". Used as the exactness argument of the script.
- 4.g6 (L159-160) "F_W is INHERITED: the window at rung q is (q, q'^2], so the longest blocked stretch below q'^2 stays the record until a longer one appears."
- 4.g7 (L75-77, L297-299, L306-307) "the period record needs every gear (L4, a re-phasing argument that requires a full period), the window record needs only the gears below the square root of its position (the square gate), and the difference is exactly that re-phasing moves the window"; "The period record is chosen: it is the maximum over all P phases ... The window record is not chosen -- it is one fixed stretch of the period, at the phase the primes give it". Stopped at L362-363: "every window-side quantity is contingent on the primes and none of it is forced."
- 4.g8 (L261-265) "Each zero gear is droppable alone because another gear covers its columns; dropping them together removes both coverers of the doubly-struck columns." And the square-gate set is jointly droppable "since every blocked window column has a prime factor at most its own square root".
- 4.g9 (L321-326) "every column of the window's longest stretch of the form (5m, p) or (p, 5m) would have to have its 5-multiple carry a second prime factor below q, or its partner be composite. That is not impossible -- it happens at rung 13 ... The machine can do it; nothing forbids it." Stopped at L325-326: "the branch does not deliver the thing the round was looking for."
- 4.g10 (L39-42) "the window is a short piece of the period and the period record is the maximum over all of it, so this is expected but not forced -- the window is not a uniformly random stretch". Stopped at the measurement (L166).

---

## 5. research/proof/derived_machine_2026-09-24.md (lines 1-642 read)

Header of the document: "Record of results for six angles, assembled 2026-09-24" (L1). Angles A-F (L3-9): "A. Derived machine on the gears", "B. Escape set against its cutoff", "C. Hand-off chain", "D. Protected stretch in two coordinates", "E. Neighbour kills and gaps", "F. Path B: forced pairs and the orbit statement". "`[Asm: ...]` marks a statement these scripts reproduced" (L22). The assembly scripts are in a Temp scratchpad directory outside the repository (L11); "Nothing under `C:/dev/primes` was modified" (L22).

### a. OBJECTS

- 5.a1 Cases and constants (L25-28): "Case κ ∈ {1, 19}. (A, B, c, B') = (28, 30, 29, 30) for κ = 1, and (10, 12, 11, 10) for κ = 19. L_1 = {±1, ±11} mod 30 and L_19 = {±7, ±13} mod 30. 'Lattice' means all residues mod h; 'units' means the nonzero residues."
- 5.a2 Derived machine, J(x) and its legs (L36, L357-359): "J(x) = (x² + c)/30 is an integer on L_κ, and its legs are 30J − 1 = x² + A and 30J + 1 = x² + B"; points "Columns x ∈ L_κ (x² ≡ 1 or 19 mod 30); gear version: primes in L_κ"; "For prime x, J(x) = J_x (the missed copy c_x)".
- 5.a3 Struck classes E_h, counts e_h (L40, L360-361): "h | (x²+A)(x²+B) = 900J² − 1 iff x mod h ∈ E_h = {±r_A, ±r_B} = J⁻¹{±30⁻¹}"; lattice class count |E_h|, unit count e_h.
- 5.a4 Striker states (L96, L362): "inert, A-only, B-only or both, by ((−A/h), (−B/h))".
- 5.a5 Pair count N(D) and pair polynomials (L49, L367-368).
- 5.a6 Missed copy (L376, L180): "c_g = copy ⌈(g²+1)/30⌉"; derived "Column x = g".
- 5.a7 Acting, revealed (L363-364): original "g² ≤ 30j + 1", derived "h ≤ x"; revealed "No acting striker; for j ≥ 1, both legs prime".
- 5.a8 Derived period and range (L83, L365-366): "The derived period is q#, and the derived range is x ∈ (√(q − A), √(q# − B)]."
- 5.a9 Dormancy set and row split (L382-384): "D_h^c = {r unit : ρ² < h − B, or (ρ even and ρ² < 2h − B')}"; "units = E_h ⊔ D_h ⊔ F_h. The 0-child holds only the gear h."
- 5.a10 Live row and λ(g) (L385-386): "h is live on g iff 7 ≤ h < g, e_h^{c(g)} > 0, and g mod h ∉ D_h. λ(g) is the maximum live row"; "d0(g) is the least even d ≥ 2 with (d+1)² ≥ 2g + 1 − B'. h* = max{h prime ≤ g − d0 : h non-inert}."
- 5.a11 Esc, Pull (L124-126, L387, L390): "Esc(q) = Pull(q) ∩ units"; "|Pull(q)| = 4∏(h − e_h − [κ = 1, h = 7])".
- 5.a12 Capped set (L388): "Cap(P) = {g > P : λ(g) ≤ P}".
- 5.a13 Doomed class (L141): "C ∈ Esc(P) is doomed iff no escaping descendant at any level P' ≥ P meets Cap(P')."
- 5.a14 Entering identity and κ (L135-137, L277, L389): "4(g² + B') = (d² + B')((d+2)² + B')"; "κ = (d² + A')/h = h + m − 2g".
- 5.a15 Hand-off, X(g), σ (L395): "g → g' holds iff g' ≤ X(g) = isqrt((g² + A)# − 41) ... Here σ(y) = min{q prime : q# ≥ y}."
- 5.a16 Serving interval, chain, RANGE (L158-160, L396-397): "A copy with legs (p, p+2) serves exactly the q in [σ(p+2), p)"; "chain(S) ⇔ S is infinite, p_0 + 2 ≤ 210, and p_{k+1} + 2 ≤ p_k#"; "RANGE ⇔ p_0 + 2 ≤ 210 and p_{k+1} + 2 ≤ p_k# on all revealed copies".
- 5.a17 W(g), Δ_i, H*(g), G (L398-401): "chain(G) ⇔ G meets W(g) = (g, X(g)] for every g ∈ G"; "Δ_i = θ(g_i² + A_i) − ln(g_{i+1}² + B_{i+1})"; "H*(g) = max{H : H# ≤ X(g) − g}"; "G = {n : n lies in a level-(n−1) escape class}".
- 5.a18 Regions, shelf start, head copies (L173, L438): "The regions [J_g, sh(g'))"; "sh(g') = ⌈(g'² − 1)/30⌉"; "the case-1 head copies (h² − 1)/30, whose upper leg is h²".
- 5.a19 Families S_1, S_stretch, S_region, SQ_unit, SQ_all (L181, L402-405), used in the implication lattice.
- 5.a20 Witness and binding machine (L184, L191): "Witnesses (least revealed copy with lower leg > q)"; "the 72 binding machines".
- 5.a21 Cell, field, comb (L409-411): "Cell: (g, n) = copy J_g + n − 1"; "Field: C_h = {(x, y) : x² + 30(y−1) ≡ −A or −B}"; "Comb: teeth {λ_h(g), λ_h(g) − t_h} + hZ, with m_h = min(t_h, h − t_h) ≥ (h − 1)/15".
- 5.a22 Stretch length, p1, abut table (L426-438): "l = min(p1, L), with L = sh(g') − J_g"; abut table s by g mod 30; "p1 = (k·g − leg)/30".
- 5.a23 Covered-run tables D_all, D_sq (L245-255).
- 5.a24 Killers at distance d (L442-447): "K(d) = ⊔_{A'} {h ≥ 7 prime : h | d² + A', (h + d)² ≡ s_{A'} mod 5}"; "K°(d) = {h ∈ K(d) : h ∤ d}. K*(d): h + d prime"; "Mirror: leg = (g − d)(g + d + κ)"; "S(D): branches (i)/(ii) of E7"; "H(w) = max_{D≤w} S(D) < (w² + 58)²/4"; ALL-KILLED(W) (L278); F30, F10 (L271).
- 5.a25 Forced pair, r_Y(j), orbit F (L451-455, L330-334): "Forced: j'² ≡ j² mod M_{max(q, sh(j'))}"; "F = {x : 25x² ≡ n² mod M_X}, with n = 5j + e and X = sh(j)".
- 5.a26 Exposure, V1, V2 (L337-339, L513, L558): "V1 (the orbit statement)"; "Exposure (0,2) gives exactly the range statement".
- 5.a27 Overloaded symbols (N4, L634-639): λ is "λ_h(x), the field level-set function" in angle D and "λ(g), the top live row" in angle B; sh is "sh(g'), a gear's shelf start" in D and C and "sh(j), the top acting gear of a copy" in F.

### b. EXACT LAWS (with stated status)

Angle A:
- 5.b1 A1 (L36-39): J integer on L_κ, strictly increasing; "The images of the two cases are disjoint ... PROVED. [Asm: x ≤ 2·10⁵, 0 repeated J.]"
- 5.b2 A2 (L40-42): "|E_h| = 2 + (−A/h) + (−B/h). It equals the unit count e_h except at (7,1)". "[Checked h = 7..3000.]" "[Asm: h ≤ 2000, 0 failures ... E^(1) ∩ E^(19) = ∅ on units for h ≤ 2000.]"
- 5.b3 A3 Separation law (L43-48): "(v − u)(v + u) ≡ τ_v − τ_u mod h"; "{0, ±2} for a same-case pair and ... {±16, ±18, ±20} for a cross-case pair". "[Checked lattice h ≤ 3000, and gear pairs ≤ 5000 (54,622 same-case, 19,664 cross-case). The cross-case offset is exactly ±18.]"
- 5.b4 A4 Leg rule (L49-54): N(D) formula; "exact except at (7,1) with D = 0"; "On the lattice it is exact everywhere"; "[Checked 2,375,252 cases, h ≤ 3000.]"
- 5.b5 A5 Type coincidences (L55-62): only for h | 4(4A − 1)(4B + 1); gear-level sets "exactly {11, 37} in case 1 and {7, 13} in case 19, at any D". "[Checked residues h ≤ 3000 and gears ≤ 20000.]"
- 5.b6 A6 Bridging (L63-64): "Twin gears share leg strikers only from {11, 29, 31} ... or from {13, 23, 37}". "[Asm: all twin gears ≤ 10⁶ ...]" (same content as E9, L294-295).
- 5.b7 A7 Acting in the coordinate x (L65-68): "h acts on x iff h ≤ x, and h = x never strikes." "[Checked 266,665 columns up to 10⁶.]"
- 5.b8 A8 Symmetry (L69-75): stabiliser {x → ±x} "for every non-inert striker except (29,1)"; "No stabiliser contains a translation." "[Checked h ≤ 3000.]"
- 5.b9 A9 (L76): "±1 is a struck class exactly at {29, 31} in case 1 and {11, 13} in case 19. [Asm: h ≤ 3000.]"
- 5.b10 A10 Joint classes (repaired) (L77-82): "PROVED by CRT. [Checked 420 residue cases and 112 raw full-period cases.]"
- 5.b11 A11 Derived period and range (L83-85): "Each nonzero survivor class occurs once." No status word.
- 5.b12 A12 Lattice hand-off (L86-89): "The chain condition is x_{i+1}² + B ≤ (x_i² + A)#. Only the sufficient direction is proved."
- 5.b13 A13 (L90-93): "One acting striker can strike the missed copies of three consecutive same-case gears", first incidences listed. "[Asm: gears < 20000.]"
- 5.b14 A14 (L94-100): cross-separation parametrisation "[Asm: algebraic check ...]"; classification by state; window thresholds "a striker h > W²/4 + B strikes at most 2 columns, and h > W⁴/4 + (A+B)W²/2 + 1 strikes at most 1", "[Refuter's rebuild to 3·10⁵.] [Asm: W = 2..8, h ≤ 4000, full periods 30h, 0 violations.]"

Angle B:
- 5.b15 B1 (L104-107): "D_h ∩ E_h = ∅, by a parity argument." "[Checked rows 7..3000; raw silence test h ≤ 400 (82,920 tests).]"
- 5.b16 B2 (L108-113): "Every striker of c_g is live, so no striker lies above λ(g). Hence c_g is revealed iff g mod 30∏_{7≤h≤λ(g)} h lies in Esc({7..λ(g)})"; "λ(g) = h* whenever h* > 2g/3; with B5(d) this covers every gear g ≥ 41." "[Checked full-definition λ for all 664,576 gears ≤ 10⁷.]" "Measured: min λ/g on [1000, 10⁷] is 0.9398 (at 1129); max (g − λ − d0) is 208 (at 1,469,893)."
- 5.b17 B3 (L114): "λ ≥ 7 for case-19 gears > 7, and λ ≥ 11 for case-1 gears > 11 ... PROVED."
- 5.b18 B4 (L115-116): "For every level-{7} escape class and every later non-inert row h, some prime gear g > h in the class is struck by h." "[Checked 360 pairs ...]"; infinitude "by Dirichlet, inherited from the brief".
- 5.b19 B5 repaired (L117-131): (a),(c) "for g ≥ 19, λ(g) ≤ g − d0(g) and d0 − 1 < g/3"; (d) "λ(g) > 2g/3 for every gear g ≥ 41. Hence Cap(P) ⊂ (P, max(37, 3P/2)] for every level P ≥ 7", proof pieces "the k = 1 lemma; full-definition λ for 41 ≤ g ≤ 10⁷; certified chains of non-inert primes ... on [6.6·10⁶, 1.26·10¹²]; and BMOR 2018 for g ≥ 1.2·10¹⁰"; (e) "at most one capped gear per class mod 30∏(7..P)"; (f) "Esc(q) = Pull(q) ∩ units"; "Proved span: P+ ≤ max Cap(P) ≤ max(37, 3P/2). The span ≈ √(2P)(1 + o(1)) is a measurement only."
- 5.b20 B6 (L132-134): "For g ∈ Cap(P) with g ≠ P+, P+ is silent on g, and g mod P+ = g − P+. [Checked P ≤ 10⁵.] [Asm: P ≤ 132,661, 0 strikes.]"
- 5.b21 B7 Entering law (L135-140): "Row λ(g) strikes c_g iff g − λ is an even root of x² ≡ −A' mod λ"; "Converse PROVED"; "[Checked ≤ 10⁷: 42 kills, 39 with κ = 2 ... and 3 with κ = 4 ...]".
- 5.b22 B8 (L141): doomed-class iff; "This iff stands."
- 5.b23 B9 (L142-145): "Every escape class at levels 7, 11, 13, 17 and 19, in both cases, holds a gear g > level whose c_g is revealed." Class counts listed; "The largest witness is 42,561,936,551."

Angle C:
- 5.b24 C1 (H1) (L149-157): four-way equivalence "(PROVED)"; "X is non-decreasing along the gears"; strict increase "PROVED when g is revealed; it is measured for g'² + A' ≤ 3·10⁸".
- 5.b25 C2 (H2) (L158-162): "RANGE ⇔ chain(T). PROVED. Measured for j ≤ 10⁷: |T| = 388,397, chain(T) holds, and the tightest ratio is 29/7 (at 29 → 59)."
- 5.b26 C3 (H3) (L163): "chain is upward-closed."
- 5.b27 C4 (H4) (L164-170): "If a hand-off is strong (g_{i+2} ≤ p_{i+1}), then Δ_{i+1} > Δ_i ... PROVED. Measured below 10⁷: 6,548 revealed gears and 6,547 hand-offs; all hold and all are strong."
- 5.b28 C5 (H5) (L171-172): "For every integer n ≥ 2, n ∈ G iff n lies in a level-(n−1) escape class. PROVED."
- 5.b29 C6 (H6) (L173-179): "The regions [J_g, sh(g')) do not overlap. They tile every j ≥ 2 except the case-1 head copies"; "chain(S_region) ⇔ RANGE"; tallies for j ≤ 10⁷.
- 5.b30 C7 (H7) (L180-183): "The gears acting on c_m = copy ⌈(m² + 1)/30⌉ are exactly the primes 7..m, for every m ≥ 0 except m = 6 and m = 10. PROVED. Forward arrows PROVED, with family bound m ≥ 7: chain(G) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE."
- 5.b31 C8 (H8 i) (L184-191): witness list; "Of the 72 binding machines, the witness is a missed copy only at q = 59 and q = 149. [Asm: q < 200.]"
- 5.b32 C9 (H8 ii) (L192-195): "measured for j ≤ 10⁷": chain(T − S_1), chain(T − stretch copies), chain(T − SQ) hold.
- 5.b33 C10 (H8 iii) (L196-197): "reduction (PARTIAL). RANGE ⇒ chain(G) is exactly chain(S_region) ⇒ chain(S_1). Position lemma PROVED".

Angle D:
- 5.b34 D1 Field (L201-209): "|C_h| = 2(h − 1)", row distribution, "[Checked h ≤ 211 raw.]"
- 5.b35 D2 Comb (L210-215): "Gaps alternate m_h and h − m_h. Three consecutive teeth span exactly h. Two teeth are D apart iff h | D(225D² − 1). There is at most 1 tooth per m_h consecutive cells and at most 2 per h cells. [Checked gears ≤ 12000: 7,558,134 strikes.]"
- 5.b36 D3 (L216-219): "Per striker, the tooth count lies between 2⌊l/h⌋ and 2⌈l/h⌉."
- 5.b37 D4 (L220): "Two strikers cover three consecutive cells only if 7 takes an adjacent pair or 29/31 takes the end cells ... No striker takes all three cells. PROVED."
- 5.b38 D5 Depth caps (L221-226): "W = ρ² + L + 30(n−1) = mh"; silence floors; "The top band h = g − d is silent." No status word.
- 5.b39 D6 Fold (L227-235): "A stretch is covered iff it is comb-covered iff it contains no twin copy"; abut rule; "[Checked all 5,761,452 gears ≤ 99,999,989.]"
- 5.b40 D7 (L236-238): "For every N and K, the statement 'every K consecutive gears include one with a revealed cell among its first N cells' is false (CRT + Shiu). For g ≥ 31, l(g) ≥ (g − 14)/15, with equality only for g ≡ 29 mod 30."
- 5.b41 D8 (L239-241): "Fixed finite striker sets (PROVED). No fixed finite set S of strikers forces a revealed cell at fixed depth." "The construction ran to N = 10 over all 5760 classes. The K gears being consecutive rests on Shiu."
- 5.b42 D9 (L242-244): "The fully covered stretches among gears 7..99,999,989 are exactly 17, 29, 37, 41 and 149 (l = 2, 1, 7, 5, 9). The only consecutive covered pair is {37, 41}, and there is no run of three."
- 5.b43 D10 (L245-256): covered-run tables for H = 7..y, y = 13..29; "In each case D_sq for the next gear's case is ≥ that gear's l: 4 ≥ 2, 6 ≥ 5, 10 ≥ 10, 14 ≥ 1, 22 ≥ 13."

Angle E:
- 5.b44 E1 (L260-265): "h kills c_{h+d} iff h ∈ K(d)"; "This restates A4.2. [Asm: 32,230 kills with g ≤ 10⁵, all in K(g − h).]"
- 5.b45 E2 (L266-269): "max K(d) ≤ (d² + 30)/2 ... This restates A4.2."
- 5.b46 E3 Distance law (L270-276): "(d+1)² ≥ 2g − 29 in case 1 and ≥ 2g − 9 in case 19 ... No killer lies in (g + 1 − √(2g − 29), g) ... This restates A4.5/A4.6. [Asm: kills with g ≤ 10⁵, 0 violations.]"
- 5.b47 E4 (L277): "κ = (d² + A')/h = h + m − 2g ... This restates A4.4."
- 5.b48 E5 (L278): "ALL-KILLED(W) iff every g ∈ W has a composite leg. The proof step is repaired".
- 5.b49 E6 repaired (L279-283): "K°(d) ∩ K°(d + D) ⊆ S(D)"; "[Checked 7,701,120 cases.]"
- 5.b50 E7 repaired (L284-288): two-branch criterion for a shared prime; "[Checked 14,923,808 residue cases.]"
- 5.b51 E8 Sharing law (L289-293): "Every shared prime factor ≥ 7 of the legs of two gears D apart lies in S(D)"; "Privacy: a prime above H(w) divides a leg of at most one gear in any window of width w"; "[Checked consecutive gear pairs ≤ 10⁷: 206,715 shared primes, 0 outside S(D).]"
- 5.b52 E9 (L294-295): twin gears' shared killers; "7 never occurs. [Asm: twin gears ≤ 10⁶.]"
- 5.b53 E10 H values (L296-310): table H(2) = 37 up to H(154) = 140,873,041.
- 5.b54 E11 (L311): "Gears ≡ 301 mod 330 are case 1 with 11 | g² + 28. By Shiu there are arbitrarily long runs of consecutive gears whose missed copies are all killed."
- 5.b55 E12 (L312): "The hand-off equivalence is restated ... with intervals (g_i, G_i]. This is LOCATING."
- 5.b56 E13 (L313): "Table A4.2 is K*(d), not K(d)."

Angle F:
- 5.b57 F1 Tie identities (L317-321): "(30x−1)(30x+1) − (30y−1)(30y+1) = 900(x² − y²)"; "(30x−1)(30x+1) − (6n−1)(6n+1) = 36(25x² − n²)". "[Asm: identities checked.]"
- 5.b58 F2 (L322): "M_X ≥ X'⁴ for X ≥ 19 ..., and this fails at X = 17."
- 5.b59 F3 (L323-324): "Forced pairs never go upward: forced ⇒ j' < j. PROVED."
- 5.b60 F4 Preservation (L325): "On a forced pair, REV(j) ⇒ REV(j'). [Checked q = 7..23: 0 violations.]" Measured.
- 5.b61 F5 Criterion (L326): "A pair is forced iff P(q, sh(j')] | ab".
- 5.b62 F6 Reach (L327-329): "P(q, sh(j')] ≤ ab < M_q. A source with j² < M_q has no forced target. There is at most one forced target per shelf and one in the window."
- 5.b63 F7 Orbit repaired (L330-336): "|F| = 2^(k − w)"; "The machine orbit is one of these orbits, and is all of F iff X = q."
- 5.b64 F8 Measurement (L337): "Every window exposure has a revealed orbit copy in the range for q ∈ [7, 61]; this is exact. For q = 67..113 the witnesses are BPSW-probable."
- 5.b65 F9 (L338): "Exposures (0,2), (0,3) and (1,2) have M = 1. Exposure (0,2) gives exactly the range statement."
- 5.b66 F10 (L339): "The orbit statement is equivalent to the fibre chain from q_e = max(7, sh(j)), with 30y⁺ + 1 ≤ (30y − 1)#. This is an equivalence, not a claim."
- 5.b67 F11 (L340-343): the nine exposure-to-own-fibre forced ties; "The list is complete for j ≤ 300, and every target is revealed. Tied pairs lie only on copies {1, 2, 5, 6, 8, 9, 14, 27}. Transfers land on {1, 2, 5, 6, 8, 9}; the last is at q = 263."
- 5.b68 F12 (L344-347): "(a) For j ≥ 12, every fibre copy lies above its column: 5x > n. (b) An untied acting gear lies in (X, sh(x)]."

Other:
- 5.b69 Implication lattice (L403-405): "forward arrows only": "chain(S_1) = chain(G) ⇒ chain(S_{≤N}), chain(S_stretch) ⇒ chain(S_region) ⇔ RANGE; chain(S_1) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE." N3 (L628-633): "This record counts only the forward arrows as proved."

### c. UNEXPLAINED REGULARITIES

- 5.c1 (L142-145) B9: every escape class at levels 7..19 in both cases holds a gear whose c_g is revealed (class counts up to 362880+114688); no mechanism; level 23 "not run" (L570).
- 5.c2 (L161, L165) chain(T) holds for j ≤ 10⁷ with tightest ratio 29/7; "6,547 hand-offs; all hold and all are strong."
- 5.c3 (L242-244, L176) The fully covered stretches among gears to 99,999,989 "are exactly 17, 29, 37, 41 and 149"; "there is no run of three". Open question at L545-547.
- 5.c4 (L256) "In each case D_sq for the next gear's case is ≥ that gear's l: 4 ≥ 2, 6 ≥ 5, 10 ≥ 10, 14 ≥ 1, 22 ≥ 13." Five cases, 0 exceptions; open question at L546.
- 5.c5 (L139, L533) Entering kills: "42 kills, 39 with κ = 2 ... and 3 with κ = 4: 23→31 (leg 28), 67→83 (leg 12), 199→227 (leg 12)"; "Only g = 31, 83 and 227 occur up to 10⁷."
- 5.c6 (L131) "The span ≈ √(2P)(1 + o(1)) is a measurement only. Decade maxima of (maxCap − P)/√(2P) are 2.387, 2.018, 1.709, 1.378, 1.223, 1.122".
- 5.c7 (L113) "min λ/g on [1000, 10⁷] is 0.9398 (at 1129); max (g − λ − d0) is 208 (at 1,469,893)."
- 5.c8 (L325) F4: "On a forced pair, REV(j) ⇒ REV(j'). [Checked q = 7..23: 0 violations.]" No proof or mechanism is stated.
- 5.c9 (L337) F8: every window exposure has a revealed orbit copy in the range for q ∈ [7, 61] (exact) and q = 67..113 (BPSW-probable); V1 "not proved" (L558).
- 5.c10 (L341-343) F11: nine forced ties, "every target is revealed"; tied pairs only on copies {1, 2, 5, 6, 8, 9, 14, 27}; transfers "the last is at q = 263".
- 5.c11 (L191) "Of the 72 binding machines, the witness is a missed copy only at q = 59 and q = 149."
- 5.c12 (L177) "l ≥ 3 for g ∈ [31, 20000]."
- 5.c13 (L273-274) "F30 up to 10⁶: d = 2, 26, 362, 392, 752, 1166. F10 up to 10⁶: 11 instances, all with d ≡ 4 or 24 mod 30."
- 5.c14 (L193-195) chain(T − S_1), chain(T − stretch copies), chain(T − SQ), chain(T − (S_1 ∪ stretch ∪ SQ)) all hold for j ≤ 10⁷.
- 5.c15 (L513-517, L562) V2's failure at q = 19, n = 33: "All 16 copies are in the range and none is revealed"; open item "A structural reason for the q = 19 V2 failure."
- 5.c16 (L525) Bridging at distance D ≥ 4: "the observed sets up to 2·10⁵ are proper subsets" of the predicted ones.
- 5.c17 (L166-168) "Δ_0 = 43.9908. First five budgets: 10.238%, 3.949%, 5.388%, 0.146%, 0.117%. Maximum ratio 79/13. Maximum gap 14,160".

### d. OWNER'S WORDS

None quoted. The document refers to "the brief" (L42 "The e-table for 7..61 matches the brief"; L86 "restatement of the brief"; L115 "by Dirichlet, inherited from the brief"; L377 "Hand-off (brief)"; L510 "The brief's K(8) is {19, 23}, while table A4.2 has {23}") without quoting an instruction, idea or prediction of the human. Section 6's heading "Locating and counting residue in what stands" (L578) applies a sorting rule whose source is not stated in this document.

### e. CLOSINGS

Section 3, "Statements refuted, with instances" (all class (i) unless noted):
- 5.e1 (L462) "Cross-case identity. 30ΔJ = v² − u² across cases is refuted. At h = 37, u = 3 (case 1), v = 5 (case 19): 30ΔJ ≡ 35 but v² − u² = 16. It fails on all 3200 cross-case ordered pairs."
- 5.e2 (L463-466) "Gear-level sentence of (6). The worker's set {7} for case 19 and the explanation 'not a case-19 distance' are refuted. Instance (17, 103), D = 86 ... The set {7} came from the cut D < 2h."
- 5.e3 (L467-469) "Original clauses of (15)": product clause "fails on the lattice at (7,1) pairs, e.g. (7,13) has 2 joint classes"; split clause fails on units at (7,1) pairs.
- 5.e4 (L470) "N(D) with e_h read as the lattice count. Fails at (7,1), D = 0 (N = 1, formula 2)."
- 5.e5 (L471) "(17). The statement text is not in the input. It is refuted by the incidences in A13."
- 5.e6 (L472, L66) "(16)'s last sentence (complete periods of the smaller striker sets 7..y) is struck. (9)'s 'only in the derived machine' is withdrawn." The withdrawal is by A7 (L65-66); class (ii). No instance is given for the struck sentence of (16); class (v).
- 5.e7 (L475) "(10) conclusion refuted ... At q = 13, c_7 = (59, 61) has λ = 0, c_11 = (149, 151) has λ = 0, and c_13 = (179, 181) has λ = 7."
- 5.e8 (L476-478, L593) "(10) core (capped-strip reduction) refuted. Cap(13) = {17, 23} and neither is revealed: 299 = 13·23, 301 = 7·43, 539 = 7²·11. It fails at 50,139 of the 148,930 prime levels in [7, 2·10⁶]." Section 6: "The one reduction to the capped strip, (10) core, is refuted."
- 5.e9 (L479) "(4) refuted by 360 struck pairs (see B4)."
- 5.e10 (L480-482, L484) "(5)(b) at g = 7: pred 5 is not a level"; "Original (5)(f) class identity. At q = 7, case 19: Pull has 12 classes, Esc has 8"; "(7) wording ... is corrected"; "664,575 gears is corrected to 664,576".
- 5.e11 (L483) "Remark struck. (8)'s closing remark 'cannot be decided at any finite level' is unproved and struck." A closing sentence removed for being unproved; no instance. Class (v).
- 5.e12 (L487) "H5 literal at n = 1. 1 is a case-1 residue, and c_1 = copy 1 is revealed, but 1 is not a gear."
- 5.e13 (L488-491) "Heredity of chain. {c_7} ∪ {c_g : g ≥ 43,849,311,221} leaves machine 59 unserved."
- 5.e14 (L492-495) H6 tallies corrected; "H7 with family bound m ≥ 16. chain(SQ) fails at q = 7, because the smallest upper leg is 271 > 210"; "H8(i) 'first time at q = 179'. Fails at q = 7"; "H8(ii) with SQ over all m ≥ 0 or all units m ≥ 1. q = 7 is left unserved."
- 5.e15 (L498) "Premise of (3). 'At most two teeth per stretch unless 7, 29, 31' is refuted at g = 43: striker 11 takes n = 1, 9, 12".
- 5.e16 (L499-500, L236-241) "(7) last sentence as originally worded is false; it is replaced by D8"; "Fixed-depth statement. 'Every K consecutive gears include one with a revealed cell among the first N' is false for every N and K." Class (ii): D7/D8, "CRT + Shiu", with "The K gears being consecutive rests on Shiu" (L241) and "Imported: D7 and D8 import Shiu" (L604).
- 5.e17 (L503-506) "Literal (6) K(d) ∩ K(d + D) ⊆ S(D) is refuted by (d, D) = (14, 2) ... Every failure is h = 7 with shift 28".
- 5.e18 (L507-510) "Literal summary piece 5 is refuted by 11 and 151 with D = 140, a = b = 30, p = 7"; "Proof step 'a composite leg is < (g+1)²' is false at g = 11 (151 > 144)"; row-by-row reading "fails exactly on the revealed gears ≤ H(w), e.g. {7, 11} at w = 4"; "The brief's K(8) is {19, 23}, while table A4.2 has {23}. The table is K*."
- 5.e19 (L513-517) "V2. Refuted at q = 19, n = 33 (exposure (6,3), legs 197 and 199) ... All 16 copies are in the range and none is revealed."
- 5.e20 (L518) "(7)(ii) literal (k counted over gears ≥ 5) is off by a factor of 2. Instance (2,2)".

Section 6, sorting of what stands (no refuting instance; a statement is filed under a word):
- 5.e21 (L312, L607) "E12 ... This is LOCATING"; "E8's privacy and H(w) are located only through E12." Class (iii), the repo's own label.
- 5.e22 (L339, L614) F10 "This is an equivalence, not a claim"; "the chain condition, which has the same shape as the Path A hand-off". Class (iii).
- 5.e23 (L596-598) "H1 and H3(iii) restate the target as 'the next revealed gear lies in (g, X(g)]'"; "Size measures: Δ and the budgets (θ); the monotone-Δ theorem, which is exact but a size-of-slack statement; and H*(g)." Class (iii) for the restatement, (iv) for the size measures.
- 5.e24 (L586-593) "Counting: B5(d) rests on BMOR 2018, an explicit prime-counting estimate in arithmetic progressions"; "these are height bounds on the capped set, not on a revealed copy". Class (iv) and (iii) (outside result named).
- 5.e25 (L603-604, L608-609) "Near-locating: D10 (D_all/D_sq, Jacobsthal-type, class level)"; "E11 rests on Shiu"; "Re-derivation: E1–E5 restate A4.2, A4.4, A4.5/A4.6 and 'revealed iff both legs prime'." Class (iii).
- 5.e26 (L618) Orbit sizes: "They are structural, not densities, and are not used for existence." Filed under "Counted".

### f. LOOSE ENDS

Section 4, "Not established (open questions)" (L522-562):
- 5.f1 (L525) "Does each predicted bridging striker occur on some gear pair at distance D? For D ≥ 4, the observed sets up to 2·10⁵ are proper subsets."
- 5.f2 (L526) "Which rational residues u/v are open under every striker? This is an S-unit search on (u² + Av²)(u² + Bv²), not run."
- 5.f3 (L527) "The converse direction of the lattice chain. Do revealed composite columns shorten any hand-off? Not measured."
- 5.f4 (L528) "A derived counterpart of the lap-machine centre." (Also L358: "No derived lap-machine centre was built".)
- 5.f5 (L529) "The distribution of fold half-separations."
- 5.f6 (L530) "Consequences (1)–(3) of item (9): their text is not on disk."
- 5.f7 (L533) "Are the κ = 4 entering kills finite? Only g = 31, 83 and 227 occur up to 10⁷."
- 5.f8 (L534) "Is Cap(q) ∩ Esc(q) = ∅ at infinitely many q?"
- 5.f9 (L535) "Is any escape class doomed? No structural statement decides it."
- 5.f10 (L538) "RANGE ⇒ chain(G), equivalently chain(S_region) ⇒ chain(S_1)."
- 5.f11 (L539) "The reverse arrows chain(S_region) ⇒ chain(S_stretch) ⇒ chain(S_1), and chain(SQ) ⇒ chain(G)."
- 5.f12 (L540) "A property weaker than the hand-off that still implies it."
- 5.f13 (L541) "Strict increase of X at every consecutive gear pair."
- 5.f14 (L542, L170) "A primality certificate for g* and its 71-digit legs"; "g* itself is BPSW-probable only".
- 5.f15 (L545) "Full covering of three or more consecutive gears beyond 10⁸."
- 5.f16 (L546) "Is D_sq(primes < g) ≥ l(g) for all g > 31?"
- 5.f17 (L547) "Are only finitely many stretches fully covered?"
- 5.f18 (L548) "A version of D8 with N growing with g."
- 5.f19 (L549) "The whole-stretch S-free variant."
- 5.f20 (L552) "ALL-KILLED on the intervals (g_i, G_i]."
- 5.f21 (L553) "Is K(d) empty for infinitely many d?"
- 5.f22 (L554) "Are F30 and F10 infinite?"
- 5.f23 (L555) "Is each realizable member of S(D) realized infinitely often? For example, 21841 (D = 16) and 128521 (D = 26) are not realized below 10⁶."
- 5.f24 (L558) "V1 (the orbit statement): not proved."
- 5.f25 (L559) "V2 beyond q = 113."
- 5.f26 (L560) "Control of the untied gears (X, sh(x)]."
- 5.f27 (L561) "Fibre chains other than via the range statement."
- 5.f28 (L562) "A structural reason for the q = 19 V2 failure."

Section 5, computations not finished or not run (L566-574):
- 5.f29 (L569) "all-pairs forced enumeration for q ≥ 29 was not run; M_29 is too large for the array method. Above-window pairs were checked only for q = 11..53. The V1 witnesses for q ≥ 67 are BPSW-probable and were not rerun."
- 5.f30 (L570) "level-23 witnesses were not run. That is 8,825,600 classes, estimated at about 60 CPU-minutes".
- 5.f31 (L571) "the S-unit search and the gear-level bridging converse were not run."
- 5.f32 (L572) "D_sq at y = 31 was not computed (the period exceeds 6·10⁹). Consecutiveness in D8 cannot be computed at those moduli."

Input gaps noted by the assembler:
- 5.f33 (L94, L471, L642) "Their numbered texts are not in the assembly input" (items (4), (7), (10), (11)); "(17). The statement text is not in the input."
- 5.f34 (N3, L628-633) "H7's adjudicated text closes a cycle, '… ⇒ RANGE ⇒ chain(G)', citing the hand-off equivalence", while three other places record RANGE ⇒ chain(G) as open; "This record counts only the forward arrows as proved."
- 5.f35 (L11) The six assembly scripts are in a Temp scratchpad directory, not under the repository.

### g. CONSTRUCTION ARGUMENTS

- 5.g1 (L38) "The images of the two cases are disjoint, because (y − x)(y + x) = 18 has no factorisation into two factors of equal parity. PROVED." Complete.
- 5.g2 (L65-66) "For prime h ≥ 7 and lattice x ≥ 7, h acts on x iff h ≤ x, and h = x never strikes. This is exactly h² ≤ 30J(x) + 1. Any statement about acting and striking on columns x is a statement about copies J(x)." Stopped at L66: "'Only in the derived machine' is withdrawn."
- 5.g3 (L97-100) Window thresholds: "D is even; a fold needs h ≤ (D² + 4B)/4; a cross needs h ≤ quartic/4; three struck columns contain a same-leg pair." Stops at the statement (≤ 2 or ≤ 1 struck columns per W-span).
- 5.g4 (L108-109) "Every striker of c_g is live, so no striker lies above λ(g). Hence c_g is revealed iff g mod 30∏_{7≤h≤λ(g)} h lies in Esc({7..λ(g)})." Stopped at L476-477 and L593: "(10) core (capped-strip reduction) refuted"; L587: "these are height bounds on the capped set, not on a revealed copy".
- 5.g5 (L120-121) "λ(g) > 2g/3 for every gear g ≥ 41. Hence Cap(P) ⊂ (P, max(37, 3P/2)] for every level P ≥ 7". Stopped at L131: "The span ≈ √(2P)(1 + o(1)) is a measurement only."
- 5.g6 (L123, L129) "(e): there is at most one capped gear per class mod 30∏(7..P)"; "Range clause: g ∈ Cap(q) implies q < g² + A and g² + B ≤ q#." Stand; filed as locating at L588-590.
- 5.g7 (L135-138) Entering law: "g² + B' = h·((d+2)² + B')/2, from 4(g² + B') = (d² + B')((d+2)² + B'). Converse PROVED". Stopped at the open question L533 (κ = 4 kills).
- 5.g8 (L158-160) "A copy with legs (p, p+2) serves exactly the q in [σ(p+2), p) ... RANGE ⇔ chain(T). PROVED." Stopped at L161: chain(T) is "Measured for j ≤ 10⁷".
- 5.g9 (L164) "If a hand-off is strong (g_{i+2} ≤ p_{i+1}), then Δ_{i+1} > Δ_i ... PROVED." Stopped at L598: "exact but a size-of-slack statement".
- 5.g10 (L180-181) "The gears acting on c_m ... are exactly the primes 7..m ... Forward arrows PROVED ...: chain(G) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE." Stopped at L196 and L538-539: the reverse arrows are open.
- 5.g11 (L173-175) "The regions [J_g, sh(g')) do not overlap. They tile every j ≥ 2 except the case-1 head copies ... Every revealed j ≥ 2 lies in the region of its top acting gear ... chain(S_region) ⇔ RANGE." Stopped at L196: "RANGE ⇒ chain(G) is exactly chain(S_region) ⇒ chain(S_1)" (PARTIAL).
- 5.g12 (L210-216) Comb: "Gaps alternate m_h and h − m_h. Three consecutive teeth span exactly h ... at most 1 tooth per m_h consecutive cells and at most 2 per h cells"; "the tooth count lies between 2⌊l/h⌋ and 2⌈l/h⌉". Stand as checked.
- 5.g13 (L220) "Two strikers cover three consecutive cells only if 7 takes an adjacent pair or 29/31 takes the end cells; otherwise three distinct strikers are needed. No striker takes all three cells. PROVED."
- 5.g14 (L224-226) "Silence floors: h − B for every k, and 2h − B'_n when k is odd ... The top band h = g − d is silent."
- 5.g15 (L229) "A stretch is covered iff it is comb-covered iff it contains no twin copy."
- 5.g16 (L236-241) "No fixed finite set S of strikers forces a revealed cell at fixed depth. For any unit class a mod P_S = 30∏S, and any N and K, there are K consecutive gears ≡ a with l ≥ N and every cell n ≤ N struck by a prime below the gear." Stopped at L241 ("The K gears being consecutive rests on Shiu") and L548 (open: "A version of D8 with N growing with g").
- 5.g17 (L270-272) "No killer lies in (g + 1 − √(2g − 29), g)." Filed at L609 as a restatement of A4.5/A4.6.
- 5.g18 (L289-292) "Privacy: a prime above H(w) divides a leg of at most one gear in any window of width w." Stopped at L607: "E8's privacy and H(w) are located only through E12."
- 5.g19 (L311) "Gears ≡ 301 mod 330 are case 1 with 11 | g² + 28. By Shiu there are arbitrarily long runs of consecutive gears whose missed copies are all killed."
- 5.g20 (L323, L327-329) "Forced pairs never go upward: forced ⇒ j' < j. PROVED."; "A source with j² < M_q has no forced target. There is at most one forced target per shelf and one in the window." Filed as locating (L613).
- 5.g21 (L330-336) "Over machine q, F splits into ∏_{X<g≤q}(g+1)/2 orbits, of which ∏_{X<g≤q}(g−1)/2 are survivor orbits. The machine orbit is one of these orbits, and is all of F iff X = q." Stopped at L558 ("V1 (the orbit statement): not proved") and L618 ("not used for existence").
- 5.g22 (L339) "The orbit statement is equivalent to the fibre chain from q_e = max(7, sh(j)), with 30y⁺ + 1 ≤ (30y − 1)#." Stopped in the same line: "This is an equivalence, not a claim."

---

## 6. research/proof/distortion_method.md (lines 1-634 read)

Header of the document: "The distortion method on the machine", "LITERATURE-AND-CONSTRUCTION lane, round 51. Parent: `research/proof/the_wall.md` section 5e" (L1-3). "Scripts in `research/anchor235/r51/` (prefix `dm_`); result outputs, untracked, in `research/anchor235/r51/results/`. Every number this document relies on is written here." (L15-16). The document quotes three outside papers and a survey (section 2, L111-215; prior-art table L583-592); this report lists what the document writes about them and adds nothing.

### a. OBJECTS

- 6.a1 The machine as a residue system C_M (L221-225): "The machine `M = {5..q}`: for each prime `5 <= g <= q`, the two classes `+-6^{-1} (mod g)` of the column index. In covering-system language it is a residue system `C_M` with `pi(q) - 2` distinct PRIME moduli, each of multiplicity **2**, the two classes at the fixed separation `d_g = 2 * 6^{-1} = 3^{-1} (mod g)`. The target is an INTERVAL of `W(q) = (q'^2 - 1)/6` columns, not `Z`."
- 6.a2 Fibre and alpha_i (L19-21, L145-148, L267): "`alpha_i(x)` is the proportion of the fibre over `x` (the class of `x` mod the product of the gears already processed) that gear `i` strikes"; in the paper's notation "the **fibre** `F(x) = {(x, y) : y in Z_{p_i^{gamma_i}}}` over a point `x in Z_{Q_{i-1}}`".
- 6.a3 Moments (L149): "`M_i^(1) := E_{i-1}[alpha_i(x)]`, `M_i^(2) := E_{i-1}[alpha_i(x)^2]`".
- 6.a4 Reweighted measures, distortion, nu (L150-155): "`P_i`, defined fibre by fibre"; "the **distortion** (eq. 12) `Delta_i(x) := max{0, log(P_i(x)/P_0(x))}`"; "`nu(d) = prod_{p_j | d} 1/(1 - delta_j)`".
- 6.a5 eta and the core inequality (CI) (L19, L136, L266): "`eta := sum_i E[alpha_i^2] < 1`"; "**(CI)** `eta = sum_i E_{i-1}[ alpha_i(x)^2 ] < 1`".
- 6.a6 eta_Z(q) (L274): "eta_Z(q) = sum_{5 <= g <= q} 4/g^2 -> 4 * sum_{p >= 5} 1/p^2 = 0.364545".
- 6.a7 eta_I, uniform and survivors (L326-329, L344): "`M^(1)` and `M^(2)` are computed exactly by partitioning the window's columns into their classes mod `Q_{<g}` and averaging the fibre proportions; `M2_surv` is the same under the uniform measure on the columns still open after the smaller gears (the method's `P_{i-1}` lies between the two)".
- 6.a8 Fibre size (L297): "`m_i = L/Q_{i-1}` the fibre size".
- 6.a9 Collapsed gear (L26-28, L283-286, L339): a gear `i` with `Q_{i-1} >= L`, at which "each fibre holds ONE column, `alpha_i` is `0/1`-valued".
- 6.a10 L*(q) (L363-366): "`L*(q)` is the least `L` with the rigorous form of (CI) below 1 (section 4.1's upper envelope, which grants the method every benefit short of falsehood) ... `L*` is the SHORTEST interval about which the localised method can say anything at all."
- 6.a11 Cut gear (L377-379): "`L*(q)` is the primorial of the cut gear: the method needs the interval to be as long as the product of all the gears BELOW the point where the tail capacity `sum_{g > cut} 2/g` drops under `1 - head`."
- 6.a12 Head and tail of the budget (L356-357): "The head (four or five gears) contributes about `0.30`; everything else contributes its full capacity `2/g`".
- 6.a13 Gain factor (L305-307, L542): "The gain of the second moment over the first is the factor `min(1, 2/m)`"; "the gain factor is `min(1, 2 Q_{<g}/L)` per gear".
- 6.a14 naive-1 and naive-2 (L399-410): naive-1 "`openings >= L prod(1-2/g) - 2 * (#gears)`"; naive-2 "Legendre's inclusion-exclusion over the `3^n` pairs `(d, class-choice)` with `|rho_d| < 1`. It needs `L >= (3^n - 1)/prod(1-2/g)`".
- 6.a15 A(K) and the open lemma (L432-434): "`A(K)` = the longest run of consecutive columns that `K` primes `>= 5`, each with two classes at its own fixed separation and any phase, can block; exact to `K = 12` (`arc_multiset.md` R1) and the open lemma is `A(K) < (p_{K+1}^2 - 1)/6`."
- 6.a16 L*max(K) (L450-453): "Take the `K` smallest gears (the worst `K`-set for the budget ...), and compute `L*max(K)`, the shortest interval the localised (CI) can rule out."
- 6.a17 L*avg(K) (L490-492): the threshold when "one localises with the AVERAGE first moments (every gear strikes its average share `2/g`, teeth independent within a fibre)".
- 6.a18 H(r) (L437-438): "the ONE-class function `H(r) = max_{omega(n)=r} j(n)`".
- 6.a19 Capacity budget (L29-30, L276-277, L294-295): "the union bound `sum 2/g`, which is face A's dead capacity budget A2 and passes 1 at four gears".
- 6.a20 FFKPY's objects as quoted (L176-180): "a **residue system** `C` is a finite MULTISET of pairs `(n, r)`"; "`delta(C)` is the density of the uncovered set `R(C)`; `alpha(C) = prod_j (1 - 1/n_j)`; `beta(C) = sum_{i<j, gcd(n_i,n_j) > 1} 1/(n_i n_j)`".
- 6.a21 Hough's objects as quoted (L167-172): "reweighted measures `mu_i` (uniform on good fibres), \"bias statistics\" `beta_k(i)` ...", condition (C0).
- 6.a22 Verification key (L113-115): "`[READ]` = read the paper's own text ... this round; `[SECONDARY]` = reported by a source I read; `[PROJECT]` = already on the project record, cited not re-derived."
- 6.a23 The three outcomes of the brief (L12-13): "(a) a localised distortion inequality below `q^2/6`, (b) above `q^2/6` but polynomial, or (c) density only, no localisation without a sieve-type input."

### b. EXACT LAWS (with stated status)

- 6.b1 Collapse lemma (L282-289; table L628 "proof, not a check | proved, one line"): "If `Q_{i-1} >= L` then every fibre of `I` (a class mod `Q_{i-1}`) contains at most one column, so `alpha_i` is `{0,1}`-valued, so `alpha_i^2 = alpha_i`, so `M_i^(2) = M_i^(1)` and `min{M_i^(1), M_i^(2)/(4 delta(1-delta))} = M_i^(1)` for EVERY `delta in [0,1/2]`." "The lemma is phase-free, measure-free and machine-free" (L291).
- 6.b2 `eta_Z < 0.36455` (L21-22, L274; table L629 "every set of primes `>= 5` | proof (`sum_{p>=5} p^{-2} = 0.091136`) | exact").
- 6.b3 Reduction of the hypothesis to (CI) (L261-270): "each term is minimised at `delta_i = 1/2`, where it equals `M_i^(2)`"; "The `delta_i` only trade against the density conclusion ...; they do not help the hypothesis." Argued in the text.
- 6.b4 Term envelope (L297-305): "each term of (CI) lies in [ 4/g^2 , min(1, 2/m) * min(1, 2/g + 2/L) ], m = max(1, L/Q_{<g})", "which is `4/g^2` when `m >= g` ... and `2/g + 2/L` when `m = 1` (full collapse)". Argued in the text (two-teeth bound, Cauchy-Schwarz).
- 6.b5 Budget over the period (table L313-317, "Exact"): `sum 2/g` = 1.7283, 1.9390, 2.2314, 2.5268; `eta_Z` = 0.3516, 0.3573, 0.3616, 0.3635; exact density against the Thm 3.1 bound "9,367x", "31,112x", "158,032x", "786,128x" at q = 59, 97, 199, 499. "**Theorem 3.1 applies to the machine as it stands and proves that the machine does not cover `Z`** - by an argument that is not the CRT." (L319-320).
- 6.b6 Budget on the real window (tables L332-353; table L630 "`q = 59, 97, 199, 499` | 8 evaluations | exact"): `eta_I` uniform 1.0740, 1.2241, 1.4693, 1.7068; survivors 1.0147, 1.1839, 1.4773, 1.7414; first collapsed gear 17, 17, 19, 19. "**The budget is above 1 at every machine, at the window's own length, with the real teeth.**" (L355).
- 6.b7 L*(q) (table L368-373): 1.0671e+04, 4.0753e+06, 1.2542e+14, 1.9338e+30, 9.3348e+52 at q = 59, 97, 199, 499, 997 against W = 610, 1684, 7387, 42085, 169514; cut gear 13, 19, 41, 79, 137. Form (L382): "L*(q) = exp( (1 + o(1)) * theta(q^{0.728}) )"; table L634: "`ln(cut gear)/ln q` rising to `0.728` | ... | 5 | measured `0.629, 0.644, 0.702, 0.703, 0.713`".
- 6.b8 Naive localisations (table L393-397): naive-1 L = 210.9, 400.4, 1028.3, 2923.2; naive-2 L = 1.0087e+08, 8.1941e+11, 1.1508e+22, 3.7035e+45. "The distortion method sits strictly between the two" (L411).
- 6.b9 Validity gate (L478-481; table L631 "`K = 1..12` | 12 | exact"): "**`L*max >= A(K)` at every `K <= 12`**".
- 6.b10 The localised budget on the open lemma (L482-485; table L633 "`K = 1..10` | 10 | exact; fails at `K = 11` (`632.9 > 308`)"): "**The localised budget proves the open lemma `A(K) < (p_{K+1}^2 - 1)/6` for every `K <= 10`, and fails from `K = 11`.**" Stated at L452-453 as: "If a localised Theorem 3.1 is valid, then `A(K) <= L*max(K)`."
- 6.b11 Average localisation is false (L490-494; table L632 "`K = 1..11` | 11 | exact, refuting instance `A(7) = 37 > 9.30`").
- 6.b12 FFKPY Lemma 2.1 on the machine (L98, L233): "`beta(C_M) = 0` (the moduli are pairwise coprime), so the lemma reduces to `delta >= alpha`, and for prime moduli with two classes each the CRT makes `delta = prod(1 - 2/g)` exactly. The lemma is the CRT".
- 6.b13 Exact density over the period (L60-61, L242-245): "the uncovered density is EXACTLY `prod_{5<=g<=q} (1 - 2/g)`"; at q = 499 "`6.36e-2` ... the expected number of openings in the window is `W * prod(1-2/g) = 42085 * 0.0636 = 2678`".
- 6.b14 Tail capacity (L357-359): "`sum_{g >= 17} 2/g` alone is `0.707, 0.918, 1.210, 1.505`. The excess over 1 grows like `2 log log q`: `1.07, 1.22, 1.47, 1.71`." Four machines.
- 6.b15 Stevens bound against A(r) (table L440-444): ratio 2.18e+01, 6.90e+04, 4.61e+10, 9.50e+14 at r = 2, 4, 8, 12, with A(r) = 5, 16, 45, 115.
- 6.b16 A(K) ladder as carried in the table (L456-467): A(1..12) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88, 101, 115 ("exact to `K = 12` (`arc_multiset.md` R1)", L433-434); "`F({5..59}) = 161` is the certified record ladder" (L375).
- 6.b17 Applicability of the quoted theorems to the machine (table L227-236): BBMST Thm 1.1 "no"; Thm 1.2, 1.4 "vacuously"; Thm 3.1 "YES"; Hough "no"; FFKPY Lemma 2.1 "YES, and it is an identity"; FFKPY Thms 2, 3, 4 "no"; Thm 7 "no"; FKMPT Remark 7 "names the system".
- 6.b18 Quoted outside statements with their verification marks (L119-139, L163-165, L182-194): BBMST Thm 1.1, 1.2, 1.4, 3.1 `[READ]`; Hough Thm 1 "`[READ abstract]` + `[SECONDARY]`"; FFKPY Lemma 2.1, Thm 2, 3, 4, 7 `[READ]`; the 616,000 minimum-modulus bound `[SECONDARY]` (L157-159).
- 6.b19 Scorecard (L94-101): E1 "HALF REFUTED"; E2 "CONFIRMED, and priced"; E3 "CONFIRMED"; E4 "CONFIRMED, and made exact"; E5 "CONFIRMED"; E6 "CONFIRMED both halves".

### c. UNEXPLAINED REGULARITIES

- 6.c1 (table L349-353) `eta_I` under the survivor measure is below the uniform value at q = 59 and 97 (1.0147 against 1.0740; 1.1839 against 1.2241) and above it at q = 199 and 499 (1.4773 against 1.4693; 1.7414 against 1.7068). The change of order is in the table and is not remarked on.
- 6.c2 (L478-479) In the validity gate the envelope is at or within a fraction of a column of the exact ladder at K = 1, 2, 4 ("`2 >= 2`, `5.03 >= 5` ... `16.06 >= 16`") and far above it elsewhere ("`633 >= 101`"). Not remarked on.
- 6.c3 (table L456-458) `L*avg` = 1.00e0 at K = 1, 2, 3. Not remarked on.
- 6.c4 (table L456-467, column "collapsed@W") The count of collapsed gears at L = W reads 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9 at K = 1..12 (K minus 3 from K = 4). Used at L487-489; the pattern of the column is not stated.
- 6.c5 (L356) "The head (four or five gears) contributes about `0.30`" at every machine; the value is given, not derived.
- 6.c6 (L483) `L*/W` "runs `0.25, 0.25, 0.37, 0.34, 0.42, 0.46, 0.55, 0.67, 0.70, 0.91`" (one step down, at K = 3 to 4), then jumps to 2.05 at K = 11. The reason for the crossing is given (L487-489); the run of the ratio below the crossing is not discussed.

### d. OWNER'S WORDS

No direct quotation of the human appears. Statements attributed to the brief or the parent:

- 6.d1 (L9-13) "Brief: read the distortion-method literature (Balister-Bollobas-Morris-Sahasrabudhe-Tiba, Hough, Filaseta-Ford-Konyagin-Pomerance-Yu), state the machine's problem in each paper's terms, take the method's core inequality and try to run it on an interval, and give a verdict: (a) a localised distortion inequality below `q^2/6`, (b) above `q^2/6` but polynomial, or (c) density only, no localisation without a sieve-type input." Followed through: sections 2, 3, 4; verdict "Outcome **(c)**" (L18, L504-506), "not (a) and not even (b)" (L522-523).
- 6.d2 (L3-7) The parent's sentence, quoted from `the_wall.md` 5e: every route from the machine's structure ends at a Jacobsthal-type covering bound at exponent 2 "which no sieve reaches and no covering method has been tried on", "and that the one untried technique named in the record is the distortion method of covering systems." Followed through: this lane; result (L529-531): "That is not a new wall; it is the same wall, and this lane's contribution is to show that the one named untried technique arrives at it too, and where."
- 6.d3 (L399-400) "**naive-1** is the reading the brief asked to be tested: \"an interval of length `L` meets each class `L/g` times up to 1, so the error is the `+1`s\"." Followed through in R6: "These are BELOW the window at every machine ... so naive-1 \"proves\" the twin prime conjecture. It is of course false" (L402-404); listed as a dead end (L612-615).
- 6.d4 (L89-90, inside the lane's pre-registration E6) "The lane must report BOTH numbers. A lane that reports only the naive one has failed." Source not attributed. Both numbers are reported (table L393-397).

### e. CLOSINGS

- 6.e1 (L18, L504-506, L550-551) Verdict: "**Outcome (c): the method gives density only, and localisation is impossible without a sieve-type input.**"; "What is dead: the distortion method as a route to `F(y) < y^2/6`. Not for want of hypotheses (the engine applies to the machine unchanged) but for want of content on an interval." Class (ii) for the collapse (the collapse lemma, L282-289), with class (i) data: `eta_I` = "`1.074, 1.224, 1.469, 1.707` at `q = 59, 97, 199, 499`" (L519).
- 6.e2 (L36-39, L417-426, L525-531) The collapsed gears: "**a level-of-distribution statement, which is precisely the remainder term of a sieve.** ... dimension 2 is face A: the lower-bound function `f_2(s)` vanishes for `s <= beta_2 = 4.2664` while the window sits at `s = 2`. That is the parity barrier again, reached from the covering side rather than the sieve side." Class (iii) closed by a label.
- 6.e3 (L29-30, L276-277, L294-295, L515-516) The union bound: "the capacity bound `sum 2/g` - face A's A2, dead since round 1, and over budget at four gears". Class (iv), cited as already closed.
- 6.e4 (L605-607) "\"Apply BBMST Theorem 1.1 (or Hough, or FFKPY Thms 2-4) to the machine.\" DEAD by hypothesis: all of them require the moduli to exceed a large absolute `M` or `N`; the machine's smallest modulus is 5, permanently." Closed on the quoted hypotheses of outside theorems; no instance in the repo's data. Nearest class (iii).
- 6.e5 (L608-611) "\"The distortion method gives a positive density, which is what we need.\" DEAD: for pairwise-coprime prime moduli the CRT gives the density exactly, `prod(1-2/g)`, and Theorem 3.1's bound is 9,367x to 786,128x weaker (R1)." Class (i), table L313-317.
- 6.e6 (L612-615, L399-407) "\"Localise the product formula by paying one unit of error per gear.\" DEAD, refuted by its own conclusion: it gives `L = 211, 400, 1028, 2923` at `q = 59..499`, below the window, i.e. it \"proves\" the twin prime conjecture." The stated ground is that its conclusion is the conjecture ("It is of course false", L403-404) together with the correction-term argument (L404-407); no interval contradicting the bound is quoted. Class (iii).
- 6.e7 (L616-618, L490-494) "\"Localise the distortion inequality with average first moments.\" DEAD, refuted by the exact adversarial ladder: it would give `A(7) <= 9.3` against the certified `A(7) = 37`". Class (i).
- 6.e8 (L619-622) "\"Choose the `delta_i` better.\" DEAD: `4 delta(1-delta) <= 1` on `[0, 1/2]` ... at a collapsed gear `M^(2) = M^(1)` for every `delta`." Class (ii), proved in the text (L261-270, L286-289).
- 6.e9 (L241-249) Density as a route to the interval: "density is not merely insufficient - it is FREE and it is EXACT ... a periodic set of positive density can have gaps of any size up to its period ... density is the mean, and the mean is not in dispute." Closed by the argument in the text; no instance. Nearest class (ii).
- 6.e10 (L358-359) "There is no version of this that improves with `q` - the head is bounded by `0.36455` forever and the tail diverges." Class (ii) by the stated bound on the head, with class (i) data (four machines, L349-353).
- 6.e11 (L484-485) The localised budget on the adversarial ladder past K = 10: "The crossing is at `K = 11`, and after it the failure is total: `L*` grows like a primorial and `W` like `(K log K)^2`." Class (i): "threshold `632.9` against `W = 308`" (L41).
- 6.e12 (L522-523) "So the answer is not (a) and not even (b): the tolerated length is not polynomial in `q` at all." Class (i), the L*(q) table (L368-373).
- 6.e13 (L229-236) Per-theorem "no" rows: Hough "condition (C0) needs the minimum modulus above `10^16`"; FFKPY Thm 7 "at `N = 5` the error term is larger than the main term"; BBMST Thm 1.2, 1.4 "the machine does not [cover Z], so they say nothing". Closed on the outside theorems' hypotheses; nearest class (iii).
- 6.e14 (L436-448, L594-599) The question "Is there a printed bound?" for A(K): "No."; "The machine's problem, stated in the covering literature's own language, is a question that literature has not asked." A literature answer, not a refutation.
- 6.e15 (L96, L103-107) Predictions: E1 "HALF REFUTED ... BBMST **Theorem 3.1 has no lower bound on the moduli at all**"; "E6's prediction that the localised bound would be polynomial (`q^{2+delta}`) was too generous: it is super-polynomial." Class (i), predictions.

### f. LOOSE ENDS

- 6.f1 (L555-561) Child "The half-collapsed regime": "Is there an ordering of the gears other than increasing that keeps more of them uncollapsed? ... Cheap to compute; it changes which gears pay `2/g` and which pay `4/g^2`, and the head is where all the mass is." Not computed in this document.
- 6.f2 (L562-569) Child "A second moment over a coarser partition": "That is a much weaker equidistribution statement than a level of distribution, and it is not obviously a sieve. It is the one crack in the collapse and it should be the next branch."
- 6.f3 (L570-574) Child "`eta_Z < 0.36455` for every prime set as a machine-free fact": "Where else does `sum 4/g^2` appear on the tree, and does the same square-summability survive any of the tree's other reductions (islands, arcs, the tiler function `h_S(L)`)?"
- 6.f4 (L537-540) "It is the first budget on the tree that does not cross 1. Everything about the root is now the question of how much of it survives on a short interval, and that question has a name: the collapse."
- 6.f5 (L543-545) "The localised budget PROVES `A(K) < (p_{K+1}^2-1)/6` for `K <= 10` and fails at 11. That is a genuine, if small, positive result about the open lemma". No kernel item or next step is attached; L452-453 states the bound with the condition "If a localised Theorem 3.1 is valid".
- 6.f6 (L546-548) "This is a reusable filter on future covering-side attempts." (the average-localisation refutation).
- 6.f7 (L486-487) "This is the first time on the tree that a general method has been seen to REACH the open lemma at all, and the exact place where it stops."
- 6.f8 (L157-159) The 616,000 bound: "I did not read the numerical section first-hand".
- 6.f9 (L163-165) Hough's Theorem 1: "The arXiv abstract as fetched reads `10^18`; the published version and the BBMST survey both say `10^16`." Left as two readings.
- 6.f10 (L370-375) "the higher `F` are past the scan wall": F is "-" at q = 97..997; `eta@W` is "-" at q = 997.
- 6.f11 (L468-474) A(K) is "-" for K = 14..32; rows K = 13, 15, 17 and others are not in the table.
- 6.f12 (L328-329) "the method's `P_{i-1}` lies between the two": the method's own measure on the window is not computed.
- 6.f13 (L15-16) "result outputs, untracked".
- 6.f14 (L406 against L409, L615) L406 says "the product of `n` such counts has `2^n` correction terms, not `n`"; L409 says "the `3^n` pairs" and L615 "the product has `3^n` correction terms". The document does not reconcile the two counts.
- 6.f15 (table L466 against L492-493, L632) The table's column "avg <= A?" reads "REFUTED" at K = 1..10 and "ok" at K = 11 and 12 (`L*avg` 1.52e2 against A = 101); the text says "at or below the exact `A(K)` at `K = 1..11`" and section 9 gives "`K = 1..11` | 11". Not reconciled in the document.
- 6.f16 (L35 against L380-382) The exponent is written "`exp(theta(q^{0.71}))`" in the verdict paragraph and "`cut ~ q^{0.728}`", "`exp( q^{0.71 ... 0.73} )`" in section 4.4.

### g. CONSTRUCTION ARGUMENTS

- 6.g1 (L21-24, L272-278) "Over the machine's full period the CRT makes `alpha_i = 2/g_i` on every fibre, so `eta = sum 4/g^2 < 0.36455` for EVERY set of primes above 3: the method applies to the machine as it stands, its hypothesis holds with room, and its conclusion - the machine does not cover `Z` - is one the CRT already gives with a better constant". Stopped at L278: "Everything now depends on whether it survives localisation."
- 6.g2 (L282-295; the collapse lemma) "Two columns of `I` congruent mod `Q_{i-1}` differ by at least `Q_{i-1} >= L >` the diameter of `I`." Stopped at L292-295: "**From the first gear whose predecessors' product exceeds the interval, the distortion method is exactly the union bound.** And the union bound on the machine is `sum 2/g`, the capacity budget, face A's A2, which passes 1 at `{5,7,11,13}`."
- 6.g3 (L297-307) "`alpha_i <= min(1, 2/m_i)` pointwise (a gear puts at most two teeth in a fibre)". Stopped at L306-307: "**the method's entire advantage is proportional to the number of columns of the interval that lie in one class of everything below the current gear.**"
- 6.g4 (L241-249) "the window is shorter than the period by a factor of order `e^q / q^2`, and a periodic set of positive density can have gaps of any size up to its period." Stopped at L248-249: "density is the mean, and the mean is not in dispute."
- 6.g5 (L404-407) "`prod(1-2/g)` is the density over the PERIOD, and the step that puts it in front of `L` is the multiplicative independence of the gears, which on an interval is not free. The `+1`s are the error in ONE gear's count; the product of `n` such counts has `2^n` correction terms, not `n`." Stopped at L408-410: naive-2 "needs `L >= (3^n - 1)/prod(1-2/g)` ... Above the window by 5, 8, 18 and 41 orders of magnitude."
- 6.g6 (L377-387) "the method needs the interval to be as long as the product of all the gears BELOW the point where the tail capacity `sum_{g > cut} 2/g` drops under `1 - head`. Since `sum_{cut < g <= q} 2/g ~ 2 log(log q / log cut)` and the head is capped at `0.36455`, the cut sits at `cut ~ q^{0.728}`". Stopped at L385-387: "**The localised distortion method's reach is super-polynomial in `q` where the target is quadratic** - and worse than the sieve".
- 6.g7 (L417-426) "At a collapsed gear the method needs to know that the surviving columns of the interval do not sit disproportionately in the two classes of the next gear ... The method's own device for it - the second moment over fibres - is unavailable by the collapse lemma. So the localised distortion method needs a sieve input, the sieve is at dimension 2 because there are two classes per prime, and dimension 2 is face A". Stopped at L425-426: "That is the parity barrier again, reached from the covering side rather than the sieve side."
- 6.g8 (L487-489) "What stops it is the collapse count: at `K = 10` seven of the ten gears are collapsed at `L = W` and their capacity `sum 2/g = 0.71` still leaves room; at `K = 11` it is eight gears and `0.83`, and the head `0.30` puts the total over 1." Stops there.
- 6.g9 (L495-498) "on a short interval the phases are CHOSEN, and a chosen phase strikes more than its average share. Any localisation of the distortion method must therefore carry the phase-adversarial first moment, which is what section 4.1's envelope does, and that envelope is what crosses at `K = 11`."
- 6.g10 (L66-70, L98) "The machine's moduli are pairwise coprime, so its correlations are exactly zero. Predicted: the method addresses a difficulty the machine does not have, and the machine has a difficulty (LOCALISATION) the method never meets." Stopped at the scorecard (L98): "both vanish or are trivial for pairwise-coprime prime moduli".
- 6.g11 (L231) "the theorem is written in terms of the fibre proportions `alpha_i`, so two classes per prime simply makes `alpha_i = 2/g_i` instead of `1/g_i`". Stopped at L319-322: "Its density conclusion is four to six orders of magnitude weaker than the CRT product."
- 6.g12 (L450-453) "Take the `K` smallest gears (the worst `K`-set for the budget, since both `4/g^2` and `2/g` fall with `g`) ... If a localised Theorem 3.1 is valid, then `A(K) <= L*max(K)`." Stopped at L484-485 (crossing at K = 11).
- 6.g13 (L556-561) "The fibres are classes mod the product of the gears already processed, so the collapse count at a given `L` is `#{i : prod of the first i-1 chosen gears >= L}` and is minimised by processing the LARGEST gears first (their product reaches `L` in fewer steps, but those steps are the cheap ones)." Stopped at L560: "Cheap to compute"; not computed.
- 6.g14 (L562-569) "The collapse is forced only because the partition is by classes mod `Q_{i-1}`. Any partition of the interval into blocks of `>= g_i` columns on which the surviving set is near-uniform would restore the second moment ... what has to be shown is that the SURVIVING measure is not concentrated in the blocks." Stopped at L568-569: "It is the one crack in the collapse and it should be the next branch."

---

## 7. research/proof/ends_or_middles.md (lines 1-481 read)

Header of the document: "Branch R3.h - ENDS OR MIDDLES: what the longest open stretch is made from" (L1). "Parent: theory_tree.md node 5 (\"made at the top\"), refined by 5d ... and 5g" (L3-4). Scripts in research/anchor235/r37/; "Results in research/anchor235/r37/results/ (untracked); every number this document relies on is written into the document." (L9-13).

### a. OBJECTS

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

### b. EXACT LAWS (with stated status)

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
- 7.b20 Laws cited as known (L104-108, L286-287, L441-445): "the merge law and the record law (docs/proofs/05, 09) ... is a theorem, not a finding; the hit law and chain law and the survivor COUNTS at m11..m23 (anchor-235 section 9d); the two-teeth kill-spacing law; the gear-5 lock (5g); the corridor law (docs/proofs/14); the count of frame columns in a window (5d.i)"; "the proved gear-5 lock of node 5g".
- 7.b21 Scorecard (L90-100): E1 "REFUTED as stated, CONFIRMED restricted"; E2 CONFIRMED; E3 CONFIRMED; E4 CONFIRMED; E5 "REFUTED, and inconsistent in direction"; E6 "REFUTED in the letter, CONFIRMED in the mechanism"; E7 "REFUTED ... replaced by W1-W4"; E8 "CONFIRMED with one exception"; E9 "CONFIRMED and sharpened".
- 7.b22 Position of the largest piece (L257-260): "The largest piece is an interior letter of the gap word at the bottom layers and an end letter at the top: at the m29 record the argmax position moves 1/26, 12/19, 11/15, 10/11, 7/8, 5/5, 3/3, 1/1 as the layer rises."

### c. UNEXPLAINED REGULARITIES

- 7.c1 (L315, L423) The window's longest stretch has fusion count exactly 2 at 160 of 160 rungs. No mechanism is given; L417-419 says the window denies the record's configuration "not by forbidding any one gear's strike but by never assembling the joint configuration".
- 7.c2 (L318, L425-426) A fusion of four or more pieces by one gear occurs in 0 of 160 windows, 0 of 1.3 million stretches. The counting version (L433-437) is filed "FACT, not a route".
- 7.c3 (L306, L309, L421) The top gear q removes a survivor from the window's longest stretch at 0 of 160 rungs; where it strikes, it is "always a column some smaller gear had already taken".
- 7.c4 (L319) "the deepest fusion of a window never sits on its longest stretch: 0 of 160 rungs."
- 7.c5 (L316-317) A fusion of 3 occurs in every window, and "the longest stretch carrying one is 0.200 to 0.920 of F_W, median 0.338".
- 7.c6 (L256-257) 48 of 48 decomposed stretches have more than half of the top three gears' removals in the middle three-fifths.
- 7.c7 (L249-253) The column just outside the record is struck by gear 5 at both ends at every record of m13, m17, m19, m29, m31 and every runner-up class of m23, m29, m31; the four m23 records are the exceptions. "The ends of a record are made at the bottom of the machine; the interior joints are made at the top." No mechanism is given at this place (the gear-5 lock is cited at L285-287 for the corridor).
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

### d. OWNER'S WORDS

- 7.d1 (L4-6) "The branch is opened by the human's question of 2026-09-04, restated: *what is the longest open stretch made from - is it alignment of the ends, or the middle parts of the meta sieves?*" (given as a restatement). Followed through: the whole branch. What happened: "**It is the ends.** The longest open stretch is not a long middle of any meta sieve dressed up; it is a row of ordinary lower gaps whose junctions the top three gears strike." (L384-385); verdict (L459-465) "**FACT (exact, kept, not a route).** ... This answers the human's question exactly and localises the remaining freedom in the two flanks, which is node 2g. It does not bound F_W, because a two-piece fusion of two long pieces is long."
- 7.d2 (L31) "Two readings of the human's question, made exact" - the MIDDLES and ENDS readings (L33-39) are the lane's, written from the question.
- 7.d3 (L430-431) "So the statement asked for is true as measured, in the form *a fusion of four ordinary lower pieces by one gear never occurs inside a window*, exact at 160 rungs." Who asked is not stated here (E7 at L72 is headed "the candidate exact statement"). What happened: "What it does **not** do is bound the length" (L431-432).

### e. CLOSINGS

- 7.e1 (L457-465, L431-433) Verdict "**FACT (exact, kept, not a route).**"; "It does not bound F_W, because a two-piece fusion of two long pieces is long"; "that is exactly how the window's longest stretches are built (203 + 39 at q = 997)". Class (i), the q = 997 stretch.
- 7.e2 (L433-437) "The counting version of the same observation -- the top three gears' joint phase has period about q^3 against a window of q^2/6 columns, so a record-shaped configuration is expected about once in 6q windows -- is node 5d.i's frame count one level up and inherits its verdict: it says where a record can sit, not that no long stretch sits in the window. FACT, not a route." Class (iv).
- 7.e3 (L413-415) The flank form: "it puts the surviving question exactly on node 2g's three-gap repulsion ... This is a reformulation of two known laws, not a new theorem, and is recorded as such." Closed under the repo's own label and handed to node 2g; no refuting instance. Class (iii).
- 7.e4 (L384, L397-398) The MIDDLES reading: "The middles contribute nothing extremal; the ends of ordinary pieces, aligned with the top gears' teeth, contribute everything." Class (i): fractions 0.30 and 0.31 through {5..17} (L394-395), closest approach 0.920 (L227).
- 7.e5 (L469-471) "**E1 as pre-registered is refuted.** A record does contain lower records: gear 5's 2 and gear 7's 5 always, gear 13's 11 and gear 17's 18 inside the m31 record, gear 17's 18 inside the m19 record." Class (i), a prediction.
- 7.e6 (L472-475) "**E5 refuted.** The record is not a corridor-extremal configuration: 0 of 44 non-degenerate stretches sit at the minimum, and m29 sits above 24 of the 35 rotations. Corridor economy is not what a record does." Class (i).
- 7.e7 (L476-478) "**E6 and E7 as pre-registered are refuted in the letter.** The top gear does strike a column of the window's longest stretch at 98 of 160 rungs, and two columns at 8 rungs. The right quantity is not the strike but the removal". Class (i).
- 7.e8 (L479-481) "**The corridor rank as a locator.** The ranks disagree in direction between m29 and m31, so no rule of the shape \"records sit at a distinguished phase mod 35\" can exist. This is the escape-distance-1 ceiling met again and is not re-entered." Class (i) for the instance (m29 against m31), with a label (iii) ("the escape-distance-1 ceiling").
- 7.e9 (L285-287) "The one corridor-level regularity that does hold is gear 5's, and that is the proved gear-5 lock of node 5g, not re-derived here." Closed by reference to an existing node of the project. Class (v).
- 7.e10 (L228-229) Lower records inside at the bottom: "but those are short gaps that occur everywhere." Closed with that sentence (gears 13 and 17 reach mx/F_g = 1.000 inside the m31 record, table L172-173). Class (v).
- 7.e11 (L104-108, L441-445) "Known and not to be re-derived" / "Not new, met on the way and not re-derived": the merge law, record law, kill-spacing law, hit and chain laws, gear-5 lock, corridor law, frame count. Set aside by reference to the project's own record. Class (v).

### f. LOOSE ENDS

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

### g. CONSTRUCTION ARGUMENTS

- 7.g1 (L400-409) "If the top gear fuses k pieces, the k - 2 interior pieces alternate strictly between the two letters a and b (the merge law's grammar), so their sum is fixed by the gear: nothing at k = 2, one letter at k = 3, exactly q' at k = 4, q' plus a letter at k = 5. Then F(M) <= F(M^-) + q' is exactly (left flank) + (right flank) <= F(M^-) + q' - (interior sum)". Stopped at L413-415: "it puts the surviving question exactly on node 2g's three-gap repulsion ... This is a reformulation of two known laws, not a new theorem".
- 7.g2 (L411-413) "Each extra pair of letters costs a whole q' of interior while the budget grants only q', so a deeper fusion demands strictly shorter flanks; that is why the fusion depth does not grow with the machine". Stopped at the same place (L413-415).
- 7.g3 (L349-360) "The junctions each gear takes sit at the distances its two teeth allow, 0 or +-d_g modulo g: at the TOP gear of every record the strikes are on opposite teeth at exactly a letter's distance ... while a middle gear may use the same tooth a full period apart instead". Stopped at L357-360: "That the spacings are the letters, and that adjacency needs the chain classes, are the kill-spacing and chain laws, already kernel-checked; what is new is that they are the entire top of the record and that the pieces they join are ordinary."
- 7.g4 (L362-370) "the interior sum being decided by the gear alone ... Only the two flanks are free, and they are ordinary gaps of the lower machine". Stopped at L464-465: "localises the remaining freedom in the two flanks, which is node 2g. It does not bound F_W".
- 7.g5 (L421-422) "the top gear q never removes a survivor from the window's longest stretch (0 of 160), whereas in a period record it necessarily does, since F(M) > F(M^-)". The period half is argued; the window half is the measurement.
- 7.g6 (L417-419, L431-433) "Everything the record needs from its top three gears, the window denies -- not by forbidding any one gear's strike but by never assembling the joint configuration." Stopped at L431-433: "What it does **not** do is bound the length: a two-piece fusion of two long pieces is long".
- 7.g7 (L45-47, L433-437) "what the record needs is a coincidence in the top gears' phases, and the window is exactly where the top gears' phases each occur a bounded number of times"; "the top three gears' joint phase has period about q^3 against a window of q^2/6 columns, so a record-shaped configuration is expected about once in 6q windows". Stopped at L435-437: "is node 5d.i's frame count one level up and inherits its verdict ... FACT, not a route."
- 7.g8 (L264, L282-284) "The layer-7 interior of a stretch is fixed by x mod 35 and the length"; "The m23 record is exactly 35 columns long, so gears 5 and 7 leave 15 survivors whatever the phase and the corridor has no say there at all." Stops there.
- 7.g9 (L77-78) "Deep fusions do occur in a window - any gear striking two adjacent survivors gives one". Used to word E9; stops at the measurement (L315-319).
- 7.g10 (L479-481) "The ranks disagree in direction between m29 and m31, so no rule of the shape \"records sit at a distinguished phase mod 35\" can exist." Stopped at L481: "is not re-entered."
- 7.g11 (L284-285) "The record does not economise at the corridor: it takes an ordinary or survivor-rich phase mod 35 and pays for the extra survivors with the higher gears." Stops there.

LANE 07 COMPLETE
