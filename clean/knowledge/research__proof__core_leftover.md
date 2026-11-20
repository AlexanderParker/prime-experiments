# research/proof/core_leftover.md

## Objects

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

## Laws, each with its status

- 1.b1 S10 ONE PHASING IS ONE POSITION; "proved" (L362-370). "the leftover of the machine at phases (a_g) on the stretch [y, y + L) equals the leftover of the real machine (all phases 0) on [y - x, y - x + L) with x the CRT lift of (a_g)". "Proof. CRT." Measured with it: "random-phase density equals the CRT product to five digits (0.037441 against 0.037439, base 3, t = 3475), the real section's is 0.035158".
- 1.b2 S11 RIGIDITY OF THE CORE; "proved" (L372-381). "Let G be pairwise coprime integers, each >= 5 and coprime to 6, each <= X. Then |G| <= pi(X) - 2, and if |G| = pi(X) - 2 every member of G is a power of a distinct prime in [5, X]." Status note: "Kernel-ready; a Formalist's item." (L381).
- 1.b3 S12 THE CROSSING; "proved, and exact on the data" (L383-389). "min over x of K_L(x) = 0 iff R(6L + 1) >= L". Measured: "On the base-3 section L0 = 278 with R(1669) = 278; random-phase seeds 254, 296, 272; the non-coprime integer set 135."
- 1.b4 S13 THE MINIMUM IS AN EXTREME VALUE OF A COUNT; "measured, 0 exceptions on 5 machines x 3 sections and 31 lengths" (L391-399). "the minimum satisfies m_L - z s_L with z between sqrt(2 ln(N/L)) and sqrt(2 ln N)".
- 1.b5 S14 THE DEFICIT NEXT TO THE ORIGIN; "measured, mechanism known" (L401-409). "the density of core-unstruck slots is below the CRT product by 6.1% at t = 3475 (0.035158 against 0.037439) and by 14% at t = 12,001 (0.0243 against 0.0283), rising monotonically with position".
- 1.b6 Periodicity of K_L (L22): "K_L is periodic in x with period the product of the core gears." Stated in the vocabulary, no status word.
- 1.b7 Loaded record rule (cited, L10-11, L30-31): "kernel TopMachine.loaded_record_rule", "on record as an iff over FREE core phasings (kernel)"; this document: "the loaded record rule's bound (min over phasings of the cost <= tail count) is slack by the whole tail at L*" (L210-211).
- 1.b8 Exhaust cap X6 (cited, L55-56): "below (6L + 1)^2 every core-unstruck slot is a twin prime (the exhaust cap X6, proof_skeleton section 5)".
- 1.b10 Free-phase greedy cover (measured, L205-211; scorecard P1 L415 "held"): greedy covers [0, L*) with core(L*) "leftover 0 ascending and descending on all three sections"; largest stretch covered "25,267 slots on base 3 (43.6 L*), 10,347 on base 7 (40.7 L*), 3,282 on base 23 (21.5 L*)".
- 1.b11 Real-phase minimum at L* (measured exactly, table L175-179): base 3 min K = 3 at 64 starts (1 cluster); base 7 min 1 at 179 starts (7 clusters); base 23 min 0 at 1 start.

## Regularities whose mechanism is open

- 1.c1 (L200-203) The record stretch on base 3 "has K = 12, and every sub-stretch of it of length 540 or more has exactly 12: all twelve leftovers lie in its middle 501 slots, its first and last 39 slots are core-covered runs." mechanism: open.
- 1.c2 (L248) "R(6L + 1) = 278 for every L in 275 .. 281" and L0 = 278 with "R(6 x 278 + 1 = 1669) = 278 exactly". The iff is S12; why the run equals its own threshold length exactly at the crossing is not discussed.
- 1.c3 (L251-252) "Near the record, for every L from 540 to 595 the section minimum is 3 (the same cluster; 98 starts at L = 545 shrinking to 48 at L = 595)."
- 1.c4 (L257-260) From L = 250 "the minimum alternates between the generic part ... and the quiet part"; positions listed, mechanism: open.
- 1.c5 (L275-276) The binomial threshold "under-reads the minimum by 1-3 up to L = 1000 and reads it exactly at 1500 (16 = 16)".
- 1.c6 (L278-281, S13 L391-399) z-score of the minimum lies "in each section between sqrt(2 ln(N/L)) and sqrt(2 ln N)" for all machines, 0 exceptions; filed at L479-480 as "Measurement with no structural content ... (an extreme-value constant of N and the tail shape)".
- 1.c8 (L346-347) "On base 7 the record IS a minimum stretch (K = 1, one of 179 starts, the only one whose single leftover the tail strikes)".
- 1.c9 (L424) Growth of the real minimum over the grid "non-decreasing except 4 -> 3 at 525 -> 550".
- 1.c10 (table L221-243, column "integers ... R") The non-coprime integer set's run R reads 135 at L = 50-150 and 211 at every L from 550 to 2000; its variance ratio falls 0.69 to 0.56. Not commented on in the text.

## Construction arguments

- 1.g1 (L19-20) A tail gear "has at most one multiple among the 6L numbers a stretch spans, so strikes at most one of its slots". Used as the definition of the tail; the supply/demand line built on
- 1.g2 (L47-56, L305-318; law S10) "The real phases are one point of the core's period ... the real machine (every gear striking its multiples) is x = 0, and the section [c, c') is the stretch of positions [c, c') of that period. Everything the real-phase leftover does that a random phasing does not is therefore a property of the stretch next to the origin, and there is exactly one such property visible in the data".
- 1.g3 (L55-56, L311-314, L404-406) "below (6L + 1)^2 every core-unstruck slot is a twin prime"; "below t^3 a t-rough number is a prime or a product of two primes above t, so the pairs the CRT product counts mostly do not exist yet".
- 1.g4 (L69-71, L328-333) "gear 5 strikes exactly 2 of every 5 consecutive slots, so contributes no variance at all to a count over a stretch of length a multiple of 5"; "a gear that strikes a stretch a few times or once behaves like a Bernoulli indicator, a gear that strikes it many times behaves like a constant".
- 1.g5 (L75-76, L84-85) Minimum 0 at L* is "impossible: a K = 0 stretch of 579 is twin-free and would be the record, which has K = 12"; L0 > 579 "is impossible by the argument in T3". Used only to bound the pre-registered ranges.
- 1.g6 (L335-341; law S12) "min K_L = 0 iff the section holds a run of L consecutive slots each struck by a prime <= 6L + 1 ... So 'min K_L >= 1 for all L > L0' is the statement that the composite machine of the primes <= t has record below t/6 on the section, for every t".
- 1.g7 (L350-358; law S11) "A pairwise coprime set of integers >= 5, coprime to 6 and at most X, has at most pi(X) - 2 members, and with that many members every member is a prime power".
- 1.g8 (L343-348) The record stretch "is twin-free because its 12 leftovers are each struck by one of the 181 tail gears that strike it, and the minimum stretch (K = 3, 64 starts) is not twin-free because the tail strikes 1 of its 3"; "on base 23 the tail is empty and the record is the unique K = 0 stretch, the core's own record".
- 1.g9 (L132-134) "the slot (c' - 2, c') holds the next cut itself, a square by S1, and is left out". Setup only.
---

## The owner's words

No direct quotation of the human appears in this document. Attributed statements:
- 1.d2 (L109-111) "T7 (the brief's prediction, put on the scorecard as the owner's/manager's). The real minimum over a section is far above the free-phase minimum, and it grows with L while the section samples many periods of the small gears but a vanishing fraction of the core's period."

## Open leads

- 1.f1 (L381, L458-459) S11 "Kernel-ready; a Formalist's item"; "the rigidity law S11 ... as a Formalist item". No kernel name is given in this document.
- 1.f3 (L484-488) "The two-dimensional Buchstab profile of the deficit (density of t-rough pairs at 1 < u < 3 as a function of u) ... was not computed here; it would give m_L on the section without measurement, and with the variance-by-threshold law the extreme value, i.e. the whole minimum as a formula in L, N and the section's position".
- 1.f5 (L339-341) The generic-part half of S12: "in the generic part the longest run of slots with a (6L + 1)-smooth member on each side"; stated, nothing further done with it.
- 1.f6 (L378-380) Prime-power substitutions "(5 -> 25, 125, 625, 3125; 7 -> 49, 343, 2401; ... only for p <= 58)" are named as the only counterfactual inside the loaded record rule's hypothesis; no run with them is reported.
- 1.f7 (L459-460) "the crossing law S12 as the exact form of 'the core alone covers a stretch'; the deficit S14 as the one measurable trace of the real phases" listed as "What survived"; no next step attached.
