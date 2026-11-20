# docs/novel/kleene-generator.md

## Objects

1. **Machine M, openings, gaps** - L41-42: "M be a machine with cyclically ordered openings o_1 < ... < o_n and gaps d_i = o_{i+1} - o_i."
2. **Next gear q', c, u', letters a, b** - L42-44: "q' be the next gear, c = 6^{-1} mod q', u' = round(q'/6), letters a = 2u' and b = q' - 2u' (the two nonzero tooth-difference classes, T1 of two-teeth-kill-spacing.md)."
3. **STATES** - L46: "STATES = { (i, s) : i an opening index, s in {+, -} the current tooth }".
4. **Max-plus matrix K** - L50-55: "K[(i,s), (i+1,s')] = d_i if d_i mod q' in {0, a, b} and (s -> s') is the T3 transition of d_i's class: class 0 (padded): s' = s (transparent); class a: legal only from s = -, lands s' = +; class b: legal only from s = +, lands s' = -; = -inf otherwise".
5. **Flank vectors L, R** - L56: "L(i) = d_{i-1} (left flank) R(i,s) = d_i (right flank)".
6. **Kleene star K\*** - L58: "K* = (+)_{m >= 0} K^m the max-plus Kleene star".
7. **Layers / qualmax** - L63-64: "Its m-th layer L (x) K^m (x) R is exactly the depth-(m+2) qualifying window maximum qualmax_{m+2}".
8. **(D) at alpha = 3** - L67-68: "F(M+q') <= F(M) + q'".
9. **Potential h and clauses (C1)-(C3)** - L69-73: "(C1) h(i,s) >= d_i; (C2) h(i,s) >= d_i + h(i+1,s') for every legal qualifying transition; (C3) d_{i-1} + h(i,s) <= F(M) + q'".
10. **Kernel objects** - L10-16: "`Potential.IsPotential` is the three one-step clauses, `Potential.D_of_potential` ... `Potential.merged_le_of_potential`"; "`h19` = the qualifying tail unfolded three deep".
11. **index(K) / fuel arity k_max** - L62: "K is nilpotent (K^A = 0, A = the fuel arity k_max)".
12. **Value-only and corridor-phase abstractions** - L166-171: "Replace h by a function of a BOUNDED local state"; columns "value only", "(phase 35, value)", "(phase 385, value)".
13. **m-point history abstraction A_m** - L193-197: "the state of opening i is the tuple of the last m-1 gap values (d_{i-m+2}, ..., d_i), optionally together with the corridor phase of o_i mod 35 / 385, and the tooth. An EDGE exists exactly when the m-tuple of consecutive gaps it encodes is REALISED somewhere in the period and the T3 transition of the middle gap's class is legal."
14. **Dictionary of realised gap 4-tuples** - L224-225: "the object that was missing was the machine's DICTIONARY OF REALISED GAP 4-TUPLES, not a finer congruence."
15. **A_relax(M)** - L227: "R45's relaxation arity".
16. **Machine-free edge set MF_m** - L233-235: "Replace \"realised m-tuple\" by \"CORRIDOR-ADMISSIBLE m-tuple with values in 1..F\" - a machine-free edge set depending only on (F, q')".
17. **Layer 0 / lemma 1** - L259-260: "Layer 0 - which is lemma 1, F_2 <= F + q', with no chain in it at all".
19. **Q\*_J (mechanic's word-legal criterion)** - L275-277: "max span of a J-gap window of M whose J-2 MIDDLE gaps (i) are each = 0 or +-s (mod q'), s = 2u' mod q', and (ii) induce a letter word (0/+1/-1) of prefix-sum range <= 1".
20. **J\*, k_win** - L331: "The attaining depth J* reproduces k_win + 1 at every step".

## Laws, each with its status

1. "The identity itself is NOT yet kernel-checked" (L154).
2. **Tropical dual certificate** - L67-78: "(D) at alpha = 3 ... holds at a step IF AND ONLY IF there is a potential h". Status: certificate direction KERNEL-CHECKED, `Potential.D_of_potential`, `Potential.merged_le_of_potential` ("NO hypothesis of it quantifies over `l`", L15); converse not kernel-checked (L22-25).
3. **Concrete potential at 19->23** - L15-19: kernel, proofs/Potential19.lean: "`h19_C1/C2/C3` discharged by machine 19's kernel ladder alone - (C2) holds with equality in every branch, its deepest branch IS `Machine19.no_big_run` (Q_6 = 0), and (C3)'s four cases are exactly F_2..F_5 <= 31, 35, 38, 47 against the budget 48."
4. **Ingredient kernel results** - L152-154: "T1-T5 in `proofs/TwoTeeth.lean`, the merge law and residue necessity in `proofs/MergeLaw.lean` (`interior_gap_mod`)".
5. **Nilpotency additivity** - L80-85: "the second summand is nilpotent of index 2 and the first of index F(M). The index of the sum is ... given exactly by L^T (x) K* (x) R."
6. **Measured table, six steps** (exact, full period) - L89-95: 11->13: index 2, 11 = F(13), budget 20, margin +9 (0.69q'), layers [11, 8]; 13->17: 2, 18, 28, +10 (0.59q'), [16, 18]; 17->19: 2, 25, 37, +12 (0.63q'), [25, 25]; 19->23: 3, 34, 48, +14 (0.61q'), [31, 33, 34]; 23->29: 2, 43, 63, +20 (0.69q'), [39, 43]; 29->31: 4, 58, 74, +16 (0.52q'), [55, 58, 55, 55].
7. **Saturation** (measured, six steps) - L97-98: "index(K) equals the fuel chain length k_max at every step, and h is always the LEAST super-solution (every state tight)".
8. **Arity ladder** (measured) - L164: "k_max = 2,2,2,3,2,4,4,3 at machines 11..37".
9. L185-187: "mod 35, 385 and 5005 gave 99, 99, 91 against a budget of 74 (exact 58)."
10. **History ladder** (measured exactly, full period) - L206-213. A_3: 11, 18, 25, 35, 43, 85, CYCL; A_3+385: 11, 18, 25, 34, 43, 72, 115; A_4: 11, 18, 25, 34, 43, 58, 88. L220-222: "A_3 + phase 385 CERTIFIES (72 <= 74), and A_4 - three gap values, phase-free, 14,368 states and 3,513 edges at machine 29 - is EXACT at all SEVEN scannable steps, machine 31 included." 31->37 run: "full period 33,426,748,355 slots, 6.23e9 gaps, 4,924 s" (L216).
11. **Soundness and monotonicity of A_m** - L202-203: "the class-level closure is a SOUND upper bound on F(M+q') at every m, and it is non-increasing in m." (argued)
12. **Nilpotency of A_m** (measured, seven steps) - L227-229: "A_m is nilpotent exactly when m > A_relax(M) ... A_relax = 1, 2, 2, 3, 2, 3, 4 and the smallest acyclic order is 2, 2, 2, 3, 2, 3, 4." (As printed, the two sequences agree at six of the seven steps and differ at the first, 1 against 2.)
14. **Refinement count** - L250-253: "From the pure machine-free start the bound falls 125 -> 86 and then STOPS ... Given ONE extra integer, F_2(29) = 55 ..., the bound falls 125 -> 74 and (D) IS CERTIFIED after 6,395 queries ... against a 1,078,282,205-slot period scan."
15. **Q\*_J is layer J-2 of K\*** - L280-287: "Q*_J = max over K-paths of J-2 edges of L (x) K^{J-2} (x) R = layer J-2 of K*, and the conjecture \"max_J Q*_J = F(M+q')\" is, verbatim, the identity of section 1. It is therefore a THEOREM".
16. **Attainment theorem** - L294-303: "Let x_0 < ... < x_J be consecutive openings of M whose J-2 middle gaps satisfy (i) and (ii). Then x_J - x_0 <= F(M + q')." Status: proved (paper proof in the text). "J = 2 is mechanic's own DELETION LADDER F_2(M) <= F(M + one gear)." (L305)
17. **Eight exact steps** (round 26, `research/qstar.py`) - L319-327: (M, q', F(M), F(M+q'), max_J Q*_J, J*) = (11,13,7,11,11,2), (13,17,11,18,18,3), (17,19,18,25,25,"2,3"), (19,23,25,34,34,4), (23,29,34,43,43,3), (29,31,43,58,58,3), (31,37,58,88,88,4), (37,41,88,91,91,4); "EIGHT steps, all exact".
18. **Attaining windows** - L333-336: "(4,8,15,7) at 19->23 ..., (7,10,21,10,7) at 29->31 ..., (11,12,37,28) at 31->37 ..., and (2,88) at 37->41 ... NEW: F(41) = 91 is attained at the window (21,14,41,15)."
19. **Two further values** - L350-351: "max_J Q*_J(43; legal for 47) = F(47) = 118 and max_J Q*_J(47; legal for 53) = F(53) = 145. Both certifications hold with margins 32 and 26".
20. **Record correction** - L353-356: "max_J Q*_J(23; legal for 29) = 43 = F(29), attained at J = 3 by the window (10,10,23) ... equality holds at 7 of 7".
21. **Two implementations agree** - L149-150: "The two implementations agree digit for digit at machines 19 and 23."

## Regularities whose mechanism is open

1. **The margins of (D)** - L90-95: +9, +10, +12, +14, +20, +16, i.e. 0.69, 0.59, 0.63, 0.61, 0.69, 0.52 of q'; L345-346: "The margins the criterion reports (0.52-0.69 q' at the literal steps) are the TRUE margins of (D) itself". Later margins 32 and 26 at 43->47 and 47->53 (L351). Zero failures of (D) at every step listed; mechanism: open for the margin is given (it is the document's open input, L360-361).
2. **A_4 is exact** - L221-222: three gap values, phase-free, "is EXACT at all SEVEN scannable steps". reason: open why history of order 4 is enough to be exact (the stated rule L227-231 concerns nilpotency, not exactness).
3. **Arity is not monotone** - L163-165: "k_max = 2,2,2,3,2,4,4,3 at machines 11..37 - it goes down as well as up, tracking the added gear's arithmetic, not the machine's size". No rule for k_max is given.
4. **J\* = k_win + 1** - L331: "reproduces k_win + 1 at every step". Stated as observed.
5. **A_m nilpotent exactly when m > A_relax(M)** - L227-229: "measured at all seven steps". Measured rule, no proof written.
6. **Machine-free layer 0** - L260-261: "its value is 2F or 2F - 2 at every step". Reason attached: "the corridor constrains where a gap sits, never how big it is".
7. **History versus phase** - L222-223: "The two axes are different information, not nested: at 19 -> 23 the round-22 mod-5005 state gives the exact 34 where A_3 alone gives 35."
8. **Value-only abstraction cyclic exactly at 19 and 29** - L179-181: "CYCLIC exactly where the infinite alternating word survives the 2-point relaxation (machines 19 and 29)".
9. **Layer profiles** - L90-95: the maximum sits in a different layer at different steps ([11, 8]; [16, 18]; [25, 25]; [31, 33, 34]; [39, 43]; [55, 58, 55, 55]). No account given.

## Construction arguments

1. **Every new gap is a merge of a killed run** - L125-127: "By the merge law, every gap of M + q' is either a gap of M or the merge of a MAXIMAL run of k >= 1 consecutive M-openings o_i, ..., o_{i+k-1} all killed by q'. Its length is d_{i-1} + (d_i + ... + d_{i+k-2}) + d_{i+k-1}."
2. **Killed neighbours sit on the two teeth** - L127-131: "Two consecutive killed openings sit on teeth {+-c} mod q', so their spacing is 0 or +-2c mod q' (T2), i.e. the interiors qualify; and the class transitions are forced (T3): +2c only from -c, -2c only from +c, 0 keeps the tooth. Hence the run is exactly a K-path of length k-1".
3. **Every legal path is realised** - L133-136: "q' is coprime to the old period, so among the q' CRT copies of the old period inside the new period there is one in which o_i ≡ s·c (mod q'); by T3 the whole path is then killed, so the k openings are all deleted and the new gap containing them is AT LEAST L(i) + (K^{k-1} (x) R)(i,s)."
4. **Old gaps never win** - L138-139: "The k = 1 layer already gives F_2(M) >= F(M), so surviving old gaps never attain the maximum."
5. **The star carries no arity** - L36-39: "A Kleene star is by construction a statement about all orders at once, so the arity never appears in the statement; it appears only as the number of terms that happen to be nonzero".
6. **The automaton exists because of the alternation** - L119-120: "the merge law makes the automaton exist at all (the T3 alternation is what makes K a partial map rather than a general graph)".
7. **Certificate** - L75-76: "any super-solution of (C1)-(C2) dominates K* (x) R entrywise, by induction on the star." L141-144 repeats it.
8. **History abstraction is sound** - L202-203: "Every real chain maps to an abstract walk of the same weight, so the class-level closure is a SOUND upper bound on F(M+q') at every m". L197-200: "Because the gap value now lives in the state, three things become exact".
9. **Corridor cannot size a gap** - L261-262: "the corridor constrains where a gap sits, never how big it is (X11, X13, in their sharpest form yet)." This is where the machine-free line stopped.
10. **Attainment** - L296-303: "The joint period of M + q' is P(M) q' with gcd(P(M), q') = 1, so some translate x + jP(M), jP(M) = r (mod q'), is a window of M with the same gaps in which gear q' blocks EVERY interior. No opening of M + q' then lies strictly between x_0 and x_J, so the gap of M + q' containing that interval is at least x_J - x_0".
11. **Depth cap without a depth bound** - L311-314: "every real legal window maps to an A_4 walk of the same weight, so the A_4 CLOSURE is an upper bound on max_J Q*_J over ALL J at once, and A_4's layer vector TERMINATES, which rigorously caps the depth".
12. **Where the (D) argument stops** - L343-347 and L360-365: the criterion equals F(M+q') exactly, so "no proof can be obtained by exploiting looseness in the criterion"; "the remaining task is a CLOSED FORM for h ... valid at every machine"; "the open part is producing (or soundly over-approximating) the dictionary without a period scan."
13. **Nilpotency of the two summands** - L80-83: "the second summand is nilpotent of index 2 and the first of index F(M). The index of the sum is therefore not bounded by any function of the two indices".
---

## Open leads

1. Not done in this document.
2. L154-155: "The identity itself is NOT yet kernel-checked; at a fixed machine it is a finite integer statement and is a natural Formalist target." Also L22-25, the converse direction.
3. L360-361: "the remaining task is a CLOSED FORM for h (or for a bounded-state super-solution) valid at every machine."
4. L364-365: "the open part is producing (or soundly over-approximating) the dictionary without a period scan."
5. L366-368: "the pruned-IE exact pattern counter (R43, `research/qualrun_zerocert.py`) decides one tuple by CRT arithmetic with no scan, and only the tuples whose window sum could exceed F + q' need deciding, which is a small set." Offered as the route; not carried to a general statement here.
6. L254-256: "(Honest: the oracle is the dumped realised set, so this SIZES the obligation rather than discharging it without a scan; and the refinement is greedy, so 6,395 is an upper bound for that strategy.)"
7. L20-22: "the recipe is generic: at any machine with a Q_J = 0 the tail function unfolded to depth J-2 is a potential and (C3)'s cases are that machine's own spectrum ladder." Exhibited only at 19->23.
8. L369-370: "Ziller-Morack Conjecture 6 / h_2 growth: the per-prime increment is a longest path in an automaton of size O(n); the growth question becomes a bound on that path."
9. L371-372: "Jacobsthal g(n): the one-residue analogue is the same construction with a single tooth (no alternation), where K is a partial map with the SAME nilpotency question."
