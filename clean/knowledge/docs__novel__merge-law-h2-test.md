# docs/novel/merge-law-h2-test.md

## Objects

1. **ZM frame** - L23-24: "integers, modulus p_n# (gears 2 and 3 included), paired progressions at EVERY even difference 2e'; h_2(n) = j_2(p_n#)."
2. **Halved frame and F_e(y)** - L25-29: "m = 2n+1 absorbs gear 2, factor 2 on all lengths. For reduced difference e, gear q in {3, 5, ..., y} blocks position n = 0 and n = -e (mod q). F_e(y) = max cyclic gap of the survivors, and h_2 = 2 * max over ALL e of F_e(y)."
3. **Twin slot frame, F_slot, F_adjacent, F(2,y)** - L31-34: "the e = 1 class only. Gear 3 confines the e = 1 survivors to one class mod 3, so F_1 = F_adjacent = 3 * F_slot, where slot k = (6k-1, 6k+1), gears 5..y, gear q blocks k = +-u (mod q), 6u = 1 (mod q). The corpus's F(2,y) is F_adjacent."
4. **The scanner and the chain condition** - L43-47: "Adding a coprime gear q' deletes, per lap, the openings whose positions lie in a two-element residue set {c, c+s} mod q' ... a run of consecutive openings is deleted together in some lap iff its positions all lie in one such set (the chain condition, exact)."
5. **Tooth separation s** - L47-49: "**e mod q'** in the halved frame (teeth {0, -e}; s = 0 when q' | e, the collapsed one-tooth case), **2u mod q'** in the slot frame (teeth {u, -u})."
6. **Merge path / construction path (operation counts)** - L76-80: "**merge path** = generation visits ... + scanner pushes ... + base-word sieve strikes and cells ...; **construction path** = sieve strikes (teeth per gear x P/q, summed over gears) + P cells scanned to read off the gaps."
7. **The difference family and its class count** - L116: "the class count is P(y)/2"; the rungs carry "127,628 classes", "2,424,932 classes", "55,773,217 classes" (L92-94).
8. **Elite lift** - L99 and L108-109: "the round-17/20 elite lift reached only h_2(19) >= 222"; "the r20 lift's best, e = 1,335,364 from a 17-champion with F = 96, reached only 111".
9. **Maximiser persistence** - L114-115: "observed at 13 -> 17 (champions stay at the 99.3-99.8th percentile)".
10. **The prune** - L154-156: "skipped words whose max(F2, best window of gaps >= 22 plus flanks) could not beat the running best".
11. **Saturation-theorem shortcut** - L167-168: "It needs q' - 1 > F(M) in matching units".
12. **A(y)** - L66-67: "the exact products A(31) = 6,226,553,025 and A(37) = 217,929,355,875" (stream opening counts).

## Laws, each with its status

1. **Frame identity** - L29: "h_2 = 2 * max over ALL e of F_e(y)." "Verified by exhaustive scans at y = 5, 7, 11, 13 (h_2 = 18, 30, 66, 150, all ZM MATCH)" (L38-39).
2. **F_adjacent = 3 F_slot** - L32; "verified for every rung here and in `gear-recursion.md` section 1" (L149-150).
3. **Twin class is not the maximiser in general** - L36-37: "at y = 13, 2*F_1 = 66 while h_2 = 150 (the twin class sits at the 13th-21st percentile of its family - harvester r17)."
4. **Chain condition** - L45-47 (quoted under a.4); status L163-164: "The condition is proven exact (`gear-recursion.md` 3-4a)"; L49-51: "Scanners s and q'-s accept exactly the same two-element sets ... F(M+q') = max over surviving old gaps and merged-run spans, read off the old word alone."
5. **Battery** - L55-59: "668 (machine, gear, class) cases, both frames ... merge == direct construction of the new period, **exact in all 668**"; slot-frame table "11+13 -> 11, 11+17 -> 16, 13+17 -> 18, 17+19 -> 25, 17+29 -> 26, 19+23 -> 34, 19+31 -> 37".
6. **Sampled level-19 classes** - L60-61: "**200/200 exact**".
7. **Argmax classes rebuilt** - L62-63: "full direct construction (periods 4,849,845 and 111,546,435): F = 129 and 183 exactly as the merge predicted."
8. **In-stream re-derivations** - L64-67: "58 and 88 reconfirmed in-stream, and the stream opening counts matched the exact products".
9. **Instrumented counts** - L82-84: "slot-sieve survivor count 22,275 == A(17); real 17->19 scan pushes 22,531 == A(17) + 256 wrap margin; summed h_2 word lengths 4,246,778,880 == the closed form."
10. **h_2 ladder** - L92-94: base 17: 192 (ZM 192, MATCH), 8.52e10 ops; 17 -> 19: **258** (MATCH), merge 1.277e11 ops vs construction 3.198e13, "**250x**"; 19 -> 23: **366** (MATCH), 1.813e13 vs 1.745e16, "**962x**", "all 2,424,932 words, 0 pruned". L98: "the **first in-project exact values at those levels**".
11. **Argmax trajectories** - L106-112: "19-argmax: e = 1,532,627 (= 1097 mod 255255, +-8 mod 19), F jumps 54 -> 129 at gear 19 (+3.95 q'). Its 17-level value 54 is the **twin's own value** - 35,848 classes rank strictly above it at 17"; "23-argmax: e = 107,207,699 (= 599 mod 255255, +-9 mod 19, +-7 mod 23), trajectory F(17) = 45 -> F(19) = 81 -> F(23) = 183 (+4.43 q' at the last step), starting **below** the twin class."
12. **Fixed-twin ladder** - L130-135: F_slot (adjacent) = 25 (75), 34 (102), 43 (129), 58 (174), 88 (264), 91 (273) at 17->19 .. 37->41, all "MATCH", chain condition "exact", op ratios 17.8x, 108x, 155x, 185x, 242x, 281x. L139-141: "including F(2,37) = 264 and F(2,41) = 273, computed from streamed words whose periods (1.2e12, 5.1e13 slots) were never materialised."
13. **Growth of the h_2 workload** - L96: "work multiplies by ~q'(q'-2) ~ 500-4000 per rung (class count x q', word length x (q'-2))".
14. **Zero fallbacks** - L163-166: "**Chain-condition fallbacks needed: zero.** ... No value was patched."
15. **Saturation regime never entered** - L168-169: "on the twin ladder 3*F_slot(M) >= 54 always exceeds q' - 1 (<= 42)."

## Regularities whose mechanism is open

1. L102-112: "h_2's argmax refuses to stay near the top of the family between rungs" - the 19-argmax comes from a class whose 17-level value equals "the twin's own value", the 23-argmax from a class "starting **below** the twin class", with jumps "+3.95 q'" and "+4.43 q'". mechanism: open for which class becomes the maximiser or for the size of the jump; the residues (+-8 mod 19; +-9 mod 19, +-7 mod 23) are listed without account.
2. L39-40: "The one coincidence: at y = 7 the twin class is a maximiser (2*F_1 = 30 = h_2)."
3. L37: "the twin class sits at the 13th-21st percentile of its family" (y = 13; cited to harvester r17). mechanism: open here.

## Construction arguments

1. L25: "m = 2n+1 absorbs gear 2, factor 2 on all lengths."
2. L31-32: "Gear 3 confines the e = 1 survivors to one class mod 3, so F_1 = F_adjacent = 3 * F_slot".
3. L43-47: "the deleted pair shifts by -P per lap and gcd(P, q') = 1 makes every c occur, so a run of consecutive openings is deleted together in some lap iff its positions all lie in one such set (the chain condition, exact)."
4. L49-51: "Scanners s and q'-s accept exactly the same two-element sets, so s = 0..floor(q'/2) covers every residue class of e mod q'. F(M+q') = max over surviving old gaps and merged-run spans, read off the old word alone."
5. L40-41: "Computing h_2 by merge therefore means merging **every** difference class of the old level, then maximising".
7. L96: the per-rung factor "~q'(q'-2)" is "class count x q', word length x (q'-2)".
8. L156-159: the prune's argument "that 23-chains need interior gaps >= 22" and where it broke (quoted under e.5).
9. L167-169: the saturation shortcut "needs q' - 1 > F(M) in matching units", which the twin ladder never satisfies.
10. L116-118: "ZM's own route to 73 is a direct extremal-sequence search in the condensed (two-free-residues) formulation, whose cost scales with h_2, not with the period - a different algorithm class, not an incremental one."
LANE 27 COMPLETE

## The owner's words

1. L171-175: "**Benchmark protocol corrected mid-test** (human feedback): early comparison runs were executed concurrently and their wall times were contaminated; all such timings were discarded, every reported wall time is from a solo sequential re-run, and the primary metric was switched to deterministic operation counts (section 2a)". The human's own words are not quoted; the feedback is reported.

## Open leads

1. L144-146: "F(2,43) = 309 stands on the covering search alone and the merge cross-check at 43 remains open (the run is one `h2ladder twin43` invocation, ~2-4 h on an idle machine)."
2. L137 and L177: F(2,47) - "(unknown - would be a first computation)"; "est. ~3 h at measured rate". Not run.
3. L95 and L176-177: exact h_2 at 29 by merge - "estimated, not run".
4. No per-difference ladder beyond the twin class is reported here.
5. L106-112: the two argmax trajectories are recorded; nothing follows up why those classes jump.
6. L135: the construction wall time at 37 -> 41 is "not run (formula value; ~4 h at measured sieve rate)".
