# research/proof/top_machine_4.md

## Objects

1. The in-use machine (l. 15-20): "The top machine with the gear set it is used with: `G = {primes in (q, Q]}`, acting on the pair coordinate over a range `[1, N]`, with `Q = floor(sqrt(N))` in the standard use."
2. Core and tail (l. 38-40): gears `{g in G : g <= F_top + 1}` - "Call those the **core** gears and the rest the **tail**, of size `t = m - |core|`."
3. The domino cost `D(U)` (l. 46-50, 569-570): "`U` is the set of cells of `[0, L)` that no core gear strikes"; `D(U)` is "the sum, over the maximal step-2 runs of `U` inside each parity class, of `ceil(run/2)`".
4. The additive form and the capacity form (l. 59-67): "`F_top` = (the core's own record) + `2t` - (parity defect)"; "`F_top ~ max{L : L - K(L) <= 2t}` with `K(L)` the core's best coverage of `[0, L)`".
5. `S(q, Q)` (l. 77, 488): "`S(q, Q) = {n <= Q - 2 : n, n + 2 both q-smooth} = {s_1 < ... < s_k}`".
6. `s(q)` (l. 91-92): "the largest `n` with `n` and `n + 2` both `q`-smooth (finite, Stormer)".
7. `u` (l. 131, 488-489): "the first open pair at or after `s_k + 1`"; in P7 "the (measured) distance from `Q` to the first opening above it".
8. `F_zone(q, Q)` (l. 308, 491): the zone record, "blocks starting at or below `Q`".
9. `A(q, N)` (l. 143-144, 308-309): "the maximum walk over `x in (Q, N]`"; "the above-zone record `A(q, N)` (blocks starting above `Q`)".
11. The smooth-pair (Stormer) list (l. 210-224): "The openings below `Q` are a *finite* list - the solutions of the Stormer problem 'both members `q`-smooth'".
12. The first-hit model (l. 331-333): "`ln(Np) / (-ln(1-p))`" with `p` the density.
13. Certified cover (l. 426-427): "An explicit cover of `[0, L)` - one phase per gear, built greedily smallest gear first - is a certificate that `F_top >= L` (L16)."
14. Covering pattern and its union bound (l. 446-452): "a pattern using the gear set `U` admits at most `2^{|U|}(N / prod U + 1)` positions `x <= N`".
15. The covering engine (l. 190, 390): "core traces enumerated exactly, tail counted by the domino cost".
16. The crossover `N` (l. 328-329, 618): "Each `q` has one crossover `N`, after which the zone wins at every larger `N`".

## Laws, each with its status

1. L46 the gear-zone identity (l. 473-485): "For every `n` with `1 <= n <= Q - 2`, the pair `n` is open **iff** `n` and `n + 2` are both `q`-smooth." Proof written, QED. "36 in-use machines, 53 to 1,226 gears, `N = 10^5..10^8`: 130,230 cells and 4,019 openings, **0 exceptions**."
2. L47 the in-use record is the largest gap of a finite list (l. 487-501): `F_zone(q, Q) = max ( max_i (s_{i+1} - s_i - 1) , u - s_k - 1 )`; `F_range(N) = max(F_zone(q, Q), A(q, N))`. "*Proof of the zone part.* Immediate from L46". "Value **and** position, 36 machines, **0 exceptions**; and at all 24 points of the `Q` sweep at fixed `N = 10^7`."
3. L48 the proved lower bound (l. 503-516): `F_range(N) >= max ( max_i (s_{i+1} - s_i - 1) , Q - 2 - s_k )`; for `Q > s(q)`, "`F_range(N) >= sqrt(N) - s(q) - 2`". Proof written; "unconditional". "True at all 36 machines; ratio true/bound **1.000 to 2.000**, and **exactly 1.000 at 17 of 36**."
4. 518-528): "`F_range(N) >= (m log m)/2 (1 + o(1)) - s(q)`"; "Measured `F_range / 2m` at `q = 5`: 1.50, 2.60, 3.39, **4.02** at `N = 10^5..10^8`"; "36 machines; the ratio is monotone in `N` at every `q <= 11`."
5. `L*(37) = 514`. "The criterion classifies **35 of 36** machines correctly; the single miss is `q = 19`, `N = 10^7`". "Where the bound is alive it is **40 to 50 times loose**."
6. L51 the ceiling on union bounds (l. 544-557): "`d <= 2 log N / log q'`". Proof written. "Measured, the in-use record exceeds that ceiling by a factor **4 to 520**."
7. L52 in use the tail is empty (l. 559-566): "an explicit cover certifies `F_top(G) >= L` with `L` from 974 to 104,259, in every case at least `Q - 1`"; "26 of 27 in-use machines (the exception has the weakest certificate)."
8. L53 the core/tail rule for the wheel record (l. 568-586): `F_top(G) = max { L : min over core phase vectors of D(U) <= t }`. Proof written. "**0 mismatches on 13 independently known records** ...; and exact decisions on 89 consecutive-prime sets."
10. L55 no saturation; the record is linear in the largest gear (l. 598-612): "at `q = 5` it is `Q - 160 - u` for every `Q` from 316 to `10^6`"; "24 sweep points at fixed `N = 10^7` ...; 12 further points on the fixed region." Measured, with a two-part mechanism stated.
11. L56 the two regimes and the crossover (l. 614-623): "`F_range(N) = max(F_zone, A)`"; first-hit model "to within a factor **0.97 to 2.38**"; "The zone wins in **26 of 36** machines; the above-zone record wins in 10, all with `q >= 13` and `N <= 10^6`."
12. THEOREM "the in-use walk in the gear zone; proved" (l. 629-646): for `1 <= x <= Q - 2`, "`L(x) = min { n in S : n >= x } - x` if such an n exists, and otherwise `L(x) = u - x`"; "Only the number `u` ... is not determined by `q`".
13. The smooth-pair lists (l. 199, 214-224): "computed complete below `10^13`"; largest members 160, 8,748, 19,600, 246,400, 672,280, 23,718,420, 23,718,420, 354,365,440, 9,447,152,317 for `q` = 5, 7, 11, 13, 17, 19, 23, 29, 37.
14. Section 9 (l. 754-765): eight statements with counts; exceptions 0 except "in use the tail is empty ... 1 (weakest certificate)" and "the covering bound alive iff `F < L*(q)` ... 1 (boundary, `H_S = 0.507`)".

## Regularities whose mechanism is open

1. `s(19) = s(23) = 23,718,420` (l. 221-222): the two lists end with the same two members; no comment.
2. Identical zone records at different `q` (l. 247-253): `q = 13` and `q = 17` at `N = 10^8` both "2,141" at "6,049"; `q = 23` and `q = 29` at `N = 10^8` both "735" at "7,039". No comment.
3. Above-zone record against the first-hit model (l. 343-345): "Ratio 0.97 to 2.38 over all 36, drifting upward with `q` and with `N`: the openings above the zone are more clustered than independent". The clustering has mechanism: open.
4. Above-zone records coinciding across `q` (l. 317-321, 339-340): 66 at 1,793 for `q = 23` and `q = 29` (`N = 10^6`); 203 for `q = 19` and `q = 29` (`N = 10^8`). No comment.
5. Fixed region `(10^6, 10^7]` (l. 375-384): record 200, 203, 252, 266, 419, 1,511 at `q = 5`; "Same at `q = 19` (86, 89, 136, 203, 419, 1,511)" - the last two values coincide. The merge law is named as mechanism; no rule for the values.
6. `F_range / 2m` at `q = 5`: "1.50, 2.60, 3.39, **4.02**" (l. 524), "the ratio is monotone in `N` at every `q <= 11`" (l. 528). Measured.
7. Certified `F_top / 2m` "runs 3.1 to 42.5 and grows with `N`" (l. 442, 564). These are greedy lower-bound certificates; the true `F_top` of the in-use sets is not computed.
8. The crossovers (l. 328-329): "`q = 13` and `17` between `10^5` and `10^6`, `q = 19, 23, 29, 37` between `10^6` and `10^7`, `q = 5, 7, 11` never". Measured.
9. "The worst ratios (1.9 to 2.0) are all at `N = 10^5, 10^6` with `q >= 23`" (l. 280-281).

## Construction arguments

1. Gear-zone identity (l. 85-87, 477-479): "let `n` be open and let `p > q` divide `n` or `n + 2`. Both are at most `Q`, so `p <= Q`, so `p in (q, Q]` is a gear and strikes `n` - a contradiction."
2. Record as the largest gap of a finite list (l. 496-497): "inside `[1, Q - 2]` the open cells are exactly `S(q, Q)`, so the pair-free blocks are exactly its gaps."
3. Lower bound (l. 263-266, 510-513): "Consecutive members `a < b` of the smooth-pair list below `Q - 2` bound a block every cell of which is struck ... and beyond the last member `s_k` every cell up to `Q - 2` is struck".
4. No parity-kind bound (l. 107-112, 518-523): "Since `Q ~ (m/2) log m`, L48 gives ... so the in-use record exceeds the large-gear parity value `2m` by an unbounded factor, and no bound linear in `m` can hold."
5. Core/tail rule (l. 52-56, 574-580): "A gear `g > L + 1` shows within the window either the domino `{x, x + 2}` or, at the ends, one cell; a domino covers two cells of one parity class, adjacent in that class, so pieces are never shared between runs and a run of `k` needs at least `ceil(k/2)` of them ... A gear `g <= L + 1` has a `g`-periodic trace which must be taken as it is, so those are enumerated."
7. In use there is no tail (l. 559-566): certified covers give `F_top >= Q - 1`, "so `{g in G : g > F_top + 1}` is **empty**: every gear is a core gear ... the parity law and the covering bound are statements about the tail". Rests on certificates at 26 of 27 machines.
8. Union-bound ceiling (l. 446-452, 548-552): "consistency pins `x` in at most two classes mod `g`, and the positions `x <= N` carrying a given pattern number at most `2^{|U|}(N/prod U + 1)`, informative only while `prod U <= N`. Each gear covers at most two cells of a window shorter than itself, so `|U| >= d/2` and `prod U >= q'^{d/2}`." The line
9. No saturation (l. 604-607): "(i) The gear zone is `[1, Q]`, not `[1, sqrt N]`: for `n <= Q` a prime factor above `q` is at most `n <= Q` and hence a gear, so L46 holds with `Q` whatever `N` is. (ii) Above the zone each new gear strikes `2N/g` cells of any region and every strike can merge two blocks into one (L13), so no gear size is ever without effect."
10. Where the covering bound survives (l. 541-542): "The bound survives only at large `q` and small `N` - exactly where the record has left the gear zone (3.5) and is a first-hit object. It never sees the gear-zone record."
11. Zone versus above-zone (l. 326-328, 618-620): the above-zone record wins "exactly where `Q` is still small enough that the `q`-smooth pairs are dense"; "`F_zone` grows like `Q` while `A` grows like a power of `log N`".

## The owner's words

1. (l. 22-23) Reported: "Construction rule (R4, owner): the top machine on the raw line, on its own; no clutch; no bottom machine; no interpretation against the twin conjecture."

## Open leads

2. The number `u`: "Only the number `u` - the first opening above the zone - is not determined by `q`" (l. 645-646).
3. The true `F_top` of the in-use gear sets: only greedy certificates (l. 426-442); the machine `q = 37`, `N = 10^6` is left with "four gears above the certified bound" (l. 440-441).
4. Clustering above the zone: "more clustered than independent" (l. 343-345), not followed.
5. "`A` grows like a power of `log N`" (l. 619-620; P9 "polylog growth", l. 177): stated; no fit is tabulated and the P9 scorecard line (l. 748) does not score it.
6. The capacity form "`F_top ~ max{L : L - K(L) <= 2t}`" (l. 65-67) is predicted and has no scorecard line of its own.
7. The lists are "computed complete below `10^13`" (l. 199); that nothing lies above `10^13` rests on the cited theorem, not on a computation in this document.
8. "18 of the 36 rows shown; the other 18 also agree" (l. 256); the rest are in untracked results (l. 185).
9. Numbering clash with `top_machine_5.md` L50-L56 (l. 4-5), deferred to the register.
10. "No interpretation against the twin conjecture is offered; the clutch does not appear." (l. 732)
