# research/proof/separation_drives_K.md

## Objects

1. Islands and gears (L26-27): "Islands of `[1, d)`: offsets `i` with `1 <= i < d` and `i mod 35 in {5, 10, 12, 17}`; `m = m(d)` their number. A **gear** is a prime `g > 7`."
2. The parent's real gear (L29-32): "classes `(2 - r) u_g` and `(-r) u_g` mod `g`, with `u_g = 6^{-1} (mod g)` and `r = q^2 mod g` any nonzero quadratic residue. The two classes sit at separation `s_g = 2 u_g = 3^{-1} (mod g)` and the phase `a_g = -r u_g` runs over the coset `-u_g * QR(g)`, of size `(g-1)/2`."
3. The family parameterisation (L32-36): "obtained by replacing `u_g = 6^{-1}` with an arbitrary nonzero `u_g` mod `g`, changing nothing else".
4. The four families (L38-43): real (`u_g = 6^{-1}`), coherent(c, r) (`s_g = c r^{-1}`, "the same rational `c/r` at every gear"), random (`u_g` uniform on `1..g-1`, independent per gear), free ("the gear picks any two classes (parent's `K_free`)").
5. `K_X(d)` (L45-46): "the least number of gears of family `X`, each used once at one reachable phase, whose strikes cover every island of `[1, d)`."
6. Gear pool (L48): "gears `11 <= g <= 3d + 2`, plus one generic singleton per island."
7. Pair-capable gear (L116-117): "it can strike two islands of `[1, d)`".
8. The four-point shape and its diagonal (L304-309; L122-124): "`x, x + S_g, x + S_h, x + S_g + S_h (mod gh)`, `S_g = CRT(s_g mod g, 0 mod h)`, `S_h = CRT(0 mod g, s_h mod h)`", `x = CRT(a_g, a_h)` free.
9. `N(y)` (L313): "`#{ i in [1, d) : i = y (mod gh), i mod 35 in {5, 10, 12, 17} }`".
10. `n_g(i)` (L335-337): the number of reachable phases of gear `g` striking island `i`, "`n_g(i) in {0,1,2}` (`n_g(i) = 2 chi_g(i)`, the parent's doubling law)".
11. Reachable-phase correlation (L338): "`C(g,h) = (1/m) sum_i n_g(i) n_h(i)`, which is 1 under no correlation".
12. Tail gear and tooth distances (L378-379): "A gear `g > d` ... its tooth distances `{s_g, g - s_g}`"; `delta` the smaller tooth distance.
13. `T`, `T_crt`, `E` (L425-426): "`T` is the total pairwise overlap `sum_{j<k} |S_j ∩ S_k|`, `T_crt = sum_{j<k} 4m/(g_j g_k)` the CRT-independent value for the same gear set, `E = sum_i (mult_i - 1)` the wasted strikes."
14. Budget (L133, L507): "the budget `sum |S_j| / m`"; "`B = sum_j max_phase |S_j|` is the budget of the `K` cheapest gears".
15. `Kneed(d)` (L456): "`K(d) > pi(sqrt(6 d)) - 3 =: Kneed(d)`".
16. The frontier (L479-481): "For the gear set `11 .. p_Kneed`, one reachable phase per gear, HiGHS-certified **maximum coverage**".
17. (S-W3) (L509-511): "For every `Kneed = pi(sqrt(6d)) - 3` gears above 7, each used once at the fixed separation `2 x 6^{-1} (mod g)` and any reachable phase, the strikes wasted on already-struck islands exceed the budget surplus: `sum_i (mult_i - 1) > sum_j |S_j| - m`."
18. (S-W3-pair) and `X` (L515-516): "any two of those gears strike at least `X` islands of `[1, d)` in common, with `X > (max mult / 2) * 2 (B - m) / (K (K - 1))`."
19. W1 / W2 (L12-14): W1 "prove the overlap bound for the one-third separation specifically"; W2 "the constant to prove is the family's".

## Laws, each with its status

1. `K_real(d) = 6, 9, 14, 17, 20, 22` at `d = 140, 280, 560, 840, 1120, 1330` (L217-218). Status: "each HiGHS-certified optimal"; "**239 ILP rows, every one HiGHS-certified optimal** ... 0 rows returned as a bound only" (L203-204, L576).
2. `K_free = 4, 6, 9` at `d = 140, 280, 560` (L218-219). Status: certified, matches the parent.
3. N-S5 (L226-231, L574): "`K_real(d)` is exactly the **mode** of the distribution of `K` over 30-40 independent random separations, and its mid-rank percentile is **0.500, 0.463, 0.750, 0.483, 0.500** at `d = 140, 280, 560, 840, 1120` (and 0.625 on the four draws affordable at `d = 1330`)". Status: measured, 6 arcs, 189 random draws, 0 exceptions.
4. Random spread (L235, L575): "The full spread is **2, 2, 1, 2, 2, 1** gears at the six arcs". Status: measured, 0 exceptions to "at most 2".
5. Pool robustness (L196-199, L240-242): pool `11 .. 12d+2` at `d = 280`: random `{8:1, 9:25, 10:4}`, `K_real` "unchanged at 9 (as it must be, the bound being proved)", percentile 0.450 against 0.463. Status: measured, one arc, 30 random.
6. Pool completeness for the real separation (L49-50): "a gear covers a pair `{i, j}` only if `g | 3(i-j) -+ 1`, so only if `g <= 3d`". Status: stated as fact (r41's complete play list, L193-194).
7. Coherent families `r = 3, 5, 7` (L248-250, L601-602): "`K = 5..6, 8..9, 13..14, 17, 20` - **identical to real and to the random mode at every arc**, and at `d = 1120` all five families (real, 1/5, 2/5, 2/7, 4/7) return exactly 20." Status: measured (table L210-214).
8. Missing-gear control (L255-262, L579): "Every `r = 11, 13` family lands **at or below** its own missing-gear baseline." Status: measured, 3 arcs x 4 families, 0 of 12 exceptions.
9. N-S1, mean-overlap identity (L322-330, L567): "For any two gears `g != h` and **any** separations `s_g, s_h`, the mean of `|S_g ∩ S_h ∩ Islands(d)|` over all `g h` phase pairs is exactly `4 m / (g h)`." Status: "Proof in one line"; "**72 checks, 0 exceptions**".
10. Reachable-phase mean overlap (L337): "`(4 / ((g-1)(h-1))) sum_i n_g(i) n_h(i)`". Status: stated formula.
11. `C(g,h)` over 861 pairs of gears `11..199` (L341-349): real 0.9755, 0.9534, 0.9740; percentile of real 0.833, 0.367, 0.967 at `d = 280, 560, 1120`. Status: measured, 30 random draws; "no consistent sign".
12. N-S2, coherence closed under CRT (L353-360, L568): "`r (S_g + S_h) = c (mod g h)`"; proved in two lines; "**every pair of gears `11..499` (4,095 pairs) for eight rationals: 32,490 checks, 0 exceptions**".
13. N-S3, the machine's diagonal is never short (L364-370, L569): "`min(S_g + S_h, gh - (S_g + S_h)) = (gh ± 1)/3` at every pair ... the measured minimum of `|diag| / gh` over all 4,095 pairs is **0.331551**, 0 exceptions. Hence for `gh > 3d` the two *diagonal* strikes of a pair of real gears can never both land in `[1, d)`." Random: diagonal below `d = 1120` on 0.165, 0.170, 0.165 of pairs; real 0.067 (273 of 4,095, "every one of those has `gh < 3d`").
14. Real smaller tooth distance (L384-386, L570): "the smaller tooth distance is `(g ± 1)/3` at every gear"; "so no gear above `3d` can take an island pair | every gear in `(d, 4d]` at 6 arcs | **0**".
15. Island-difference filter (L380-382): "the distance must be an island difference mod 35 (i.e. in `{0, 2, 5, 7, 12, 23, 28, 30, 33}`, 9 of 35 residues), and the number of island pairs at a distance `delta` falls off linearly in `delta`." Status: stated.
16. N-S4 (L398-404, L571-572): tail tooth distance "at **0.688-0.697 of the arc** at every one of the six arcs, against 0.496-0.503 for a random separation - **outside the entire random range at all six arcs (180 draws, 0 exceptions)**"; island pairs reached 0.42, 1.40, 2.19, 2.95, 3.92, 5.26 against random means 1.10, 1.93, 3.79, 5.62, 7.92, 9.32, "below the whole random range at 5 of the 6 arcs".
17. Pair-capability by band (L409-416, L573): real below every random draw in `(1.5d, 3d)`; "3 arcs x 10 draws | **0** of 30". Fractions: "real 0.14-0.34 and random 0.15-0.45" (L161).
18. Budget at the optimum (L271-282): real below the random median at four of five arcs (1.062 vs 1.125, 1.156 vs 1.203, 1.167 vs 1.240, 1.227 vs 1.266), above at `d = 140` (1.188 vs 1.062). Status: measured.
19. Optimal real gear sets (L284-294): "the compulsory prefix `11..31` present from `d = 385` on, then a tail", sets listed for the six arcs. Status: reported from the ILP.
20. Anatomy (L428-443): real `T/T_crt` 0.300 at `d = 280` (random 0.380-0.924), 0.400 at `d = 560` (random 0.396-0.717). Status: measured, one optimal cover per family, 8 random draws; "confounded" (L444).
22. N-S7 frontier (L483-490, L578, L624-626): the `pi(sqrt(6d)) - 3` cheapest gears "leave **0, 2, 3, 3, 4, 4** islands open at `d = 140, 280, 560, 840, 1120, 1330`". Status: HiGHS-certified maximum coverage. Random separations on the same sets leave "0-2, 0-1, 2-3, 2-4, 3-4 and 3-4" (L492).
23. Cover identities (L501-504): "`m = |union S_j| = sum_j |S_j| - E`", "`T = sum_i C(mult_i, 2)`", "`E >= 2 T / max_i mult_i`". Status: stated identities.
24. Constants on the frontier sets (L521-526): `X` needed 0.200, 0.194, 0.244, 0.275, 0.298, 0.314; CRT-independent mean 0.222, 0.300, 0.401, 0.469, 0.505, 0.527; ratio 0.90, 0.65, 0.61, 0.59, 0.59, 0.60; adversary `T/T_crt` 1.21, 0.74, 0.67, 0.55, 0.57, 0.54. Status: computed exactly.
25. Maximum multiplicity on the frontier (L485-490, L536): 3, 3, 3, 3, 4, 4.

## Regularities whose mechanism is open

1. The margin `K - Kneed` is exactly +1 at every arc `d = 560 .. 1330` and exactly 0 at `d = 140, 280` (L468, L471-475): "the margin is exactly one gear at every arc where it holds". mechanism: open for the exact value.
2. The tightness of the random distribution (L233-235): "36 of 40 draws give the same value as the real machine at `d = 140`, 33 of 40 at `d = 280`, 27 of 30 at `d = 840`, 33 of 35 at `d = 1120`, 3 of 4 at `d = 1330`". mechanism: open for why `K` is nearly constant across separations beyond "the one-phase rule drives `K`" (L640).
3. The flat ratio (L530, L541-543): "The ratio the proof needs settles at about 0.59-0.60"; "the object is the ratio, and the ratio is flat." mechanism: open.
4. The adversary's `T / T_crt` on the frontier sets settles at 0.55, 0.57, 0.54 (L526). mechanism: open.
5. The real optimum has "the **lowest** `T/T_crt` of the comparison at both arcs" (L441-445); "Filed, not claimed" (L633). mechanism: open; flagged "confounded".
6. The real budget ratio is below the random median at four of five arcs (L279-282): "slightly *tidier*". mechanism: open.
7. Real `C(g,h)` is below 1 at all three arcs (0.9755, 0.9534, 0.9740) and the random medians are 0.9599, 0.9585, 0.9632 (L343-345), where "1 under no correlation" (L338). mechanism: open for the common deficit below 1.
8. Islands left open by the cheapest `Kneed` gears: 0, 2, 3, 3, 4, 4 (L485-490). mechanism: open for the values.
9. `coh:1/5` returns one gear fewer than real at `d = 140, 280, 560` (5, 8, 13 against 6, 9, 14; L210-212). Reported as within the random spread; mechanism: open.
10. At `d = 1120` real, 1/5, 2/5, 2/7, 4/7 all return exactly 20 (L250, L602).

## Construction arguments

1. Pool completeness (L49-50): "a gear covers a pair `{i, j}` only if `g | 3(i-j) -+ 1`, so only if `g <= 3d`; a singleton is available at infinitely many gears above that". Stopped: complete as stated.
2. Restriction direction (L51-52): "a large gear whose random `s_g` happens to land below `d` can pair two islands - and a restriction can only *raise* `K`".
3. Mean overlap (L326-328): "island `i` lies in exactly two of the `g` classes of gear `g` (`a_g = i` and `a_g = i - s_g`) and in exactly two of the `h` classes of gear `h`, so it is counted in exactly four of the `gh` phase pairs; summing over islands gives `4m`, whatever the separations are."
4. Rigid shape (L316-318): "**Only the shape `{0, S_g, S_h, S_g + S_h}` depends on the separations**; the two phases move the whole shape rigidly."
5. Pair-capability threshold (L115-117): "`3 s_g = 1 (mod g)` forces `s_g = (g+1)/3` or `(2g+1)/3`, so `min(s_g, g - s_g) = (g +- 1)/3` for **every** gear. Hence every gear `g < 3d` is **pair-capable** ... and no gear above `3d` is - a sharp threshold."
6. CRT closure and the diagonal (L355-357, L365-367): "`S_g + S_h` is `s_g` mod `g` and `s_h` mod `h`, so `r(S_g + S_h)` is `c` mod `g` and mod `h`, hence mod `gh`"; "so it is never below `gh/3` ... Hence for `gh > 3d` the two *diagonal* strikes of a pair of real gears can never both land in `[1, d)`."
7. Tail gears (L378-382, L401-403): "A gear `g > d` covers at most two islands, and two only if the two islands differ by exactly one of its tooth distances"; "Because the number of island pairs at a given distance falls linearly in that distance, the real tail gear reaches about **half** as many island pairs as a random one".
8. Coherent family losing a gear (L251-252): "the rational `c/r` **has no value at the gear `g = r`**, so those families simply lose gear 11 or gear 13."
9. Wasted strikes (L506-507, L513): "**no `K` gears can cover if `E > B - m` at every phase choice**"; pairwise form "follows from `E >= 2T / max mult`".
10. The requirement (L453-460): "The window statement follows from `K(W(q)) > pi(q) - 3` with `W ~ q^2/6`, i.e. `K(d) > pi(sqrt(6 d)) - 3`"; "the constant `c` must exceed **6**".
11. Cheapest gears (L479-480): "The requirement asks that **no** `Kneed` gears cover. The cheapest `Kneed` gears have the largest budget, so they are the natural place to look."
12. What buys the growth of `K` (L558-561): "bought by the one-phase-per-gear rule (the parent's factor: 20 against 12 at `d = 1120`) and by *having* a fixed separation at all (the parent's factor 1.5 against `K_free`), and by nothing about **which** separation it is." Stopped there.
13. Pre-registered mirror argument (L76-77): "a *short* record and a *large* cover number are the same statement, 'these teeth cover badly'".

## The owner's words

none quoted. The document refers to "the brief" without attribution to the human: "the form the brief asks for" (L513) and "The brief's rule: `K_real` above the 80th percentile of the random distribution at every `d` means W1 ...; `K_real` typical means W2" (L547-549).

## Open leads

1. "The live object is a lower bound on the wasted strikes `E` directly." (L540; repeated L686-687 "not on `T`"). Not picked up in this document.
2. (S-W3) is stated (L509-511) and open or tested beyond the frontier table.
3. "the target statement is about the **family** ... and the constant to prove is the family's constant, not the machine's" (L657-659). Left as the statement to prove.
4. "the object is the ratio, and the ratio is flat" (L542-543).
5. "Any future family comparison must use `r` outside the gear range or delete the same gear from every family." (L681-682).
7. Coverage gaps in the tables: 4 random draws at `d = 1330` (L177, L229 "the four draws affordable"); no coherent families at `d = 1330` and only four at `d = 1120` (L214-215); `K_free` only at `d = 140, 280, 560` (L213-215); anatomy at `d = 280, 560` only (L424); pairwise overlap at `d = 280, 560, 1120` only (L181).
8. The low `T/T_crt` and low budget ratio of the real optimum: "two more measurements in which the real teeth are *better* than random for the adversary, not worse" (L633-636). Filed, not followed.
10. "Whatever the separation does, it does through the reachable-phase restriction or through the minimum." (L332-333). The minimum over reachable phases (P5b, L109-113) was answered with the correlation `C` (L160); the fraction of gear pairs achieving overlap 0, the quantity P5b names, is not reported.
