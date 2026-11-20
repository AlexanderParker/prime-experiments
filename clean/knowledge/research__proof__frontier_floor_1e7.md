# research/proof/frontier_floor_1e7.md

## Objects

1. Column `k`: "the pair `(6k - 1, 6k + 1)`" (L45).
2. The cut `p`: "a prime; `q = prevprime(p)` is the prime below it, and the composite machine acting there is the engine `{5..p}`" (L45-46).
3. The square column `W = (p^2 - 1)/6`, "the column whose upper member is `p^2`" (L46-47).
4. The straddling run: "Under `{5..p}` that column is struck by `p` itself, so a blocked run runs through it"; with `t_0` the last twin lower member below `p^2`, `k_0 = (t_0 + 1)/6`, `t_1` the first twin lower member above `p^2`, `k_1 = (t_1 + 1)/6`, "the straddling run is `(x_s, L_s) = (k_0 + 1, k_1 - k_0 - 1)`" (L47-54).
5. `L_top = W - k_0`, "the part at or below the square column"; `L_1 = k_1 - W`, "the first-twin offset above `p^2` in columns" (L54-56).
6. `d_0(p)`: "the first opening of `{5..p}`, is the column of the first twin whose lower member exceeds `p` - the first-twin distance" (L56-57).
7. The frontier's hypothesis / a "biting" cut: `L_s >= d_0(p)` (L18, L57-58, L109).
8. The top-run share `tau = L_top' / (W - q//6)`, "where `L_top'` is the run of the SMALLER machine `{5..q}` ending at the top of its prefix and the denominator is that prefix's column count" (L66-68); `L_top' = 0` if `p^2 - 2` is prime, `= L_top` otherwise (L73).
9. The floor constant `c = 4.625` and the statement `H_4.625(q)` (L5, L37-38).
10. Reduction (R): "the openings of `{5..p}` below the top of its prefix are the twin columns with lower member above `p`" (L48-49), with the clause "plus `W(q)` when `q'^2 - 2` is prime" (L71).
11. The review's sufficient condition `(1 - tau) W >= 4.625 (tau W + L_1 + 1)` and its reduced form `L_1 + 1 <= 0.13292 W` (L33, L175, L184).
12. The long arc bound `L_1 < (2p + 1)/3` (L101, L177, L186).
13. The frontier's ceiling `1/(c + 1) = 0.1778` at `c = 4.625` (L208).
14. The scan instrument: a column sieve by primes `5 <= g < 1000` then `gmpy2.is_prime` outward from `W` until a twin is met on each side (L81-85).

## Laws, each with its status

1. E10 (the straddling run's exact decomposition): "`L_s = L_top + L_1 - 1` at every one of the 664,576 cuts, with no exception" (L60-64). Status: exact identity checked over the range; corrects the review's `L_s = L_0 + L_1 + 1`.
2. E11 (the floor at every prime cut to 10^7): "measured, 0 exceptions". "For every prime cut `p` in `[11, 10^7]` the straddling run of `{5..p}` satisfies `x_s >= 4.625 L_s` whenever `L_s >= d_0(p)`. The hypothesis holds at 23 cuts, all in `[11, 487]`, and at each the ratio is at least 4.75." (L144-148).
3. The hypothesis `L_s >= d_0` "bites at exactly 24 cuts, the last at p = 487 ... no new biting cut appears anywhere between 20,011 and 10^7" (L18-20). Measured, 664,576 cuts; table of the 24 at L111-125.
4. Minimum ratio 4.7500 at `p = 11`; at the 20 biting cuts with `p >= 23`, minimum 6.7273 at `p = 31`; `p = 7` ratio 4.0000 (L20-23). Measured.
5. `tau`: "Over every cut whose lower prime `q` is at or above 23, `max tau = 0.083333`, attained at the single cut `p = 31` and nowhere else"; over `p` in `[10^6, 10^7]` the maximum is `4.64 x 10^-9` (L29-32, L200-207). Measured.
7. "`L_1 < (2p + 1)/3` at all 664,576 cuts, 0 exceptions, the largest fraction being 0.7714 at `p = 53`" (L186-189). Measured, by a second method than the r3 scan.
8. `L_top' = 0` (i.e. `p^2 - 2` prime) at "74,911 of the 664,576 cuts (11.27 %)" (L75). Measured.
9. E8 (cited from lengthen_never_precede): carries the floor constant from one cut to the next "provided the run that straddles the cut satisfies `x_s >= c L_s` whenever `L_s >= d_0`" (L4-6); "E8 (`c <= 6.25`, `p >= 118`)" (L37); E8-a "interior section runs never below 6.25 for `p >= 118`" (L217-218); E7 (L169). Cited, status not restated here beyond "handle without measurement" (L169).
10. "`H_4.625` now holds at every cut to 10^7" by E8 plus the base `H_4.625(q)` on `q = 23..19,997` plus this scan (L37-38, L216-219). Status: measured reach.
11. Above 487: "the largest value of `L_s / d_0` anywhere below 10^7 is 0.8263, at `p = 1,231`"; "only 79 cuts reach `L_s >= d_0/2` and only 189 reach `L_s >= d_0/4`" (L161-164). Measured.
12. "the last cut at which they meet is `p = 487`, where `L_s = d_0 = 87` exactly" (L161). Measured.
13. "over the 664,576 cuts the median of `d_0/(p/6)` is 1.0000 exactly"; median `L_s` is 1.66 times `(2 ln p)^2 / (6 x 2C_2)`; largest `L_s = 1,822` at `p = 8,675,573`; largest `L_1 = 1,683` at `p = 1,253,089`; median `L_s` 188 (L141-142, L153-156). Measured.
14. Reproduction of every published number of the two parent documents (table L90-101). Measured, exact match.
15. Cited implication: the straddling condition "by lengthen_never_precede 5.2 implies a twin in `(p^2, 1.216 p^2 + p]` at every cut, hence infinitely many twins" (L229-231).

## Regularities whose mechanism is open

1. E11, 0 exceptions on `[11, 10^7]` (L144-148). Section 4 gives a mechanism in terms of sizes ("a demand growing linearly in `p` set against a supply growing like `ln^2 p`", L157-158); the document also says "Nothing here is a proof above 10^7. Both inputs are measurements of twin gaps at prime squares." (L228).
2. `L_1 < (2p + 1)/3` at all 664,576 cuts, 0 exceptions (L186). mechanism: open here.
3. `max tau = 0.083333` attained once (at `p = 31`) "and never approached again" (L221-222). mechanism: open beyond the measured collapse of the share.
4. "the median of `d_0/(p/6)` is 1.0000 exactly" (L153-154). Stated with "`d_0 = p/6` up to the first-twin distance"; no further argument.
5. Median `L_s` "is 1.66 times that quantity" (L155-156). mechanism: open.
6. `p^2 - 2` prime at 11.27 % of cuts, "which is the density `3/ln(p^2)` for a number that is odd and ... never divisible by 3" (L75-76). A density statement, no proof.
7. The same minimiser and maximiser recur: ratio minimum at `p = 11`, `tau` maximum at `q = 29`, arc fraction maximum at `p = 53`, "the same maximiser and the same number" as earlier scans (L27, L187-188, L209-210).

## Construction arguments

1. "Under `{5..p}` that column is struck by `p` itself, so a blocked run runs through it: the straddling run." (L47-48). Complete.
2. "under `{5..q}` the column `W` is open when `p^2 - 2` is prime, because the only divisor of `p^2` is `p` and `p` is not a gear of `{5..q}`" (L69-71). Complete. "The straddling run itself is untouched by this: under `{5..p}` the column `W` is always struck." (L76-77).
3. Why the condition stops biting (L152-169): "`d_0(p)` is the column of the first twin above `p`, so `d_0 = p/6` up to the first-twin distance ... `L_s` is a twin gap at height `p^2`, so it is of order `ln^2(p^2)` in numbers ... So the condition `L_s >= d_0` needs a twin gap across `p^2` of at least `p/6` columns, which is a demand growing linearly in `p` set against a supply growing like `ln^2 p`. The two cross once, near `p = 500`, and never again in the range".
4. "The floor's whole content at large cuts lives in the inherited runs and the interior section runs, which E7 and E8-a handle without measurement." (L168-169). Stated by citation; no further line.
---

## The owner's words

None quoted from the human. Quoted or paraphrased from the brief and the review:

## Open leads

1. "nothing is proved above 10^7" (L39); "Nothing here is a proof above 10^7." (L228).
2. "Any future search for a failure of E8's proviso should be a search for an unusually long twin gap at a prime square with `p` small, not a scan of large cuts." (L235-237). Not picked up in this document.
4. "Nothing is committed." (L11); outputs gitignored (L10).
