# research/proof/walk_transforms.md

## Objects

1. The orders of interaction: "**order 0** - the anchor `2,3,5` alone ...; **order 1** - one gear, through its proven per-gear pattern ...; **order 2** - a proven pairwise law ...; **order 3+** - needs the joint behaviour of three or more gears; **no proof on record**" (L27-33).
2. k_0: "`k_0 = (q^2 - 1)/6` - the column holding `q^2` (the walk's first column)" (L43).
3. dep(k) and ms(k): "`dep(k)` = the number of gears of `{5..q}` striking column `k`; `ms(k)` = the smallest such gear (0 if the column is open)" (L44-45).
4. The path P(q): "columns `k_0 .. k_0 + L - 1`, all blocked, with `k_0 + L` the landing (the first opening at or above `k_0`); `L = L(q)` is the walk length" (L46-47).
5. The section S(q): "columns `(p^2, q^2]`, i.e. `k_p + 1 .. k_0` with `k_p = (p^2-1)/6` - the new part of the machine's window, in the project's vocabulary" (L48-49).
6. The run-out: "`[k_0, k_1]`, `k_1 = (q'^2-1)/6` - where the path lives (above the window)" (L50).
7. The tooth arcs: "`c = 6^{-1} mod q`, `u_q = min(c, q-c)`, `d = 2c mod q` (the forward tooth arc), `q - d` (the backward tooth arc)" (L53-54).
8. The six representations: "(a) **blocked string** `B(k) = [dep(k) >= 1]` ...; (b) **depth string** ...; (c) **smallest-striker word** ...; (d) **hop sequence per layer** ...; (e) **anchor-30 cycle coordinate**: `k mod 5`, i.e. which of the three twin slots (`11|13` at `k = 2`, `17|19` at `k = 3`, `29|31` at `k = 0 mod 5`) the path crosses; (f) **mirror path**: the backward walk from `k_0` to the previous opening, length `L^-`" (L58-65).
9. What counts as a rule: "(i) a statement about positions or residues, not a rate; (ii) an exact exception count over a stated range; (iii) uniform in `q`. A density, a fitted exponent or an average is not a rule." (L127-128).
10. The offset transform: "`g strikes offset i iff i = i_lo or i = i_hi (mod g)`, `i_lo = (2 - q^2) 6^{-1} mod g`, `i_hi = -q^2 6^{-1} mod g`, `i_lo - i_hi = d_g`" (L227-228).
11. The quadratic-residue bar and the admissible set: "Gear `g` can strike offset `i` for *some* `q` only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`" (L238-239).
12. The square phase vector: "the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L252-253).
13. Class A and class B: "class A (`q = +-1, +-11 mod 30`, 1,122 walks) ... class B (`q = +-7, +-13 mod 30`, 1,137 walks)" (L192-193).
14. The depth profile: "dip, plateau, spike" (L260, L422).
15. The forced square columns: "Column `k_0 - 6t^2` carries the member `q^2 - 36t^2 = (q-6t)(q+6t)`" (L291-292).
16. The twin-gap null: "`(ln q^2)^2 / (12 C_2)`" (L361).
17. Chains across levels: "20 chains from `q = 5..79`, 49 levels, `g` to 734,471" (L166).
18. A tight walk: "`L/d` above 0.4" (L80).

## Laws, each with its status

1. The run-out lemma: "On `[k_0, k_1)` an opening of `{5..q}` is exactly a twin column, because a number `n <= q'^2` with no prime factor `<= q` is prime or `q'^2`, and no prime lies in `(q, q')`" (L51-52); "certified twins by the window lemma" (L168).
2. P1 (pinned start slot): "For every prime `q > 5` the walk starts on the 29-31 slot if `q = +-1, +-11 (mod 30)` and on the 17-19 slot if `q = +-7, +-13 (mod 30)`; never on 11-13. **0 exceptions in 2,260 walks and 49 chain levels.** Order 0." (L384-386).
3. P2 (the anchor's fixed contribution): "Gear 5 never strikes offset 0, strikes offset 1 at every `q > 5` (hence `L >= 2`), and strikes exactly the offsets `1, 4 (mod 5)` (class A) or `1, 3 (mod 5)` (class B) ... **0 exceptions in 2,260 walks** ... Order 0." (L388-393). "Gear-5 share of the 88,677 path columns: **0.4025**, i.e. `2/5` exactly" (L194).
4. The 2/3 successor law: "`P(next letter = 5 | this letter is not 5) = 2/3` exactly, against the share 2/5" (L308); "Measured inside paths: **35,693 of 52,212 = 0.6836**" (L311).
5. The +1/-1 asymmetry: "Opening density at offset `-1`: 0.03230 against 0.00044 at `+1`" (L196-197).
6. T2 / the frame: "Exceptions to `k_0 = -c`, next strike at `+d`, previous at `-(q-d)`: **0 of 2,260**" (L212-213); arcs "`(2q+1)/3`" and "`(q-1)/3`" for q = 1 mod 6, "`(q+1)/3`" and "`(2q-1)/3`" for q = 5 mod 6 (L206-207).
7. P3 (one tooth per run): "`L < d` and `L^- < q - d`. **2 exceptions in 2,260 walks**: `q = 31` (backward, `L^- = 12` against `q - d = 10`) and `q = 53` (forward, `L = 27` against `d = 18`); none above `q = 53` ... the maximum of (path)/(arc) over all walks is 1.5000 short against 0.7692 long. Order 1 for the frame; the inequality itself is order `pi(q)`." (L395-400).
8. P4 (the unique sole-striker tooth): "**0 exceptions over 337,011 teeth** (`q <= 4000`); one-line proof for all `q`. Order 1." (L402-404).
9. P5 (the offset transform): "**0 disagreements in 493,101,490 (gear, offset) checks; 0 walks with a wrong separation.** Order 1." (L406-408).
10. P6 (the quadratic-residue bar): "At `i = 0` the admissible set is exactly `{g = +-1 (mod 8)}`; at `i = -6t^2` it is everything. **0 strikes by a barred gear in 493,101,490 checks; 0 of 3,212 first-column strikers outside `+-1 (mod 8)`.** Order 1." (L410-414). Admissible fractions: 0.4960 at i = 0, "0.7473 (min 0.7323)" median over nonzero offsets (L242-244).
11. P7 (the square phase vector): "Exact for every `q`. **And it makes no difference to the length**: percentile of `L` among random blocked columns 0.5270. Order 1 per gear, order `pi(q)` as a joint constraint." (L416-420).
12. P8 (the depth profile): "2.4212 at the first column, 3.24-3.39 across the interior (independent-gear value `sum 2/g = 3.1805`, measured 3.2692 on a random blocked column), 3.7668 at the last blocked column (independent-gear value `sum 2/(g-2) = 3.7007`). `dep(k_0) = 1` iff `q^2 - 2` is prime: **0 exceptions in 2,260**. Orders 1 (dip, plateau) and 2 (spike)." (L422-426).
13. P9 (the per-offset depth law): "correlation **0.9694** across 193 offsets, range 2.0465 to 5.8209. The variance is not reproduced (correlation 0.5621, measured 2.7224 against 2.9171). Order 1 for the mean." (L428-431); "mean 3.3905 measured against 3.5962 predicted, max deviation 0.5888" (L286-287).
14. P10 (the forced square columns): "Column `k_0 - 6t^2` is blocked at every `q > 6t + 1` ...: **9,021 checked, 0 open**. Forward the nearest such column is at `i >= (2q+2)/3`, beyond the tooth arc ... Order 1." (L433-435).
15. P11 (the word's transitions): "The only forbidden transition is `g -> g` (12 zero diagonal cells for gears `<= 43`); every one of the 132 off-diagonal cells occurs. Order 2 (neighbour-of-hit)" (L437-439).
16. P12 (double strikes): "A gear strikes the path twice only if `min(d_g, g-d_g, g) < L`, and consecutive same-gear strikes are `d_g`, `g - d_g` or `g` apart. **0 exceptions each.** Order 1" (L441-443).
18. T5: "**BOTH CONFIRMED** (0 / 2,260; min at offset 0 in 666 of 2,212)" (L142).
19. Forward against backward, measured: "correlation of `L` and `L^-` **0.0589**; `L^- > L` at 1,074 of 2,260; the forward word equals the reversed backward word at **0 of 44** walks with `q <= 200`" (L215-217).
20. T9 (null): "the spectrum is the gear lines, `k_0` sits at percentile 0.37-0.50" (L146); "The largest peak is the gear-5 line `2/5` at every one of the 20 sampled `q`" (L321-322).
21. T10 (null): "percentile 0.5270; 47.3% of tooth walks longer" (L147); "The path `L` sits at percentile **0.505** (median over `q`) among its own section's blocked runs" (L317-318).
22. T11 (null): "`L_n` vs `L_{n+1}` correlation **0.0940** ...; the square gate is not inherited (open to shut 11 times, shut to open 4, shut to shut 13, open to open 1)" (L371-374). The frame across levels: "levels with `L < d`: **48 of 49** ...; levels starting on slot 11-13: **0 of 49**; ... **49 of 49**" for the depth-1 gate (L377-380).
23. T12 (scaling): table L347-358; "Overall `L`: min 1, median 25, mean 39.24, max **402 at `q = 8,699`**"; ratios to the twin-gap null by decade "1.176, 0.911, 1.029, 1.071, 1.001, 0.917, 0.988, 1.008, 1.006, 0.982" (L360-362).
24. The order-2 spike: "`P(g strikes x | x+1 open) = 2/(g-2)` and the expected depth becomes `sum 2/(g-2) = 3.7007` against `sum 2/g = 3.1805`" (L478-479); "kernel-checked as `AnchorChain.neighbour_of_hit`" (L479-480).

## Regularities whose mechanism is open

1. P3: `L < d` and `L^- < q - d` with "**2 exceptions in 2,260 walks** ...; none above `q = 53`" (L396-398). "the inequality itself is order `pi(q)`" (L400); "The lowest-order unexplained feature of the path's shape is therefore the length itself, and its sharpest small-scale form is P3" (L490-491).
2. P7 with T10: the phase vector is confined to "one part in `2^{pi(q)}` of the phase space" and "the length statistic does not notice it (percentile 0.5270 against 0.5). Why an order-`pi(q)` restriction of density `2^{-pi(q)}` leaves the covering length untouched is the branch's sharpest open question about interactions" (L498-502).
3. The two exceptions of P3 both sit "in the short direction of their own class" and "the maximum of (path length)/(arc) is **1.5000 in the short direction and 0.7692 in the long one**" (L210-212). Called "the short-arc explanation of both" (L519-520); no derivation beyond the arc lengths.
4. The depth variance at a fixed offset: "measured variance 2.7224 against 2.9171 predicted for independent gears, correlation 0.5621 across offsets" (L288-289). The document: "untested rather than unexplained" (L495).
5. The per-offset mean depth is reproduced in shape (correlation 0.9694) with "mean 3.3905 measured against 3.5962 predicted" (L286). The gap in the mean is not commented on.
6. "`L` tracks the twin-gap null to within 2% from `q = 200`" (L149). "That is a rate; stopped there." (L363).
7. The energy share of the gear lines of gears <= 43 "falls with `q`: 0.9909 (`q = 101`), 0.9934 (131), 0.6670 (307), 0.3903 (541), 0.2228 (2,161), 0.1280 (6,569), 0.0597 (11,467), 0.0799 (19,997)" (L323-325). mechanism: open.
8. Along chains "`L` increases at 25 of 29" level pairs (L371). mechanism: open ("Nothing crosses").

## Construction arguments

1. The start slot: "`q` is coprime to 30, so `q^2 = 1` or `19 (mod 30)` and `k_0 = 0` or `3 (mod 5)`: the walk's first column is pinned to one of two anchor-open slots. Since gear 5's teeth are `+-1 (mod 5)`, that single pinned residue fixes gear 5's entire pattern along the path in advance" (L447-450); "It also forces offset 1 to be blocked at every `q > 5`" (L452). Complete (order 0).
2. The offset transform: "`6(k_0+i) - 1 = q^2 + 6i - 2` and `6(k_0+i)+1 = q^2+6i`, so `g` strikes offset `i` iff `q^2 = 2-6i` or `-6i (mod g)`" (L455-456). Complete.
3. The bar: "`q^2` is a square, so `g` can reach offset `i` only if `2-6i` or `-6i` is a residue mod `g` - a quarter of the machine is barred from each offset, and at `i = 0` a half is" (L461-463). Complete.
4. The shallow start: "`q^2 = q x q` and every other tooth of `q` in the window carries `q m` with `1 < m < q`, whose factors are all gears - so `k_0` is the only column in the whole window where `q` is a sole striker" (L464-466). Complete.
5. The arcs: "`k_0 = -6^{-1} (mod q)` sits on a tooth with `d` ahead and `q-d` behind, one of them `~q/3` and the other `~2q/3` by `q mod 6`" (L468-469).
6. The far-end spike: "conditioning on `g` missing column `x+1` leaves both teeth available at `x`, so `P(g strikes x | x+1 open) = 2/(g-2)`" (L477-478). "No other pairwise law was needed anywhere in the branch." (L480-481).
7. The run-out: "a number `n <= q'^2` with no prime factor `<= q` is prime or `q'^2`, and no prime lies in `(q, q')`" (L51-52).
8. Forced columns only behind: "`q^2 - 36t^2 = (q-6t)(q+6t)`, blocked at every `q > 6t+1` ... Forward, `q^2 + 6i` is a square only for `i >= (2q+2)/3` ... - beyond the tooth arc in both classes. So the forced-composite square columns lie only behind the walk." (L291-294).
9. The 2/3 law and its excess: "two of the three non-5 residues are followed by a 5-residue" (L304-305); "The excess over `2/3` is a selection effect - a blocked run cannot end at a column whose successor is a 5-tooth" (L311-312).
10. Double strikes: "A gear `g` strikes the path twice only if `min(d_g, g - d_g) < L`, i.e. only if `g <= 3L + 1`" (L98-99).
11. The square phase vector: "Both phases are functions of `q^2 mod g`, and `q^2` is a square modulo every gear, so the walk's phase vector lies in the image of the squaring map" (L251-252).
12. Where the construction stops: "After orders 0-2 the path's *local* shape is fully accounted for ... What is not accounted for is **the first offset that every progression misses** - the length `L` - and its two-sided form P3. This is the covering question: `2 pi(q)` progressions with pinned separations `d_g` and square phases, and the question is where they leave a hole." (L483-488).
---

## The owner's words

1. "Owner's organising question for this branch, verbatim: *'How does the machine build the path, what parts of the machine contribute to the shape of the path, are those parts of the machine measured individually and understood and proven, and if they are, then work on figuring out how to prove their interactions' involvement in the path-shape.'*" (L21-24).

## Open leads

1. The free-phase test of P7: "it is testable: it predicts that a counterfactual family with free phases has the same `L` distribution as the real square-phase one" (L502-503); "That is either the reason the walk is short (and then it is a route) or a coincidence to be measured out on the counterfactual family. The measurement is stated above as the next test." (L553-554). Not run in this document. In this lane, walk_path.md (document 7) L316-326 reports a one-gear-at-a-time FREE against REAL re-phasing (max L 39.18 against 33.93); the two branches ran "in parallel without contact" (L16), and neither document connects the two.
2. The depth variance: "it is named here as the next thing to measure properly rather than as a result" (L495-496).
3. P3's inequality, "order `pi(q)`" (L400): no next step beyond naming it.
4. Spectra were taken on "20 sampled `q` from 101 to 19,997" (L164); the reversed-word test on "44 walks with `q <= 200`" (L216-217); P4 on "`q <= 4000`" (L404); chains on "29 consecutive level pairs" (L369).
5. T3's sharpened form: "the sharpened two-sided form is P3" (L140); the short-arc statement is given with its two exceptions and no proof.
6. "see `docs/novel/walk-path-transforms.md` for the split" (L19): the split between the two branches is deferred to a file outside this lane.
