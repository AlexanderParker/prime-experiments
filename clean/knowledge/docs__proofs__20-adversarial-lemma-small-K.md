# docs/proofs/20-adversarial-lemma-small-K.md

## Objects

- Gear, strike, teeth: "A **gear** is a prime `g >= 5`; it **strikes** column `k` iff `g` divides `6k-1` or `6k+1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} (mod g)`" (L23-24).
- Separation and arcs: "their **separation** is `d_g = 2 u_g = 3^{-1} (mod g)`; the **short arc** is `a_g = min(d_g, g - d_g)` and the **long arc** is `g - a_g`" (L25-27).
- Run, cover, phase: "A **run of `L`** is `L` consecutive columns. A set `S` of gears **covers** a run of `L` if there are phases -- one integer per gear, the position of one of its teeth -- making every column of the run struck by some member of `S`"; "gear `g` at phase `c` strikes the columns `k = c` and `k = c + d_g (mod g)`" (L29-33).
- `F(S)`: "the least `L` that `S` cannot cover" (L35).
- `A(K)`: "`A(K) = max{ F(S) : S a set of K distinct primes >= 5 }`, the least run length that **no** `K` primes cover" (L37-39). Convention: "`A(4) = 16` means \"some four primes cover 15 consecutive columns and no four primes cover 16\"" (L47-49).
- `W(K)`: "`W(K) = (p_{K+1}^2 - 1)/6`, with `p_j` the `j`-th prime above 3, is the window the conjecture's route (file 01) attaches to a machine of `K` gears: `W = 8, 20, 28, 48, 60, 88, 140, 160, 228, 280` at `K = 1..10`" (L39-41).
- `maxstrike(g, L)`: "`2 floor(L/g) + e`, `e = 2` if `(L mod g) > a_g`, 1 if `1 <= (L mod g) <= a_g`, 0 if `L mod g = 0`" (L72-73).
- Types at level `L`: "the primes with `g - a_g <= L-1` (equivalently `g <= (3L-2)/2`), one by one; for each even `a < L` a *domino of arc `a`* with multiplicity the number of primes among `{3a-1, 3a+1}` that are big at `L`; and one *single-column* type of unbounded multiplicity" (L92-94).
- `T(L)`, `S`, `m`, auxiliary gears: "`T(L) = {primes 5 <= g < L}`"; "`S` be those of them that lie in `T(L)` and `m = |S|`"; the other `K - m` gears are the auxiliary gears (L148-150).
- Holes `H`, `D(g)`, `M(H)`: "`H` be the set of columns of the run that `S` leaves unstruck"; "`D(g) = {a_g, g - a_g} n [1, L-1]`"; "`M(H)` is the largest number of pairwise disjoint pairs of holes that can be assigned injectively to distinct primes `g >= L` with the pair's distance in `D(g)`" (L154-162).
- Counting filter (C): "`sum_{g in S} maxstrike(g, L) + 2 (K - m) >= L`" (L152). Matching filter (M): "`|H| - M(H) <= K - m`" (L160).
- Head collision: "`maxstrike(5, L) + maxstrike(7, L)` is 12, 16, 20 at `L = 16, 22, 28`, but the largest number of columns gears 5 and 7 can strike *together* is 11, 15, 18" (L241-242).
- The 0/1 feasibility program over the type list (L279-284).
"`eta_max` ... is the union bound `sum_g 2 ceil(L/g) / L` on the collapsed gears plus `4/g^2` on the head" (L361-362).
- Tiler function `h_S(L)`: named in "a lower bound on the tiler function `h_S(L)` -- \"`k` prime gears cannot leave fewer than `2(K-k)+1` holes in a run of `W(K)` columns\"" (L465-467).
- Free-residue adversary: "the record of the *free-residue* adversary, the one `the_wall.md` face 5a names as strictly stronger than the root" (L398-399).

## Laws, each with its status

- Theorem A (adversarial lemma for `K <= 10`): "No `K` primes above 3, each striking two residue classes at its own separation `3^{-1} (mod g)` with any phase, cover `W(K) = (p_{K+1}^2 - 1)/6` consecutive columns" (L53-55). Status: "Kernel: **none**. Nothing in this file is in Lean" (L320); "Proved by a finite certificate that is a computation rather than a hand-checkable object ... Its ten infeasibility results come from HiGHS through `scipy.optimize.milp`" (L335-337); corroboration (i)-(iv) listed "in the absence of a checkable infeasibility certificate" (L337-344).
- Theorem B (exact ladder): "`A(K)` = 2, 5, 7, 16, 22, 28" at `K = 1..6`; "the longest run `K` primes can cover is `1, 4, 6, 15, 21, 27`, and covers of exactly those lengths exist" (L57-63). Status: `A(1) = 2`, `A(2) = 5` "Proved by reasoning, with no computation anywhere in the argument" (L322-323); `A(3) = 7` "Proved by reasoning plus a table small enough to check by hand" (L325-326); "`A(4) = 16` (5 cases, 6,595 phase vectors, 1,005 search nodes), `A(5) = 22` (18 cases, 756,870 phase vectors, 15,475 nodes, of which four cases need the matching filter), `A(6) = 28` (53 cases, 29,418,815 phase vectors nominal, 266,643 nodes ..., of which two cases need the matching filter)" by "reasoning down to a stated finite list of cases, each case then settled by exhaustive enumeration in a script" (L328-333).
- Lemma 1 (arc law): "For every gear `g`, `3 a_g = g -+ 1`; hence `a_g` is **even**, the long arc `g - a_g = 2 a_g -+ 1` is **odd**, and `g = 3 a_g +- 1`" (L67-68). Status: proved by reasoning (L322).
- Lemma 2 (capacity): gear `g` strikes at most `maxstrike(g, L)` columns in a run of `L`, "and the bound is attained. In particular every gear with `g >= L` strikes at most 2" (L70-75). Status: proved by reasoning.
- Lemma 3 (span lemma): "`t` **even** forces `t = a_g` and `g in {3t - 1, 3t + 1}`; `t` **odd** forces `t = g - a_g` and `g in {(3t-1)/2, (3t+1)/2}`. So at most two primes in all can strike two columns of the run at any given distance, and which two is decided by the distance alone" (L77-84). Status: proved by reasoning.
- Lemma 4 (type lemma): if `g - a_g >= L` the struck set is "`{}`, `{i, i + a_g}` with `i + a_g <= L-1`, `{i}` with `i < a_g` or `i >= L - a_g`, a list depending on `a_g` alone" (L86-91). Status: proved by reasoning.
- Monotonicity: "if `K` gears cover a run of `L` they cover any shorter run inside it, so the coverable lengths form an initial segment and `A(K)` is exactly the threshold" (L142-144). Status: proved by reasoning.
- Explicit covers: `K = 1`: `5@0`; `K = 2, L = 4`: `5@0, 7@3`; `K = 3, L = 6`: `5@0, 7@3, 11@0`; `K = 4, L = 15`: `7@0, 5@1, 11@9, 17@4`; `K = 5, L = 21`: `5@0, 11@8, 29@3, 7@4, 23@6`; `K = 6, L = 27`: `5@3, 23@1, 11@2, 37@16, 7@0, 17@5` (L174-180). Status: "checked by direct arithmetic".
- `A(4)` case table: five subsets survive (C), with "max columns S can strike" 11, 13, 13, 11, 14 and "holes at best" 5, 3, 3, 5, 2 against `2(K-m)` = 4, 2, 2, 2, 0 (L226-236). Status: the fourth column is "the exact maximum, over all phase vectors of `S`" by enumeration (L233-235).
- Head collision numbers: sums 12, 16, 20 against joint maxima 11, 15, 18 at `L = 16, 22, 28` "(35 phase pairs at each `L`)" (L241-243). Status: enumerated.
- `A(5)` matching cases: `{5,7,11}` leaves `[4,10,15,17]`, `M = 0`; `{5,7,11,13}` leaves `[10,15]` (distance 5); `{5,7,11,17}` leaves `[15,17]` (distance 2); `{5,7,11,19}` leaves `[10,15]` (distance 5) (L250-254). "No prime `>= 22` has short arc 2 or long arc 5" (L257-258).
- `A(6)` matching cases: `{5,7,11,17}` leaves `[3,6,11,13]`, "of the six distances 3, 5, 7, 8, 10, 2 only 10 is spannable by a prime >= 28 (29 or 31)"; `{5,7,11,17,23}` leaves `[6,13]`, "distance 7, spannable only by `(3*7-+1)/2 = 10, 11`; 11 < 28 and is spent" (L265-271).
- Program results: infeasible at `L = W(K)` for `K = 1..10` with 53 to 34,099 binaries (L286-293). "The same program is infeasible at `L = A(K)` for `K = 1..10` -- `A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88` -- and feasible at `L = A(K) - 1` with an explicit cover; with monotonicity that is the stronger statement `A(K) < W(K)`, the ratio running `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31`" (L297-300). Status: solver result.
- Gate: "`F({5..q}) = 5,7,11,18,25,34,43,58` at `q = 7..31` reproduced" (L309).
- "`F(M) - 1 <= A072753` is therefore a theorem, verified: 1, 4, 6, 10, 17, 24, 33, 42, 57, 87 against 2, 4, 10, 24, 31, 42, 60, 74, 94, 117 at `{5}` to `{5..37}`, equal at `{5,7}` alone" (L403-405). Status: stated as a theorem by the CRT reading of `j_2` (L399-402).
- "`A(K) >= F({5..p_K})` at every `K` (with equality at `K <= 3` and at `K = 10`, `arc_multiset.md` R1)" (L457-458). Status: recorded.
`{5,7,11,23,29}` covers 21 with `eta = 0.698`; `{5,7,11,13,17,23,31,37,47}` covers 67 with `eta = 0.923`" (L353-356).

## Regularities whose mechanism is open

- "the recorded ratio `A(K)/W(K)` is flat at `0.26-0.37` over `K = 4..12` with no proof that it stays bounded" (L464-465); the listed ratios `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31` (L299-300).
- The leftover holes land at distances no free prime spans: "the leftover positions can be finished off only at particular distances, and usually they are at the wrong ones" (L18-19); "In each of the last three rows the two surviving holes sit at a distance that only gear 5 or gear 7 could span -- and both are already spent inside `S`" (L256-257). Which holes are left is found case by case by enumeration; no general reason is given for where they fall.
- Head collision: "The two smallest gears cannot both be maximal and disjoint" with deficits 1, 1, 2 at `L = 16, 22, 28` (L241-243, L441-442): found over 35 phase pairs at each `L`; "the same thing recurs at `K = 5` and `K = 6`" (L239); no statement for general `L`.
- "`A(K) >= F({5..p_K})` at every `K` (with equality at `K <= 3` and at `K = 10`)" (L457-458): the equality at `K = 10` is recorded without a reason.
- "the fixed separation costs more than the free choice of primes buys at every `K` except `K = 2`, where both are 4" (L392-393): stated from the two tables.
- Most cases close by hole count alone: 14 of 18 at `K = 5`, 51 of 53 at `K = 6` (L246, L262).

## Construction arguments

- Arc law: "`3 d_g = 1 (mod g)` and `1 <= d_g <= g-1` give `3 <= 3 d_g <= 3g - 3`, so `3 d_g in {g+1, 2g+1}`" (L100-101); hence the short arc is even and the long arc odd (L108-109). No
- Capacity: "the struck columns of `g` are periodic of period `g`, two per period, at distances `a_g` and `g - a_g` alternately" (L111-112); "If `g >= L` then `q = 0` and `e <= 2`" (L118). No
- Span: "`g >= L` means each residue class mod `g` meets the run at most once, so the two struck columns are in different classes and their difference satisfies `t = +-d_g (mod g)` ... the parity of `t` decides which" (L120-123). No
- Type: "the partner tooth sits at `i + a_g` or `i - a_g` in the integers ... and it must be outside the run" (L129-131). No
- The split: "By Lemma 2 the other `K - m` gears strike at most two columns each" (L149-150); "Each auxiliary gear covers at most two holes, and by Lemma 3 it covers two only if their distance `t` lies in `D(g)`" (L155-156).
- `A(1) = 2`: "A gear never strikes two adjacent columns (file 02(d)), so no gear covers a run of 2" (L187-188). `A(2) = 5`: "two gears strike at most 4 < 5" (L191). `A(3) = 7`: "Every one of the twelve contains a distance no prime `>= 7` spans (1 or 3), or asks twice for a distance that only the single prime 7 supplies" (L219-220).
- `A(5)`: "the two surviving holes sit at a distance that only gear 5 or gear 7 could span -- and both are already spent inside `S`. No prime `>= 22` has short arc 2 or long arc 5" (L256-258).
- Where the argument by reasoning stops: "Proved by reasoning, with no computation anywhere in the argument: Lemmas 1-4; monotonicity; the split and both filters; `A(1) = 2`; `A(2) = 5`" (L322-323); from `A(4)` on "each case then settled by exhaustive enumeration in a script" (L328-329); and "There is no argument here that passes from `K` to `K+1`; each `K` is a separate finite computation whose cost grows with the item list" (L462-463).
---

## The owner's words

none (no statement is attributed to the human; the source list says `research/proof/dead_branches_reopened_2.md` "reading-as-a-whole item 1, which set this round", L493).

## Open leads

- "the open lemma `A(K) < (p_{K+1}^2 - 1)/6` for all `K`" (L455).
- "the recorded ratio `A(K)/W(K)` is flat at `0.26-0.37` over `K = 4..12` with no proof that it stays bounded" (L464-465).
- "The residual named on the record is unchanged: a lower bound on the tiler function `h_S(L)`" (L465-466).
- "the lemma is the covering form of the route of file 01 and the one formulation face A does not forbid (`the_wall.md` 5d, 5e)" (L479-481): named as the one formulation not forbidden; no induction on `K` is recorded.
- "Kernel: **none**. Nothing in this file is in Lean" (L320).
- Theorem A rests on a solver "in the absence of a checkable infeasibility certificate" (L337-338); the solver-free corroboration is stated for `K <= 6` (L338-339) and `K <= 5` (L339-340); for `K = 7..10` the listed corroboration is agreement of the `A(K)` values with round 50's implementation, "cross-checked at `K = 7, L = 37` by brute force" (L340-343).
- The head collision is named "because the same thing recurs at `K = 5` and `K = 6`" (L239); it is not stated or tested beyond `L = 16, 22, 28`.
- "the recorded values `A(K)` for `K = 1..12` ... here re-derived independently for `K <= 10`" (L379-380): `K = 11, 12` are not re-derived here.
- "the converse (every listed set is realised) is true for the pairs and the singletons but is not needed" (L139-140).
- "**Erdos problem #689** ... is adjacent in shape and open" (L430-431).
- "Outputs land in `research/anchor235/r53/results/` (untracked)" (L316).
