# docs/proofs/21-collision-laws.md

## Objects

- Gear with separation and phase: "with **separation** `s_g` and **phase** `c_g` it **strikes** the columns `k = c_g` and `k = c_g + s_g (mod g)`. The real machine has `s_g = 3^{-1} (mod g)`"; "the **short arc** is `a_g = min(s_g, g - s_g)` and the **long arc** is `g - a_g`" (L31-35).
- `max_g(L)`: "the most columns of a run of `L` that gear `g` can strike, over its phases" (L40).
- `joint_max(B; L)`: "the most columns of a run of `L` that a set `B` of gears can strike between them (the size of the union), over all phase vectors" (L49-50).
- Block deficit and collision deficit: "`c_B(L) = sum_{g in B} max_g(L) - joint_max(B; L) >= 0`, and for a pair we write `c(g, h; L) = c_{{g,h}}(L)`, the **collision deficit**" (L51-55).
- Onset: "the **onset** `L0(g, h)` is the least `L >= 2` with `c(g, h; L) > 0`" (L57). Permanent onset: "`L1 = 1 + (last zero in [1, gh])`, beyond which `c > 0` for good" (L87-88).
- Twin pair of gears: "`(g, g+2)` with both prime" (L60).
- One-orbit reduction: "by CRT every phase vector is a diagonal translate ... Quantifying over all phases is therefore the same as sliding a window of length `L` over one period of the one fixed pattern `U_B = union_{g in B} ({0, s_g} + g Z)`" (L62-66).
- Four-point shape: "the four residues mod `gh` that both gears strike" (L72); "`{0, S_g, S_h, S_g + S_h}`" (L193).
- `bound_b(K, L)`: "the maximum, over every `K`-set of gears (those `>= L` granted 2 strikes each with no deficit ...), of the best block-`b` value of Theorem 5" (L141-143).
- `rho_b(S)`, `rate(B)`: "`rho_b(S) = sum_{g in S} 2/g - max over partitions into blocks of size <= b of sum_B rate(B)`, `rate(B) = sum_{g in B} 2/g - (1 - prod_{g in B} (1 - 2/g))`" (L162-163).
- `c_max`, `c_dis`: "the deficit under joint maximality" and "the deficit under disjointness" (L254-255).

## Laws, each with its status

- Theorem 1 (linear deficit law): "For every pair of gears `g < h`, with **any** separations, and every `L >= 1`, `c(g, h; L + gh) = c(g, h; L) + 4`"; "`c(g, h; L) >= 4 floor(L/gh)`; every zero of `c` lies in `[1, gh]`"; block form "`c_B(L + P) = c_B(L) + sum_{g in B} 2P/g - (P - prod_{g in B} (g - 2))`, which is `+4` for a pair and `4(g+h+k) - 8` for a triple" (L81-93). Status: "Proved by reasoning, with no computation in the argument" (L343); kernel note: "`proofs/ArcFloor.lean` (namespace `ArcFloor`) now carries Theorem 1 as `collision_add`" (L512). Checks: "228 pairs `g < h <= 97`, 248,334 instances | **0**"; random separations "120 draws, 67,400 instances | **0**"; triples "20 triples, 61,980 instances | **0**" (L366-371).
- "`|U| = gh - (g - 2)(h - 2) = 2g + 2h - 4`" (L189); "`c(g,h;gh) = 4` | 228 pairs | **0**" (L369).
- Theorem 2 (shared-arc law): "If two gears have the same short arc, `a_g = a_h = a`, then `c(g, h; a + 1) >= 1`" (L95-97). Status: proved by reasoning (L345). Check: "14,340 shared-arc configurations over all 253 pairs and all arcs, not only the real separation (value 1 in 13,328, value 2 in 1,012) | **0**" (L372).
- Corollary 2.1 (twin gears): "every twin pair `(g, g+2)` collides at `L = a + 1 = (g + 4)/3`" (L99-105). Status: the collision is proved by reasoning; the "exactly" uses Theorem 3 (L229-230). Checks: "twin pairs have onset exactly `a + 1` | 7 of 7 twin pairs to `(71, 73)`"; "twin pairs have onset `< g`; non-twin pairs do not | 7 of 7 and 246 of 246" (L373-374).
- Theorem 3 (arc floor): "For the **real** separation, `c(g, h; L) = 0` for every `2 <= L <= max(a_g, a_h)`" (L107-110). Status in the body: "CERTIFICATE, open" (L107); "253 pairs `g < h <= 97`, 5,009 instances, 0 exceptions; and the failure under random separations is 134 exceptions in 12,306 instances, carried by 134 of 759 draws" (L240-242). Status in the closing kernel note: "Theorem 3's arc-floor content as `collision_eq_zero_of_arcs` (zero collision on runs `2 <= L <= max arc` whenever both arcs are at least 2, with the arc-1 exception exact as `collision_two_of_arc_one`)";
- Theorem 4 (head collision, permanent collision of 5 and 7): "`c(5, 7; 16), c(5, 7; 22), c(5, 7; 28) = 1, 1, 2`"; "`c(5, 7; L) > 0` for every `L >= 21`, with `L = 20` the last zero" (L114-120). Status: "Proved by reasoning plus a table small enough to check by hand" (L349); the table: "the values at `L = 21..35` are `1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4`" (L258).
- "at `L = 28` gears 5 and 7 **cannot strike disjointly at all**, at any phase" (L255-256); "`c_max = 1, 1, 2`" and "`c_dis = 1, 2, undefined`" (L254-255). Status: computed over the period 35.
- Theorem 5 (block bound): for any partition of a covering set into blocks, "`L <= sum_{i} joint_max(B_i; L) = sum_{g in S} max_g(L) - sum_{i} c_{B_i}(L)`" (L123-126). Status: proved by reasoning (L345). Check: "the block bound never violated by an explicit cover | the 7 recorded covers, blocks of size 2 | **0**" (L377).
- Corollary 5.1: `bound_b(K, W(K))` table: `b = 1`: 26, 51, 72, 113; `b = 2`: 24, 46, 65, 102; `b = 3`: 21, 42, 61, 95; `b = 4`: -, 38, 55, 87, against `W(K)` = 28, 48, 60, 88 at `K = 3..6` (L145-152); "At `K = 7..10` block size 4 is not enough: `147, 178, 264, 335` against `140, 160, 228, 280`" (L156-157). Status: "proved by reasoning plus stated computations" (L140); the numerical half is a "Certificate, exhaustive over a stated finite range" over "64, 1,093, 4,944 and 82,160 subsets" (L353-356).
- "At `K = 4` the whole margin is one pair deficit, `c(5, 7; 48) = 5`, applied to the set `{5, 7, 11, 13}` where counting alone gives 51" (L298-299).
- Recorded fact 6 (order obstruction): "the least block size with `rho_b < 1` is" 1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`; "so `b >= K - 3` from `K = 6` on" (L167-172). Status: "Recorded fact, neither proved nor claimed general" (L358).
- All-pairs increment: net rate "`(2/q')(1 - 2 sum_{g in M} 1/g)` which turns **negative** once `sum_{g in M} 1/g > 1/2`, that is from `M = {5,7,11,13}` on (`1 - 2 sum 1/g` runs `+0.600, +0.314, +0.133, -0.021, -0.139, -0.244, -0.331` ...)" (L280-283).
- "at `K = 5`, `rho_2 = 0.997 < 1` but `bound_2(5, 60) = 65 > 60`" (L320-321).
- Measurements (stated as "measurements, not results"): "at the real machines `m11..m23` the record stretch is almost exactly maximal gear by gear (the shortfall from per-gear maximality is `0, 1, 0, 1, 2`)"; "the sum of the pairwise deficits at the record length tracks that price to within one unit at four of five rungs (`1, 0, 5, 12, 14` against `1, 2, 5, 10, 15`)"; "The valid matching part is much smaller -- 27% of the price at `m23`" (L465-472).
- Kernel note additions: "the rich direction's law as `coincidence_add`"; "the near gear needs only `3 <= g`"; "green at 1231 jobs; axioms standard; zero sorries" (L512).

## Regularities whose mechanism is open

- "twin pairs have onset `< g`; non-twin pairs do not | 7 of 7 and 246 of 246 | **0**" (L374): the non-twin half has no proof or mechanism in this document.
- Shared-arc deficit "value 1 in 13,328, value 2 in 1,012" (L372): when the value is 2 is not explained.
- "at the real machines `m11..m23` the record stretch is almost exactly maximal gear by gear (the shortfall from per-gear maximality is `0, 1, 0, 1, 2`), so the record's whole price is overlap" (L466-468): a measurement.
- "the sum of the pairwise deficits at the record length tracks that price to within one unit at four of five rungs (`1, 0, 5, 12, 14` against `1, 2, 5, 10, 15`)" (L468-470): called "an accounting coincidence".
- The block-size ladder `1, 2, 2, 3, 4, 5, 6, 7, 8, 8` (L170): "no argument here shows that the ladder continues, only that it does so to `K = 12`" (L315-316).
- The four `bound_b` values that matter are "each attained at the `K` smallest gears" (L297-298): reason: open stated.
- Arc floor: in the body, 0 exceptions in 5,009 instances with "No proof is on record" (L234, L240-241); the closing kernel note records a kernel proof with weaker hypotheses (L512).

## Construction arguments

- One-orbit reduction: "the moduli are pairwise coprime, so by CRT every phase vector is a diagonal translate" (L62-63), so all phases is one window slid over one period. No
- Linear deficit: "A window of length `L + gh` starting at `t` is the window `[t, t + L)` together with the full period `[t + L, t + L + gh)`, which contains exactly `|U|` marks whatever `t` is. So every window count rises by exactly `|U|`" (L185-187); "The `4` is exactly the number of residues mod `gh` that **both** gears strike" (L192). No
- Shared arc: "A run of `a + 1` columns has room for exactly one arc of length `a`, and there is only one place to put it" (L215-216); "If both gears strike two columns, by step 8 both strike the same two columns, the two ends, and the union has size 2" (L220-221). No
- Arc floor: the offered mechanism "\"below the larger short arc neither gear can be forced onto the other\""
- Permanent collision of 5 and 7: "For `L >= 36`, Theorem 1 gives `c(5, 7; L) = c(5, 7; L - 35) + 4 >= 4 > 0`" (L259). No
- Block bound: "Every column of the run is struck by some gear of `S`, hence lies in the union of the strikes of the block containing that gear" (L268-269).
- Why all pairs cannot be subtracted: "subtracting every pairwise deficit subtracts each higher-order coincidence repeatedly" (L278-279); the net rate "turns **negative** once `sum_{g in M} 1/g > 1/2`, that is from `M = {5,7,11,13}` on" (L281-282).
- Order obstruction: "capacity is an order-1 sum `sum 2/g` while the truncated tail's leading term is order 2, and a partition into blocks of size `b` allows only about `K/b` of the pairs" (L316-318).

## The owner's words

none (no statement is attributed to the human; the source line refers to "the eight predictions and their verdicts" of the branch document `research/proof/collision_laws.md`, L501-502, which are not listed in this file).

## Open leads

- "The one candidate the branch leaves open, and it is weak: a statement of the form \"at every `L`, some growing number of disjoint pairs of the machine's gears are past their permanent onset\" would give a deficit growing with `K` rather than a fixed one. Item 6 says a fixed number of pairs is not enough; nothing here supplies a growing number, and nothing here forbids it" (L493-497).
- "the exhaustive maximum at block size 5 and above was not run" (L387).
- "no argument here shows that the ladder continues, only that it does so to `K = 12`" (L315-316).
- The Status section still reads "Kernel: **none**. Nothing in this file is in Lean" (L341) and "The arc floor has no proof" (L384), while the kernel note at L512 records `ArcFloor.collision_add` and `collision_eq_zero_of_arcs`; the body was not revised.
- The kernel note names "the rich direction's law as `coincidence_add`" (L512); "the rich direction" is not explained in this file.
- Theorems 2, 4 and 5 are not named in the kernel note (L512).
- "Two smaller readings of the record are worth stating and are measurements, not results" (L465-466): "the record's whole price is overlap" (L468) is not followed in this file.
- "What a new gear costs the adversary is not a bounded number of pairwise collisions but a share of every higher-order overlap" (L460-462): stated; no law for that share is given.
- "blocks whose period exceeds 9,000,000 are not evaluated and that block option is dropped" (L300-301).
- The random-separation rows are "**sampled**, not exhaustive" (L380).
