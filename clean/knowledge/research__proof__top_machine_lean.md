# research/proof/top_machine_lean.md

## Objects

3. `StrikesR` / `OpenN` : the "residue form", "`r % g = 0 ∨ (r + 2) % g = 0`".
4. `ColOpen G k` : "column coordinate", "`∀ g ∈ G, ¬ ((g : ℤ) ∣ 6 * k - 1 ∨ (g : ℤ) ∣ 6 * k + 1)`". Lines 26-27: "`G` is an arbitrary `Finset ℕ`. **No theorem assumes primality**". R33:
5. `anchor m j` (lines 220-221): "`if j < (m + 1) / 2 then 4 * j else 4 * (j - (m + 1) / 2) + 1`", the domino anchor of gear `j`.
6. `SignR` / `SignsN` (lines 318-319): "`SignR g n := n % g = 1 ∨ (n + 1) % g = 0`; two residues per gear, `1` and `g - 1`". R34:
7. `off g y` (lines 402-405): "the least `j >= 0` with `g | y + j`, i.e. `(-y) mod g`".
8. `Res` / `mexS` (lines 424-426): `Res G x` = union over gears of `{off g x, off g (x + 2)}`; `mexS` its mex.
9. `StrikesN` / `OpenNum` (lines 467-468): "The single-number view": `(g : ℤ) ∣ n`; no gear divides `n`.
10. `IsStart G n` (lines 469-470): "`OpenNum G n ∧ OpenNum G (n + 1) ∧ OpenNum G (n + 2)`" (a run-of-three start, the "twin candidate").
11. `Res3` / `mexT` (lines 471-473): three offsets per gear and their mex.
12. `BothR` / `BothN` (lines 554-555): "`¬ StrikesR g r ∧ ¬ StrikesR g (r + d)`", and for every gear.
13. `CorrTeeth g d` / `corrCoeff g d` (lines 572, 594-597): "`{off g 0, off g 2, off g (d:ℤ), off g ((d:ℤ)+2)}`"; the per-gear factor `g - 2`, `g - 3` or `g - 4`. R35 (lines 692-708), with line 711: "The owner's vocabulary: tier 1 is the motor, tier 2 the wheels, `cut q k` is tier `k`'s period and the lower edge of tier `k + 2`":
14. `gearsIoc a b` / `primesLE C` : primes in `(a, b]`; `gearsIoc 1 C`.
15. `cut q` : `cut q 0 = q`, `cut q 1 = ∏ gearsIoc 1 q`, `cut q (k+2) = ∏ gearsIoc (cut q k) (cut q (k+1))`.
16. `tier q` : `tier q 0 = ∅`, `tier q 1 = gearsIoc 1 q`, `tier q (k+2) = gearsIoc (cut q k) (cut q (k+1))`.
17. `stack q k` : union of `tier q (j+1)` for `j <= k`.
20. `CutMono q k` : "`∀ j < k, cut q j ≤ cut q (j + 1)`". R36 (lines 906-918):
21. `trace g n L` : "what gear g shows in [0, L)".
22. `Piece x` / `CoveredBy S k` / `domCost S` : "`{x, x + 2}` -- a distance-2 domino"; `S` inside the union of at most `k` pieces; "`sInf {k | CoveredBy S k}` -- D(S)".
23. `run a j` : "`(Finset.range j).image (fun i => a + 2 * i)`".
24. `core G L` / `tailG G L` : gears `g ≤ L + 1` / gears `L + 1 < g`.
25. `uncovered C n L` : cells of `[0, L)` struck by no gear of `C`.
26. `Coverable G L` : "`∃ n : ℤ, ∀ i : ℕ, i < L → ¬ IsOpen G (n + (i : ℤ))`"; "literally the membership predicate of `parity_law`'s set" (line 921). R37 (lines 1219-1234):
27. `ConsecOpen` / `ConsecOpenN` : "n and n + d are consecutive open pairs: both open, nothing open strictly between"; residue form.
28. `Ncount G d` : "the census N_d(G): residues mod the wheel at which n, n + d are consecutive open".
29. `Offs d S` / `E d S g` : "the offsets n must avoid, and E_g(S) = their negatives mod g".
30. `AvoidN G F n` : "`∀ g ∈ G, n % g ∉ F g`", "the general per-gear avoidance predicate behind K3". R38 (lines 1422-1431; namespace `ArcFloor`, an engine object, lines 1398-1401):
31. `Hit g s c k` / `strikeSet g s c L` : "gear g, teeth at cyclic separation s, phase c: column k is struck iff k = c or c + s (mod g)"; the struck columns of the run `[0, L)`.
33. `maxStrike` / `minStrike` : sup / inf over phases of the strike count, "max_g(L)", "min_g(L)".
34. `jointMax` / `jointMin` : sup / inf over independent phase pairs of the union's size.
35. `collision` / `coincidence` : "`maxStrike g s L + maxStrike h t L - jointMax g s h t L` -- c(g,h;L)"; the same with `min` -- "k(g,h;n)".
1. `SmallFactor q n` (line 1584): "`∃ p, p.Prime ∧ 5 ≤ p ∧ p ≤ q ∧ p ∣ n` -- a gear of {5..q} divides n".
2. `Blocked q k` (line 1585): "`SmallFactor q (6 * k - 1) ∨ SmallFactor q (6 * k + 1)` -- column k struck".
3. `W q'` (line 1586): "`(q' ^ 2 - 1) / 6` -- the square column".
4. `MaxRun q a b` (lines 1587-1588): "maximal run a..b": every column `a..b` blocked, `a - 1` and `b + 1` not blocked.
5. `hgap` (lines 1593-1595): "'`q'` is the next prime after `q`' enters only as `hgap : ∀ p, p.Prime → p < q' → p ≤ q` (no prime strictly between)".
6. Home column and exception set (lines 1640, 1656-1658): "the home column `(q' + 1)/6`", "the square column `W`", "the document's `N_1 ∪ N_2`".
7. `Rough B n`, `PrimeOrSemiprime B n`, `primesIn N` (lines 1760-1761): "no prime factor below B"; "the primes in [5, N]".
8. `Covered / leftover / run / record` (lines 1761-1762): "for an abstract `Struck : N -> Prop`".

## Laws, each with its status

All rows below are stated as kernel theorems (namespace `TopMachine` unless marked); status as written in the document's ledgers. R32 ledger (lines 53-83), all "proved" unless noted:
| # | law | Lean name | hypothesis | line |
|---|---|---|---|---|
| 1 | L1 teeth | `strikesR_iff` | `3 ≤ g` | 55 |
| 2 | L1 count `g-2` | `card_open_residues` | `3 ≤ g` | 56 |
| 3 | L2 arcs `(g-3, 1)` | `open_residues` | `3 ≤ g` | 57 |
| 4 | L2 shield `n = -1` | `not_strikes_neg_one` | `2 ≤ g` | 58 |
| 5 | L3 partner law | `partner` | none | 59 |
| 6 | L3 dominoes `{x, x+2}` | `strikes_iff_domino` | none | 60 |
| 7 | L4 forbidden gap 4 | `open_of_open_add_four`, `no_gap_four` | none | 61 |
| 8 | L5 wheel count `prod (g-2)` | `wheel_count` | gears `≥ 3`, pairwise coprime | 62 |
| 9 | L5 CRT engine | `card_filter_crt` | `a, b` coprime, residue-invariant predicates | 63 |
| 10 | L6 shield open | `shield_open` | gears `≥ 2` | 64 |
| 11 | L6 antipode `n = 2`, `n = -4` | `two_open`, `neg_four_open` | gears `≥ 5` | 65 |
| 12 | L6 origin clump | `clump_open`, `origin_clump` | gears `≥ q' ≥ 3` | 66 |
| 13 | L7 mirror | `strikes_mirror`, `open_mirror` | none | 67 |
| 14 | L7 unique fixed point | `mirror_fixed_iff` | none | 68 |
| 15 | L8 sufficiency | `strikes_affine`, `open_affine` | `c = ±1` mod each gear | 69 |
| 16 | L8 necessity, one gear | `affine_teeth` | `g` odd, `g ∤ c` | 70 |
| 17 | L8 adjacency | `affine_step` (+ `affine_one`, `affine_neg_one`) | none | 71 |
| 18 | L8 group is exactly `(Z/2)^m` | - | "R32: **will not close**; **closed in R33**" | 72 |
| 19 | L10 run `< q' - 2` | `no_long_run`, `run_lt` | `5 ≤ q'`, `q' ∈ G` | 73 |
| 20 | L10 run `q' - 3` attained | `run_attained` | gears `≥ q' ≥ 3` | 74 |
| 21 | L10 chain `< q' - 1` | `no_long_chain2`, `chain2_lt` | `q'` odd, `3 ≤ q'`, `q' ∈ G` | 75 |
| 22 | L10 chain `q' - 2` attained | `chain2_attained` | `q'` odd, gears `≥ q' ≥ 3` | 76 |
| 23 | L12 chain law | `chain_law` | none | 77 |
| 24 | L13 merge law | `merge_law` | none | 78 |
| 25 | L17 parity, upper bound | `parity_core`, `parity_upper` | gears odd and `> 2m + 1` | 79 |
| 26 | L17 parity, attainment | - | "R32: **will not close**; **closed in R33**" | 80 |
| 27 | L19 conjugacy | `strikes_iff_col`, `conjugacy` | `6k ≡ n+1` mod each gear | 81 |
| 28 | L19 the column exists | `exists_column` | `gcd(6, W) = 1`, gears `∣ W` | 82 |
| 29 | L19 against `Census.lo/hi` | `conjugacy_census` | `1 ≤ k` | 83 |
R33:
30. `exists_crt`, `crt_unique` (lines 185-202): Finset-indexed CRT, existence and uniqueness modulo the product. Proved, pairwise coprime.
31. `exists_avoiding` (lines 207-211): `V.card < g` gives a residue avoiding `V`. Proved ("pigeonhole").
32. `parity_attained` (lines 235-237, 248-250): a run of `2 * G.card - G.card % 2` struck pairs exists. Proved; hypothesis pairwise coprime only: "The lower bound needs NO size and NO oddness hypothesis".
33. `parity_law` (lines 239-247): "`parity_law` is L17 in full: the longest run of consecutive struck pairs is EXACTLY `2m - (m mod 2)`" (an `IsGreatest`). Proved; gears odd, `2m + 1 < g`, pairwise coprime.
34. L8 necessity assembly (lines 265-288): `symm_not_dvd_mul` ("No primality, no size beyond `g ≥ 2`"), `isolate` (gears `≥ 5`), `affine_gear`. Proved.
35. `affine_group_of_unit`, `affine_group`, `affine_group_form` (lines 291-306): every symmetry is "`n ↦ c(n + 1) - 1` ... with `c = ±1` modulo every gear". Status (line 386): "proved (necessity unconditional for prime gears; general form under invertibility)".
36. `exists_symmetry` (lines 312-314): every sign vector occurs. Proved, by CRT.
37. `sign_count` (lines 322-323): the count is `2 ^ G.card`. Proved; gears `≥ 3`, pairwise coprime. R34 (ledger lines 657-665):
38. `off` lemmas (lines 409-415): `off_lt`, `dvd_add_off`, `off_eq_of_dvd`, `off_eq_iff`, `off_zero`, `off_two`. Proved.
39. L30 `mex_form` (lines 428-442): "**the next open pair at or after `x` is exactly `x + mexS G x`**" (`IsLeast`). Proved; "`2m < g` (openness half only)" (line 659).
40. L31 `mexS_le`, `mexS_le_parity` (lines 448-460): `mexS ≤ 2m`; `mexS ≤ 2m - (m mod 2)`. Proved; gears odd, `2m + 1 < g` for the sharp form.
41. L34 `triple_mex_form`, `mexT_le` (lines 475-481): the next run-of-three start is `x + mexT G x`; `mexT ≤ 3m`. Proved; `3m < g`.
42. L35 `triple_upper`, `triple_attained`, `triple_law` (lines 486-500): "`triple_law` is **L35 in full: `F_3(G) = 3m` exactly**". Proved; `3m + 3 <= g`, pairwise coprime.
43. L45 triple holes (lines 530-546): `start_of_start_add_two`, `start_of_start_add_three`, `no_start_gap_two_three`, `no_start_gap`: "the twin-candidate gap census has holes exactly at 2 and 3". Proved; "**No hypothesis whatever** - not even `0 < g`".
44. L45 pair hole `d = 4` (lines 548-549, 665): `no_pair_gap_four`. Proved, none.
45. L44 `corr_prod`, `card_both_residues`, `corrTeeth_card_*`, `pair_corr` (lines 557-609): the count of `n` with `OpenN G n ∧ OpenN G (n + d)` over a period is `∏ corrCoeff g d` (factors `g - 2` / `g - 3` / `g - 4`, table lines 582-587). Proved; `5 <= g`, pairwise coprime. R35 (ledger lines 867-880):
46. Stride containment (lines 721-728): `card_dvd_window_le_one`, `card_strikes_window_le_two`, `spans_two_below`, `stride_containment`: a gear of tier `k + 3` strikes at most 2 pairs in any window of one period of tier `k + 1`. Proved; `P < g`.
47. `isOpen_add_period`, `tier_pattern_repeats` (lines 729-736). Proved.
48. Non-containment (lines 741-753): `lt_prod_of_two_le`, `not_spans_self`, `gear_le_period_below`, `not_spans_below`. Proved; "tier has 2 or more gears".
49. Exhaust cap `exhaust_home_or_echo` (lines 758-759): `C < n ≤ C^2`, `C < p`, `p ∣ n` give `n = p` or a prime `≤ C` divides `n`. Proved; "**Primality of the exhaust gear is never used**" (line 766).
50. `openNum_iff_prime`, `open_iff_twin` (lines 760-763): on `(C, C^2]` open for `primesLE C` iff prime / iff twin primes. Proved; `2 <= C`.
51. `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent`, `stack_open_iff_twin` (lines 774-783). Proved under `CutMono` in R35; "unconditional for every prime base `q >= 5`" after R36 (lines 1133-1135).
52. `le_prod_primesLE` (`n <= n#`), `cut_zero_le_one`, `cutMono_one`, `stack_one`, `wheels_open_iff_twin` (lines 796-810): "motor plus wheels leave a pair open on `(q#, (q#)^2]` iff it is a twin prime", "**no hypothesis beyond `q >= 2`**". Proved (Bertrand).
53. Zone laws (lines 815-831): `smooth_zone_num`, `smooth_zone` ("L46 exactly"), `wheels_smooth_zone`, `quiet_zone` ("the manager's reading of R4.b.vii, arithmetic half": open on `n ≤ Q^2` iff `n = s * P`, `s` smooth, `P = 1` or a prime above `Q`). Proved. R36 (ledger lines 1171-1188):
54. L67 tail piece (lines 927-934): `trace_subset_domino`, `trace_card_le_two`, `trace_one_parity`. Proved; "**no hypothesis except `L + 1 < g`**".
55. L67 two teeth, two separations (lines 939-946): `trace_subset_off`, `off_pair_diff`. Proved.
56. L67 ends-joining (lines 949-971): `trace_crosses_parity_iff` (crossing parity iff `g ≤ L + 1`, for `g` odd, `5 ≤ g`, `4 ≤ L ≤ g`) and `ends_join_iff` (striking both `0` and `L - 1` iff `g = L + 1`). Proved; ledger line 1176: "proved, and SHARPER (`g = L + 1`, not `g <= L + 1`)".
57. L68 (lines 976-1000): `piece_one_parity`, `card_le_two_mul_of_coveredBy`, `domCost_union_parity`, `domCost_run` (`domCost (run a j) = (j + 1) / 2`). Proved. "L68 general maximal-run formula | - | **not attempted**" (line 1181).
58. L69 (lines 1005-1049): `cost_le_tail_of_coverable` (necessity, hypothesis "**none**"), `coverable_of_cost_le_tail` (sufficiency, pairwise coprime), `loaded_record_rule`, `record_set_eq`, `record_isGreatest_iff`, `coverable_mono`. Proved.
59. L71 (lines 1054-1088): `boundary_cost` (`domCost (range L) = 2 * (L / 4) + min (L % 4) 2`), `boundary_greatest`, `parity_law_of_rule` ("**a second, independent proof of L17**"), `rule_gives_parity_law`, `parity_law_agrees`. Proved.
60. X12/X13 `CutMono` from `q = 5` (lines 1097-1135): `prod_gearsIoc_split`, `exists_prime_mem_gearsIoc`, `four_mul_lt_prod_gearsIoc`, `thirty_le_cut_one`, `eight_mul_le_cut_one`, `cut_two_gt_four_mul`, `cut_succ_gt_four_mul` (`4 * cut q k < cut q (k + 1)`), `cutMono_of_five_le`. Proved; "`q` prime and `5 <= q` and nothing else". R37 (ledger lines 1366-1375):
61. K1 (lines 1244-1264): `mod_eq_off_iff`, `strikesR_add_iff`, `not_mem_E_iff`, `avoidN_E_iff`, `avoidN_E_empty_iff`, `not_openN_add_iff`, `consecOpenN_iff_residues`, `consecOpenN_iff_avoid`. Proved; `0 < g`.
62. K2 `card_filter_forall_not` (lines 1269-1281). "proved, general (any `A`, `J`, `P`)".
63. K3 `card_avoid_prod`, `card_range_filter_not_mem`, `card_avoid_E`, `pair_corr_teeth` (lines 1286-1305). Proved; gears positive, pairwise coprime.
64. L22 / W22 `gap_census`, `gap_census_int`, `gap_census_raw` (lines 1310-1328): `Ncount G d = ∑ S ∈ (Ioo 0 d).powerset, (-1)^S.card * ∏ g ∈ G, (g - (E d S g).card)`. "**proved**"; "every gear positive, gears pairwise coprime. No `g >= 5`, no `g > d + 2`, no primality, no odd-gear hypothesis".
65. L4 / W24 from the formula (lines 1333-1344): `offs_four_insert_two`, `E_four_insert_two`, `gap_four_zero` (`Ncount G 4 = 0`). Proved. R38 (namespace `ArcFloor`; ledger lines 1544-1553):
66. E4 arc floor (table lines 1449-1465): `arc_le_dist`, `card_le_one_of_arc`, `maxStrike_eq_one`, `hit_self`, `exists_unstruck`, `arc_floor_of_arc_ge`, `arc_floor`, `collision_eq_zero_of_three_le`, `collision_two_eq_zero`, `collision_eq_zero_of_arcs`, `jointMax_le_add`, `jointMin_le_add`, `jointMax_comm`. "**proved** | `3 <= g`, `3 <= h` (or nothing, in the arcs-`>= 2` form)".
67. E4 `L = 2` exception (lines 1461-1462): `collision_two_of_arc_one` (`= 1`), `maxStrike_two_of_arc_one`. Proved, none.
68. File 21 Theorem 3 (line 1548): "(was a certificate) | `collision_eq_zero_of_arcs` + `arc_real_ge_two` | **proved**, for the real teeth at `g >= 5` and beyond them".
69. E5 and file 21 Theorem 1 (table lines 1497-1508): `hit_periodic`, `card_strikeSet_add`, `card_filter_union_range`, `card_union_add`, `maxStrike_add`, `minStrike_add`, `jointMax_add`, `jointMin_add`, `collision_add` (`c(g, h; L + gh) = c(g, h; L) + 4`), `coincidence_add` (`k(g, h; n + gh) = k(g, h; n) + 4`), `collision_add_mul`, `coincidence_add_mul`, `four_mul_div_le_collision`. "**proved** | distinct teeth, `Coprime g h`". Pre-formalisation checks and audits (measured, not kernel):
70. R32 (lines 33-49): every statement reproduced on a brute-force model "with **zero exceptions**" (arcs for gears 5..37; wheel counts 495, 1485, 2805, 5355, 7425, 25245, 135, 126225; parity law on 16 scanned wheels; "the 8 affine maps at `W = 1001`").
71. R33 (lines 252-256, 343-347): "all 389 gear sets of `m = 1..11` ... **0 failures**"; "gears `{5, 7, 11}`, `W = 385`, all `385 x 385` affine maps ... exactly **8 = 2^3** preserve the open set".
72. R34 (lines 613-623): pair mex form on three wheels "**0 mismatches**; max walk 5"; triple mex form on two wheels "max walk **9 = 3m**"; correlation `d = 0..39`, "**0 mismatches**".
73. R35 (lines 835-840): bounded brute force, each "0 failures" (`n <= n#` for `n < 400`; open-iff-twin at `C = 30`; exhaust cap; zone law and quiet zone at `q = 5, Q = 30`; stride containment for gears 31, 37, 101, 1009).
74. Audit statements, every round (lines 11-13, 157-167, 179-180, 366-374, 396-397, 642-649, 686-687, 853-860, 900-901, 1155-1162, 1211-1213, 1357-1361, 1414-1416, 1532-1539): "zero sorries, no `native_decide`, no `decide`, no `Lean.ofReduceBool`"; declaration counts 59, 29, 70, 48, 63, 41 ("310 declarations across seven libs"), 66 ("376 declarations across eight libs").
R39 (namespace `OneStepE`; ledger lines 1737-1749):
1. (E) general form (lines 1612-1615, 1739): `blocked_iff_of_sqrt_le`, `blocked_iff_min_sqrt`: `Blocked q k ↔ Blocked r k` for `sqrt(6k+1) <= r <= q`, `q < 6k - 1`. "**proved**"; "The true general form needs no next prime at all" (line 1609).
2. (E) as `position_frontier.md` states it (lines 1616-1617, 1740): `blocked_iff_sqrt`. "**proved inside the prefix** `6k + 1 < q'^2`".
4. E6, one step (lines 1630-1638, 1742): `blocked_succ_iff`: for `6k + 1 < q'^2`, `Blocked q' k ↔ Blocked q k ∨ 6 * k - 1 = q' ∨ 6 * k + 1 = q'`. "**proved**".
5. E6, exception set `N_1 ∪ N_2` (lines 1643-1658, 1743): `blocked_succ_W`, `blocked_W_iff` ("N_2: new iff q'^2 - 2 prime"), `home_minus_open_iff` ("N_1: new iff (q', q'+2) twin"), `home_plus_blocked` ("q' = 1 (mod 6): never new"), `new_iff`, `not_new_of_ne`. "**proved**"; "`new_iff` is E6 verbatim".
6. `h(q') <= d_0(M)`, equality iff twin (lines 1662-1671, 1744): `blocked_of_lo_lt`, `le_lo_of_open`, `home_isLeast_open`. "**proved**".
7. Reduction (R), one member (lines 1676-1677, 1745): `smallFactor_iff_not_prime`, `smallFactor_of_lt`: for `n` coprime to 6, `q < n < q'^2`, `SmallFactor q n ↔ ¬ n.Prime`. Proved.
8. Square-column identities (lines 1680-1681): `exists_sq_eq_six`, `six_mul_W_add_one` ("`6 * W q' + 1 = q'^2` for `q'` coprime to 6"). Proved.
9. E7, pointwise (lines 1688-1691, 1746): `blocked_succ_iff_of_ne`, `blocked_succ_iff_of_not_new`. "**proved**".
10. E7, maximal runs (lines 1692-1708, 1747): `maxRun_succ` ("a maximal run of `M + q'` inside `[2, W - 1]` ... is a maximal run of `M` with the same first and last column") and the converse `maxRun_succ_of`. "**proved**".
11. E7, the frontier clause `R_min` (lines 1710-1712, 1748): "**not formalised** (no `R_min`, `d_0`, `F_pre` objects in the corpus)".
12. E8, the induction step (line 1749): "not attempted (not in the brief; needs the frontier objects)". R40 (namespace `CoreLeftover`; lines 1764-1780; no status table, each listed as a kernel theorem):
13. "**S11 rigidity**" (lines 1764-1767): `rigidity`, `card_eq_card_primesIn`, `eq_minFac_pow`: "a Finset of integers in [5, N], pairwise coprime, each coprime to 6, with at least as many members as there are primes in [5, N], consists of prime powers and its least-prime-factor map is a bijection onto those primes."
14. "**The two-prime lemma**" (lines 1768-1769): `primeOrSemiprime_of_rough_lt_cube`: "1 < n < B^3 and B-rough gives n prime or n = p q with primes p, q >= B. No hypothesis on B."
15. "**The depth lemma, slot form**" (lines 1770-1772): `twin_of_rough`, `slot_types_of_rough`, `twin_of_not_blocked`, `slot_types_of_not_blocked`, `not_blocked_iff_twin`: "both members B-rough and n + 2 < B^2 gives a twin; below B^3 each member is a prime or a two-prime product."
16. "**S12 the crossing**" (lines 1773-1778): `leftover_eq_zero_iff`, `exists_leftover_zero_iff`, `run_isGreatest`, `le_record_iff`, `sInf_leftover_eq_zero_iff`, `min_leftover_eq_zero_iff_record`, `crossing`, `crossing_core`: "the minimum leftover over a section is 0 iff the record (the longest fully covered run beginning in the section) is at least L"; `blocked_unbounded_open`.
17. "**The section identity**" (lines 1779-1780): `leftover_eq_card_twins`, `stretch_twins`: "inside a stretch below (q + 1)^2 the leftover of {5..q} is exactly the number of twin slots in it."
Audits:
18. R39 (lines 1578-1579, 1721-1733): "32 declarations (4 defs, 28 theorems), zero sorries ... The ledger is now 408 declarations across nine libs"; green, 740 jobs. R40 (lines 1755-1758): "green at 1036 jobs. Zero sorries; no `decide`, `native_decide` or `Lean.ofReduceBool`. Audit of twenty declarations".

## Regularities whose mechanism is open

1. Lines 619-620: "the number of run-of-three starts is `2240` and `4480`, both `= prod (g - 3)` (the branch's table)". Checked in the scratch script; no Lean statement of this count is listed in the round's ledger (lines 657-665).
2. Lines 343-346: at `{5, 7, 11}` every open-set-preserving affine map has "`c` a unit"; for composite gears invertibility "is NOT derived in this generality" (lines 331-333).

## Construction arguments

1. Lines 96-98 (`affine_teeth`): an affine map preserving gear `g`'s struck set has `(c, b) ≡ (1, 0)` or `(-1, -2)` mod `g` - "the branch's one-line argument, that the map must permute the tooth pair `{0, -2}`". In the kernel.
2. Lines 104-106: "`affine_step` shows the map translates consecutive pairs by exactly `c`, so adjacency survives iff `c = ±1` in `ℤ_W`."
3. Lines 112-116 (`parity_upper`): "each gear's strikes inside a window of length `≤ g - 2` lie in one distance-2 domino, hence in ONE parity class; the even and odd positions are therefore covered by disjoint gear pools of at most two positions each, and for odd `m` the two ceilings `⌈m/2⌉` cannot both be paid out of `m` gears". Exact stop in R32: lines 116-118, "Attainment needs a *construction* ... Same missing lemma as L8." Resumed and finished in R33.
4. Lines 126-130: `TwoTeeth.Kill` "has its teeth symmetric about `0`, whereas the top machine's teeth are `0` and `-2` - an *offset* pair, not a symmetric one".
5. Lines 194-197 (`exists_crt`): "the new modulus is coprime to the product of the old ones, so the old solution is corrected by a multiple of that product".
6. Lines 224-232, 248-250 (`parity_attained`): the first `ceil(m/2)` gears tile the even positions, the rest the odd; "a gear always strikes both ends of the domino its residue names - so oddness and `g > 2m + 1` are used only by the upper bound."
7. Lines 276-280 (`symm_not_dvd_mul`): "if a gear divided `c`, then `n` and `n + tP` ... would have images congruent modulo EVERY gear, so openness would be invariant under `n ↦ n + tP`; but `P` is invertible mod `g`, so some `t` slides the always-open shield `n = -1` onto `g`'s own tooth."
8. Lines 281-285 (`isolate`): "At each other gear only four residues are forbidden ... and the gear has at least five, so `exists_avoiding` supplies a residue".
9. Lines 286-288 (`affine_gear`): "with every other gear missing both `n` and its image, 'open' IS '`g` does not strike', so preserving the open set is preserving `g`'s struck set."
10. Lines 331-338, exact stop of the L8 necessity argument at composite gears: "for a composite gear with `1 < gcd(c, g) < g` the shift argument of `symm_not_dvd_mul` yields no contradiction and the counting behind `exists_avoiding` would need `2 + 2 gcd(c, g) < g`."
11. Lines 437-442 (`open_mexS`): "a set of `2m` numbers cannot contain all of `0..2m` ... so the mex is below every gear, and for `r < g` the only strikes of `g` in `[x, x+g)` are its two listed residues."
12. Lines 455-458 (`mexS_le_parity`): "every position below the mex is struck, so `mexS` is a run of consecutive struck pairs, and round 32's `parity_upper` (L17) bounds such a run".
13. Lines 505-510 (`triple_upper`): "if `3m` consecutive positions were all non-starts, the mex at the first of them would exceed `3m`, contradicting `mexT_le`"; "the mex route needs only `3m < g`, one notch weaker than the branch's `3m + 3 <= g`".
14. Lines 512-517 (`triple_attained`): "gear `j` is asked by `exists_crt` to divide `n + 3j + 2`, and that single multiple kills all three starts `3j`, `3j+1`, `3j+2`".
15. Lines 519-525: "`parity_attained` tiles with the GAPPED domino `{x, x+2}`, which lives in one parity class, so `anchor` must split the gears into an even pool and an odd pool and one cell is lost when `m` is odd ... `triple_attained` tiles with the SOLID triomino, which needs no split and loses nothing ... The parity defect is a property of the separation, not of the tooth count."
16. Lines 539-542 (L45): "If `x` and `x + d` are both run-of-three starts with `d` in `{2, 3}`, the three unstruck numbers of each overlap enough to make `x + 1` a start as well, so the two are never CONSECUTIVE".
17. Lines 562-565, 589-591 (L44): "'both open' is a per-gear condition, so it factors"; "`5 <= g` is used in exactly one place: the cases `g | d +- 2` need `g` not to divide 4, to rule out the SECOND collision".
18. Lines 733-736: "Two teeth, so two positions: `card_strikes_window_le_two` is the union of the two one-multiple counts at `x` and at `x + 2`."
20. Lines 766-769 (exhaust cap): "`n = p m` with `m >= 2` forces `m (C+1) <= C C`, hence `m < C`, hence a prime factor of `n` at or below the cut."
21. Lines 788-793 (`CutMono`): "a prime-density statement about `(cut q j, cut q (j+1)]`, not stack arithmetic". Exact stop in R35: "So it is carried explicitly." Resumed in R36 (item 28).
22. Lines 805-810 (`le_prod_primesLE`): "`n = p m` with `p` least ... Bertrand supplies a prime in `(m, 2m]` ... `n# >= p' m# > m m >= p m = n`."
23. Lines 827-829 (`quiet_zone`): "the 'at most one' coming from `p r >= (Q+1)^2 > Q^2` for two prime factors above `Q`."
25. Lines 987-993 (L68): "a piece meets any set in at most two cells, so `k >= |S| / 2`"; "pieces never cross parity, so a cover splits into two disjoint pools and the costs ADD". Exact stop: lines 995-998, the general maximal-run identity "was not attempted".
26. Lines 1021-1032 (L69): necessity - "Every gear that strikes an uncovered cell is a tail gear by definition, and `trace_subset_domino` ... puts its whole trace inside one piece"; sufficiency - "a gear given the residue `-(c + 2)` strikes both `c` and `c + 2` whatever its size ... A tail gear's EXTRA strikes inside the window ... can only help a cover, never hurt it."
27. Lines 1076-1083 (`parity_law_of_rule`): "at `L = 2m - (m mod 2)` every gear is above `L + 1`, so the core is empty ... **oddness is used exactly once and exactly here** - at even `m` the hypothesis `g > 2m + 1` leaves `g = 2m + 2` possible in principle, and it is oddness that pushes `g` to `2m + 3`".
28. Lines 1114-1130 (`CutMono` from `q = 5`): "ONE strong induction on `b` with a halving step, and no logarithm appears"; "the motor carries `2, 3, 5` and `q`, so `q# >= 30q`"; "at `q = 5` it is the finite evaluation `7 * 11 * 13 = 1001 > 120 = 4 * 30`".
29. Lines 1321-1328 (`gap_census`): "the size hypotheses of the branch are only needed to EVALUATE `|E_g(S)|` (W23's universality), not to state or prove the law."
30. Lines 1338-1342 (`gap_four_zero`): "At `d = 4` the interior position `2` contributes the offsets `2` and `4`, both already among the boundary offsets `{0, 2, 4, 6}`, so `E_g(S u {2}) = E_g(S)` ... the two products agree and the signs differ, and the sum is `0`."
31. Lines 1434-1436: "**the one-orbit / CRT reduction is not used for E4 at all**, only E5's count `|U| = 2g + 2h - 4` needs CRT."
32. Lines 1471-1479 (`exists_unstruck`): "three consecutive columns have three distinct residues mod `g >= 3` and a gear has two teeth, so at EVERY phase some column of the first three is unstruck"; "The far gear ... needs no size hypothesis at all - `L <= arc h t` with `L >= 1` already forces `h >= 2 L`"; "`3 <= g` cannot be dropped: `g = 2, s = 1` strikes every column of every run".
33. Lines 1510-1516 (+4 laws): "a one-tooth gear carries one strike per period, not two"; "the union count `gh - (g-2)(h-2)` is CRT; for `g = h` the period is `g`, not `g^2`"; "`max` and `min` handled by the same per-phase identity (`card_union_add`), so the two directions are one proof".
2. Lines 1620-1625 ((E), "Mechanism, as proved"): "a gear `p <= q` dividing a member `n > q` shows `n` composite (`p ≠ 1`, `p ≠ n`), so the least prime factor of `n` has square `<= n <= 6k + 1` ..., is `>= 5` because `n` is coprime to 6 ..., and is a gear of `{5..r}` for every `r >= sqrt(6k+1)`. The hypothesis `6k - 1 > q` is used exactly once, to rule out `n = p` (a prime member that is itself a gear)".
3. Lines 1634-1638 (E6): "Below its square the new gear's only new strike is at its home column: if `q' | n` with `n < q'^2` and `n ≠ q'` then `n` is composite, its least prime factor `r` has `r * r <= n < q'^2` so `r < q'`, hence `r <= q` by `hgap`, and `r >= 5`."
4. Lines 1668-1671 (`home_isLeast_open`): "every column whose lower member is below `q'` is struck by `{5..q}` (a prime member below `q'` is a gear; a composite one has a prime factor `<= sqrt < q'`). That is the identity `h(q') <= d_0(M)` ... with equality iff twin."
5. Lines 1680-1683 (square column): "`{5..q}` does not strike `q'^2` ... this is where `q < q'` rather than `q ≤ q'` is forced - at `q = q'` the old engine strikes the square".
6. Lines 1702-1705 (`maxRun_succ`): "the home column cannot lie in such a run at all, because every column below it is blocked under `{5..q}` (`blocked_of_lo_lt`), so the open neighbour `a - 1 >= 1` would be blocked - the run would have started at column 1."
7. Lines 1705-1708 (`maxRun_succ_of`): "the run through the square column keeps its start and grows into the section; the run next to a new home column fuses with the initial run".
8. Lines 1710-1712, exact stop of the E7 line in the kernel: "The frontier clause of E7 ... is not formalised: it needs `R_min`, `d_0`, `F_pre` as objects, none of which the corpus has. `maxRun_succ` is the statement it is proved from."
9. Lines 1764-1767 (S11): a pairwise-coprime set in [5, N], coprime to 6, with at least as many members as primes in [5, N] "consists of prime powers and its least-prime-factor map is a bijection onto those primes. A pairwise-coprime replacement core does not exist."
10. Lines 1768-1772 (two-prime and depth lemmas): "1 < n < B^3 and B-rough gives n prime or n = p q with primes p, q >= B"; "both members B-rough and n + 2 < B^2 gives a twin".
11. Lines 1773-1778 (S12): "the minimum leftover over a section is 0 iff the record ... is at least L; for the engine {5..6L+1} as the core the hypothesis 'some slot beyond every x is open' is discharged by `blocked_unbounded_open` (an explicit open column with members 1 and 3 modulo every gear)."
12. Lines 1779-1780 (section identity): "inside a stretch below (q + 1)^2 the leftover of {5..q} is exactly the number of twin slots in it." The document ends here.
---

## The owner's words

No verbatim quotation of the owner appears in this stretch. References to the owner:
1. Lines 28-29: "The owner's construction (primes above `q`, so `g ≥ 7`) satisfies all of them"; lines 338-339: "The owner's gears are the primes above `q`, so `affine_group` covers the construction".
2. Lines 684-685: "node R4.b.viii (the owner's stack)".
3. Lines 711-713: "The owner's vocabulary: tier 1 is the motor, tier 2 the wheels, `cut q k` is tier `k`'s period and the lower edge of tier `k + 2`". Adopted as the definitions `tier`, `cut`. (Line 826-827 attributes `quiet_zone` to "the manager's reading of R4.b.vii". Lines 1197-1198: "the `CutMono` transcription requested mid-round" - requester not named.)

## Open leads

(Items that no later round of this document picks up, through line 1780.)
1. Lines 132-134: "`MergeLaw.newgap_le` remains the right vehicle if a spectrum/qualifying-bound ladder is ever wanted on the raw line; nothing here blocks that."
2. Lines 329-341: invertibility at a composite gear, hypothesis `hunit`, not derived.
3. Lines 444-445: sharpness of the mex form's `2m < g`.
4. Lines 668-670: L32, "the general mex form for gear sets with small gears".
5. Lines 671-672: L33, "the counting bound".
6. Lines 672-673: L36-L39, "the walk distribution `C(j)`, its closed form, the hop law and the nested form".
7. Lines 673-675: L40-L43, "everything spectral and bitwise".
8. Line 885: "nonemptiness of a tier at height `k >= 2`" (not stated as a theorem after R36's `cut_succ_gt_four_mul`).
10. Lines 995-998: L68's "sum over maximal runs" identity.
11. Lines 1046-1049: "The existence of a greatest element is not asserted in general" for the record set.
12. Lines 1190-1192: L70, the capacity bound.
13. Lines 1193-1195, 1377-1386: L73 (moment vanishing) and L74 (`r(d) = D(d-1)`); with them W23's evaluation `|E_g(S)| = e(S)` for gears `> d + 2` (lines 1380-1382).
14. Line 1375: L15, L9, L18 as instances of `gap_census` "not written out".
15. Lines 1552, 1555-1557: file 20 Lemma 2's capacity formula `2 floor(L/g) + e`.
16. Lines 1553, 1557-1559: file 21 Theorem 2, the shared-arc law.
17. Lines 1560-1561: Theorem 4's table for `(5, 7)`.
18. Lines 1476-1478: the sharpness instance for `3 <= g` is "a remark, not in the kernel".
19. `top_machine_8.md`'s laws W95-W102 (and `top_machine_7.md` L72, L75) are not mentioned in any ledger of this document through R38.
1. Lines 1710-1712, 1748: E7's frontier clause "`R_min^{M+q'}(L) = R_min^M(L)` for `d_0(M+q') <= L <= F_pre(M)`", not formalised.
2. Line 1749: E8, the induction step, not attempted. (None of the loose ends listed under Stretch 1 is picked up in Rounds 39 or 40. The Round 40 section, lines 1751-1780, has no "not attempted" list; the document ends at line 1780 with the section identity.)
