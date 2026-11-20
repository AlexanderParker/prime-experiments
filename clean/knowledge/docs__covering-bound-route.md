# docs/covering-bound-route.md

## Objects

- Covering: "an assignment of one offset per gear that blocks a whole run as long as the window" (L14-15); "Coverings are offset vectors, and there are only `P = prod q` of them in total" (L19).
- The frame: "In halved coordinates each odd prime `q <= y` blocks the adjacent residue pair `{o_q, o_q + 1} mod q`, one offset chosen per prime - this is the frame of `maxgap.rs`, and it is exact, since by CRT every combination of offsets is realised by some absolute position." (L26-28).
- Q, P, d: "Q = {3, 5, ..., y}  P = prod_{q in Q} q  d = prod_{q in Q} (1 - 2/q)" (L30); "`d` is the chance a single position escapes every prime" (L32).
- N(L) and F_h: "`N(L)` be the number of offset vectors covering all of `[0, L)`. Then `F_h(y)` is the least `L` with `N(L) = 0`." (L32-34).
- t-space: "The positions gear 3 leaves open form an arithmetic progression of difference 3; reindexing those by `t`, gear `q` blocks two residues mod `q` separated by `s_q = 3^{-1} mod q`." (L118-120). N'(M), P', d' are the same quantities for the reduced set (L126-128).
- Step law: "N(L) / N(L-1) <= 1 - d" (L195); "covering the earlier positions must not make covering the next one *easier*" (L197-198).
- Tooth separation and helpers: "Gear `q` blocks `{r, r + s_q}`, so it covers both `i` and `i + delta` from a single offset precisely when `delta = +/- s_q mod q`. Those are the gears that 'help' at distance `delta`" (L202-205).
- Disfavoured and favoured offsets: "o_q = i blocks i and i+s - contributes nothing earlier, so it is DISFAVOURED; o_q = i - s blocks i-s and i - dual use, so it is FAVOURED" (L253-256).
- Spread: the range, over the q offsets of a gear, of the number of run positions blocked (L334-338).
- M_n(S), B_n: "`M_n(S)` counts offset vectors of gears `q_1..q_n` covering the set `S`, and `B_n(o_n)` is what gear `n` blocks" (L458-459).
- U(v): "the number of uncovered positions of `[0,L)` for offset vector `v`" (L486).
- Smallest-gear-first splitting: "Removing the smallest gear `q_1` splits `[0,L)` into the `q_1 - 2` residue classes it leaves open. Each class reindexes to an interval of length `L/q_1` ... the remaining gears act on the shorter interval with **separations rescaled to `s_q q_1^{-1} mod q`**." (L516-519). f(L), f' (L527-528).
- Uniform adjacency: "all gears share tooth separation 1" (L553).
- Separation vector: an assignment of a tooth separation to every gear; searched exhaustively (L609-614, L624-635).
- Bernoulli slack (L657-663); kappa and E(m): "max E(2) = 1.06747 against the available slack kappa^2 = 1.06100" (L709); "the sub-problem excess `E(m)`", "available slack `kappa^m`", "`kappa - 1 = d'^2 (9 - d')/27`" (L759-764).
- Needed rate: "a decay rate of about 2 log P / y^2 ~ 2/y" (L413).
- Gaps of the exposed set, and the identity object: "`N(L)` counts the positions from which `L` consecutive slots are all blocked ... **N(L) = sum over gaps g of the exposed set of max(0, g - L)**" (L775-779).
- G(L): "`G(L)` counts gaps exceeding `L`, and `N(L) = sum over j >= L of G(j)`" (L801-802).
- Hazard rate: "**h(L) := G(L) / N(L) >= d for every L** - the *hazard rate* of the gap distribution is at least `d` everywhere" (L852-854).
- Block starts: "`G` is constant on the blocks `L in {1,2}, {3,4,5}, {6,7,8}, ...` while `N` keeps decreasing, `h` rises within each block, so **the minima sit at the block starts** `L = 1, 3, 6, 9, ...`" (L916-918).
- Section 18 notation: "A = prod_G (q-2), M = prod_G q, P = 3M, d = A/P, B = #{gaps = 3}, C = #{gaps = 6}, alpha = A/M = prod_G (1 - 2/q), beta = prod_G (1 - 4/q)" with G the gears at least 5 (L923-927).
- X and Y: "`X = #{m, m+6 both exposed}`" (L964); "`Y := #{m, m+3, m+6 all exposed}`" (L937).
- Per-gear factor / f(S): "`#{m : every position of m + S is exposed}` is a product of per-gear factors, `prod_q (q - |W_q(S)|)` with `W_q(S) = {s-1, s : s in S} mod q`" (L1002-1003).
- k-units: "Write gaps as `3k`, let `n_r = #{gaps = 3r}`, `A = sum n_r` (the gap count), `K = sum r n_r = P/3`" and "r = alpha^2/beta" (L1073-1076).
- D and gamma: "D = #{gaps = 9}" (L1271); "`gamma = f({0,3,9})/M`" (L1281).
- s_j, t_j: "s_j = (sum_{i<=j} n_i)/M, t_j = (sum_{i<j} (j-i) n_i)/M" (L1137).
- R_1, R_2, r_inf: "`R_1 = (2r + alpha)/3`" (L1316); "limit `2 r_inf/3 = 1.679767`", "`5 r_inf/11 = 1.145296`", "`r_inf = 2.519651`" (L1323-1329).
- The per-j recipe: four steps - write the condition in r, alpha and higher products; drop terms that only help; find a threshold y_0; check y < y_0 directly (L1334-1340).
- S_j, T_j in "3j A^2 >= P S_j + 3 A T_j" (L1445); not defined beyond the formula.
- New exact value: "F(2,47) = 354, F_k(47) = 118" (L831).

## Laws, each with its status

- The lemma: "**Lemma (open).** For a gear set containing 3, `N(L) <= P (1 - d)^L`." (L38). Status: open. Measured: exhaustive over all offset vectors for {3,5} to {3,...,19}, worst ratio 1.0000, violations 0 (L78-85); "up to `P = 4.8` million and `L = 80`" (L178); "verified exhaustively at `y = 19, 23, 29, 31` over 4.8 million, 111 million, 3.2 billion and 100 billion offset vectors, with worst ratio exactly `1.000000` throughout" (L748-749).
- Conditional consequence: "Given the lemma ... F_h(y) <= L_0(y) = ceil( log P / -log(1 - d) ) which is of order `theta(y)/d(y)`, that is `y log^2 y` up to constants." (L43-47).
- Single-prime pair factors: distance >= 2 gives "1 - 4/q", adjacent gives "1 - 3/q" (L54-57). Status: exact, stated.
- Gear 3 and adjacency: "of any two adjacent positions at least one is always blocked by gear 3 alone" (L62-63). Measured table L68-72: Pr[adjacent both escape] = 0.000000 for {3,5,7} and {3,5,7,11}; 0.166234 against d^2 = 0.122955 for {5,7,11}.
- Exact F_h: "6, 15, 21, 33, 54, 75" for top gear 5..19, matching "the independent covering search exactly at every size" (L88-89); 102 at y=23, 129 at y=29, 309 at y=43 (L106-108). "Exact values settle `y <= 43`" (L101).
- Without 3 the bound breaks: {5,7} worst ratio 1.1375, 1 violation; {5,7,11} 1.1026, 2; {7,11,13} 1.2941, 3 (L93-97). Status: measured.
- Bound against window: L_0 = 190 > 180.5 at y=19; 251 < 264.5 at y=23; 55222 < 509040.5 at y=1009 (L103-111). "**The two ranges overlap on `23 <= y <= 43`, so their union is every `y`.**" (L113). Status: conditional on the lemma.
- No adjacent teeth in t-space: "Adjacency in `t` would need `s_q = +/-1`, that is `q | 3 -/+ 1`, so `q = 2` - impossible for a gear. Checked for every gear from 5 to 199" (L120-122). Status: argued and checked.
- The gear-3 reduction: "N(L) = sum over o_3 of N'(M), M approx L/3 ... (1 - d')^{L/3} <= (1 - d'/3)^L = (1 - d)^L since 0 <= d'^2 (9 - d')/27 ... so the `t`-space bound implies the lemma" (L126-130). Status: "The reduction is valid" (L124).
- t-space bound: zero violations for {5,7}, {5,7,11}, {5,7,11,13}, {5,7,11,13,17} (L133-138). Status: measured.
- M = 2 criterion: "at `M = 2` the bound reads `1 - 2d + Pr[both escape]` against `1 - 2d + d^2`, so it holds precisely when the distance-1 escape probability is at most `d^2`" (L141-142). Status: exact.
- t-space pair correlations: "for gears `5, 7, 11, 13`, five of the twelve distances `1..12` are positively correlated - distances 2, 5, 7, 10, 12, corresponding to gears dividing `3 delta -/+ 1` - and the bound holds regardless" (L144-146). Status: measured.
- Small-L confinement: "The adjacent-teeth ratio exceeds 1 only at `M = 2, 3`, and is below 1 from `M = 4` onward; the ratio then decays roughly geometrically, reaching 0.08 by `M = 10`." (L150-151). Status: measured.
- Step identity: "A vector covers `[0, L+1)` exactly when it covers `[0, L)` **and** covers position `L`" so the lemma "follows by induction from the single step" (L189-195). Status: exact reduction; the step law itself open.
- Residue condition: "gear `q` helps at `delta` iff `3^{-1} = +/- delta mod q`, that is **q | 3 delta - 1 or q | 3 delta + 1** ... Verified with zero mismatches over gears 5 to 299 and `delta` 1 to 39." (L209-215). Helper count "at most `omega(3 delta - 1) + omega(3 delta + 1)`, which is at most `2 log_2 (3 delta + 1)`" (L217-218).
- Step law, measured (L225-237): t-space sets {5,7}..{5,...,17}: 10 to 20 steps, 0 violations; sets with 3 at separation 1 up to {3,...,17}: 18 to 40 steps, 0 violations; sets without 3 at separation 1: 1 violation each, at L=2, ratios 1.13750, 1.10264, 1.29408. "The worst ratio is exactly `1 - d` in every passing case, attained at `L = 1`" (L239).
- Conditional blocking per gear: "`Pr[gear q blocks the new position | [0,L-1) covered]` against the unconditional `2/q` - shows it almost always **below** `2/q`" (L245-247). Aggregate escape probabilities for gears 5,7,11,13: "0.368, 0.356, 0.387, 0.522, 0.448, 0.552, 0.423, 0.400, 0.667, 1.000 against `d = 0.297`" (L249-250). Status: measured.
- "`s_q = 3^{-1} mod q` equals `(q+1)/3` or `(2q+1)/3`" (L276-277). Status: stated.
- "`F_h` behaves like `0.165 y^2`" (L283-284). Status: stated as behaviour, no range given here.
- "**Spread lemma.** ... every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions - **a spread of at most 2, whatever `i` and `q`. When `q` divides `i` the spread is exactly 0**" (L334-338). Status: "The spread lemma is proved and exact." (L369). Measured for q = 5, 7, 11, 29 (L340-341).
- Step ratios at y = 29, "3.2 billion offset vectors enumerated exhaustively": 0.933626 at L=1, 0.920303 at L=10, 0.884753 at L=30, 0.861040 at L=60, 0.724816 at L=90, 0.642857 at L=120; "Zero step-law violations" (L351-363).
- Needed decay rate table (L417-426): d / needed = 0.92 (short) at y=19, 1.02 at y=23, 1.27 at y=29, 1.35 at y=43, 2.18 at y=101, 9.14 at y=1009, 49.5 at y=10007, 2184 at y=10^6. "The slack grows like `y / (2 log^2 y)`" (L428). "at `y = 29` the measured maximum step ratio is `0.933626` against a permitted `0.947926`" (L429-430).
- Gear recursion: "M_n(S) = sum over o_n of M_{n-1}( S \ B_n(o_n) )" exact (L454-456); the step needs "(1 - a)^t <= 1 - a t ... exactly Bernoulli's inequality and holds - verified over 25 `(a,t)` pairs with zero violations" (L462-465).
- Size-only bound false: gears 3,5 with S = 5 multiples of 5: M(S) = 6 against target 4.915; gears 3,5,7 with 12 multiples of 7: 30 against 16.513 (L471-477).
- Second moment: "N(L) <= P/(L d)" under "all covariances are at most zero"; at y=29, L=129 "N <= 3.23e9 / 8.57 = 3.8e8, against the truth N = 0" (L486-492).
- Step law status: "verified and open: zero violations across every gear set tested, 100 billion offset vectors at `y = 31`" (L508-509).
- Recursion closes under one assumption: "f(L) <= f'(L/q_1)^{q_1 - 2} [sub-problem negative correlation] ... <= (1 - d)^L [Bernoulli]" (L530-533). Measured in t-space, gear 5 removed, {7,11,13} remaining: ratios 0.588, 0.441, 0 at m = 1, 2, 3; "Zero violations, also for `{7,11,13,17}` and for removing gear 7 from `{11,13,17}`" (L541-547).
- Forced separation 1: "`{7,11,13}` gives ratio `1.2065` at `m = 1`, and `{11,13,17}` gives `1.1064`" (L551-552).
- Divisor law: "**gear q becomes adjacent at level q_1 <=> q | 3 q_1 - 1**. Verified with zero mismatches for every `q_1` up to 60 against all gears to 200." (L569-571); "the last is proved" (L600); "correct as arithmetic" (L619).
- Separation-vector search with 3: {3,5} 8 vectors, {3,5,7} 48, {3,5,7,11} 480, {3,5,7,11,13} 5760: 0 failures, worst ratio 1.000000; without 3: 4 of 24 (17%), 56 of 240 (23%), 512 of 2880 (18%) (L627-635).
- Bernoulli slack against worst t-space failure: {5,7}: 1.1375 against 1.2145 at L=6; {5,7,11}: 1.1026 against 1.1250 at L=6 (L660-663).
- Machine t-space excess: "`E(m)` was measured at `0.907, 0.943, 0.961, 0.971, 0.977` of the available slack `kappa^m`, covered in every case but with the margin narrowing as gears are added" (L759-761); "at `m = 1` the ratio is exactly `1/kappa`" (L763).
- Gap identity N(L) = sum max(0, g - L). Status: "By CRT"; "Verified with zero mismatches for `{3,5,7}`, `{3,5,7,11}`, `{3,5,7,11,13}` over all `L` up to and past `F_h`, against direct enumeration." (L775-783).
- Mod-3 law: "Gear 3 leaves exactly one residue class mod 3, so all exposed points are congruent mod 3 and every gap is a multiple of 3 ... Consequently `F_h(y) = 0 mod 3`, and all twelve known values comply: 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309." (L787-796). Status: argued (L931-933); "verified against all thirteen known values" (L1416).
- Step law as tail decay: "the step law `N(L+1) <= (1-d) N(L)` is exactly **G(L) >= d * sum over j >= L of G(j)**" (L802-804). "Verified with zero violations over every `L`" for four sets, "the last with 22275 gaps in a period of 255255" (L806-808). Status: equivalence exact; inequality measured.
- "F(2,47) = 354" from "The pruned covering search of `rust2/src/bin/maxgap.rs`, run from `L = 309`, completed" (L829-831). Exact table of thirteen: "y = 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47 giving F_h = 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309, 354" (L842-843). "`F_k = 118` against `y^2/6 = 368.2`, ratio `0.320` - inside the `0.31` to `0.61` band of the twelve earlier values, and consistent with the `0.055 y^2` fit, which predicts ... 121 against the true 118" (L836-838).
- h(1): "h(1) = d/(1 - d) > d always" (L860); proved in 18b: "h(1) = A/(P - A) = d/(1 - d) > d" (L944).
- Hazard not monotone: "`h` dips at `k = 3, 6, 8, 9` in every set tested. For gears to 19, by `k`: 0.0847 0.1014 0.0996 0.1074 0.1336 0.1132 0.1316 0.1023 0.1024" (L868-870). Status: measured.
- Minimum at k = 1 for gears to 7, 11, 13, 17, 19, 23, with F_k = 5, 7, 11, 18, 25, 34 (L876-887). Status: measured, six sets.
- "h(3)/d 1.400 1.418 1.362 1.313 1.275 1.247" for y = 7..23 (L893-894). Status: measured.
- "**Gear 3 blocks one of any two adjacent positions.** ... its two forbidden offsets for positions `m, m+1` are `{m-1, m, m+1}` - all three residues." (L931-933). Status: proved in line.
- "**Gear 5 blocks one of any three positions spaced 3 apart.** For `m, m+3, m+6` the forbidden offsets are `{m-1, m, m+2, m+3, m+5, m+6}`, which modulo 5 is ... all five residues. Hence `Y ... = 0`, verified directly for three gear sets." (L935-937). Status: proved in line.
- L = 3 proved: "`B = prod_G (q-4)` ... the condition `h(3) >= d` rearranges to **A^2 >= M B** ... which holds factor by factor, since (1 - 2/q)^2 / (1 - 4/q) = 1 + 4/(q(q-4)) > 1 for every q >= 5" (L948-956). Margin "2.143 ... 2.518 for gears to 7 ... 1009 - increasing to a limit near 2.52" (L958-959).
- "**`C = (8/3) B`**, verified exactly for five gear sets - `B, C` equal `3, 8` then `21, 56` then `189, 504` then `2457, 6552` then `36855, 98280`" (L969-970). Status: derived from per-gear factors (L964-967) and Y = 0.
- L = 6 proved: "`h(6) >= d` rearranges to 2 alpha^2 >= beta (alpha + 11/3)" (L972-977); numerical ratios "1.047 ... 1.355 for gears to 7 .. 1009" (L978-979).
- Gap counts in closed form: "#{gaps = L} = sum over subsets T of the interior multiples of 3 of (-1)^{|T|} * #{ {0} u T u {L} all exposed }" (L1006-1007). "Verified against direct enumeration for `{3,5,7}`, `{3,5,7,11}`, `{3,5,7,11,13}`: the predicted profile equals the measured one exactly." (L1010-1011).
- "N(3j) = P - 3j A + sum_{i<j} 3(j-i) * #{gaps = 3i}; G(3j) = A - sum_{i<=j} #{gaps = 3i}" (L1023-1024). Status: exact.
- Block-start table h(L)/d for y = 7..43, L = 3, 6, 9, 12, 15 (L1034-1043): "All hold. Every column decreases with `y` ... **the last column is the smallest in every row from `y = 11` onward**" (L1045-1046).
- "`D/B` is `2/3` at `y = 7` and `22/21` at `y = 11`" (L1053). L = 9 condition: "9 A^2 >= 14 A B + 11 M B + 3 M D" (L1059).
- "**h(3) >= h(1) <=> 2r + alpha >= 3**" and "**h(6) >= h(1) <=> 5r + (2/3) alpha >= 11**" (L1081-1082). Status: proved (L1089-1108). "`r = prod_G (1 + 4/(q(q-4)))` ... only increases as gears are added" (L1084-1085).
- Exact equality at {3,5,7}: "alpha = 3/7, beta = 3/35, r = 15/7; 5r + (2/3) alpha = 75/7 + 2/7 = 77/7 = 11 ... `h(6) = h(1)` there" (L1097-1100). Measured run "11.000, 11.505, ... 12.607 for gears to 7 ... 10^6" (L1110-1111).
- General block-start condition: "**(3j - 1) alpha^2 + alpha (s_j - 3 t_j) >= 3 s_j**" (L1141). Status: derived exactly; "Verified against the directly computed hazard for `y = 7 .. 29` and `j = 1 .. 5`, all holding." (L1145).
- Ratio table j = 1..5 by y = 7..37 (L1151-1157): "the minimum over everything tested is exactly `1.0000`, attained at gears `{3,5,7}` at `j = 2, 3, 5`. So for that set `h(1) = h(6) = h(9) = 1/6`" (L1159-1160).
- Thresholds: "j = 1..5 base {3,5,7} F_h = 15; j = 6..7 base {3,5,7,11} F_h = 21; j = 8..11 base {3,5,7,11,13} F_h = 33; j = 12..18 base to 17 F_h = 54; j = 19..25 base to 19 F_h = 75" (L1172-1176).
- Universal hazard bound: "**h(L) = G(L)/N(L) >= 1/(F_h - L)**. Verified for every `L` at gears `{3,5,7}` ... `{3,5,7,11,13,17}`. It is exactly tight where only the maximal gaps contribute" (L1202-1208). Status: derived in one line; quotes F_h.
- Every block start: gears to 19, P = 4849845, F_h = 75, 25 block starts, 0 failures; gears to 23, P = 111546435, F_h = 102, 34 block starts, 0 failures; "min h/h(1) 1.000000 at L=1" (L1256-1259). "the tightest genuine constraint is `L = 9` at `1.064`" (L1264).
- "**D = #{gaps = 9} = f({0,9}) - 2 f({0,3,9})**. Verified exactly for gears to 7, 11, 13, 17, 19, 23: `D = 2, 22, 238, 3374, 53690, 1060150`" (L1271-1273). Per-gear factors L1276-1277.
- L = 9 condition: "**8 alpha^2 >= beta (17 + 25 alpha/3) - gamma (6 - 2 alpha)**" with exact equality at {3,5,7}: "LHS = 72/49 ... RHS = ... 72/49" (L1284-1291). Margins "1.0000, 1.0449, 1.0798, 1.1007, 1.1174, 1.1288, 1.1361 for y = 7 .. 29" (L1292).
- Non-monotone ratios: "adding gear `q` changes it by `(2/3q)[4r/(q-4) - alpha]`, which turns negative once `alpha (q - 4) > 4r`" (L1316-1317); "`R_1` peaks at `1.705697` near `q = 83` and then falls to its limit ... `R_2` peaks near `q = 1009`" (L1323-1324). Status: derived and measured "over gears to 3 million" (L1317-1318).
- "**`r` itself is monotone**: every factor `1 + 4/(q(q-4))` exceeds 1 ... `r_inf = 2.519651`, `alpha -> 0`" (L1327-1329).
- L = 9 proved: sufficient condition "**8 r >= 17 + 25 alpha / 3**"; "For `y >= 19` ... `19.253968 >= 18.951995`. For `y = 7, 11, 13, 17` the full condition including `gamma` was verified directly ... So `L = 9` holds for every gear set. QED" (L1348-1356).
- "Proved unconditionally: `L = 1, 3, 6, 9`. Thresholds `y_0` were `none, 11, 19` respectively" (L1364). "`f_j/c_j` is `3/2 = 1.5`, `11/5 = 2.2` and `17/8 = 2.125` - all below `r_inf`" (L1369-1370).
- "**n_4 = #{gaps = 12} = f({0,12}) - f({0,3,12}) - f({0,6,12}) - f({0,9,12}) + f({0,3,9,12})**. Verified exactly for gears to 7, 11, 13, 17, 19, 23: `n_4 = 0, 6, 96, 1536, 26208, 539136`." (L1380-1382).
- j = 4 condition "holds throughout, with ratios `1.0659, 1.1121, 1.1482, 1.1749, 1.1975, 2139, 1.2250, 1.2537` for `y = 7 .. 43`" (L1384-1385; the sixth value is printed as "2139"); "`s_4 - 3 t_4 = -68/35` at `y = 7`" (L1386).
- Conditions needed: F_k = 5, 34, 103, 118 at y = 7, 23, 43, 47; last inclusion-exclusion 2^4, 2^33, 2^102, 2^117 terms (L1392-1397).
- min h/d table (L1464-1471): gears to 7..23, min h/d equals 1/(1-d) at L = 1 in every row (1.166667 ... 1.076763); max h/d 2.333333 ... 4.675720. "The minimum is `1/(1-d)` exactly, attained at `L = 1`, in every case - checked over every block start." (L1473).
- Multiset counter-instance: "for the multiset `{3, 3, 15}` ... `h(1) = 1/6`, but at `L = 3`, `G = 1` and `N = 12` give `h = 1/12 < 1/6`" (L1517-1518).

## Regularities whose mechanism is open

- The bound at the machine's separations holds with zero violations and worst ratio exactly 1.000000 (L78-89, L748-749). Final wording: "The machine's configuration is special rather than generic" (L741).
- The step law holds with zero violations and "the margin grows monotonically in trend" with L/q (L363-365, L508-510). "the final implication is still a conjecture" (L375).
- The t-space bound holds for {5,7} to {5,...,17} although "five of the twelve distances `1..12` are positively correlated" (L133-147).
- Violations of the bound sit only at L = 2 or 3; "From `L = 4` onward the ratio is below 1 in every case measured, adjacent teeth included, and decays roughly geometrically" (L165-167).
- Sub-problem negative correlation in t-space: zero violations in the three sets tested (L539-547). No proof.
- Conditional blocking probability per gear "almost always **below** `2/q`" (L246). A reason is stated ("an offset spent at the far end of the run contributes nothing to covering the rest of it", L248); Lemma A proves it only for i < q, s_q < q - i.
- "`F_h` behaves like `0.165 y^2`" (L283-284).
- E(m) fractions "0.907, 0.943, 0.961, 0.971, 0.977" rising toward 1 as gears are added (L759-761).
- "min_L h(L) = h(1)": the hazard minimum is at L = 1 at every block start for six gear sets, "up to 34 block starts at `y = 23`" (L1481-1485, L1534-1535). Three cases proved (L = 3, 6, 9); no argument for general L.
- {3,5,7} is exactly tight at three block starts: "`h(1) = h(6) = h(9) = 1/6`" (L1160); "At every block start proved or examined, the condition is an exact equality at `{3,5,7}` and strict beyond it" (L1296-1297). mechanism: open for the repeated equality.
- "`h` dips at `k = 3, 6, 8, 9` in every set tested" (L868). mechanism: open.
- "the genuine cases sit above the free one, with the gap between them roughly constant" (L1047-1048). Called "the useful structural observation"; mechanism: open.
- `D/B` not constant while `C/B = 8/3` is (L1052-1053). The per-gear factors are listed (L1276-1277); the document says "its small-`q` factors differ case by case" (L1063).
- "`F_k = 118` against `y^2/6 = 368.2`, ratio `0.320` - inside the `0.31` to `0.61` band", "the `0.055 y^2` fit" (L836-838). mechanism: open.
- "`f_j/c_j` ... all below `r_inf`, but with no margin to spare at `j = 2`" (L1369-1370). No argument it stays below.
- Ratio table rows all increase with y for y = 7..37 (L1159) and are later found to peak and fall (L1323-1325); the peak positions ("near `q = 83`", "near `q = 1009`") are measured.
- Tail of h(L)/h(1) at y = 23: "end `1.897, 2.480, 1.854, 3.108, 2.546, 2.533, 2.605, 4.342`" (L1263-1264). Recorded only.

## Construction arguments

- The contradiction frame (L12-22): the constructor "finds a twin in the window `(y, y^2]` unless every slot of that window is threatened ... a **covering** exists ... If the number of covering vectors is provably below 1, there are none".
- Gear 3 kills adjacency (L59-64): "Gear 3 blocks `{o, o+1}` of its three residues, leaving only `o+2`, so of any two adjacent positions at least one is always blocked by gear 3 alone. The positive correlation is annihilated by the 6-cycle itself."
- No adjacent teeth in t-space (L120-122): "`s_q = +/-1`, that is `q | 3 -/+ 1`, so `q = 2` - impossible for a gear." Complete.
- The conspiracy cannot recur (L202-221): "no single distance is the tooth separation of more than a logarithmic number of gears." Restated as the remaining target at L293-299.
- Far-end offsets are disfavoured (L247-257) and Lemma A's proof: "the offset `o_q = i` blocks no position of `[0,i)`: the first tooth needs `i >= q` to wrap back into the run, and the second, at `i + s_q`, needs `s_q >= q - i`. So vectors carrying that offset require the remaining gears to cover `[0,i)` unaided" (L267-270).
- Section 9, the mechanism as the contradiction (L308-347): "any slot they all leave open is a twin pair" (L310); "prevention requires the step ratio to exceed `1 - d`" (L325-326); "every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions" (L336-337); "no offset of any gear is materially more useful than another, and the conditioning cannot concentrate on the offsets that block the next position" (L343-345).
- Induction on the number of gears (L454-465): "Gear `n` removes a `2/q_n` fraction of `S` on average ... The recursion delivers precisely `P_n (1 - d_n)^{|S|}`".
- Smallest-gear-first recursion (L516-537): "`q_1 = 3` blocks two of three classes, so it leaves **exactly one** sub-problem" (L521); "each level consumes a gear and shortens the interval" (L536-537).
- Uniform adjacency cannot occur (L566-583, L594-598): "that would require every gear to divide the single number `3 q_1 - 1`."
- Gear 3's slack absorbs the failure (L650-668, L677-679): "gear 3 reduces the problem by a factor of 3 in length while reducing `d` by a factor of 3 in strength, and Bernoulli makes that trade favourable by a margin that grows with `L`".
- Coverings are gaps: "By CRT, offset vectors correspond bijectively to positions in the period, so `N(L)` counts the positions from which `L` consecutive slots are all blocked. A position starts such a run exactly when the next exposed point is more than `L` away" (L775-777). Complete (exact identity).
- Mod-3 law: "Gear 3 leaves exactly one residue class mod 3, so all exposed points are congruent mod 3 and every gap is a multiple of 3." (L787-788); restated L931-933. Complete.
- Gear-5 law: for m, m+3, m+6 the forbidden offsets are "all five residues" (L935-937). Complete.
- Minima at block starts: "Because `G` is constant on the blocks ... while `N` keeps decreasing, `h` rises within each block" (L916-918). Complete.
- L = 3: "per-gear factor is `1` at `q = 3` and `q - 4` for `q >= 5`, giving `B = prod_G (q-4)` ... holds factor by factor" (L948-956). Complete.
- L = 6: "`Y = 0` by the gear-5 law ... Hence `C = (8/3) B`" (L964-979). Complete.
- The explicit method for every block start (L985-988): "express `#{gaps = 3j}` through inclusion-exclusion ... each a product of per-gear factors, then rearrange."
- Per-gear product for any position set: "gear `q` blocks position `s` exactly when its offset is `s - 1` or `s`" (L1002-1004); "A term vanishes exactly when its position set contains three points spaced 3 apart, by the gear-5 law" (L1009-1010). Complete as machinery.
- r only increases: "`r = prod_G (1 + 4/(q(q-4)))` is a product of factors each above 1, so it only increases as gears are added" (L1084-1085). Carries L = 3, 6, 9. Stopped for general j at L1367-1371.
- Universal bound: "`N(L) = sum_{g>L} (g - L)` has `G(L)` terms each at most `F_h - L`" (L1202).
- Why ratios turn: "adding gear `q` changes it by `(2/3q)[4r/(q-4) - alpha]`, which turns negative once `alpha (q - 4) > 4r`, and `alpha` decays only like `1/log^2 q`" (L1316-1317). Complete.
- Degeneration at the top: "as `j` approaches `F_k`, `s_j -> alpha` and `t_j -> j alpha - 1`, making both sides equal `3 alpha` - the condition becomes `0 >= 0`, carrying no information exactly where `N(L)` vanishes" (L1406-1408). This is the
- The remaining gap as a statement about the pattern: "It is a single minimisation claim about the gap distribution of the admissible pattern." (L1487-1489).
- Log-concavity route: "Since `N(L+1)/N(L) = 1 - h(L)`, the claim says the decay ratio is maximised at `L = 1`, which follows if the ratio is decreasing" (L1497-1498).
- Tail-fraction route: "From `N(L) <= N(1) - (L-1) G(L)`" (L1506).

## The owner's words

none (no statement of the human is quoted or attributed in lines 1-767)
none (no statement of the human is quoted or attributed in lines 768-1537; "which is the signal I should have read", L1460, is the writer's first person)

## Open leads

- "A proof of geometric decay - `N(L+1) <= c N(L)` for some `c <= 1 - d` once `L` exceeds a small threshold - would suffice" (L172-175). Picked up as the step law (section 8, L189-195); the step law stays open (L508).
- Section 8d: "Show that a set of at most `2 log_2 (3L)` gears cannot do so." (L293-294).
The checks reach "`L/q` of about 4" (L285).
- Section 10b: the loose inequality "N(L)/N(L-1) <= 1 - 2 log P / y^2 ... A far weaker statement about the mechanics of section 9" (L435-441). Section 11a then says it "does not reduce the problem" (L445).
- Section 11b: "the inductive hypothesis must be **spread-aware** - it has to record how `S` sits modulo each remaining gear, not just how large it is" (L479-480). No spread-aware hypothesis is written down in this stretch.
- Section 12b: "the entire bound follows from the one correlation statement" (L535-536): sub-problem negative correlation, measured with zero violations in t-space (L539-547), is open; it is not returned to after section 13 except through the gear-3 reduction.
- Section 14d: "That narrowing is the thing to watch ... a proof along these lines needs the `m >= 2` behaviour to compensate, which is where the measured ratios do fall away." (L763-766).
- "**prove that `min_L h(L) = h(1)`**" (L1481). The document ends with it open (L1534-1537).
- "closing it needs an argument that treats all `j` at once" (L1430-1431). Nothing later supplies one.
- "the base cases along the threshold diagonal, which section 21c identified and which the circularity of section 22 leaves untouched" (L1308-1309); "The second is the harder half, since it concerns `L` close to `F_h`" (L1195-1196). Not returned to.
- Statement 1 of 23d: "the condition is exactly tight at the smallest admissible gear set for each `L`" - "verified at `L = 6, 9`" (L1303-1306). Not checked at the next bases ({3,5,7,11} for j = 6..7 and beyond).
- "whether for each `j` the conservative form has a finite threshold. That needs `f_j / c_j < r_inf` ... no argument yet that the ratio stays below it for all `j`" (L1367-1371). Section 25b closes the recipe on term count; the f_j/c_j question is not answered.
- "Whether the resulting inequalities all reduce to products bounded away from 1 ... is the open question." (L992-994). Picked up: 19d (no single identity, L1053-1055), 24c (L = 9 proved), 25b (recipe does not scale).
- "that is extrapolation from six points" about h(3)/d (L896-898). Picked up: h(3) >= h(1) is proved in 20b.
- "Any proof must use the admissible pattern's actual gap counts." (L1519-1520). Nothing later.
- "at `y = 7` the full condition is an exact equality" (L1360) and "why `{3,5,7}` keeps appearing as the tight case" (L1161): recorded; the reason given is only that the minimum "is attained at three separate block starts".
