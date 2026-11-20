# research/proof/top_machine_8.md

## Objects

1. **The wheels** (lines 13-18): "pairwise coprime odd gears `G` acting on the pair coordinate with teeth `0` and `-2` (dominoes `{x, x+2}`), the record `F_top(G)`, the gap census `N_d(G)`, and the covering problem both reduce to"; core gears `<= L + 1`, tail the rest; domino cost `D(U)`.
2. **Pieces of length `d`** (lines 27-28): "the family `J_p = {p-2, p} n [1, d-1]`, `p in [1, d+1]`, `p != 2, d` (L73)".
3. **Cover** (line 28): "a subfamily whose union is `[1, d-1]`".
4. **`C_t(d)`** (lines 28-29): "the number of covers with exactly `t` pieces; a *minimum cover* has `t = r(d)`".
5. **Half-index** (lines 29-31): "the coordinate `i = c/2` on the even cells and `i = (c-1)/2` on the odd cells of a window, in which a domino `{c, c+2}` is an adjacent pair `{i, i+1}`".
6. **Half-turn** (lines 31-32): "`H = 2^{-1} mod W_core = (W_core + 1)/2` (not to be confused with the *antipode* `n = 2, -4` of document 1 or the column antipode `(P +- 1)/2`)".
7. **`mu(P)`** (lines 49-50, 476): "sum over T subset of P with union T = [1,d-1] of (-1)^{|T|}".
8. **Cover polynomial** (line 89): "`sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`".
9. **`P_G(e)` and `Delta`** (lines 100-101, 461): "`P_G(e) = prod_{g in G} (g - e)` and `Delta` the forward difference in `e`".
10. **`W_core`** (line 132): "`W_core = prod core`".
11. **Adjacent-teeth core wheel `Q`** (lines 133-135, 567-569): "position `i` struck iff some core gear has `i = u_g` or `u_g - 1 mod g`"; "the struck set of the core gears with teeth `{0, -1}` at phases `u_g = 2^{-1} a_g mod g`".
12. **Window cost `c_ell(x)`** (lines 569-570): "the domino cost (pieces = adjacent pairs and singletons) of the unstruck part of `[x, x + ell)` in `Q`".
13. **Decoupled minimum** (lines 140-143): `min_x c_e(x) + min_x c_o(x)` against `min_x [c_e(x) + c_o(x + H)]`; "the decoupled record formula".
14. **The two adjacent-pair grids** (line 148): "`{2j, 2j+1}` and `{2j+1, 2j+2}`".
15. **Anchoring** (lines 155-156): "some optimal phasing at `L = F` has a core gear striking cell 0 ... likewise for cell `L - 1`".
16. **`A_g(L)`** (lines 171-172, 590-591): "the set of achievable pairs `(|trace n even|, |trace n odd|)` over its `g` phases".
17. **`Lcap2(G)`** (lines 179, 593-594): the parity-refined capacity bound.
18. **Three levels at `L = F + 1`** (lines 189-192): "capacity (`Lcap2`), counts-with-overlap (`min_v ceil(|U_e|/2) + ceil(|U_o|/2)` over actual phase vectors, which sees overlaps but not runs), and exact `D`"; hence the "overlap kind" and the "run-parity kind" (lines 416-417).
19. **Core density** (lines 394-396): "`rho = sum_{g <= F+2} 2/g` (the fraction of cells the core could cover if its traces never overlapped)".
20. **Two-state transfer matrix** (lines 94, 535-538): per parity class; "the state is 'the pair ending here was taken'".

## Laws, each with its status

1. **W95 non-cancellation with the sign** (lines 464-481): "`M_{r(d)}(d) = (-1)^{r(d)} r(d)! C_{r(d)}(d)`, and `C_{r(d)}(d) >= 1` whenever `r(d)` is finite; hence `M_{r(d)}(d) != 0` for every `d != 4`." Status: proof block lines 471-478; evidence "`d = 2..26`, **0 mismatches of 25**; the 34 minimum covers of `d <= 14` each have `mu = (-1)^r` by direct summation, **0 exceptions**". "closes `top_machine_7.md` L75".
2. **W96 minimum-cover count in closed form** (lines 483-503): "`C_{r(d)}(d) = d/4 - 1 (d = 0 mod 4), 1 (d = 1 mod 4), (d+6)/4 (d = 2 mod 4), ((d+1)/4)^2 (d = 3 mod 4)`, so a wheel of exactly `r(d)` gears, all above `d + 2`, has exactly `r(d)! C_{r(d)}(d)` gaps of length `d` per period." Status: proof block lines 492-499; evidence "`d = 2..26`, **0 mismatches**; the eight published multiplicities, **0 mismatches of 8**; the census by scan on 5 wheels and by L22 on a sixth, **0 mismatches of 8**".
3. **W97 universal signature = cover polynomial** (lines 505-522): "`sum_e c_e(d) z^e = sum_t C_t(d) (1 - z)^t z^{d + 3 - t}`". Status: proof block lines 510-513; corollaries lines 515-519 (L73, W95, L74, L4, L24); evidence "every coefficient, `d = 2..26`, **0 mismatches**".
4. **W98 census as a cover sum, and its cost** (lines 524-541): "`N_d(G) = sum_{t = r(d)}^{m} C_t(d) (-1)^t (Delta^t P_G)(d + 3 - t)`"; "`deg N_d = m - r(d)`"; `C_t(d)` "computable by a two-state transfer matrix in `O(d^2)`". Status: proof block lines 534-538; evidence "27 universal `(d, G)` cases against L22 and scans, **0 mismatches**; transfer matrix against brute force `d = 2..22`, **0 mismatches**; signatures tabulated to `d = 60`".
5. **W99 bijection behind the universal record multiplicity** (lines 543-556): "`N_d = r(d)! C_{r(d)}(d)` with no inclusion-exclusion". Status: proof block lines 549-554; evidence "the 8 scan/L22 cases of 3.3, **0 mismatches**".
6. **W100 second moment** (lines 558-564): "`M_{r+1}(d) = (-1)^r (r+1)!/2 [C_r(d) (2d + 6 - r) - 2 C_{r+1}(d)]`" for `d >= 3`, `d != 4`. Status: proof lines 559-563; evidence "`d = 3..26`, **0 mismatches**".
7. **W101 half-turn law** (lines 566-588): "`F_top(G) = max { L : min over x in Z_{W_core} of c_{ceil(L/2)}(x) + c_{floor(L/2)}(x + H) <= t(L) }`". Status: proof block lines 577-580; evidence "19,896 phase vectors of 200 loaded sets, **0 mismatches**; the record re-decided by full enumeration on 6,659 sets, **0 mismatches**".
8. **W102 parity-refined capacity bound** (lines 590-606): "`F_top(G) <= Lcap2(G)`", "`Lcap2 <= Lcap`".
10. **Run structure matters** (lines 371-372, 586-587): "On **1,875** loaded sets the counts-only criterion ... wrongly says 'coverable' at `L = F + 1`". Status: measured.
11. **Anchoring** (lines 377-381, 587-588): "some minimiser has a core gear striking cell 0 on 4,796 of 5,006 loaded sets, and cell `L - 1` on the same 4,796. The **210 exceptions are all** the sets `{7} u {four gears > 13}` at `F = 12`, `t = 4`, core `{7}`". Status: measured, 0 exceptions to the description of the 210 (line 738).
12. **How special the optimum is** (lines 330-343): median 4 distinct `D` values, median 5.71% of phase vectors at the minimum; "exactly one minimising phase vector (necessarily self-mirror under `c -> L - 1 - c`) on **1,515** loaded sets, exactly two on **1,450**, and 19 sets with only 2 minimisers among more than a million phase vectors". Status: measured over 5,006 loaded sets.
13. **Enumeration re-decides every record** (lines 322-324): "`min D <= t` at `L = F` and `min D > t` at `L = F + 1` on all **6,659** sets, **0 mismatches** against `F_rule`".
14. **The cost of the scan** (lines 353-357): "largest core period in the family is `W_core = 5,766,215` at `{5,7,13,19,23,29}` - and there `W_core = W`"; "`sum W_core = 182,554,029` against `sum W = 33,595,744,071`; the median `W / W_core` is 29,939". Status: measured.
15. **Slack by core density** (table lines 398-405; text 407-412): "`Lcap2` is exact on **every** set with `rho < 0.376`"; "the first loose set is `{9,13,17,19,23,25}`, `F = 14`, core `{9,13}`, `rho = 2/9 + 2/13 = 0.376`, `Lcap2 = 29`; the densest exact set is `{5,7,17}`, `rho = 0.686`. Above `rho = 0.7` the bound is never exact". Status: measured on 6,659 sets.
16. **What the slack is made of** (lines 414-419): loose at `L = F + 1` on 2,577 loaded sets; counts level refuses 702 ("the overlap kind"); "the remaining **1,875** are refused only by the run structure `D`". Status: measured.
17. **Census zero above the record** (lines 316-318): "where `r(d) > m` the census is zero ... the record itself, `F_top = max{d : r(d) <= m} - 1`, L26, now with the count attached". Status: stated with three instances.
18. **Tables** (lines 252-263, 279-292, 302-306): `r(d)`, `C_r(d)`, `M_{r(d)}(d)` for `d = 2..26`; `C_t(d)` for `d = 2..14`; continuation "`r(27) = 14, C = 49, M = 4271736268800`; `r(30) = 15, C = 9`; `r(31) = 16, C = 64`; `r(40) = 20, C = 9`; `r(50) = 25, C = 14`; `r(60) = 30, C = 14`". Status: exact to 26 against `moments.py`; beyond 26 by transfer matrix only.
19. **In-use density** (lines 629-633): "in use, `rho = sum_{q < p <= Q} 2/p ~ 2 log(log Q / log q)` exceeds 1 as soon as `Q > q^{1.65}`, so no capacity bound reaches the in-use record". Status: stated in one line; no evidence line.

## Regularities whose mechanism is open

1. `Lcap2 = F` on every set with `rho < 0.376`, 3,349 sets, 0 exceptions (lines 407-409, 736). The ledger says "Two measurements with a mechanism attached: the exactness threshold of W102 (why the first loose set is `{9,13}` at `rho = 0.376`)" (lines 621-622); the text names the first loose set (lines 407-409) and gives the general statement "slack is of order `1/(1 - rho)`" (line 412); no derivation of the threshold value appears.
3. The record cover is unique up to reflection on 2,965 loaded sets: "exactly one minimising phase vector ... on **1,515** loaded sets, exactly two on **1,450**" (lines 341-343, 654-655); "19 sets with only 2 minimisers among more than a million phase vectors". mechanism: open.
4. "cell 0 on 4,796 of 5,006 loaded sets, and cell `L - 1` on the same 4,796" (line 378). The coincidence of the two counts is not commented on (the exceptions are explained, lines 379-385).
5. "Above `rho = 0.7` the bound is never exact" (lines 409-410) and "the densest exact set is `{5,7,17}`, `rho = 0.686`". Stated; mechanism: open beyond "density bounds".
6. Distribution of the number of distinct `D` values at `L = F` (lines 338-339): 2: 1,015; 3: 1,256; 4: 1,087; 5: 430; 6: 376; 7: 482; 8: 222; 9: 83; 10: 39; 11: 15; 12: 1. Reported as measurement.
7. Decoupling failure rate rises with core size (lines 363-364): 1,060 of 1,986; 981 of 1,377; 581 of 654; then all. mechanism: open.
8. The run-parity kind outnumbers the overlap kind "by 2.7 to 1" (lines 418-419). mechanism: open for the ratio.

## Construction arguments

1. Non-cancellation (lines 425-428; proof 471-478): "At `k = r(d)` only minimum covers have covering subfamilies (themselves), so each contributes `(-1)^r`; nothing else contributes; nothing can cancel." Reaches QED.
2. Count factorises over parity (lines 428-431; proof 492-498): "because dominoes never cross parity: an even run tiles in one way, an odd run of `2a + 1` cells has `a` interior double-covers and one cover per end singleton, and the end singletons are exactly `{1}` and `{d-1}`". Reaches QED.
3. `d = 0 mod 4` (lines 269-270): "the odd class has neither, `d/4 - 1`, which is `0` at `d = 4` - L4 again".
4. Cover polynomial (lines 433-438; proof 510-513): "`M_k = 0` below `r` because `(1-z)^t` vanishes to order `t` at `z = 1`; the degree of `N_d` is `m - r` because `Delta^t` lowers degree by `t`; `d = 4` has no cover." Reaches QED.
5. The bijection (lines 440-445; proof 549-554): "a gap of length `d` at `n` forces each gear's trace inside `[n+1, n+d-1]` to be one piece ... the `m` pieces must cover, so they are a minimum cover with a bijection to the gears, and CRT makes each such assignment exactly one `n` mod `W`." Reaches QED.
6. Two classes as two windows (lines 447-451; proof 577-580): "Multiplication by `2^{-1}` mod `W_core` conjugates the teeth `{0, -2}` to `{0, -1}`; the even cells `2i` ... become `i` ... and the odd cells `2i + 1` become `i + 2^{-1}`, i.e. the window starting half a turn round the core wheel." Reaches QED.
8. A gear's dominoes cannot keep a fixed parity pattern (lines 146-150, 451-453, 749-750): "Consecutive dominoes of one core gear are `g` apart in half-index, `g` odd, so they alternate between the two adjacent-pair grids ...; the run between two consecutive dominoes of the same gear, when no other gear intervenes, has length `g - 2`, odd, and costs `(g-1)/2` pieces for `g - 2` cells: one half-piece of waste per interior run."
9. The run structure (lines 373-375): `{5,7,9,17}` at `L = 15`: "the uncovered cells can be made few but not adjacent."
10. Anchoring exceptions (lines 379-385): "the single core gear has a **unique** optimal phase, `a = 3`, trace `{1, 3, 8, 10}`, which leaves `U_e = {0,2,4,6}` and `U_o = {5,7,9,11}` - two runs of four, cost `2 + 2 = 4 = t`. Every phase that strikes cell 0 ... leaves an odd run in a class and costs 5." Complete for the 210 sets.
11. Parity-refined bound (lines 598-601): "At any phase vector the even class has at least `ceil(L/2) - sum a_g` uncovered cells and needs at least half that many tail pieces, likewise the odd class, and a tail piece serves one class (L67)". Reaches QED. Both capacity bounds are density bounds".
12. Capacity bounds cannot reach the in-use machine (lines 629-633): "in use, `rho` ... exceeds 1 as soon as `Q > q^{1.65}`, so no capacity bound reaches the in-use record". Stops there.
14. Census zero above the record (lines 316-318): "where `r(d) > m` the census is zero ... `F_top = max{d : r(d) <= m} - 1`".
15. Second moment (lines 559-563): the three kinds of sequences of length `r + 1`; "`sum_P #(minimum covers inside P) = C_r (d - 1 - r)`". Reaches QED.
16. Transfer matrix (lines 535-538): "a run of `ell` cells is covered ... iff, scanning left to right, every cell is met by the pair ending at it, the pair starting at it, or its singleton".
17. L24's coincidence (lines 294-296): "the two signatures agree because `(z + (1 - z))^2 = 1`".
---

## The owner's words

No statement is attributed to the owner in this document. Two hypotheses are attributed to "the task" (the brief), quoted here because the document treats them as given from outside:

## Open leads

1. Kernel coverage (line 626): "the Formalist's lane; L67-L69 in progress, W95-W102 written in `Finset` shape". (Picked up in `top_machine_lean.md`; see section 4 of this report.)
2. Complexity of the core minimisation (line 627): "a question about algorithms". "Not re-entered" (line 759).
3. L22 in the kernel by the shorter route (line 618): "`N_d` is a `Finset` sum over covers with a closed-form count, no `Finset.powerset` inclusion-exclusion needed in the universal regime". Offered, not done here.
4. Non-universal census (line 649): "a wheel with a gear `<= d + 2` still needs L22's full sum".
5. The exactness threshold of W102 (lines 621-622): "why the first loose set is `{9,13}` at `rho = 0.376`" is listed as having "a mechanism attached"; mechanism: open text for the threshold follows.
6. `Lcap2` "beyond the scan (`>= 3m + 39`)" (table lines 398-405; line 410 "almost always runs past the scan limit `3m + 40`"): 20 + 364 + 479 + 298 sets whose `Lcap2` was not determined within the scan limit.
7. Values beyond `d = 26` (lines 302-306) come from the transfer matrix alone; brute-force agreement is to `d = 22` (line 276), `moments.py` to `d = 26`.
8. `mu(P)` checked cover by cover only for `d <= 14` (34 covers, line 249).
9. "no capacity bound reaches the in-use record". Nothing is offered for the in-use record.
