# research/proof/top_machine_3.md

## Objects

1. Pair view (l. 34-37): "`O = {n : forall g, n mod g not in {0, g - 2}}`, `|O| = prod (g - 2)` per wheel".
2. Single-number view (l. 38-39): "The object is the integer `n`; gear `g` strikes `n` iff `g | n`: **one tooth, at `0`.** Open integers `S = {n : forall g, n mod g != 0}`."
3. Twin candidate and `T` (l. 39-43): "A **twin candidate** is a run of three consecutive open integers `n, n + 1, n + 2`; it contains the open pair `(n, n + 2)`"; "`T = {n : forall g, n mod g not in {0, g - 1, g - 2}}`: **three teeth, at `0`, `-1`, `-2`, solid.**"
4. Gapped domino versus solid triomino (l. 45-46): "The pair view's teeth are a *gapped* domino `{0, -2}`; the triple view's are a *solid* triomino `{0, -1, -2}`. That difference is the branch's main mechanism."
5. The walk `L(x)` (l. 50): "`L(x) = min { j >= 0 : x + j in O }` the walk to the next open pair".
6. The twin-candidate walk `R(x)` and `F_3(G)` (l. 51-55): "`R(x) = min { j >= 0 : x + j in T }`"; "`max_x R(x) =: F_3(G)` is the longest stretch with no twin candidate."
7. The transforms (l. 57-61): Fourier "`f^(a) = (1/W) sum_n f(n) omega_W^{-a n}`"; bitwise "gear `g` is the periodic mask with ones at `0` and `-2`; blocked `= OR`, open `= AND` of complements, and `XOR` is the parity of the striker count."
8. mex (l. 65-66): "the least non-negative integer not in a given set".
9. `a_g`, `b_g`, `c_g^i` (l. 78, 99): "`a_g = (-x) mod g` and `b_g = (-x - 2) mod g`"; "`c_g^i = (-x - i) mod g` for `i = 0, 1, 2`".
10. All-struck count `C(j)` (l. 116): "`C(j) = #{x in Z_W : x, x + 1, ..., x + j - 1 all struck}`, `C(0) = W`".
11. `T(j, k, e)` (l. 134-135): "the number of `k`-subsets `S` of `[0, j)` with exactly `e` elements `s` such that `s - 2` is also in `S`."
12. General mex form and its AP terms (l. 153-155): "`L(x) = mex ( union_g ( {a_g, b_g} + g Z_{>=0} ) )`", with "`2 sum_g ceil((B + 1)/g)` terms".
13. `H_S` and the counting bound (l. 158): "`H_S = sum_{g in G, g <= L} 1/g`".
14. Landing, hop, hop chain, double hop (l. 176-185): "`y = x + L_G(x)`"; "`g` hops at `y` iff `y mod g in {0, g - 2}`"; `d1`, `d2` "the `G`-gap at `y`" and "at `y + 2`" (l. 189).
15. The nested form `W(i, x)` (l. 730-732): "`W(i, x) = y - x` where `y` starts at `x + W(i-1, x)` and is pushed to `(y + 1) + W(i-1, y+1)` while gear `i` strikes it."
16. Per-gear transform `u_g^(a)` and the shield coordinate (l. 207-211, 746): "`n' = n + 1` (the teeth become `+1` and `-1`, symmetric)".
17. Run indicator (l. 224-227): indicator of "a run of `L` open pairs starts here"; per-gear factor "a Dirichlet kernel of length `L + 2`".
18. Striker-parity bit (l. 238-239, 773-774): "The XOR of the gears' masks is the parity of the number of striking gears (a Liouville-type bit restricted to `G`)."
19. Correlation `B(d)` and `c_g(d)` (l. 261-262): "`B(d) = #{n : n and n + d both open} = prod_g c_g(d)`".
20. Holes (l. 269-272, 807-810): distances absent from the consecutive (gap) census.
21. Exact cover of a record block (l. 531-549, 785-786): a record block "struck **exactly once at every cell**"; table of "blocks covered exactly once".
22. The mean walk (l. 383-385): "`(1/W) sum_{j>=1} C(j)`".

## Laws, each with its status

None of L30-L45 is in the kernel in this document; l. 879-884 lists them as "Kernel-checkable next".
2. L31 the location bound (l. 597-608): "If every gear is odd and exceeds `2m + 1` then `L(x) <= 2m - (m mod 2)`". Proof written. "Attained in every wheel satisfying the hypothesis".
3. L32 the general mex form (l. 610-620): for any gear set. Proof "Identical to L30 without the truncation step." "24,000 in-use walks, gear sets of 160-443 gears, `N = 10^6` and `10^7`, **0 mismatches**; 107 to 7,914 terms."
4. L33 the counting bound (l. 622-633): "`L <= 2m / (1 - 2 H_S)` provided `H_S < 1/2`". Proof written.
5. L34 the twin-candidate mex form (l. 635-644): "if every gear exceeds `3m`". Proof written. "0 mismatches in six large-gear wheels (1,397,654 positions) and in `{11,13,17}`." (Section 8, l. 951: "1,400,085 positions, 7 wheels".)
6. L35 the triple record (l. 646-664): "If every gear is at least `3m + 3` then `F_3(G) = max_x R(x) = 3m` exactly." Proof written (upper bound and attainment by CRT). "`m = 3, 4, 5`: `F_3 = 9, 12, 15`, seven wheels, 0 exceptions."
7. L36 walk distribution and gap census as second difference (l. 666-683): five identities, "exactly, for every gear set". Proof written. "0 mismatches on all five identities in ten wheels."
8. L37 the closed form of `C` (l. 685-709): "If every gear is at least `j + 2`, `C(j) = sum_{k, e} (-1)^k T(j, k, e) prod_g (g - 2k + e)`". Proof written. "0 mismatches in the six wheels where the hypothesis holds; `T` verified against brute force for `j = 0..12`."
9. L38 the hop law and the collapse (l. 711-728): "If `g > F_G + 3` the hop chain has length **at most 2**, a double hop occurs **iff** `y = -2 (mod g)` and the `G`-gap at `y` is exactly 2". Proof written. "Twelve layers, 391,048 positions: hop law 0 exceptions, longest chain exactly 2 in every layer, the double-hop rule 0 exceptions (3,280 double hops), the one-line formula 0 mismatches."
10. L39 the nested form and its cost (l. 730-738): "Exact against the scan in seven wheels; the mean number of hops per walk is below 1 in the large-gear regime (0.38 to 0.90 measured, against `sum_g 2/g` = 0.31 to 0.62)". No proof block.
11. L40 the per-gear transform (l. 740-759): proof written. "Exact DFT at five wheels, 32,077 frequencies, max error 1.1e-16; the shifted transform real to 1.1e-16."
12. L41 full spectral support (l. 761-771): "`O^(a) != 0` for every `a`, because `cos(2 pi a/g) = 0` needs `4a = g (mod 2g)` and `g` is odd." "Minimum magnitudes 3.3e-07 to 3.1e-05 over five wheels, never 0".
13. L42 the striker-parity bit (l. 773-783): "`#{even} = (W + prod(g - 4))/2`". Proof written. "10 wheels, exact."
14. L43 the record block is an exact cover; the XOR run reaches the record (l. 785-794): "In every wheel tested at least one record block is struck **exactly once at every cell**"; longest XOR run equals `F_top` "10 of 10, at both parities of `m`." Measured.
15. L44 the correlation is a true product (l. 796-805): proof written. "400 values, 10 wheels, 0 mismatches."
16. L45 the holes (l. 807-817): pair view "the only gap hole below the record is `d = 4` (L4), 10 of 10"; triple view holes `d = 2` and `d = 3`, proof written; "10 of 10."
17. Mean-walk identity (l. 383-395, 849-851): "`sum_x L(x) = sum_{j >= 1} C(j)` exactly"; "Verified to six decimals in seven wheels."
18. Section 8 (l. 944-966) lists seventeen statements, each with count and "0" exceptions.

## Regularities whose mechanism is open

1. L43 existence of an exactly-covered record block (l. 548-549, 785-786): "So an exactly-covered record block always exists" rests on "10 wheels"; no proof written. For odd `m` "two thirds of them are" (12 of 18 at four three-gear wheels, l. 536-539); the fraction has no derivation.
2. Mean hops per walk (l. 485-487): "about 1.24 to 1.45 times `sum_g 2/g` (the independent-hit expectation) - the excess is the double hops, which the chain law makes correlated." The factor is measured.
3. Double-hop counts per layer (l. 450-461): 2, 20, 224; 2, 32, 544; 2, 44, 896; 2, 56, 1,456. Exact counts, no formula given.
4. Tail of `C` (l. 366-378): the last values are 18 in all five three-gear wheels (including `{7,11,13}` at `C(5) = 18`) and "216, 72, 24" in the three four-gear wheels from 11 up; the document says only "The last nonzero value is the universal record multiplicity of L18 (18 at `m = 3`, 24 at `m = 4, 5`) reappearing as `C(F)`."
6. Collapse holding outside its hypothesis (l. 471): lower machine `11,13`, gear 7 added last, "`g > F_G + 3`: no", longest hop chain 2, "holds". No comment.
7. Triple-view extra holes (l. 567-569): "`{16, 19, 20}` at `{7,11,13,17}`, `{14}` at `{11,13,17,19}` - a sparseness, not a structure."
8. In-use walk statistics (l. 405-423, 430-432): "median 2 to 10, 99th percentile 19 to 66, against records of 71 to 3,006." Measured; no rule.
9. Where the in-use machines cross `H_S = 1/2` (l. 439-441): "between `q = 19` at `10^6` and `q = 19` at `10^7`".

## Construction arguments

1. The spawning observation (l. 9-13): "a gear's struck set is a disjoint union of dominoes `{x, x + 2}` ... If the blocked stretch is that rigid, then **the walk from an arbitrary position to the next opening should be computable from the residues alone**, without scanning the line."
2. Mex form (l. 82-85, 586-591): "a set of at most `2m` numbers cannot contain all of `0, 1, ..., 2m`, so `M <= 2m < g` for every gear ... the congruences are equalities, so no gear strikes `x + M`."
3. Location bound (l. 91-96, 600-605): "If both `a_g` and `b_g` lie in `[0, 2m]` then `b_g = a_g - 2` ... So the listed numbers inside `[0, 2m]` form at most `m` pairs of equal parity, plus singletons." Hypothesis: every gear odd and `> 2m + 1`.
4. General mex form (l. 610-617): for any gear set, "Identical to L30 without the truncation step"; needs "any bound with `L(x) <= B`" to truncate.
5. Counting bound (l. 627-630): "Gear `g` strikes at most `2 ceil(L/g)` of `L` consecutive positions ... `L <= sum_{g > L} 2 + sum_{g <= L} (2L/g + 2) = 2m + 2 L H_S`."
6. Triple record (l. 651-662): "since `g >= 3m + 3 >= L + 2`, at most one block meets the window and the window cannot split one, so the trace is a *solid* interval of at most 3 cells. Hence `L <= 3m`. Attainment: assign gear `i` the block `[3i, 3i + 3)` ... CRT realises the phase vector". "*The parity defect is a property of the separation, not of the tooth count.*" Hypothesis: every gear `>= 3m + 3`.
7. Pair piece cannot tile (l. 658-660): "The pair machine's piece is the **gapped** domino `{x, x + 2}`, which lies in one parity class and therefore cannot tile an interval; that is the whole source of the `- (m mod 2)`."
8. Walk distribution (l. 675-677): "Inside a gap of length `d` beginning at an open `a`, the values of `L` are `0, d-1, d-2, ..., 1`".
9. `C` is not a product (l. 706-709, 844-847): "'all struck' is not a per-gear condition, while 'all open' is. That is the exact reason the walk's distribution is harder than the run spectrum, and the reason the record cannot be read off a product (L41)."
10. Closed form of `C` (l. 694-698): "`|U(S)| = 2|S| - e(S)` because the only coincidence `-s = -s' - 2` is `s' = s - 2` (the other, `s' - s = g - 2`, needs `g <= j + 1`)."
11. Hop law and collapse (l. 189-192, 721-723): "The teeth are `0` and `-2`, so from a strike at `y = 0` the next strike of the same gear is at `y + g - 2 > y + F_G + 1`, past the next `G`-opening; from `y = -2` it is at `y + 2`, which is a `G`-opening only if `d1 = 2`, and the strike after that is at `y + g > y + F_G + 3`."
12. Smallest-first (l. 169-173, 737-738): "adding gears in increasing order makes the new gear the largest so far ...; largest-first would put the small gears, the only ones with a long letter inside the window, last, where they break every bound."
13. Mean hops (l. 199-201): "each gear hits a given landing with probability `2/g`, so the expected number of hops is `sum_g 2/g < 1` for large-gear sets". Measured value is 1.24 to 1.45 times that (l. 485-487);
14. Per-gear transform and shield coordinate (l. 750, 752-756): "`sum_r u(r) omega^{-ar} = 0 - 1 - omega^{2a}`"; "the top machine is the `u = 1` machine, and the bottom's fold is replaced by one translation."
15. Full support (l. 220-222, 761-762): "`cos(2 pi a/g) = 0` needs `4a = g (mod 2g)` and `g` is odd."
16. Run-indicator zeros unreachable (l. 509-512): "a nonempty run needs `L <= q' - 3` (L10), so `L + 2 <= q' - 1 < g` for every gear".
18. Parity bias (l. 781): "`sum_n (-1)^{number of strikers}` factors over the gears as `prod_g ((g - 2) - 2)`."
19. XOR bound from below (l. 249-250, 786-790): "since `{XOR = 1}` is contained in `{blocked}`, the longest run of ones of the striker-parity bit equals `F_top` exactly". The equality rests on the measured existence of an exactly-covered block ("In every wheel tested"); for odd `m` "the 'one unit of waste' of L17 is paid by a gear whose second tooth falls outside the window, not by a doubly covered cell."
20. Correlation product (l. 801-802): "'Both open' is a per-gear condition forbidding `{0, -2} u {-d, -d-2}`, whose size is 4 minus the overlaps, and the only overlaps are `d = 0, +-2 (mod g)`."
21. Holes (l. 807-808, 812-815): "Since `c_g(d) >= g - 4 > 0`, the correlation never vanishes"; triple view: "so `x = -3 (mod g)`, and that gear then strikes `x + 1, x + 2, x + 3`. So the next twin candidate is at `x + 1`, or at `x + 4` or beyond."
22. In-use cost (l. 428-430): "a gear larger than the record contributes a term only when its residue happens to land inside the window".
23. Verdict (l. 892-895): "the whole metric behaviour of the machine - the record `2m - (m mod 2)`, the increments `+3, +1`, the impossibility of a gap of 4 - is the combinatorics of those `2m` numbers falling into same-parity pairs `{a, a - 2}`."
---

## The owner's words

1. (l. 16-17) Reported: "Construction rule (R4, owner): the top machine on the **raw line**, on its own; the bottom machine as inspiration only; no clutch; no interpretation against the twin conjecture."
2. (l. 19-20) Reported: "Deliverable (owner, this round): **a closed form for locating the next opening from any position, with a proof.**"

## Open leads

1. "**Kernel-checkable next**, in order of cheapness: L30 and L34 ...; L45's triple-hole proof ...; L44 ...; L35's upper bound (... its attainment needs the same missing `Finset`-indexed CRT lemma as L17's); L36's identities ...; L42" (l. 879-884). Not done in this document.
3. L43: existence of an exactly-covered record block is measured at 10 wheels, open (l. 785-790).
4. L39: the nested form has evidence ("seven wheels") and no proof block (l. 730-735).
6. The triple walk at `m = 5` (`{19,23,29,31,37}`): "(record only)", mex form not compared with the scan (l. 351).
7. The in-use test of the general mex form covers the pair walk `L` only (l. 399-401); the statement that the twin-candidate form is "exact for every gear set at all" with progressions (l. 829-830) has no in-use table.
8. Q7's prediction is worded for "every step of every ladder from `q' >= 7`" (l. 173-174); the test is twelve layers on machines of at most four gears (l. 445-461).
9. Numbering clash with `top_machine_2.md` L30-L38 (l. 4-5), deferred to the register.
10. "No interpretation against the twin conjecture is offered; the clutch comes later." (l. 915)
