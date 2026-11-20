# research/proof/spectrum_sum_rule.md

## Objects

1. Machine, openings, gaps, multiplicity function (L36-39): "`M = {5..y}` is the machine, `P = prod_{q in M} q` its period, `O` its openings, `N = |O| = prod (q - 2)`"; "`m_M(v)` is the number of gaps of size `v` per period ('the multiplicity function'); `Spec(M) = {v : m_M(v) > 0}`; `F(M) = max Spec(M)`."
2. Teeth and letters (L40-41): "`T_q = {u_q, -u_q}` with `u_q = 6^{-1} mod q`; letters `a_q = 2u_q`, `b_q = q - 2u_q`, `d_q = 2u_q` as a residue".
3. The autocorrelation count and its local factor (L42-43): "`A_M(v) := #{k mod P : k and k + v both open}`", "`c_q(v) := #{r mod q : r and r + v both open for q} = q - |T_q u (T_q - v)|`".
4. Coupled / uncoupled (L44-45): "`v` is coupled in `M` iff some `q in M` has `q | v` or `v = +- d_q (mod q)`; otherwise uncoupled."
5. Adding a gear (L46-47): "`M' = M + q'`, `P' = P q'`, `q'` copies of `M`'s period, deletion phase `r_j` per copy, each opening of `M` struck in exactly two copies".
6. `J`-run, ends, interiors, span (L48-50).
7. Merge term and run weight (L76-78, L188): "`w(R)` = the number of copies in which every interior of `R` is struck and neither end is"; `Merge_{q'}(v)` the sum of `w(R)` over `J >= 2` runs of span `v`.
8. Survival term and survival share (L202, L229).
9. `rho(v)` (L177, L286): "`rho(v) := m(v)/A(v)`", "the fraction of open pairs at distance `v` that are actually adjacent".
10. Raw depletion `r(v)` (L283-284): "`r(v) = m(v) / median{m(w)}` over coupled neighbours within 4".
11. Depleted size (L8-10, L12-13): "12-128 times rarer than their coupled neighbours"; "the machine's gap spectrum is depleted exactly at twice the twin columns above the machine".
12. Phase hole / span hole (L253-266): an absent size whose runs of that span exist with total weight 0, against one with no run of that span.
13. Twin column `c`, size `2c`, flip rung `q' = 6c - 1` (L104-106, L352-354).
14. First uncoupled size `v_1(y)`, first uncoupled even size `v_e(y)`, first twin column above `y`, `d_0(y)` (L402-410).
15. `y`-rough index (L413-414): "only 2, 3 and primes above `y` divide it".
16. The two-class and three-class systems (L394-398): openings "the survivors of TWO residue classes per gear (`+-u_q`)"; uncoupled sizes "the survivors of THREE (`0, +-d_q`)".
17. The LP polytope (L320-322): "cut out by every identity available: (a), (b), (d), (e), and `0 <= m(v) <= A(v)` at every size".
18. Arithmetic and capacity classes of holes (L277-279).

## Laws, each with its status

1. S1 (L501; L156-157): "`sum_v m(v) = prod (q-2)` and `sum_v v m(v) = P`. **9 of 9** machines m5..m31."
2. S2 (L502-503): "`m(v)` even for every `v >= 2`; `m(1)` odd. **7 of 7** machines sieved (= docs/proofs/03 (e), instrument check)."
3. S3 (L504-505): "`m(1) = prod (q-4)`. **7 of 7**. `m(2) = 8 prod_{q>=11}(q-4) = (8/3) m(1)`. **6 of 6** machines containing 5 and 7."
4. S4 (L506-507; L161): "`A(v) = prod_q c_q(v)` for every `v <= F`. **102 of 102** cells (= `depth-sum-identity`, cited)."
5. Values of `c_q(v)` (L163-164): "`q-2` if `q | v`, `q-3` if `v = +-d_q (mod q)`, and `q-4` otherwise -- the chain law read as a count".
6. S5 (L508-509; L169-171): "`A(v) >= prod (q-4)`, with equality iff `v` is uncoupled; `A(1) = prod(q-4)`. Proved; measured at every cell of S4."
7. `v = 1` (L172-174): "**`v = 1` is uncoupled in every machine** ... **every open pair at distance 1 is a gap.**" Status: argued.
8. S6 (L510-511; L175-177): "`rho(1) = rho(2) = 1`. **4 of 4** machines checked directly (m19, m23, m29, m31); proved for all."
9. The recursion (L195-196): "**`m_{M+q'}(v) = c_{q'}(v) . m_M(v) + Merge_{q'}(v)`**"; `w(R) in {0, 1, 2}` (L200). Status: derived; "the recorded `paired-holt-recursion` ... "Nothing in the derivation above is new." (L210).
10. S7 (L512-513): "`survival_{M+q'}(v) = c_{q'}(v) . m_M(v)`. **137 of 137** (rung, size) cells, `5->7 .. 29->31`".
11. S8 (L514-515): "The recursion reproduces the directly sieved spectrum. **94 of 94** sizes at the six sieve-checkable rungs, **0 error**; at m29 and m31 it reproduces every corpus value, 13 of 13." Gate values at L139-144.
12. S9 (L516; L218-220): "`m_{M+q'}(v) >= (q'-4) m_M(v)` and `Spec(M) subset Spec(M+q')`. **137 of 137** cells."
13. S10 (L517; L221-223): "Every size's first appearance has survival 0. **55 of 55** sizes at m31."
14. Survival/merge split (L229-240): survival share 18.2% (`v = 24`), 32.6% (36), 16.9% (35), 8.6% (37) at 29->31. Status: measured.
15. Merge mass by depth at 29->31 (L248-249): "`J = 2`: 413,380,422; `J = 3`: 7,999,018; `J = 4`: 12,992; `J = 5`: 4. Depth-2 merges carry 98.1%".
16. S11 (L518; L256-268): "Every size absent below `F(M')` is a phase hole, never a span hole. **7 of 7**"; run census 28, 420, 3,276, 2,457, 36,855, 700,245, 2,334,150 "are exactly `A_M(v) = prod c_q(v)` in each case".
18. The `rho` deflation (L292-298, L307-310): raw factors 101.3, 6.9, 36.3, 12.5 become residuals 22.5, 1.3, 8.9, 2.9; "three fall inside the ordinary scatter of the coupled sizes after that division; only `v = 24` at m29 remains an outlier." Status: measured, 4 cells with `m > 0`; coupled control geometric sd 1.92 and 1.97 (L300-301).
19. LP intervals (L324-335): `m(24)` at m29 in `[0, 15,767,400]` against measured 1,180; "Zero is feasible at every one of them" (L337-338). Budget shares "`5.7 x 10^-6` of the count budget and `2.8 x 10^-5` of the length budget at m29" (L340-341). Status: exact LP (HiGHS) at m19, m23, m29, m31.
20. Monotone family (L344-346): "**every identity in which coupling appears at all does so through `c_q(v)`, and `c_q(v)` is MINIMAL for uncoupled `v`.**"
21. Life-cycle table (L356-366): multiplicities of `v = 4, 6, 24, 36, 41` at m5..m31 and `r(4)`, `r(6)`, `r(24)`, `r(36)`.
22. The flip (L370-375): "the flip is worth exactly `1 + 1/(q'-4)` on the survival term and nothing else"; 5.9% at `13 -> 17` for `v = 6`; `68/67`, 1.5% at the twin gear of column 12.
23. Saturation (L380-382): "`A(24)/A(23) = 0.315` and `A(24)/A(25) = 0.3125` at m29 and again to four figures at m31".
24. First appearance against the flip (L383-386): "2 of 4 first appearances coincide with the flip and 2 do not."
25. S12 (L519-520; L402-405): "The first uncoupled even size of `{5..y}` is twice a twin column above `y` and lies below `y^2/3`. **2,260 of 2,260** prime rungs `5..19997`."
26. First-uncoupled statistics (L406-410): "`v_e(y)/y` lies in `[0.335, 2.244]` with median 2.020"; "`v_1(y)` is even at only **374 of 2,260** rungs"; "`v_e(y) = 2 d_0(y)` ... at only **25 of 2,260** rungs".
27. Index sequence (L413-416): "the measured sequence is exactly the 3-smooth twin columns `c = 2, 3, 12, 18, 72, 192, 432`; past `y` the index is prime, `c = 5023, 10357, 20123` at `y = 4999, 9973, 19997`."
28. The equivalence (L418-419): "**an uncoupled even size below `y^2/3` exists <=> a twin column with a `y`-rough index sits in the window.** That implies the root and is not implied by it."
29. Parent's facts cited (L6-10): H6, "5,505 of 5,505 cells"; depletion "10 of 10 cells".

## Regularities whose mechanism is open

1. `v = 24` at m29 "remains an outlier" after the pool is divided out (L294, L309-310): residual factor 22.5, percentile 2.6. mechanism: open.
3. `r(4)` and `r(6)` "settle at 0.56-0.60 and stay there for five rungs" (L376-377; values L359, L361). mechanism: open for the level.
4. `v_e(y)/y` median 2.020, "the first even uncoupled size sits around `2y`" (L406-407). mechanism: open.
5. `v_1(y) < y^2/3` at 2,260 of 2,260 rungs and the twin half-column at 2,260 of 2,260 (L402-405). Measured; the document names the covering statement behind it as the residual (L537-541).
6. Depth-2 merges carry 98.1% of what the rung creates (L248-249). mechanism: open.
7. "Merge dominance is a function of how rare and how large a size is, not of coupling." (L244). Stated from six cells; mechanism: open.
8. `v = 6` "recovered from `r = 0.18` to `r = 0.67` at `11 -> 13`, one rung BEFORE its flip, while still uncoupled, and by merges alone" (L374-375). mechanism: open.
9. `v_1(y)` is odd at 1,886 of 2,260 rungs (L408-409); "an odd uncoupled size encodes a quarter-column prime". Named only.

## Construction arguments

1. The opening argument (L12-18): "If twins were finite then for `y > Y` no even `y`-rough size below `y^2/3` would be depleted ... If some identity can only be satisfied with depleted sizes present, the identity forces twin columns above every `y`".
2. Survival coefficient (L56-60): "An old gap of size `v` survives as a gap of `M'` in exactly those copies where NEITHER of its two end openings is struck by `q'`; each end is struck in exactly two copies, and the two pairs of copies overlap by 2, 1 or 0 according to the chain law ... So the survival count is `q' - 4 + overlap = c_{q'}(v)`".
3. Coefficient too small (L61-64): "the ratio to a coupled neighbour's coefficient is at most `(q'-2)/(q'-4)`, which is `<= 5/3` for `q' >= 7` -- far too small to produce a factor of 12-128, so the depletion must live in `Merge`."
4. Merge weights (L186-200): "A run of `J >= 1` consecutive gaps ... is a single gap of `M'` in copy `r` iff every interior `x_1..x_{J-1}` is struck by `q'` in that copy and neither end is"; "For `J >= 2` the interiors must lie in `{r, r+d}` for a common `r`, so there are at most two candidate phases ... `w(R) in {0, 1, 2}`." Complete.
5. The floor (L169-171): "Immediate from `c_q(v) in {q-4, q-3, q-2}`. The uncoupled sizes are exactly the distances with the SMALLEST possible number of open pairs". Complete.
6. `v = 1` uncoupled (L172): "`1 = +-d_q (mod q)` would force `q | 4` or `q | 8`". Complete as written.
7. `m(2) = A(2)` (L175-176): "because gear 5 alone forbids three consecutive openings, so no pair at distance 2 has an opening between it." Complete.
8. No size lost; every size born a merge (L218-222): "`m_{M'}(v) >= (q'-4) m_M(v) >= m_M(v)`"; Complete.
9. Run census is the pair count (L267-268): "since a run of span `v` is a pair of openings at distance `v`." Complete.
10. Pool, not likelihood (L313-316): "Uncoupledness shrinks the POOL of candidate pairs, by `prod (q-3)/(q-4)` or `prod (q-2)/(q-4)` over the coupling gears; it does not by itself make a pair less likely to be adjacent."
11. Monotone in the wrong direction (L344-348): "It can certify that an uncoupled size is rare and it can cap it; no combination of upper caps and two global sums can force a size to be present."
12. The flip (L372-379): "the flip is worth exactly `1 + 1/(q'-4)` on the survival term and nothing else"; "by the fibre theorem a size can be the short letter of at most the two gears of its own column, so the total lift available is `prod (q-3)/(q-4)` over those two gears." Complete.
13. Saturation (L380-382): "a new gear coupling neither size changes nothing. The identity part of the depletion is a bounded constant in `y`, not a growing one."
14. Two systems (L390-398): "`v` is uncoupled in `{5..y}` iff `v` avoids the three residues `{0, +d_q, -d_q}` modulo every gear `q <= y` ... It is the same covering question with one more class per gear, on a strictly thinner set."
15. Rough index (L412-415): "its INDEX `c` must itself be `y`-rough ... While `c < y` that forces `c` to be 3-smooth". Complete.
16. Mechanism 1 (L431-434): "it propagates a spectrum, it never creates one. Everything a spectrum contains was made by merges ..., and merges are indifferent to coupling: they need a run of the right span and a phase". Stopped there.
---

## The owner's words

none attributed to the human. The branch cites "item 2 of the 'reading as a whole'" of a parent file (L4-5) and numbers its sections by brief items (items 1 to 5: L149, L183, L225, L251, L318, L350, L388).

## Open leads

3. Odd uncoupled sizes (L408-409): "an odd uncoupled size encodes a quarter-column prime, not a twin column".
5. "merges ... need a run of the right span and a phase, and runs of every span below `F_2` exist in abundance" (L433-434). The phase condition is not examined further.
6. Filing instructions (L543-549): S5 and the `rho` deflation "belong beside `half_column.md` 2.3-2.4, which they explain and correct"; S11 "belongs beside the recorded spectrum holes"; S9 and S10 "belong beside `paired-holt-recursion`".
7. The hole census covers rungs `7->11 .. 23->29` (L132); the sizes absent at m31, `{54, 56, 57}` (L142), are not in the phase-hole table (L256-264).
9. "Parity (c) is a congruence, not a face; it moves an endpoint by at most 1." (L322). Left out of the LP.
