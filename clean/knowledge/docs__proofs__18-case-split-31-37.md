# docs/proofs/18-case-split-31-37.md

## Objects

- Machine 37: "`{5, 7, 11, 13, 17, 19, 23, 29, 31, 37}`" with teeth "`(1,4), (6,1), (2,9), (11,2), (3,14), (16,3), (4,19), (24,5), (26,5), (6,31)`" (L14-16).
- Stretch, fully blocked: "A **stretch** of width `W` at column `p >= 1` ... is `{p, p+1, ..., p + W - 1}`; it is **fully blocked** if it contains no opening" (L18-19). ("the round notes call it a window, which in this series means only the certified range", L18.)
- (phase, offset) coordinates and phase vector: "gear `q` blocks offset `i` of the stretch at `p` iff `(p mod q + i) mod q` is a tooth of `q`; so whether a stretch is fully blocked depends only on the **phase vector** `(p mod 5, ..., p mod 37)`" (L19-21).
- Held gears and free gears: "The **held gears** are 5, 7, 11" with "`5 * 7 * 11 = 385`" phase values (L43-44); "the seven **free gears** `13, 17, 19, 23, 29, 31, 37`" (L52).
- `Pos_c`, `n_c`: "the list of offsets `i < 95` blocked by none of the held gears at those phases"; "`n_c := |Pos_c|`, e.g. 34 in case 0" (L48-51).
- `c_a(r, t)`, `D(t)`: "\"free gear `a` at phase `r` blocks position `t in Pos_c`\" and `D(t) := sum_a c_a(r_a, t)`" (L57-59).
- Certificate: "weights `w_t >= 0` (one per position), a vector `u` (the dual multipliers of the phase-consistency links), and the numbers below computed from them" (L59-61).
- `lo(t)`: "the smallest index `a` with `c_a(r_a, t) = 1`" (L64).
- `N_ab`, `S_a(r)`, `rhs_c`, recursion row (R): "`N_ab := #{t : a = lo(t), c_b(r_b, t) = 1}`"; "`S_a(r) := sum_t (w_t + 1) c_a(r, t)`"; "`sum_a S_a(r_a) - sum_{a<b} N_ab(...) >= sum_t w_t + n_c =: rhs_c`" (L74-80).
- `P_0b`, `M_1b`, `E_1b`, `N'_ab`: two-phase lower bounds on the pair terms (L82-90).
- `L_a(r)`, `aS_a(r)`, `aP_ab`: the decoupled terms (L91-94). Block maxima `MS_a`, `MP_ab` (L102-103).

## Laws, each with its status

- Theorem: "Every stretch of 95 consecutive columns (from column 1 on) contains an opening of machine 37. Hence every gap of machine 37 is at most `95 = 58 + 37`: the budget inequality holds at the step 31 -> 37" (L29-31). Status: kernel `CaseCert37.blocked`, `CaseCert37.no_run`, `CaseCert37.F_le`, `CaseCert37.D_31_37_case`, `CaseCert37.nocase0 .. nocase384`, `CaseCert37.nocov0 .. nocov384`, `cert0 .. cert384`, `CaseSplit.*`, `Machine37.opSeq37_gap_empty` (L132-140). "The inputs are the primes up to 37 and, per case, 1049 integers; no census of any machine and no period scan enter" (L33-34). Measured: "the 385 certificates with margins `1/5 .. 3`"; "`F(37) = 88` exactly by scan, so the width 95 has slack 7" (L144-145).
- Lowest-blocker identity: "`1 + #{ (a, b) : a < b, a = lo(t), c_b(r_b, t) = 1 } = D(t)`" (L66). Status: kernel `CaseSplit.lowest7` "checked over all `2^7` blocking patterns"; `CaseSplit.degpos7` (L69-70).
- Pair-term bounds: "`N_0b = P_0b(r_0, r_b)` ... exactly"; "`N_1b ... >= P_1b(r_1, r_b) - M_1b(r_1, r_b)`"; "`N_ab >= 0` always" (L82-89). Status: kernel `CaseSplit.ind_low2`, `le_mxr`, `CaseSplit.ind_nonneg`.
- Decoupling identity `hid` "by `ring`" (L98-100). Block maxima by `decide +kernel` (`CaseSplit.mxr`, `mxr2`, `le_mxr`, `le_mxr2`) (L102-106).
- Certificate inequality: "`cert_c : sum_a MS_a + sum_{a<b} MP_ab < rhs_c` (case 0: `32 < 34`, margin 2)" (L107-109). Status: kernel.
- From stretches to gaps: `CaseCert37.F_le`, `CaseCert37.D_31_37_case` "`g37 n <= 58 + 37`" (L115-118). Status: kernel.
- "`CaseCert23` and `CaseCert31` are the same construction at 19->23 (5 cases) and 29->31 (35 cases)" (L141-142). Status: kernel.

## Regularities whose mechanism is open

- "the record notes that the row is numerically almost entirely a Kounias row at the smallest free gear" (L151-152): a numerical observation with mechanism: open.
- The number of held gears needed: 5 cases at 19->23, 35 at 29->31, 385 at 31->37 (L141-142, L44); "`k = 3` held gears is the smallest number that certifies this rung" (L126-127). No account of how the needed number of held gears depends on the rung.
- Certificate margins "`1/5 .. 3`" (L144) and "the width 95 has slack 7" (L145): reported numbers.

## Construction arguments

- "whether a stretch is fully blocked depends only on the **phase vector** `(p mod 5, ..., p mod 37)`" (L20-21), because "gear `q` blocks offset `i` of the stretch at `p` iff `(p mod q + i) mod q` is a tooth of `q`" (L19-20). No
- The seven free gears cannot cover what the three held gears leave open: "the lowest blocker pairs with each of the other `D(t) - 1` blockers exactly once" (L68-69), summed with weights into row (R) (L71-80), decoupled by `u` (L91-101), bounded by block maxima (L102-106), and "this is a contradiction: no phase tuple of the free gears covers `Pos_c`" (L109-110).

## Open leads

- "the only rung past 29->31 that is kernel-checked; the template for any further rung the LP thread emits" (L179-180): no further rung is recorded in this document.
- Minimality of `k = 3` is "not a kernel statement" (L128).
- "the row is numerically almost entirely a Kounias row at the smallest free gear" (L152): recorded and not followed here.
- "supplies no induction step" (L174).
