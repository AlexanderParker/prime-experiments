# docs/proofs/02-tooth-rule.md

## Objects

1. Column, gear, strike (l.16-17): "Column `k` is the pair `(6k-1, 6k+1)`; a gear is a prime `q >=
   5`; gear `q` strikes column `k` if `q | 6k-1` or `q | 6k+1`."
2. `u_q` (l.17-19): "the integer `u` with `6u = q - 1` (when `q = 1 mod 6`) or `6u = q + 1` (when
   `q = 5 mod 6`); so `u_q = round(q/6)`, `1 <= u_q`, and `4 u_q < q`".
3. Teeth and openings of a gear (l.19-20): "The residues `+-u_q mod q` are the **teeth** of `q`;
   the other `q - 2` residues are its **openings**."
4. Long arc and short arc (l.34-36): "the **long arc** `u_q + 1, ..., q - u_q - 1` of `q - 2u_q -
   1` residues, and the **short arc** `-(u_q - 1), ..., u_q - 1` of `2u_q - 1` residues, centred at
   `0`".
5. The shield (l.41-42): "`k = 0 (mod q)` is never struck; it is the centre of the short arc."
6. The low tooth / self-blocking (l.42): "The low tooth `u_q` is the column that contains `q`
   itself: `q = 6u_q -+ 1`."
7. Twin gears' shared tooth (l.46-47): "`u := (p+1)/6` is an integer and `u_p = u_{p+2} = u`".
8. The four double-strike classes, product column, split class (l.48-50): "`k = +-u` or `k =
   +-u(p+1) (mod p(p+2))`"; "At `k = u(p+1)` the lower member is `p(p+2)` itself"; "The split class
   "`p | 6k-1` and `(p+2) | 6k+1`" is exactly `k = u (mod p(p+2))`".
9. The letters `a`, `b` (l.140, l.161): "the letters `a = 2u_q'`, `b = q' - 2u_q'` of file 05 are
   the two spacings of (b)".
10. The kernel's definition of a strike (l.124): "`TwoTeeth.Kill q u x := x % q = u or x % q = q -
    u`".

## Laws, each with its status

1. (a) Tooth rule (l.30-32): "`q` strikes `k` iff `k = u_q` or `k = -u_q (mod q)` ... So `q`
   strikes exactly two residues per period and leaves `q - 2` open." Status (l.123-127): "The tooth
   rule (a) is not a named theorem: the kernel takes it as the definition of a strike ..., and
   `TwoTeeth.teeth_letters` carries `6u mod q in {1, q-1}`. Steps 1-3 and 7-8 are written here."
   Check: "every gear `5..199` and to `q = 100000`" (l.129).
2. (b) Arcs and spacing (l.34-39): "consecutive struck columns of `q` are spaced alternately `q -
   2u_q` ... and `2u_q` ..., two consecutive spacings sum to `q`, and no two struck columns are
   closer than `2u_q`." Status: Kernel `TwoTeeth.kill_spacing`, `TwoTeeth.kill_spacing_min`,
   `TwoTeeth.kill_period`, `TwoTeeth.next_kill_of_lo`, `TwoTeeth.next_kill_of_hi`,
   `TwoTeeth.teeth_letters`, `TwoTeeth.gear_side`, `TwoTeeth.kill_spacing_gear`,
   `TwoTeeth.kill_spacing_min_gear` (l.116-119).
3. (c) The shield and self-blocking (l.41-42). Status: steps 7-8 "written here" (l.127); kernel
   `Layer.slot_cap` "(a gear never strikes both members of one column)" (l.122-123).
4. (d) Teeth are never adjacent (l.44): "If `q` strikes `k` then `q` does not strike `k + 1`."
   Status: Kernel `AnchorChain.neighbour_of_hit` (l.119).
5. (e) Twin gears (l.46-50): shared tooth, four double-strike classes, product column, split
   class. Status: Kernel `Polignac.twin_product_slot`, `Polignac.twin_mirror_slot`,
   `Polignac.twin_split_class_iff`, `Polignac.twin_pin_le`, `Polignac.twin_pin_self_block`,
   `Corridor.product_slotOf`, `Corridor.product_slotOf_sq`, `Corridor.twin_product_pin`
   (l.119-122). Check: "twin pairs to 3000 (60 pairs to 2000, 81 to 3000)" (l.130).
6. (e) gap-two corollary (l.50-51): "if `q > 3` and `q + g` are prime, `g > 0`, `6k - 1 = q` and
   `(q+g) | 6k+1`, then `g = 2`." Status: Kernel `Polignac.own_slot_pin_gap_two` (l.121).

## Construction arguments

1. Two teeth (l.57-64): "`6` is invertible mod `q` since `q >= 5`. So `q | 6k -+ 1` iff `6k = +-1`
   iff `k = +-6^{-1} (mod q)`"; "`u_q` and `-u_q` are distinct residues because `0 < 2u_q < q`. So
   exactly two residues are struck."
2. Arcs and spacing (l.70-80): "The two teeth `u_q < q - u_q` cut the residues `0..q-1` into the
   run ... and the run ..."; "Since `4u_q < q`, `2u_q - 1 < q - 2u_q - 1`: short and long"; "Spacings therefore alternate and any two distinct struck columns differ by a positive number
   congruent to `0`, `2u_q` or `q - 2u_q`, hence by at least `2u_q`."
3. The shield (l.9-11, l.84-85): "the column at the exact centre of the short stretch can never be
   struck, because the gear divides the number halfway between the pair"; "If `k = 0 (mod q)` then
   `q | 6k`, so `q | 6k +- 1` would give `q | 1`."
4. Self-blocking (l.86-87): "`q = 6u_q -+ 1` says `q` is a member of column `u_q`; `q` divides
   itself, so `q` strikes `u_q`".
5. Never adjacent (l.91-94): "Subtracting, `1 = 0`, `1 = 2u_q` or `1 = -2u_q (mod q)` ... `3 =
   6u_q = -+1`, so `q | 2` or `q | 4` ... Both are impossible for `q >= 5`."
6. Twin gears (l.98-110): "`p = 5 (mod 6)` and `6 | p + 1`"; "Since `p` and `p+2` are coprime, the
   Chinese remainder theorem gives four classes mod `p(p+2)`"; "`6 u(p+1) - 1 = (p+1)^2 - 1 =
   p(p+2)`, divisible by both gears".
7. Gap two (l.111-112): "If `6k - 1 = q` then `6k + 1 = q + 2`, so `(q+g) | q + 2` forces `q + g
   <= q + 2`, i.e. `g <= 2`; both `q` and `q + g` are odd primes, so `g` is even, so `g = 2`."
8. Where the file stops (l.155-157): "Bookkeeping (exact machinery): a complete description of one
   gear ... it establishes nothing about how the openings of many gears space out".
---

## Open leads

1. l.123-127: the tooth rule (a) "is not a named theorem: the kernel takes it as the definition of
   a strike"; steps 1-3 and 7-8 exist only as written proof.
3. l.162-163: "(e) is the one place two gears strike a column deterministically inside every
   window." - named; this file takes it no further.
4. l.156-157: "it establishes nothing about how the openings of many gears space out".
