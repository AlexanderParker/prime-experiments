# research/proof/island_witness.md

## Objects

1. **The object for a prime (the parent's N-R4)**: "Fix a prime `q >= 5`; the machine is `M = {5..q}` (all primes up to `q`). `k_0 = (q^2 - 1)/6` is the column of `q^2`; the column at **offset** `i` is `k_0 + i` and carries the two members `q^2 + 6i - 2` and `q^2 + 6i`." (L25-27)
2. **Strike at an offset**: "Gear `g` **strikes** offset `i` iff `q^2 = 2 - 6i (mod g)` or `q^2 = -6i (mod g)`, equivalently `i = (2 - q^2) u_g` or `i = -q^2 u_g (mod g)` with `u_g = 6^{-1} (mod g)`." (L27-34)
3. **Opening**: "An offset struck by no gear of the machine is an **opening**." (L34-35)
4. **Arc `d`**: "`d = 2 u_q (mod q)` is the distance from the `q^2` column to the top gear's next tooth (`(q+1)/3` if `q = 5 mod 6` - the **short arc**; `(2q+1)/3` if `q = 1 mod 6` - the **long arc**)." (L35-37)
5. **Island for bound `B`**: "an offset that no gear `5 <= g <= B` can strike at any `q` at all (the quadratic-residue bar): for `B = 7` exactly `i = 5, 10, 12, 17 (mod 35)`; for `B = 11` twelve classes mod 385; for `B = 13` forty-eight classes mod 5,005." (L37-40)
7. **The all-integers version**: "Let `q >= 5` be any integer with `gcd(q, 6) = 1` (prime or not) ... The machine is still `M = {5..q}` = the primes up to `q`, and gear `g` strikes offset `i` by the same congruence ... the only thing lost is that `q` itself need not be a gear and that `q^2 (mod g)` may be `0` for a gear `g | q`." (L43-49)
8. **Divisor classes of a gear dividing `q`**: "`i = 0 (mod g)` [the upper member `q^2 + 6i` is 0 mod g]; `i = 2 u_g (mod g)` [the lower member `q^2 + 6i - 2` is 0 mod g]" (L209-215). **Barred classes** `Bar(g)`: classes "the gear could never reach at a `q` coprime to it" (L217-218); "`Bar(5) = {0, 2} (mod 5)`" (L230).
9. **Minimum cover at a failure**: "The exact minimum number of gears needed to cover every island in `[1, d)`" (L94-95), exact ILP (L294).
10. **MBS, the blocking set of the struck islands**: "Minimum number of gears of `(7, q]` accounting for every island of `[1, d)` that is struck (exact ILP, proved optimal)" (L356-357).
11. **`K(d)`, the adversarial cover number**: "Give every gear `g > 7` its full freedom - any nonzero quadratic residue `r` for `q^2 (mod g)` ... putting its two strike classes at `(2 - r) u_g` and `-r u_g`, two classes mod `g` at the fixed separation `d_g = 2 u_g`; each gear may be used at one phase. `K(d)` is the fewest gears that can then strike **every** island of `[1, d)`." (L375-379)
12. **Counting lower bound**: "how many gears does it take for the strike budget to reach the island count" (L399-401).
13. **Sole striker**: "the gear whose removal would free an island" (L131-132).
14. **Free islands (slack)**: "Free `B = 7` islands in `[1, d)`" by band, with the band minimum as "the quantity of interest" (L126-128, L432).
15. **`S_B` and `Fail_B`**: island sets with "`S_13 ⊆ S_11 ⊆ S_7`" and failure sets "`Fail_7 ⊆ Fail_11 ⊆ Fail_13`" (L140-142).
16. **First free island and `L`**: "a free island is an opening and `L` is the first opening" (L556).
17. **Smallest possible modulus of a failure**: "the product of the `K(d)` smallest gears above 7" (L410-411).
18. **Surrogate for `q` even or `3 | q`**: "keep the machine `{5..q}` and start at the column of `q'^2` for the largest `q' <= q` coprime to 6" (L288-289).

## Laws, each with its status

1. **The divisor rule by `g mod 8`**: number of the two divisor classes that are barred classes is 0, 1, 2, 1 for `g = 1, 3, 5, 7 (mod 8)`; "**301 gears, 0 exceptions**" (L222-228), gears 5..2000 exhaustive (L202).
3. **Multiples of 7**: "**9 failures, the largest `q = 2849`, in 7,619 values.**" (L240). Measured.
4. **Witness over all integers coprime to 6** (table L244-249): 66,666 integers, 13,364 failures; coprime to 35: 45,714 integers, 22 failures, largest 1,649. The 22 failures listed (L253-255). "Above `q = 1649` there is not a single failure coprime to 35 in 45,338 integers; above `q = 2849` not one coprime to 30 in 52,574." (L259-260). Measured, `q <= 200000`.
7. **No object for `q` even or `3 | q`**: "`k_0 = (q^2 - 1)/6` is an integer iff `gcd(q, 6) = 1`, and `6^{-1} (mod q)` (hence `d`) exists iff `gcd(q, 6) = 1`." (L285-287). By argument.
8. **The failures table** (L296-318): for each of the 21 failing `q` coprime to 35 (17 prime), arc, `d`, islands `m`, exact minimum cover (ILP, HiGHS, proved optimal); minima up to 24 (`q = 1487`) and 25 (`q = 1649`).
9. **Short arc**: "**16 of the 17 prime failures are `q = 5 (mod 6)`** and the one exception is `q = 73`" (L320-321).
10. **Fragility**: "At 20 of the 21 failures some island has exactly one striker ... The one exception is `q = 29`, whose single island `i = 5` is struck by both 11 and 13." (L330-333)
11. **No residue coincidence**: "Over the 17 prime failures the largest class is 3 of 17 at `q mod 11`, `q mod 13`, `q mod 17`, `q mod 19`, and 2 of 17 from `q mod 23` on." (L335-336); island count at a failure "never exceeds 57 (64 including composites)" (L337-338).
12. **MBS of struck islands** (table L359-366): e.g. `q = 19699`: 1,501 islands, 65 free, 1,436 struck, MBS 220, ratio 0.153. Exact ILP on 146 machines (L199). "The MBS grows without bound - roughly `0.17 x` the island count" (L368).
13. **`K(d)`** (table L389-397): "`K(d)` is exact 3, 4, 6, 9, 14, 20 at `d = 35..1120`" and "21 .. 31" (ILP bounds) at 2,240; counting lower bound 2, 4, 5, 7, 9, 10, 11. Exact, "certified optimal by HiGHS" (L387).
14. **Failure modulus table** (L413-420): smallest possible modulus 2,431; 46,189; 3.08e7; 1.45e12; 5.59e20; 1.13e32 at `d = 35..1120`.
15. **Slack by band** (L434-441): min free `2, 4, 12, 21, 57, 107` over six bands to 200,000; "The minimum is strictly increasing over every band" (L443). Measured, primes only.
16. **Gear strike shares** (L450-461), every prime `q <= 12000`: gears 5, 7 make 0 island strikes; gear 11 share 0.0721 and sole-strike share 0.0710; "**53.7% of all sole strikes are made by gears above 100 and 22.8% by gears above 1,000**" (L466-467); "The largest gear ever a sole striker in the sweep is 11,909." (L469-470). Measured.
17. **Enrichment on higher-`B` islands** (L474-479): 0.3231 against base 0.2727 (ratio 1.185); 0.1132 against 0.0839 (ratio 1.349), over 9,605,439 free islands; "0.97 and 0.93 of the independent-gear prediction" (L485-486). Measured.
18. **Bounds 7, 11, 13** (L491-495): failures 17 / 73 / 237, largest failure 1,487 / 9,281 / 33,623 (primes `<= 200000`); five `B = 13` failures above 20,000.
19. **Nesting**: "`Fail_7 inside Fail_11 inside Fail_13` 0 exceptions in 17,982 primes" (L508);
20. **N-I2 (the one-class witness)**: "For every prime `q` in `(13001, 200000]` **each** of the four island classes separately carries a free island in `[1, d)`: 0 exceptions in 16,436 primes. For the single class `i = 12 (mod 35)` the threshold is `q = 5477`, with 0 exceptions in 17,261 primes." (L529-533; per-class thresholds 7,109 / 11,717 / 5,477 / 13,001, L522-527). Measured. "Two classes together ... are exception-free from `q = 3467`" (L535-536).
21. **N-I3 (the short-arc witness)**: "For every prime `q` in `(20000, 200000]` a free island sits inside `[1, 0.152 d)`: 0 exceptions in 15,722 primes; and the first free island's absolute offset never exceeds **2,392** anywhere in the sweep, against an arc `d` reaching 133,331." (L550-554). Measured.
22. **N-R4 extended / N-I5**: "a free `B = 7` island exists ... every prime in `(1487, 200000]`, 17,748 primes" 0 exceptions (L624; L668-672). Measured.
23. **Table of ten exception-free statements with ranges** (L620-631).
24. **N-I4**: `K(d)` values "certified optimal, against a counting requirement of `2, 4, 5, 7, 9, 10`. The counting requirement is bounded ...; the cover number is not." (L659-667)

## Regularities whose mechanism is open

1. **The witness itself (N-R4 extended)**: 0 exceptions in 17,748 primes in `(1487, 200000]` (L624). The structural reason offered is the `K(d)` modulus (L422-426), but "`K(d)` is measured at six arcs and its growth law is open" (L701-702).
2. **`K(d)` outgrowing the counting bound**: "it is double the counting bound by `d = 1120` and the gap widens at every step" (L403-404). Reason in words (fixed separation, L613-614); growth law "open" (L702).
3. **N-I2, each island class alone suffices**, 0 exceptions above 13,001 (L529-533). mechanism: open; class 12 has the lowest threshold (5,477) with reason: open.
4. **N-I3, free island in the first 0.152 of the arc and absolute offset at most 2,392** (L550-554). mechanism: open.
5. **Minimum free-island count strictly increasing by band** (2, 4, 12, 21, 57, 107; L443, L631). The free fraction is stopped as "a rate" (L444-446); mechanism: open for the minimum.
7. **The shortfall from independence**: measured 0.97 and 0.93 "of the independent-gear prediction, the same slight shortfall the parent found at the landing. Order one, no residue left over." (L485-487). mechanism: open for the shortfall.
8. **Thresholds by `B`**: "1,487 / 9,281 / 33,623 - each about `4-6x` the last, while the island density falls by `3-4x` each step" (L499-501).
9. **Fragility of failures**: a single striker on some island at 20 of 21 failures (L330-333).
10. **Sole strikes are spread over large gears**: "The last island standing is normally the private business of one large gear; it is just never the *same* large gear." (L468-469)
11. **Gear shares above the rate column**: island-strike share 0.0721 for gear 11 against `(2/g)/sum(2/g)` 0.0545, and likewise for 13..29 (L456-461). Table only; no comment in the text.
12. **MBS/struck falls** 0.556, 0.349, 0.277, 0.174, 0.176, 0.153 (L361-366), summarised "roughly `0.17 x` the island count" (L368). mechanism: open.

## Construction arguments

3. **The nesting is forced.** "`S_13 ⊆ S_11 ⊆ S_7` (an island for a larger bound is barred by strictly more gears), so `[1, d)` contains **fewer** islands at larger `B` and failure is **easier**" (L140-142; L503-505). Complete; "a gate".
4. **No blocking set inside the machine.** "a free island is by definition struck by no gear of `(7, q]`. So the minimum blocking set of all the islands of `[1, d)` inside the machine does not exist" (L349-351). Complete given the measured free island.
5. **What the adversary can play is finite.** "A covered set of size `>= 3` needs two islands in one class mod `g`, so `g < d`; a covered set of size 2 taken from the two different classes needs `g | 3(i - j) - 1` for two islands of `[1, d)`, so `g <= 3d`; a covered set of size 1 is available for every island at infinitely many gears above `3d`." (L381-387). Complete as a certificate for the ILP.
6. **A failure pins `q` modulo the product of `K(d)` gears.** "A failure at `q` needs at least `K(d)` distinct gears each in one of at most four prescribed classes, so it **pins `q` modulo the product of those gears**" (L409-411); "from `d = 280` on the modulus exceeds `q` by nine orders of magnitude and more, so a failure is not a residue class that `q` can fall into - it is a single coincidence per astronomically long period." (L423-425).
7. **The fixed separation cannot be tuned.** "To strike **every** island the adversary must solve a covering problem, and its cost `K(d)` grows ... because the two classes a gear may place are at a *fixed* separation `d_g = 2 x 6^{-1}` and cannot be tuned to the island pattern." (L611-614).
8. **Why the failures die out.** "as `d` grows the number of islands grows linearly while the number of gears able to take two or more of them does not." (L605-606). No further step.
9. **The short arc carries half the islands.** "`q = 5 (mod 6)` gives `d = (q+1)/3`, half the arc of `q = 1 (mod 6)`, so a short-arc machine carries half as many islands to defend." (L321-323)
11. **A large gear covers at most 2 offsets of the arc.** "each large gear covering at most 2 offsets of `[1, d)` - is at least `ceil(free/2)`" extra gears to defeat the witness (L118-120). Stated in the prediction; ends with the measured minimum free count (L176).
12. **`L` is at most the first free island.** "Since a free island is an opening and `L` is the first opening, `L <=` the first free island always; that is the gate the parent recorded" (L556-557).
---

## Open leads

1. **`K(d)` growth law**: "It does not yet bound anything: `K(d)` is measured at six arcs and its growth law is open." (L701-702); "it is where a proof would have to live" (L615-616); "the shape a proof would have to take" (L704). Not picked up in the document.
2. **`K(2240)`** is only bracketed: "21 .. 31", "ILP bounds" (L397).
3. **The smallest statement** (L583-585), "a much smaller and much better conditioned target for the interaction that R2.a.i and R2.a.i.a both stop at" (L706-707). Open; no next step named.
4. **N-I2 and N-I3**: "Both are measured with 0 exceptions above their thresholds." (L575). No proof attempt.
5. **Sufficiency of `gcd(q, 5) = 1`**: "necessary and (measured) sufficient above 2,849" (L713).
6. **Filed, not claimed**: "the four composite failures `121, 247, 341, 1649`; the fragility of the failures ...; the enrichment ...; the nesting ...; the free fraction" (L673-677).
7. **Sole strikes by large gears** (53.7% above 100; L466-470): stated, not followed.
8. **The independence shortfall** 0.97 / 0.93 (L485-486): stated, not followed.
