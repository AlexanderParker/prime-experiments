# docs/novel/island-witness-integers.md

## Objects

1. The column of `q^2`: "`q^2` sits at the top of a column `k_0 = (q^2 - 1)/6`; the column `k_0 + i` carries the pair `q^2 + 6i - 2`, `q^2 + 6i`" (L8-10).
2. Strike: "Let the machine be every prime `5 <= g <= q`; gear `g` strikes offset `i` when it divides one of the two members" (L10-11).
3. `d = 2 x 6^{-1} (mod q)`: "the distance from `q^2`'s column to the next place where `q`'s own tooth would land" (L11-12).
4. Islands (for bound 7): "Four of the offset classes modulo 35 - `i = 5, 10, 12, 17` - can be struck by neither gear 5 nor gear 7, whatever `q` is" (L14-15).
5. The island witness (parent's finding): "at least one island below `d` is struck by no gear at all" (L16-17).
6. Permanently unreachable (barred) classes of a gear: the offsets a gear "can never reach when `q` is coprime to it", decided by `g mod 8` (L22-24); parent's bar size `|Bar(g)| = (g + 1 - chi(2) - chi(-2))/4` (L86).
7. One-class witness (L43-47) and short-arc witness (L49-51).
8. Cover number `K(d)`: "Let every gear `g > 7` be free to take any nonzero quadratic residue `r` as its value of `q^2 (mod g)` ... which places its two strike classes at `(2 - r) 6^{-1}` and `-r 6^{-1}`, i.e. two classes modulo `g` at the fixed separation `2 x 6^{-1}`. Let each gear be used at one phase. Define `K(d)` as the fewest gears that can then strike every island below `d`." (L53-57).
9. Counting requirement: "how many gears it takes for the strike budget `sum 2/g` to reach 1" (L65).

## Laws, each with its status

1. The divisor rule: "If a gear `g` divides `q` then `q^2` is `0` modulo `g`, so the two offsets it strikes are ... `i = 0` and `i = 2 x 6^{-1} (mod g)` ... whether each is one of the gear's permanently unreachable classes is decided by `g mod 8` - 0, 1, 2, 1 of the two, for `g = 1, 3, 5, 7 (mod 8)`" (L20-24). Status: proved (L115-118); `iw_slack.py` "exhaustively over every gear `5..2000` and every offset class: 0 exceptions" (L100-101).
3. "If `gcd(q, 5) = 1` the witness holds for every integer `q` coprime to 6 above 2,849 - prime or composite (52,574 integers, 0 exceptions), and above 1,649 if also `7 !| q` (45,338 integers, 0 exceptions)" (L31-33). Status: MEASURED to 200,000 (L118-120).
4. "The full list of failures coprime to 35 is finite and explicit: `11, 17, 23, 29, 41, 53, 73, 113, 121, 137, 173, 197, 233, 247, 263, 341, 353, 461, 683, 1151, 1487, 1649`" (L38-41), within the sweep to 200,000.
5. One-class witness: "`i = 12 (mod 35)` from `q = 5477`, `i = 5` from 7,109, `i = 10` from 11,717, `i = 17` from 13,001 - 0 exceptions in every case up to 200,000" (L44-45). Measured (primes).
6. Short-arc witness: "for every prime in `(20000, 200000]` one sits inside `[1, 0.152 d)`, and its absolute offset never exceeds 2,392 anywhere in `1487 < q <= 200000`, against an arc `d` running to 133,331" (L49-51). Measured.
7. `K(d)` = 3, 4, 6, 9, 14, 20, "21 .. 31" at `d` = 35, 70, 140, 280, 560, 1,120, 2,240; counting requirement 2, 4, 5, 7, 9, 10, 11 (L59-63). Status: exact ILP, "certified optimal by HiGHS at `d <= 1120`" (L112-113).
8. "a failure of the witness at arc `d` forces `q` into a residue class modulo a product of at least `K(d)` gears, and the smallest such product is `1.1 x 10^32` at `d = 1120`, where `q` itself is about `3 x 10^3`" (L67-69).
9. Reproduction of the parent: "17 prime failures at `B = 7`, largest 1,487; 232 at `B = 13` with largest 18,839 inside `q <= 20000`" (L97-99).
10. Document status: "SCRIPT-VERIFIED (finite), exact - no sampling" (L94); "Everything about the *existence* of a free island above a threshold is MEASURED with the exception counts stated." (L118-120).

## Regularities whose mechanism is open

1. The witness holds for every integer coprime to 30 above 2,849 (52,574 integers, 0 exceptions, L31-32). Existence is "MEASURED" (L118-120); mechanism: open.
2. A single island class suffices above its own threshold (5477, 7,109, 11,717, 13,001), "0 exceptions in every case up to 200,000" (L44-45). mechanism: open.
3. The unstruck island's "absolute offset never exceeds 2,392 anywhere in `1487 < q <= 200000`, against an arc `d` running to 133,331" (L50-51). mechanism: open.
4. "composites coprime to 30 satisfy the witness at exactly the primes' rate and stop failing at the same place" (L37-38).
5. The one-clause account given: "because the two classes a gear may place sit at a separation fixed by the modulus and cannot be tuned" (L80-82); no growth law for `K(d)` is stated.

## Construction arguments

1. Where primality enters: "If a gear `g` divides `q` then `q^2` is `0` modulo `g`, so the two offsets it strikes are the ones where a member vanishes: `i = 0` and `i = 2 x 6^{-1} (mod g)`. Neither `0` nor `-2` is a *nonzero* square, so those are offsets the gear can never reach when `q` is coprime to it ... Gear 5 is `5 (mod 8)`, so both its classes are unreachable ones, and they are exactly `i = 0, 2 (mod 5)` - which is where all four islands lie" (L20-26); "a gear that divides `q` does not lose its strikes, it *relocates* them onto its own permanently unreachable classes" (L77-78). Completed for the failing direction. For `gcd(q,5) = 1` it
2. The cover number: "a failure of the witness at arc `d` forces `q` into a residue class modulo a product of at least `K(d)` gears" (L67-68), because "the two classes a gear may place sit at a separation fixed by the modulus and cannot be tuned" (L80-82).
3. Completeness of the adversary's moves: "a covered set of size `>= 3` needs two islands in one class so `g < d`; a covered set of size 2 across the two classes needs `g | 3(i - j) - 1` so `g <= 3d`; a covered set of size 1 is available for every island at infinitely many gears above `3d`" (L107-110). Completed.
---

## Open leads

1. "The cover number is the first thing found under R2 that increases with scale while the counting margin does not, so it is where a proof of the witness would have to live." (L128-130). No proof attempted here.
2. Existence of a free island above the thresholds is measured only (L118-120), to `q <= 200000`.
3. `K(2240)` is bracketed "21 .. 31" (L62); `K(d)` certified optimal only at `d <= 1120` (L113).
4. "(b), (c) make that local statement much cheaper to aim at" (L141).
5. "NOT YET CHECKED (no web access in this lane). Searches to run: ..." (L147-150).
6. "Index line for `docs/novel/README.md` (to be added by the manager - this lane is not permitted to edit that file)" (L152-155).
