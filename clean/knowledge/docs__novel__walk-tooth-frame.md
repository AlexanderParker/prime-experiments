# docs/novel/walk-tooth-frame.md

## Objects

- a1. The walk: "Take the machine `{5..q}` and start at the column that holds `q^2` - the bottom of the certified window - and walk upward to the first opening (the layered walk of `docs/proof-search/anchor-235.md` 9c, which always lands on a twin pair)" (L9-11).
- a2. "`c = 6^{-1} mod q` (so gear `q`'s teeth are the columns `+-c mod q`), `u_q = min(c, q-c) = round(q/6)`, `k_0 = (q^2-1)/6` (the column whose upper member is `q^2`), `L` = the walk length (landing column minus `k_0`), and `T` = the largest gear that is the smallest striker of some traversed column" (L24-27).
- a3. Tooth arc d: "The next strike of `q` is `d = 2c mod q` columns higher, where `d = 2 u_q` when `q = 5 mod 6` and `d = q - 2 u_q` when `q = 1 mod 6`" (L30-31).
- a4. Square gate: "`q^2 - 2` prime is the project's **square gate** ... in its role as a necessity criterion for a gear" (L63-64).
- a5. The pair's walk: "Let `(g, g+2) = (6k-1, 6k+1)` be a twin pair, so `k` is its shared first tooth column, and let `k_0' = k(g-1) = 6k^2 - 2k` be the first column of that pair's own walk (its upper member is `g^2`)" (L34-36).
- a6. The four transfer numbers: "(6j)^2 + 6i - 2", "(6j)^2 + 6i", "(6j+2)^2 + 6i - 2", "(6j+2)^2 + 6i" (L39-40).
- a7. Twin-product column: "the pair's twin-product column `6k^2`" (L45-46).

## Laws, each with its status

- b1. (W1) Tooth start and one strike: "`6 k_0 = q^2 - 1 = -1 (mod q)`, so `k_0 = -c (mod q)`: the walk starts on a tooth ... Hence the top gear strikes the interval `[k_0, k_0 + L]` exactly once whenever `L < d`." (L29-32). PROVED; "Verified at all 667 gears `q <= 4999`, 0 exceptions, and the strike count inside `[k_0, landing]` matched the rule at all 667." (L73-74). Exception count: "(W1) **one** (`q = 53`, `L = 27 >= d = 18`)" (L96).
- b2. (W2) The square-gate top layer: "`T = q` iff `q^2 - 2` is prime, provided `L < d`." (L33). PROVED (L76-80); "153 walks with the gate open, all with `T = q`; 514 with it shut, none with `T = q`; 0 exceptions either way" (L81-82).
- b3. (W3) The level-free transfer rule: "If a gear `h` strikes column `k + j` then `h` strikes column `k_0' + i` iff h | (6j)^2 + 6i - 2 or h | (6j)^2 + 6i (h hit the lower member at k+j); h | (6j+2)^2 + 6i - 2 or h | (6j+2)^2 + 6i (h hit the upper member at k+j). Neither `k` nor `g` occurs." (L36-42). PROVED (L84-86); "341 twin pairs `g <= 20000`, `|j| <= 8`, `i <= 40`, 832,915 checks, 0 mismatches" (L87-88).
- b4. (W3) at i = 0: "the conditions are `h | (6j)^2 - 2` and `h | (6j+2)^2 - 2` - the square-gate numbers of the offsets - so at `j = +-1` the entire admissible set is `{7, 17, 31}`" (L42-44); census "produced exactly `{7: 1663, 17: 1149, 31: 281}` carry-overs of 50,906 triples" (L88-89).
- b5. (W4) The pair's frame: "`k_0' = 6k^2 - 2k` sits exactly `2k` columns below the pair's twin-product column `6k^2` ...; those are consecutive strikes of each member, so both newest gears strike the next level's walk interval once each, at distance `2k = (g+1)/3`." (L45-48). PROVED (L91-93); "667 landings, spacing brute-forced over the whole `2k` gap at the 30 smallest, 0 failures" (L93-94).
- b6. Overall status: "PROVED (mechanisms below, all elementary) + SCRIPT-VERIFIED (every prime gear 5..4999; 832,915 congruence checks at the transfer rule)" (L3-4). "Exception counts, all ranges as stated: (W1) **one** ...; (W2) **zero**; (W3) **zero**; (W4) **zero**." (L96-97).
- b7. Hop shares: "Gear 5 makes 40.4% of the 18,743 hops over all 667 walks, gear 7 another 17.5%, gears above `sqrt(q)` only 15.1%, and a median of 3.2% of a machine's gears do all the work of any one walk." (L102-104). Measured.
- b8. `L < d`: "It is measured, open; median `L/d = 0.0231`, max 0.5217 above `q = 53`." (L117-118).
- b9. "the square gate's density (153 of 667 primes `q <= 5000`)" (L119). Measured.

## Regularities whose mechanism is open

- c1. `L < d` holds at 666 of 667 gears; the one exception is "`q = 53`, `L = 27 >= d = 18`" (L96); "median `L/d = 0.0231`, max 0.5217 above `q = 53`" (L117-118). Measured, open.
- c2. "a median of 3.2% of a machine's gears do all the work of any one walk" and the hop shares 40.4% / 17.5% / 15.1% (L102-104) - mechanism: open.
- c3. Carry-over counts "`{7: 1663, 17: 1149, 31: 281}` ... of 50,906 triples" (L88-89): the set {7, 17, 31} is derived; mechanism: open for the counts.

## Construction arguments

- g1. (W1): "The walk begins standing on one of the top gear's two teeth, and the top gear's other tooth is a third or two thirds of `q` further on, so the top gear strikes the whole walk exactly once - at the very first column - and is then inert for the rest of it." (L14-16); "the certified window opens exactly on a tooth of the gear that certifies it, so the new gear is structurally absent from the first third of the region it creates" (L55-57).
- g2. (W2): "Since `q^2 - 2 < q^2`, a composite `q^2 - 2` has a prime factor below `q`; so gear `q` is the smallest striker there iff `q^2 - 2` is prime. For `q` to be the smallest striker of a later traversed column, one member must be `q m` with `m` free of primes below `q`, hence `m` prime and `m >= q`; `m = q` is the start, so `m >= q+2` and the column is at least `d` further on, which needs `L >= d`." (L76-80). Ran to completion conditional on `L < d`.
- g3. (W3): "If `h | 6(k+j) - 1` then `6k = 1 - 6j (mod h)`, so `g = 6k - 1 = -6j` and `g^2 = (6j)^2 (mod h)` ... substitute." (L84-86); "the carriers are pinned by offsets alone" (L61). Ran to completion.
- g4. (W4): "Modulo `g` the teeth are `+-k` and `k_0' = -k`, so the next strike is `2k` on; modulo `g+2` the teeth are `{k, 5k+1}` and `k_0' = 3k+1`, so the next strike is again `2k` on, at `6k^2`." (L91-93). Ran to completion.
- g5. "the walk from `q^2` ... is decided by the *old* gears, not the new one" (L101-102).

## Open leads

- f1. "NOT YET CHECKED (round 37 branch had no web access). Terms to try: ..." (L125-127).
- f2. `L < d` "measured, open" (L117).
- f4. The single (W1) exception `q = 53` (L96) - recorded, no account given here.
