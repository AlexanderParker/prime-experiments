# docs/gap-without-lattice.md

## Objects

- First tooth: "With `R = ceil(sqrt(n))`: compute each gear's first tooth as `first(p) = (p - n mod p) mod p`" (L9-10).
- Eager lattice (version 1, `rust/src/main.rs`, `next_prime_any`): "mark the whole lattice `first(p), first(p)+p, first(p)+2p, ...` up to `R` for every gear, then scan for the first unmarked candidate offset" (L10-11).
- Lazy cursors (version 2, `rust2/src/main.rs`, `get_next_prime_gap`): "keeps one cursor per gear and advances each only as far as the candidate under test" (L14-15).
- Per-candidate test (version 3, `closedgap.rs`, `gap_by_candidates`): "Offset `t` is open exactly when no `p <= R` divides `n + t`, so walk the candidates and test each directly, exiting at the first gear that divides." (L23-25).
- The floor: "**There is a floor, and it is `pi(R)`.** Certifying that a slot is open means consulting every gear once" (L54).
- The gap: "least t >= 1 with n + t coprime to primorial(R)" (L74).
- The ledger: per-gear next tooth, per-offset openness, the gap (L81-85).

## Laws, each with its status

- "For odd `n` gear 2's teeth are all at odd offsets while the candidates are even, so gear 2 can never block one" (L18-19). Status: argued in line.
- "a gear with `p >= test_gap` can only reach `test_gap` on its first tooth, and the first teeth were already checked" (L20-21). Status: argued; qualified at L61-63.
- Agreement of the three versions: "All three return the same prime on every benchmark case, and on **28,000 consecutive odd `n`** across three ranges - from `10^6`, `10^10` and `999,999,000,000` - with zero disagreements." (L38-39). Status: measured, 0 exceptions.
- Operation counts (L30-36), e.g. n = 10^15: R 3.16e7, gap 37, lattice ops 98,360,900, cursor ops 39,039,200, cand ops 2,925,888. "`pi(R)` at the largest case is `1,951,958`." (L41).
- "**The lazy-cursor version is already 15 times faster than the eager lattice** at `n = 10^15`." (L45); "**A further 2.9 times is available**" (L48). Status: measured.
- "The candidate version costs `2.9M` against a floor of `1.95M`, so it is within `1.5` times optimal; the eager lattice was paying `log R * log log R` times the floor." (L55-56).
- "Offset `t` is open iff `gcd(n + t, primorial(R)) = 1`" (L71-72).
- Ledger: "**per-gear next tooth** - closed form, in all three versions; **per-offset openness** - closed form ...; **the gap** - not closed form, and equivalent to the open problem." (L83-85).

## Construction arguments

- Gear 2 cannot block a candidate for odd n (L18-19). Complete.
- Large gears reach a candidate only on their first tooth (L20-21). Complete as used; the exception is at L61-63: "a gear with `p == test_gap` can block `test_gap` on its *second* tooth when `p | n`, since then its first tooth is at 0".
- The floor: "Certifying that a slot is open means consulting every gear once, which is exactly the window identity." (L54-55). Complete as stated.
- No closed form for the gap: "By CRT the open offsets are a union of residue classes modulo the primorial, exponential in `R`, and locating the least element above a given point is precisely the localisation problem" (L76-78).

## Open leads

- "Replacing it with a direct per-candidate divisibility test, or with a bitset of first teeth, removes that term." (L51-52).
- "the guard is one character from being wrong if the function is ever reused on an even argument" (L65). No fix recorded.
