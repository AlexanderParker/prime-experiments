# proofs/README.md

## Objects

- D03.a.1 **Blocked n y g** (L10): "the gap `g` is ruled out from `n` by divisors up to `y`: some prime `q ≤ y` has `q ∣ n + g`".
- D03.a.2 **Running-cursor form** (L11): "`q` blocks `(-n mod q) + k q`".
- D03.a.3 **nextGap n** (L14): "the operation: the least unblocked slot, divisor bound tracking the candidate".
- D03.a.4 **BlockedTwin n y g** (L17): "the twin version: two cursors per divisor, `q ∣ n+g` or `q ∣ n+g+2`".
- D03.a.5 **twinGap n** (L20): "the twin gap operation, defined where the search terminates".
- D03.a.6 **Survivor y m** (L22): "no prime `q ≤ y` divides `m` or `m + 2`".
- D03.a.7 **Certified window** (L23): "the certified window `(y, y*y]`".
- D03.a.8 **CentreSurvivor y c** (L33): "(no divisor up to `y` divides `c^2 - 1`)".

## Laws, each with its status

Status of all (L38-41): "`lake build` completes with no errors and no `sorry`. File: `BlockedSlots.lean` (L3).
- D03.b.1 `blocked_iff_cursor` (L11): the relation equals the running-cursor form.
- D03.b.2 `prime_of_not_blocked` (L12): "an unblocked slot is prime once the divisor bound reaches `sqrt(n+g)` - soundness".
- D03.b.3 `not_blocked_of_prime` (L13): "a prime above the divisor bound is never blocked - no false negatives".
- D03.b.4 `exists_gapOK` (L15): "the search terminates (only outside input: Euclid's theorem)".
- D03.b.5 `nextGap_spec` (L16): "`n + nextGap n` is prime and nothing between `n` and it is prime".
- D03.b.6 `twin_of_not_blockedTwin` (L18): "an unblocked twin slot gives two primes".
- D03.b.7 `not_blockedTwin_of_twin` (L19): "no false negatives for twins".
- D03.b.8 `twinGap_spec`, `no_twin_between` (L21): "it returns the next twin pair".
- D03.b.9 `survivor_iff_twin` (L23): "inside the certified window `(y, y*y]`, survivor and twin pair are the same thing".
- D03.b.10 `twins_infinite_of_survivor_in_window` (L24): "**the reduction**: a survivor in the certified window for arbitrarily large `y` gives infinitely many twin primes".
- D03.b.11 `survivor_in_window_of_gap_bound` (L25): "the gap form of that hypothesis".
- D03.b.12 `survivor_step` (L26): "lockstep: moving to the next divisor destroys at most the survivor equal to that divisor".
- D03.b.13 `centreSurvivor_iff_survivor`, `centreSurvivor_iff_twin` (L34).

## Construction arguments

- D03.g.1 (L26) `survivor_step`: "lockstep: moving to the next divisor destroys at most the survivor equal to that divisor". Proved in kernel.

## Open leads

- D03.f.1 (L53-56) The two hypotheses named in D03.e.2 are left open; "Everything around them is now verified."
