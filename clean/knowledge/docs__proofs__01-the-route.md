# docs/proofs/01-the-route.md

## Objects

1. Column (l.17): "A **column** `k >= 1` is the pair `(6k-1, 6k+1)`."
2. Gear and strike (l.17-18): "A **gear** is a prime `q >= 5`; gear `q` **strikes** column `k` if
   `q` divides `6k-1` or `6k+1`."
3. Machine (l.18-19): "The **machine** `{5..y}` is the set of primes in `[5, y]`."
4. Opening (l.19-20): "column `k` is an **opening** of the machine if no gear of the machine
   strikes it."
5. Window (l.20-21, l.86): "The **window** of `{5..y}` is the set of columns whose members lie in
   `(y, y^2]`, i.e. `y < 6k-1` and `6k+1 <= y^2`"; in columns "`(y+1)/6 < k <= (y^2-1)/6`".
6. `Survivor y m` (l.24-25): "no prime `q <= y` divides `m` or `m+2`" (the kernel's form, for the
   lower member `m = 6k-1`).
7. The record `F(M)` (l.87): "the largest distance between consecutive openings, see file 06".
9. The project's target (l.124-126): "`F(y) < y^2/6`", "stated for the realised teeth rather than
   the maximum over class assignments".

## Laws, each with its status

1. Theorem 1, window lemma (l.30-31): "Let `y < m`, `m + 2 <= y^2` and `m > 1`. Then `Survivor y m`
   holds iff `m` and `m+2` are both prime." Status: Kernel `BlockedSlots.survivor_iff_twin`,
   `BlockedSlots.twin_of_survivor` (l.94). Check: "the openings of `{5..y}` inside the window and
   the twin pairs there coincide for `y = 11..1009`" (l.102-103).
2. Theorem 2, the route (l.33-37): "The set `{p : p and p+2 prime}` is infinite iff for every `N`
   there are `y >= N` and `m` with `y < m`, `m + 2 <= y^2` and `Survivor y m`." Status: Kernel
   `BlockedSlots.twins_infinite_of_survivor_in_window`,
   `BlockedSlots.survivor_in_window_of_twins_infinite`,
   `BlockedSlots.twins_infinite_iff_survivor_in_window` (l.95-97).
3. Theorem 3, gap form (l.39-40): "Fix `y`. If every interval `(a, a+G]` contains an `m` with
   `Survivor y m`, and `y + G + 2 <= y^2`, then the window of `y` contains a survivor." Status:
   Kernel `BlockedSlots.survivor_in_window_of_gap_bound` (l.98).
4. Theorem 4, horizon (l.42-44): "If `y < m < y^2` and `m` is composite, then `m` has a prime
   factor `p < y` (strictly)", with the twin consequence. Status: Kernel
   `Horizon.exists_prime_factor_lt`, `Horizon.prime_of_no_prime_factor_lt`,
   `Horizon.twin_of_no_prime_factor_lt` (l.98-99).
5. Column form (l.84-86): "With `m = 6k-1`, `Survivor y m` says no prime `q <= y` divides `6k-1` or
   `6k+1`; primes 2 and 3 never do, so this is exactly "no gear of `{5..y}` strikes `k`"" - written
   in the file; no kernel name given for the translation. (The file lists the kernel names in one run, l.94-100, without mapping each to a theorem; the
mapping above follows the names.)

## Regularities whose mechanism is open

none (the one computed item, l.102-103, is a check of Theorem 1).

## Construction arguments

2. The anchor (l.23-24): "Since 2 and 3 never divide `6k +- 1`, column `k` is an opening of
   `{5..y}` iff no prime `q <= y` divides `6k-1` or `6k+1`."
3. The horizon (l.79): "A composite `m > 1` has a prime factor `r = minFac m` with `r^2 <= m <
   y^2`, hence `r < y`."
4. Why the record is the object (l.86-90): "the openings of `{5..y}` are periodic, every `F`
   consecutive columns contain one, so as soon as the window contains `F({5..y})` consecutive
   columns it contains an opening, and by Theorem 1 that opening is a twin prime pair."

## The owner's words

none (no sentence in the file is attributed to the owner).

## Open leads

1. l.134: "It establishes no size statement and depends on nothing measured."
3. l.124-125: "the project's target `F(y) < y^2/6`" - a target; not settled in this file.
4. l.135-136: "Everything else in this directory is machinery for the record `F(M)`, which enters
   the conjecture only through Theorem 3."
