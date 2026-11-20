# docs/proofs/15-layer-and-shadow-laws.md

## Objects

- Members: "the members of a set of columns are the numbers `6k +- 1`" (L14-15).
- Layer: "For a prime `y` and the next prime `y'`, the **layer** is the interval of members `(y^2, y'^2)`: the new part of the window when the horizon advances from `y^2` to `y'^2` (file 01)" (L15-17).
- Ledger line: "`R_q(S) :=` the number of composites `m in S` whose least prime factor is exactly `q`; its **partners** are the cofactors `m/q` of those `m`. \"`q` exposes `m`\" means `q | m`" (L17-19).
- Novel workload of gear `y` in the layer: "exactly `{y^2} cup {y c : c prime}`" (L37).
- Square gate: "a gear is droppable from a window's certificate iff it owns no pseudo-twin there" (L129). "pseudo-twin" is not defined in this document.

## Laws, each with its status

- (a) Slot cap: "A prime `q >= 3` never divides both members of one column" (L26). Status: kernel `Layer.slot_cap` (L89).
- (b): for composite `1 < m < y'^2` with no prime strictly between `y` and `y'`, "the least prime factor of `m` is `< y` or `= y`" (L28-29). Status: kernel `Layer.minFac_lt_or_eq` (L89).
- (c) Semiprime shape: least prime factor exactly `y` and `y^2 < m < y^3` gives "`m = y c` with `c` prime and `y < c`" (L31-32). Status: kernel `Layer.eq_mul_prime_of_minFac_eq` (L89-90).
- (d) Layer law: "Every composite `m` in the open layer `y^2 < m < y'^2` is either exposed by a prime strictly below `y`, or is `y c` with `c` prime, `y < c`"; "`c < y'^2/y < 4y`" (L34-38). Status: kernel `Layer.layer_novelty` "(d, with `y'^2 <= y^3` as hypothesis)" (L90); "Step 6's use of Bertrand is written" (L94-95).
- (e) Shadow law: "A composite whose least prime factor is `q` is at least `q^2`. Hence if every member of `S` lies in `(1, q^2)`, `R_q(S) = 0`: a gear's ledger line opens at `q^2`" (L40-41). Status: kernel `Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq` (L90-91).
- (f) One line, exactly: "If every member of `S` lies in `(1, q^3)` and `q` is prime, then `R_q(S)` equals the number of primes `c >= q` with `q c in S`" (L43-44). Status: kernel `Gear.semiprime_of_fiber`, `Gear.not_prime_mul`, `Gear.minFac_mul`, `Gear.partners`, `Gear.R_eq_card_partners`, `Gear.mem_partners`, `Gear.window_bounds` (L91-93).
- Per-gear cap: "`Gear.R_le_card_multiples`, `Gear.R_prefix_le` (`R_q` over the first `t` columns is at most `6t/q + 2`)" (L93-94). Status: kernel.
- Measured: "the nine layers 13->17 .. 43->47; seven of nine owe nothing in-band beyond `y^2`, the exceptions being `221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L97-99).
- Use: "full-set sieving is equivalent to graded sieving inside a window (a gear first matters in its own section)" (L128).

## Regularities whose mechanism is open

- "seven of nine owe nothing in-band beyond `y^2`, the exceptions being `221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L97-99): two exceptions in nine, each noted as sitting beside a prime; no account of when a layer owes more than `y^2`.

## Construction arguments

If `1 < m < q^2` for every `m in S`, no `m in S` is rooted at `q`" (L73-74).
- The new composites of a layer must be `y^2` or `y` times a larger prime: "Let `r` be the least prime factor of the composite `m`. Then `r^2 <= m < y'^2`, so `r < y'`. If `r > y` then `r` is a prime strictly between `y` and `y'`, contradicting the hypothesis" (L51-54); with (c), "`m = y c`, `c` prime, `c > y`" (L65-66).
- A gear cannot strike both members of a column: "If `q | m` and `q | m + 2` then `q | 2`, so `q <= 2`" (L48). No

## Open leads

- "the difficulty is only in the number of layers" (L9-10): the number of layers is not taken up in this document.
- The two exceptions "`221 = 13 x 17` beside the prime 223 and `437 = 19 x 23` beside the prime 439" (L98-99) are recorded and not followed.
- "Step 6's use of Bertrand is written" (L94-95).
