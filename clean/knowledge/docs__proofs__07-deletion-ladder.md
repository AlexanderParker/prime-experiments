# docs/proofs/07-deletion-ladder.md

## Objects

- `F_j(M)`: "the largest sum of `j` consecutive gaps of `M`, i.e. the largest `x_j - x_0` over `j + 1` consecutive openings `x_0 < x_1 < ... < x_j` (a stretch spanning `j - 1` interior openings); `F_1 = F` is the record" (L14-16).
- Strike rule: "A gear `q` strikes column `k` iff `k = +-u_q (mod q)`, `6u_q = q -+ 1` (file 02)" (L16-17).
- The translation `s`: "`s = 0 (mod P)` and `s = u_{q_i} - x_i (mod q_i)` for `i = 1, ..., r`" (L39-41).
- "Free caps past the scan wall" (L66): upper bounds on old-machine spectra read from records above the step.

## Laws, each with its status

- Theorem: "Let `q_1, ..., q_r` (`r >= 1`) be distinct gears not in `M`. Then `F_{r+1}(M) <= F(M + q_1 + ... + q_r)`" (L25-27). Status: "Kernel: none (written proof only)" (L61). Measured: "all 32 `(M, j)` pairs at which both sides are known exactly, with one equality `F_2(17) = 25 = F(19)` and tightest non-equality `F_2(37) = 90` against `F(41) = 91`" (L64-65).
- Corollaries: "`F_2(M) <= F(M + q')` for any gear `q'` not in `M`" and "`F_j(M) <= F(M + the next j-1 primes)`" (L29-32). Status: as the theorem.
- `M'` has openings: "`prod (q - 2) > 0` of them per period, e.g. column `0`" (L48).
- Measured slack: "its slack `F(M+q') - F_2(M)` is `3, 1, 0` at 29->31, 37->41, 41->43" (L56-57).
- Caps obtained: "`F_2(41) <= 103`, `F_2(43) <= 118`, `F_3(43) <= 145`, `F_4(43) <= 161`, `F_2(53) <= 161`" (L66-67).

## Regularities whose mechanism is open

- The slack values "`3, 1, 0` at 29->31, 37->41, 41->43" (L56-57) and the single equality "`F_2(17) = 25 = F(19)`" among 32 pairs (L64-65) are reported as numbers; mechanism: open for when the ladder inequality is tight.

## Construction arguments

- A stretch with `r` interior openings must become one gap after adding `r` gears: "Since `gcd(P, q_i) = 1` for each `i` and the `q_i` are distinct primes, the Chinese remainder theorem gives an integer `s >= 0`" with `s = 0 (mod P)` and each interior opening put on a tooth of its own gear; "Translation by `s` preserves the openings of `M`" (L38-45); "By step 3 no opening of `M'` lies strictly between `x_0 + s` and `x_{r+1} + s`" (L47).

## Open leads

- "Kernel: none (written proof only)" (L61).
