# research/proof/nth_prime_closed_form.md

## Objects

- a1. "The stack by squares from base 2. Cut c_1 = 2. Given c_k, let p_k be the first prime at or above c_k and c_{k+1} = p_k^2. Section k is the integers in [c_k, c_{k+1}); machine k is the set of primes at most p_k (its gears). The first five cuts are 2, 4, 25, 841, 727609, 529420677769" (lines 11-14).
- a2. "The count of a section, n_k = the number of open members of machine k in section k (plus its resident gears). N_k = n_1 + ... + n_{k-1} is the number of primes below c_k" (lines 22-23).
- a3. "The walk of machine k is the sequence of its open members in increasing order. The next open member after y is y + mex of the union over gears g of the progression { ((-y) mod g) + j g : j >= 0 } truncated at a bound B, certified exact when the mex is below B" (lines 24-27).
- a4. The assembled function: "p_n = c_k + W_k( n - N_k ), k the unique index with N_k < n <= N_{k+1}, where W_k(j) is the offset of the j-th open member of machine k in section k, produced by the walk started at c_k" (lines 32-35).
- a5. Stretch count: "a stretch (x, x + 6L] and the core t = 6L + 1"; "Omega_core(x, L) = #{ m in (x, x + 6L] : no prime <= t divides m }"; "S_tail(x, L) = #{ m in (x, x + 6L] : m = P1 P2, P1 <= P2 primes > t }" (lines 56-63).
- a6. Folded form: "p_n = 30 m_n + r_n, r_n in {1, 7, 11, 13, 17, 19, 23, 29}" for n >= 4 (lines 97-100).

## Laws, each with its status

- b1. Square-root rule on a section: "(proof skeleton step 3; kernel `OneStepE.blocked_iff_sqrt`, `CoreLeftover.twin_of_rough`) ... on section k the primes are exactly the open members of machine k, together with the gears that sit in the section" (lines 15-21).
- b2. `p_n = c_k + W_k(n - N_k)`: "Checked against sympy's `prime(n)` at 15 of 15 values of n across the first four sections (n = 1 .. 58175)" (lines 39-40); section table lines 42-48; "p_147 = 853 ..., p_1000 = 7919, p_10000 = 104729, p_58175 = 721859 all exact" (lines 50-51).
- b3. Stretch count: "Whenever x + 6L < t^3: pi(x + 6L) - pi(x) = Omega_core(x, L) - S_tail(x, L)" (lines 57-59). Kernel cited: `CoreLeftover.primeOrSemiprime_of_rough_lt_cube` (line 66), `TopMachineRecord.loaded_record_rule` (line 69). "Checked at 12 of 12 random stretches, x from 9.6 x 10^6 to 8.5 x 10^8, L in {50, 100, 200, 400}" (lines 74-75).
- b4. Twin version of the count: "`CoreLeftover.leftover_eq_card_twins`" (line 93).
- b5. Fold: "Gears 2, 3, 5 leave eight residues in every cycle of 30 (1, 7, 11, 13, 17, 19, 23, 29)" (line 97); "the walk is shorter by the factor 30/8" (line 104).

## Construction arguments

- g1. Square-root rule on a section: "a member of section k greater than 1 with no prime factor among the gears of machine k is prime, because its least prime factor would otherwise exceed p_k and its square would exceed c_{k+1}. Conversely every prime in section k either is a gear of machine k (only possible in the two lowest sections, where p_k lies inside its own section) or has no gear as a factor" (lines 16-20).
- g2. Stretch count: "a member of the stretch with no prime factor at most t and below t^3 is a prime or a product of exactly two primes above t ...; the core's open members are therefore the primes plus those products, and the products are the tail's strikes on core-open members (each tail gear strikes at most one position in the stretch ...)" (lines 65-69).

## Open leads

- f1. Section 5 of the stack: "(not walked; 5.3 x 10^11 members)" (line 48).
- f2. "A formula in n would be a closed form for W_k(j), the j-th open position of a machine on a stretch, i.e. for the iterated mex over the gears' residues; no expression on the record compresses the iterate" (lines 112-114).
