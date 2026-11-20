# research/harvest/r1/jacobsthal_check.md

## Objects

1. Ziller-Morack's `j_2(n)` / `h_2` (L19-L25): "the least `m` such that every paired progression
   `<a,b>_m = {(a+i, b+i) : i = 1..m}` with `2 | b - a` carries a pair coprime to `n`"; "the
   free-residue two-class covering record: two arbitrary classes per gear."
2. The project's machine as an instance (L25-L28): "the single instance `D = 2` - teeth at `0` and
   `-2`, separation `3^{-1} (mod g)` in the column coordinate - and that instance is one competitor in
   the maximum, not the maximum."
3. `j_k` engine (L31-L32): "`j_k = D (m+1)`, `m` = the longest run coverable by `k` non-zero classes
   per prime; `D = 6` at `k = 2`, giving `A288815 = 6 A072753 + 6`".
4. Real twin-candidate gap at primorials (L41-L42): "Direct sieve of `{k : gcd(k(k+2), p_n#) = 1}`
   over the full period `p_n#`, maximum cyclic difference of consecutive survivors."
5. Unit convention (L61-L64): "a gap of `w` columns carries `w - 1` blocked columns ..., the integer
   gap is `6 w`"; "`A288815(n) = 6 (omega_2 + 1)` with `omega_2 = A072753(n)` the covering length."
6. `F(M)` by column sieve (L68-L69): "full-period sieve of the columns `k = +- 6^{-1} (mod g)` for `g
   in {5..M}`, widest gap between survivors."
7. Free two-residue covering record (L81-L84): "cover the run `[0, L)` of columns, each gear `g in
   {5..M}` contributing two arbitrary residue classes mod `g` ... The largest coverable `L` is
   reported."
8. The project's adversary `A(K)` (L101-L103): "each gear's two classes are forced to separation
   `3^{-1} (mod g)` (free phase), and the primes are free: the pool is every prime in `[5, 3L+2]`".
9. Conjecture 6 (L17): "`h_2(n) < p_n^2 - p_n`"; called "the adversarial window statement" (L168).
10. Doc 20 Theorem A (L176-L177): "no `K` primes at fixed separation cover `W(K) = (p_{K+1}^2 - 1)/6`
    columns, `K = 1..10`".
11. W72 rescaling (L57, L189): "`6 F_col + 5`".

## Laws, each with its status

1. L44-L54. Real max twin-candidate gap at `p_n#` equals `6 F(p_n)`: 12, 30, 42, 66, 108, 150, 204 at
   `n = 3..9`. "Seven of seven agree with `6 F(M)`." Status: computed by full-period sieve, "No CRT
   shortcut, no reuse of the project's ladder" (L42); largest instance "a full 223-million-cell sieve"
   (L56).
2. L71-L77. `F(M)` by independent column sieve = 2, 5, 7, 11, 18, 25, 34 at `{5}`..`{5..23}`. "Seven
   of seven." Status: recomputed, matches documents.
3. L86-L97. Free two-residue record = A072753 at `K = 1..5`: 2, 4, 10, 24, 31. "Five of five."
   "`A288815 = 6 A072753 + 6` is exactly the rescaling to integers." Status: exhaustive DFS.
4. L105-L114. `A(K)` = 2, 5, 7, 16, 22 at `K = 1..5`, matching doc 20. "Five of five, by an
   implementation written for this file".
5. L130-L134. `K = 6..10` rows: real `F(M) - 1` = 24, 33, 42, 57, 87; `A(K) - 1` = 27, 36, 44, 67, 87; A072753 = 42, 60, 74, 94, 117. Status (L128): "Continuing from the documents (`docs/proofs/20`,
   verified there, not re-run here)".
6. L142-L145. "fixing the gear set to `{5..p_K}` makes the fixed-separation free-phase adversary
   identical to the real machine over its period (every phase vector occurs once per period,
   `the_wall.md` 5a)". Status: cited to the_wall.md 5a.
7. L148-L150. "The domination `F(M) - 1 <= A072753(M)` is a theorem, not a measurement: `D = 2` is one
   admissible even difference among those `h_2` maximises over."
9. L10. "All 24 checks agree on the first run."
10. L192-L193. `docs/novel/jk-growth-discriminator.md`'s `j_k` engine "reproduces nine published
    A288815 values (`z = 2..31`) exactly".

## Regularities whose mechanism is open

1. L138. "real = project adversary at `K = 1, 2, 3` and again at `K = 10`". A cause is given for the
   first break at `K = 4` (L139-L142); mechanism: open for the equality returning at `K = 10`
   (87 = 87). The document says "These are equalities of value, not of definition" (L142).
2. L146. "real = free two-class at `K = 2` only (4 = 4)." mechanism: open for the single equality.
3. L147-L148. "the ratio widens: 87 against 117 at `K = 10`". Reported, mechanism: open.
4. L153. "the free classes win at every `K` in `1..10` except `K = 2`, where both are 4."

## Construction arguments

1. L22-L28. "For each prime `p | n`, position `i` is blocked iff `i = -a` or `i = -a - D (mod p)`; by
   CRT both `a` and `D` may be chosen to give any pair of residues, independently at every prime. So
   `h_2` is the free-residue two-class covering record ... The project's machine is the single
   instance `D = 2` ... one competitor in the maximum, not the maximum." Runs to completion (L28).
2. L139-L142. "`{5,7,11,17}` covers 15 columns and the initial segment `{5,7,11,13}` covers 10. The
   cause is doc 20's arc mechanism: `3 a_g = g -+ 1`, so twin gears share an arc and the initial
   segment must buy both members of every twin pair (`the_wall.md` 5d)."
3. L142-L145. "fixing the gear set to `{5..p_K}` makes the fixed-separation free-phase adversary
   identical to the real machine over its period (every phase vector occurs once per period ...), so
   the two columns can only differ through the choice of primes."
4. L148-L150. "`D = 2` is one admissible even difference among those `h_2` maximises over" - hence
   `F(M) - 1 <= A072753(M)`.
6. L102-L103. "Lemma 4 of doc 20 makes larger primes single-column types, granted as an unlimited
   wildcard".
---

## Open leads

1. L128. The `K = 6..10` rows are "verified there, not re-run here".
2. L138. Equality real = project adversary "again at `K = 10`" - stated, nothing later in the file
   takes it up.
