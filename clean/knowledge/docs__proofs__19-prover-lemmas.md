# docs/proofs/19-prover-lemmas.md

## Objects

- `M`, `q'`: "`M = {5..p}` is a machine with period `P` and openings `O_M`; `q'` is the next prime after `p`" (L22-23).
- Pair statement and chain statement: "The **pair statement** PS is `F_2(M) <= F(M) + q'`; the **chain statement** is `Q*_J(M; q') <= F(M) + q'` for all `J >= 3` (file 08)" (L24-25).
- `g_L`, `g_R`: "the gaps immediately left and right of `x`" (L25-26).
- `d_0(M)`: "the least positive opening of `M`" (L26).
- Sole striker: "A gear `q` is the **sole striker** of a column if it is the only gear of `M` striking it" (L27-28).
- Tooth-counterfactual family: "a symmetric two-tooth machine is a set of primes `q >= 5` where gear `q` strikes `k = +-v_q (mod q)` for some chosen `1 <= v_q <= (q-1)/2`; the real machine is `v_q = u_q = round(q/6)`" (L30-32).
- Letters and separation in the family: "the letters are `{2v' mod q', q' - 2v' mod q'}` and `a := min` of the two; the **separation** of an old gear is `a_q := min(2v_q mod q, q - 2v_q mod q)`" (L33-34).
- Named facts: "**(L)** `a = 2 round(q'/6)`; **(T)** no old gear has adjacent teeth, `2v_q != +-1 (mod q)`" (L35).
- Re-phased machine `M'`: "obtained by moving the teeth of each `q in S` to `T_q`" (L58-59).
- "the twin-Bertrand obstruction" (L161): the theory tree's name for the twin-existence statement contained in the pair statement.

## Laws, each with its status

- L1 (reduction): "The budget inequality `F(M+q') <= F(M) + q'` holds iff both PS and the chain statement hold; and PS is implied by the budget inequality at the same rung" (L44-45). Status: written, "on record"; from files 07 and 08 (L73-75).
- L2 (trivial discharge): "For every opening `x`: `g_L + g_R <= F(M) + min(g_L, g_R)`. Hence PS holds at every opening whose smaller flank is `<= q'`; a violating pair needs both flanks in `[q' + 1, F]`, so PS holds outright whenever `F_2(M) <= 2q' + 1`" (L47-49). Status: written. Measured: "PS free through m31 (`F_2 = 11, 16, 25, 31, 39, 55, 68` against `2q' + 1 = 27, 35, 39, 47, 59, 63, 75`), first content at m37" (L136-137).
- L3 (column-0 instance): "the gaps at 0 are `(d_0, d_0)`, and PS at column 0 is exactly `2 d_0 <= F(M) + q'`, i.e. `F(M) >= 2 d_0 - q'`. Moreover `d_0 > (p-1)/6`, and if `6 d_0 + 1 < q'^2` then `6 d_0 +- 1` are both prime and `d_0` is the column of the least twin prime pair both of whose members exceed `p`" (L51-55). Status: written; kernel ingredients `Mirror.mirror_gear`, `Horizon.prime_of_no_prime_factor_lt` (L132-133). Measured: "`d_0 <= q'` for all 78,496 primes `5 <= p <= 10^6` (max `d_0/q' = 0.2857`)" (L137-138).
- L4 (re-phasing): "The machine `M'` obtained by moving the teeth of each `q in S` to `T_q` is a translate of `M`; in particular `F(M') = F(M)`. Corollary: if `g_L + g_R > F(M)` at an opening `x`, then every gear of `M` is the sole striker of at least one column of `(x - g_L, x + g_R)` other than `x`" (L57-61). Status: written. Measured: "every pair with `g_L + g_R > F` certified at m11..m23 (20/20, 88/88, 124/124, 400/400, 130/130) and one-class `P_5..P_9`" (L140-142).
- Prover C, Lemma 1: "(a) (L) holds iff `v' = round(q'/6)`. (b) (T) holds at gear `q` iff `a_q >= 2` iff `v_q != (q-1)/2`. (c) At gear 5, (T) forces the real tooth `v_5 = 1`; at gear 7 it allows `v_7 in {1, 2}`, of which 1 is real. (d) ... (T) + (L) say \"no gear, old or new, has letter 1, and the incoming letter is `(q' -+ 1)/3`\"; the real machine has every gear's separation equal to `(q -+ 1)/3`" (L63-69). Status: written. Measured: "checked on the 142,560-row family at m19" (L142).
- Status of all four: "Kernel: none for the four lemmas (written proofs only)" (L131). (T) for the real machine is kernel `AnchorChain.neighbour_of_hit` (L36, L132).
- Open (stated as such): "PS itself ...; the chain statement (Prover C: no proof from (T) + (L), and a family member with `Q*_4 = F + q'` exactly, so any proof must be exact); `d_0 <= q'` for all `p`" (L145-148).

## Regularities whose mechanism is open

- "`d_0 <= q'` for all 78,496 primes `5 <= p <= 10^6` (max `d_0/q' = 0.2857`)" (L137-138): zero exceptions; "`d_0 <= q'` for all `p`" is listed as open (L148); mechanism: open.
- "PS free through m31 ... first content at m37" (L136-137): measured.
- "a family member with `Q*_4 = F + q'` exactly" (L147-148): an exact equality in the family, reported without mechanism.

## Construction arguments

- L2: "`g_L <= F(M)` and `g_R <= F(M)` (each is a gap). So `g_L + g_R <= F(M) + g_R` and `<= F(M) + g_L`; take the smaller" (L78-79).
- L3: "Column 0 is an opening (file 03 (a)) and the opening set is closed under `k -> -k` (file 03 (c)) ... So the openings adjacent to 0 are `-d_0` and `d_0`" (L85-88); "For `1 <= k <= (p-1)/6` ... a gear of `M` strikes `k`. Hence `d_0 > (p-1)/6`" (L89-91).
- L4: "`O_{M'} = O_M + s`, the gaps of `M'` are those of `M`, and `F(M') = F(M)`" (L103-104); corollary: if some gear `q_0` were nowhere the sole striker, re-phasing it onto `x` gives "a gap `>= g_L + g_R > F(M) = F(M')`. Contradiction" (L105-112).
- Lemma 1: "Gear 5: `v in {1, 2}`, and `(5-1)/2 = 2` is excluded, leaving `v_5 = 1 = u_5`" (L123).

## The owner's words

none (the source lines name Prover A, Prover C and "the manager's one-class sole-coverer argument (round 32)", L187-189; no statement is attributed to the human).

## Open leads

- "Kernel-shaped items noted by Prover A and not built: L2 as a one-line inequality on naturals; L3's equivalence; L4's translation lemma" (L133-134).
- "a twin pair in `(p, 6q' + 1]` would suffice and is open" (L146-147).
- "L4 is the only mechanism that converts a two-flank statement into a gap of `M`, and it is one-class as well" (L182-183): the sole-striker corollary has no further use recorded in this document.
- "at gear 7 it allows `v_7 in {1, 2}`, of which 1 is real" (L66-67): what pins gear 7 (and larger gears) to the real tooth is not stated.
- PS has "first content at m37" (L137): the pairs with both flanks above `q'` from m37 on are not treated here.
