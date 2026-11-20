# docs/proofs/13-literal-and-polignac-caps.md

## Objects

- Corridor `E_35`: "the set of residues mod 35 open for both gears 5 and 7 (file 14): `{0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}`; a column `k >= 1` is **exposed** if `k mod 35 in E_35`" (L16-18).
- Literal chain of gear `q` based at `r` with parity `ph`: "`member_i := r + floor((i + ph)/2) * q + [ (i + ph) odd ] * 2u_q`" ... "consecutive struck columns of `q` at the alternating spacings. Its **length** is the number of leading members that are exposed" (L20-26).
- `capC(c)`: the per-class maximum (L39-43); "`capC(c) = PSORD(c) + 1`" (L29).
- `sOf(c)`: "`sOf(c) := (c -+ 1)/3`" (L68); the walk `wpos(c mod 35, sOf(c) mod 35, r mod 35, ph, i)` (L71).
- Halved frame: "a position `n` denotes the pair `(2n + 1, 2n + 1 + 2e)`, and (after one CRT translation) an odd prime `q` blocks `n = 0` and `n = -e (mod q)`" (L48-50).
- Literal chain for gap `d`: "a maximal run of consecutive strikes of `q'` (spacings alternating `e`, `q' - e`) that survive gear 3, all of which survive gears 5 and 7; strikes that gear 3 blocks are skipped and neither count nor end the run" (L50-53).
- `cap(gcd(e, 105))` (L53-56); the kernel scan `capOK e L 26` (L112); normalisation `PolignacCap.adm e q n` (L96).
- `E_e` with "`|E_e| = prod_{q in {3,5,7}} (q - r_q)`" (L170).
- "word-indexed identity" (L177, L194): named, not defined here.

## Laws, each with its status

- Theorem 1 (literal cap): "If `member_0, ..., member_{L-1}` are all exposed then `L <= capC(q mod 210) <= 6`", with `capC = 6` on `{37, 53, 83, 127, 157, 173}`, 4 on 14 classes, 3 on `{29, 59, 151, 181}`, 2 on the remaining 24; "The table is exact"; "No class has cap 5"; word form "`ell < capC(q mod 210)`" (L36-46). Status: kernel `LiteralCap.s_eq`, `LiteralCapTable.cap_table_maximal`, `LiteralCap.no_run_seven`, `LiteralCapTable.literal_chain_le_capC`, `LiteralCap.literal_chain_le_six`, `LiteralCapTable.cap_table_realized`, `LiteralCap.cap_six_classes_sharp`, `cap_two_classes`, `cap_three_classes`, `cap_four_classes`, `cap_six_classes`, `no_cap_five`, `cap_spectrum_counts`, `LiteralCapTable.word_length_lt_capC` (L65-84; full list L143-153). Measured: "the per-class caps against a 140-step maximal-run computation at all 48 classes and class invariance against every prime to 2000 and 5000 ... zero mismatches; every realised chain length in `research/data/fuel_census.csv` respects its class cap, saturating it at `q' = 19` and `31`" (L160-163).
- Census: "`{2: 24, 3: 4, 4: 14, 6: 6}`" (L81). Status: kernel.
- "`2u_q = sOf(c) (mod 35)` (kernel: `LiteralCap.s_eq`)" (L69).
- "over all 1,225 pairs `(t, s)` mod 35 the run spectrum reaches 140; the restriction to `t` invertible and `s = sOf(t)` does real work" (L88-89). Status: recorded scope note.
- Modelling trap: "treating gear 3 like gears 5 and 7 (as ending a run rather than filtering the candidate list) gives caps `2/4` instead of `6/10/12`" (L138-139).
- `LiteralCapTable.tripled_teeth_antipode`: "`{3u, q - 3u} = {(q-1)/2, (q+1)/2}`" (L152-153). Status: kernel.
- "`capC(c) <= 3 iff c in S`" (L195). Status: kernel (file 12, `inadmissible_iff_capC`).

## Regularities whose mechanism is open

- "No class has cap 5" (L45; kernel `no_cap_five`, L82): decided by the finite check; reason: open stated.
- The Polignac cap values: 10 at `gcd = 15`, 12 at `gcd = 105`, 6 at all six other classes including `gcd = 21` and `35` (L55-56): decided by the finite scan; reason: open for the values is stated.
- Realised chain lengths respect the class cap, "saturating it at `q' = 19` and `31`" (L163): no account of where saturation occurs.
- "over all 1,225 pairs `(t, s)` mod 35 the run spectrum reaches 140; the restriction to `t` invertible and `s = sOf(t)` does real work" (L88-89): the restriction is stated to do the work; mechanism: open for why it gives 6.

## Construction arguments

- A gear cannot make seven consecutive tightest strikes inside the corridor of 5 and 7: "Exposure of `member_i` depends only on `member_i mod 35` ... Both `q mod 35` and `2u_q mod 35` are functions of `c := q mod 210`" (L65-67), so the chain is a finite walk and "the first `capC(c) + 1` walk members are all in `E_35` ... never" (L73-74).
- All even gaps: "the whole run structure of `q'`'s strike sequence is a walk on `Z_105` determined by `(e mod 105, t)`" (L100-101); "the cap is a function of `gcd(e, 105)` alone" (L108-109); "26 steps suffice" (L118-134).

## Open leads

- Theorem 2 steps 5, 7, 9 "are written" (L157-158); "(This step is written; the kernel statement is literally step 8.)" (L133-134).
- Padded runs "escape the cap" (L86-87): nothing in this document bounds them.
- "the Polignac cap is the first all-gap statement in the ledger" (L196): no later use of the all-gap statement is given in this document.
- Recorded "NOVEL AS FAR AS SEARCHED (2026-08-23)" (L176-177).
