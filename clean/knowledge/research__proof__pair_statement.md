# research/proof/pair_statement.md

## Objects

- a1. **The pair statement (PS); `F_2(M)`; `F(M)`** (lines 9-11): "For every machine `M = {5..p}`, with `q'` the next prime after `p`: `F_2(M) <= F(M) + q'`, where `F_2(M)` is the largest sum of two consecutive gaps of `M` (the longest stretch containing exactly one opening, endpoints open) and `F(M)` the largest gap."
- a2. **The attainment identity; the chain statement** (lines 13-17): "`F(M + q') = max( F_2(M), max_{J >= 3} Q*_J(M; q') )`"; the chain statement is "`max_{J>=3} Q*_J(M; q') <= F(M) + q'` ... the `J >= 3` layers".
- a3. **The deletion ladder** (line 17): "`F_2(M) <= F(M+q')`, alignment-rules 3.4".
- a4. **Flanks `g_L, g_R` at an opening `x`** (line 78): "consecutive gaps `g_L, g_R` at an opening `x`".
- a5. **`d_0`** (lines 90-97): "`d_0` the least positive opening, the pair at 0 is `(d_0, d_0)`"; on the real machine "`d_0` is the column of the FIRST TWIN PRIME PAIR ABOVE `p`" (when `6 d_0 + 1 < q'^2`).
- a6. **The family `V(11)..V(19)`; tooth-counterfactual members** (lines 33, 54, 101, 155-157): "symmetric two-tooth sieves" with free teeth; "the whole family m11..m19 (14,610 members)"; the exhibit "`V(19) (1,1,4,3,5,2)`".
- a7. **The wrap pair / wrap-failure member** (lines 46, 157-161): the pair `(d_0, d_0)` at column 0; at the exhibit it is `(25, 25)`.
- a8. **The re-phased machine `M'`** (lines 128-130): "for each `q in S` let `T_q` be a translate of `q`'s tooth set. The machine `M'` with the gears of `S` moved to `T_q` is a TRANSLATE of `M` (CRT ...)".
- a9. **Sole striker; `q0`-sole column** (lines 41, 133-136): a column struck by one gear only.
- a10. **The single-gear certificate `cert(x, q0, T)`** (lines 140-145): "Walking outward from `x` in `M'` gives an exact gap `cert(x, q0, T)` of `M`, and PS at `x` follows whenever `max_{q0, T} cert >= g_L + g_R - q'`."
- a11. **Loss** (lines 151, 220-222): "`loss` the distance from the stretch ends to one gear's nearest surviving sole columns".
- a12. **The one-class world; the one-hole record; `j(P_k)`** (lines 48, 169-172): "one residue per prime"; "one-hole record `= 22, 26, 34, 40, 46 = j(P_6..P_10)` at P_5..P_9".
- a13. **Non-wrap slack** (line 199): "`F + q' - (g_L + g_R)`".
- a14. **Offset sets `R_g`, `L_g`; `W^-`, `W^+`** (lines 188-193): "at an opening `x` the right offset set of gear `g` is `R_g = {u_g - x, -u_g - x}` and the left one is `L_g = -R_g`".
- a15. **The mirror, the shield** (lines 89-90, 237-239): "The mirror `k -> -k` preserves the opening set and column 0 is open (kernel: `Mirror.mirror_gear`, the shield)"; "the shield (column 0 unkillable ...)".
- a16. **The survivor generator** (lines 239-240): "`F_2(M) = F(M+Q)` for far `Q`, an exact identity that restates PS as 'a far gear costs at most `q'`', with no slack".
- a17. **The letters** (line 177): "the letters `a, b ~ q'/3`".

## Laws, each with its status

- b1. **L1, the reduction** (lines 13-18, 73-75): "the budget inequality `F(M+q') <= F(M) + q'` holds iff BOTH `F_2(M) <= F(M) + q'` ... AND `max_{J>=3} Q*_J(M; q') <= F(M) + q'`"; "the pair statement is IMPLIED by the budget inequality at the same rung." "PROVED (on record)."
- b2. **L2, trivial discharge** (lines 77-86): "`g_L + g_R <= F + min(g_L, g_R)` because the larger gap is at most `F`. Hence PS holds at every opening whose smaller flank is `<= q'`, and a VIOLATING pair must have both flanks in `[q'+1, F]`, which forces `F_2 > 2q' + 1`." "PROVED." "PS is free through m31 -- not only through m17 as the brief says -- and m37 (`F_2 = 90 > 83`) is the first machine where it has content." Gate: "`bothflanks>q' = 0` at m11..m23, `L2free = True` at all five."
- b3. **L3, the column-0 instance** (lines 88-98): "PS at column 0 <=> 2 d_0 <= F(M) + q' <=> F(M) >= 2 d_0 - q'"; "`d_0 > (p-1)/6`". "PROVED (the equivalence); its routes REDUCED TO open statements." Kernel named: `Mirror.mirror_gear`.
- b4. **Gate `d0`** (lines 99-101): "for all 78,496 primes `5 <= p <= 10^6`, `d_0 <= q'` (max `d_0/q' = 0.2857` at `p = 5`; `d_0 = 2,3,3,5,5,5,7,7,7,10` at m7..m41 ...), so the instance is true by L2 at every real machine in range." Measured, 0 exceptions.
- b6. **L4, the re-phasing (sole-striker) lemma** (lines 127-145): `M'` "is a TRANSLATE of `M` ..., so every gap of `M'` is a gap of `M` and `F(M) >= F(M')`"; "Sole-striker corollary. If `g_L + g_R > F(M)` then EVERY gear of `M` is the sole striker of at least one column of `(x-g_L, x+g_R)` other than `x`." "PROVED, teeth-free, both worlds." Gate: "every sole count is `>= 1` at every `F_2` maximiser at m11..m23 and P_5..P_9".
- b7. **The real-teeth re-cover rule** (lines 142-143): "for real teeth `{u, -u}` the class `+u` is re-covered iff `x = 3u = 2^{-1} (mod q0)` and the class `-u` iff `x = -3u`, otherwise no sole column of `q0` survives."
- b8. **L4 measured** (lines 147-161): real m11..m23 "certified 20/20, 88/88, 124/124, 400/400, 130/130 pairs"; one-class P_5..P_9 "22/22, 22/22, 94/94, 70/70, 286/286 pairs above `j`"; family "V(11) 446/446; V(13) 6362/6364 ...; V(17) 97,672/97,682 ...; V(19): 345,330/346,090 (the first 30 above-record pairs per member)"; "on the whole family m11..m19 (14,610 members, `famfail` logs) every pair with content is certified by L2 or by one-gear re-phasing EXCEPT the single wrap pair, where no certificate can exist."
- b9. **L5, one-class** (lines 168-172): "MEASURED, plus one structural fact PROVED": "the one-class world has NO counterfactual family -- one residue per prime is always a CRT translate of `0 mod q` -- so 'teeth-free' and 'the true Jacobsthal sieve' coincide there."
- b10. **L6, residue form** (lines 188-193): "`R_g = L_g` iff `x = 0 (mod g)`, and `R_g`, `L_g` are DISJOINT otherwise ... So the left tiling is the right tiling reflected gear by gear, identical exactly on the gears dividing `x`, and at `x = 0` on all of them (`W^- = W^+ = d_0`)." "PROVED." The correlation itself "MEASURED; `F_2` below one shuffle at "19/30, 134/180, 1257/1440, 12,320/12,960" (lines 184-187).
- b11. **L7, non-wrap slack** (lines 199-204): minimum non-wrap slack "6 at V(11) ..., 6 at V(13) ..., 5 at V(17) ..., 4 (member `(2,2,5,3,7,3)`, `F = 20`, pair sum 39 at `x = 90584`) at V(19)"; "`F_2 = 2d_0` at 4/30, 5/180, 7/1440, 11/12,960 members". MEASURED.
- b12. **Slack on the real record** (lines 84-85, 249): at m47 "the slack is still 37"; "every computed rung has slack `>= 9`".
- b13. **Kernel-shaped items** (lines 267-274): L2 "as a one-line `Nat` inequality"; L3's equivalence; L4's translation lemma; L6's residue fact. Listed as "cheap; none load-bearing for a proof"; not stated as done.

## Regularities whose mechanism is open

- c1. Lines 99-100: "`d_0 <= q'`" for all 78,496 primes `5 <= p <= 10^6` (max ratio 0.2857). mechanism: open; "the general statement is a twin-Bertrand postulate ...
- c2. Lines 220-224: "`loss <= q'` held at every pair with content on every real machine and one-class primorial checked but is a fact about the joint placement of sole columns, not about residues."
- c3. Line 157: on the family every pair with content is certified by L2 or one-gear re-phasing "EXCEPT the single wrap pair"; the 760 single-gear misses at V(19) "ALL but one have their smaller flank `<= 23` (L2-free)".
- c4. Lines 148-154: "the top gear alone is NOT always the certifier (best gear at the `F_2` maximisers: 7, 13, 13, 17/19, 7)"; one-class "the best prime is usually not the top one (P_9: 17 at 104 pairs, 23 at 86, 19 at 84, 7 at 12)". mechanism: open for which gear certifies.
- c5. Lines 169, 48: "one-hole record `= 22, 26, 34, 40, 46 = j(P_6..P_10)` at P_5..P_9" (the one-hole record of `P_k` equals `j(P_{k+1})`), 5 of 5. Measured; mechanism: open.
- c6. Lines 184-187, 262-263: the lag-1 negative correlation is present "in ~90% of members ... and it is absent in the rest"; "absent at ~10% (not anticipated)". mechanism: open for which members lack it.
- c7. Lines 199-202: the non-wrap slack is positive on the whole family (minimum 6 / 6 / 5 / 4); "0 of 12,960 members has a non-wrap pair with slack `<= 3`" at V(19). mechanism: open.
- c8. Lines 203-204: "the wrap pair is the `F_2` maximiser only rarely, and never at a real machine m11..m23."
- c9. Lines 260-261 against 50-51: the scored result reads "the top prime has the fewest sole positions, 1-2; the smallest primes the most, 6-10", recorded "as expected"; the pre-registration at lines 50-51 reads "expect the smallest primes to have the fewest sole positions (1-2) and the top prime the most". Both lines reported as written; mechanism: open for the sole-position counts is given.

## Construction arguments

- g1. Lines 78-80 (L2): "`g_L + g_R <= F + min(g_L, g_R)` because the larger gap is at most `F` ... a VIOLATING pair must have both flanks in `[q'+1, F]`".
- g2. Lines 89-98 (L3): "The mirror `k -> -k` preserves the opening set and column 0 is open ... So the openings adjacent to 0 are `+-d_0` ..., the pair at 0 is `(d_0, d_0)`"; "every `k <= (p-1)/6` is blocked (`6k+1 <= p`, so `6k-1 >= 5` has a prime factor `<= p`), whence `d_0 > (p-1)/6`."
- g3. Lines 128-137 (L4): re-phasing a set of gears is a translate, "so every gap of `M'` is a gap of `M`"; "(Else re-phase that gear alone onto `x`: the whole stretch is blocked in `M'`, a gap `>= g_L + g_R > F`.)"
- g4. Lines 140-145 (single-gear certificate): "the columns that open are the `q0`-sole columns whose residue is not in `T`".
- g5. Lines 158-161 (the wrap-failure member): "it cannot succeed, and the reason is visible: every gear is a sole striker within nine columns of 0 (`2:[19] 3:[13] 5:[17] 7:[11] 8:[7] 9:[5]`)."
- g6. Lines 170-172 (L5): "one residue per prime is always a CRT translate of `0 mod q`", so the one-class world has no counterfactual family.
- g7. Lines 175-179 (what two-class has and one-class lacks): "the mirror fixed point being OPEN (the shield forces the pair `(d_0, d_0)`; in one-class `0` is struck by every prime and the pair at 1 costs `q'+1`) and the letters `a, b ~ q'/3` (two kills in one stretch need a gap `>= 2p` one-class but only `>= a` two-class ...)".
- g8. Lines 188-193 (L6's residue form): "`R_g`, `L_g` are DISJOINT otherwise (`u - x = x + u` or `-u - x = x - u` force `x = 0`; the cross cases force `x = +-u`, blocked)."
- g9. Lines 121-125: "combined with ANY bound `F(M) <= B(p)`, PS at column 0 places a `p`-rough twin pair `6k +- 1` at `k <= (B(p) + q')/2`; with the measured `F ~ q'^2/24` that is a twin prime pair below `q'^2/8`." Used as the reason the instance is called a twin-existence statement.
- g10. Lines 238-239: "the shield (column 0 unkillable, which is why the wrap stretch can never be merged in place)".
---

## The owner's words

No sentence in this document is attributed to the owner. Attributions to the manager and the brief, as written:

## Open leads

- f1. Lines 57-60, 201-202, 264: the hypothesis "that the TIGHTEST non-wrap pairs sit at columns `x` congruent to 0 modulo all gears but one (one-gear-shifted copies of the wrap structure)" is "untested, not scored".
- f2. Lines 267-274: the four kernel-shaped items (L2, L3's equivalence, L4's translation lemma, L6's residue fact) are listed, not done.
- f3. Lines 83-85: "m37 (`F_2 = 90 > 83`) is the first machine where it has content"; "At m47 the recorded maximiser `[54, 80]` has both flanks above `q' = 53`". The certificate (L4) is measured on real machines only at m11..m23 (line 148), where every pair is already free by L2 (line 44-45).
- f4. Lines 163-166: "a bound `min-loss <= q'` needs the JOINT placement of every gear's sole columns". No work on the joint placement follows.
- f5. Line 193: "I did not find an inequality on `E[W^- | W^+ >= L]` from this".
- f6. Lines 186-187, 262-263: the ~10 % of family members without the negative correlation ("not anticipated") are not examined.
- f7. Line 157: the three two-gear failures other than the wrap pair, "three L2-free record-plus-small-flank pairs `(33,11)`, `(39,6)`, `(6,39)`", are not examined further.
- f9. Line 157: V(19) was measured on "the first 30 above-record pairs per member".
