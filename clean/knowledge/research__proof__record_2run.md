# research/proof/record_2run.md

## Objects

- a1. Machines `M = {5..y}` for y = 11..31, written m11..m31 (L31-32).
- a2. Column: "A **column** `k` is the pair `(6k-1, 6k+1)`; gear `g` strikes `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} (mod g)`" (L32-33).
- a3. Gap, `F(M)`, `m(v)`: "A **gap** is the distance between consecutive openings, cyclic over the period; `F(M)` is the largest gap; `m(v)` is the number of gaps of size `v` per period" (L33-35).
- a4. Neighbour profile `n1(v) := max over gaps of size v of max(left neighbour, right neighbour)`; "the same object as the adjacent-pair row top `r(v)`" (L37-39).
- a5. Neighbour-sum profile `N(v) := max over gaps of size v of (left + right)` (L40).
- a6. Sum profile `Sig(v) := v + n1(v)`; maximiser `v*`; the pair `(v*, n1(v*))` is "the **`F_2` pair**"; `F_2(M)` = "the largest sum of two gaps sharing an opening" (L41-43).
- a7. Top band `T(M) := { realised v : v >= 0.8 F(M) }`; top-band deficit `D_top(M) := F_2(M) - max_{v in T} Sig(v)` (L44-45).
- a8. The record's 2-run `(F, n1(F))`; record deficit `D_rec(M) := F_2(M) - F - n1(F)` (L46-47).
- a9. Isolation: `s_k` the k-th largest realised size; `iso_k := s_k - s_{k+1}` (L48).
- a10. Lineage / fusion word: "every gap of `M + q'` is a run `(p_1, ..., p_J)` of consecutive gaps of `M` (its fusion word)"; rank fraction of a piece `p` = `|{realised sizes >= p}| / |{realised sizes}|` (L49-52).
- a11. Frontier `Rest(a)` and budget slack `s(a) = F(M) + q' - a - Rest(a)`; `a*` the minimiser of `s`, "the size at which the record of `M + q'` is made" (L53-55).
- a12. Rarity null `n1_0(v)` = "the largest `r` with `2 m(v) P(a random gap is >= r) >= 1`, i.e. the largest neighbour one would expect from `2 m(v)` blind draws" (L230-233).
- a13. The configuration enumerator: "every residue configuration realising a gap of a given size, with its two neighbours, its sole-striker map and the strikers of the columns just outside its ends" (L171); "a class `lam_g` per gear is one column of the period by CRT, so the solutions of 'offsets 0 and `F` open, every offset between them struck' are in bijection with the record gaps of the period" (L468-470).
- a14. Capacity margin and shortest uncoverable window at the spectrum's holes: capacity `sum_g max strikes`, demand `v - 1`, margin, "shortest uncoverable window" (L173, L447).
- a15. First-outside column: "the column immediately outside the record (the first column of the neighbour gap)" (L505-506).
- a16. The tightness-carrying run: the run attaining `min_a s(a) = F(M) + q' - F(M + q')` (L572-574).
- a17. Tooth-counterfactual family: "alignment-rules section 5, seed 20260906 ... 20 members plus the real machine at `{5..13}`, `{5..17}`, `{5..19}`" (L174).
- a18. Letters `a_L`, `b_L` of a rung and the pad `q'`, used for the interior pieces of record words (L323-327).

## Laws, each with its status

- b1. `max_v (v + n1(v)) = F_2(M)`: "identity, verified (instrument)", 7 of 7 machines (L211, L780).
- b2. `n1(v) <= N(v) - 1` for every realised size: "identity, verified (instrument)", 186 of 186 (L211-212, L781).
- b3. RECORD SATURATION LAW: "At every occurrence of a record gap, every gear of `M` is the sole striker of some column strictly inside the record gap." 68 of 68 occurrences over eight machines `{5..11}`..`{5..37}`, "not sampled, *enumerated*" (L485-487); status "measured, exhaustive (not sampled); strictly stronger than the spare-gear lemma's conclusion" (L782).
- b4. Every gear is a sole striker inside every gap of the top band: 20 of 21 top-band sizes of `{5..29}`, `{5..31}`, `{5..37}`; measured; one failure `v = 35 = 0.814 F` at `{5..29}` (L783).
- b5. Gear 5 strikes the first column outside an end of the record: 124 of 130 ends, measured (L517, L784); "All six exceptions are at `{5..23}`, where the first outside column is struck by `[23]`, `[11]` or `[13, 23]`" (L517-518).
- b6. "gear 5 strikes at least one of any three consecutive columns" - given as "arithmetic and one line" from `u_5 = 1` (L522-524).
- b7. `n1(v) < n1_0(v)` (rarity null) on the top band: 34 of 35 cells, measured; "the exception is a tie at `{5..11}`" (L247-248, L785).
- b8. `n1(F) <= q' - 6`: 8 of 8 rungs, slack `10, 10, 12, 18, 24, 29, 32, 39`, "measured, one out of sample" (L566-567, L786).
- b9. `iso_1 = F - s_2 = 3` at `{5..29}`, `{5..31}`, `{5..37}` - "3 of the 3 machines above `{5..23}`", measured, one out of sample (L389, L787).
- b10. `iso_2 <= 2`: 7 of 7 scanned machines, measured - "and false at `{5..37}`, where `iso_2 = 8`" (L390, L396, L788).
- b11. No piece of any attaining record word is among the top 3 sizes of `M`: 4 of 4 rungs from 19->23 on (0 of 3 below); measured, one out of sample (L315-316, L789). Same for `F_2(M+q')`: 3 of 3 rungs from 23; 31->37 untested (L348-350).
- b12. Interior pieces of every attaining record word are letters of `q'` or the pad `q'`: "the chain law (docs/proofs/05 T2), cited; verified here on the complete word list" (L323-327, L790).
- b13. Attaining record words come in mirror pairs: every rung, measured (L328, L791).
- b16. Top law `Rest(F) = n1(F)` (or `N(F)` at the two interior-legal rungs): cited from `frontier_collapse.md` 2.4 (L552-553, L672-673).
- b17. Merge law "Every gap of `M + q'` is a run of consecutive gaps of `M`": docs/proofs/05, cited (L296).
- b18. Out of sample `{5..37}`: "`m(88) = 2`, `n1(88) = 2`, `N(88) = 4`", enumerated scan-free "in 34 seconds and 76.6 million nodes" (L532-536);
- b19. `F_2({5..37}) >= 90`: `max_{v >= 55} Sig(v) = 90 = F + 2`, attained at `v = 88, 85, 62` (L430-431).
- b20. Lineage rank-fraction switch: largest piece rank fraction `0.143, 0.000, 0.000` at rungs 13, 17, 19 and `0.348, 0.303, 0.268, 0.327` from rung 23 on; measured, every word enumerated (L312-316).
- b21. At rung 29->31 the largest pieces `30` and `25` of the four record words "are exactly the two minimisers `a* = 30, 25` of the frontier's slack" (L328-332).
- b22. `M`'s own `F_2` pair is the tightness-carrying run at rungs 13 and 19, sits inside it at rung 17, and never is from rung 23 on (3 of 3) (L585-587).
- b23. Instrument gate: enumerator vs sieve "24 of 24 cells, 0 mismatches" (L187); the same gate is given as "20 of 20 cells" at L646 and L792 (both figures are in the document).
- b24. Spectrum of `{5..37}` from 55 up, scan-free, with thirteen certified holes `73, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 86, 87` and `89, 90` above the record (L409-411, L422-426).
- b25. Spare-gear lemma (cited, `pinned_letter.md` 3.1): for the 2-run `(L, F)` "each gear is obstructed at the middle opening or is a sole striker somewhere in `(x_0 - L, x_0 + F)`" (L489-493).

## Regularities whose mechanism is open

- c1. Record saturation, 68 of 68 (L485-487): given as measured; the document derives consequences from it but gives no derivation of why it holds.
- c2. `iso_1 = 3` three machines running, one out of sample (L389-390); "the isolation is real, its mechanism is not local" (L713-714).
- c3. Top-band saturation 20 of 21, the one failure "is exactly that machine's `F_2` maximiser, the top-band cell with the longest neighbour (`n1 = 20`) and the weakest suppression (`-3`)" (L783). Coincidence recorded, mechanism: open.
- c4. `D_top = 0` at six machines then 3 at `{5..31}`; 51 of 60 family members (L275-288). mechanism: open; "there is reason: open on record for it to return" (L605-606).
- c5. The sharp switch at rung 19->23 (largest piece from top of spectrum to rank fraction 0.27-0.35), "and it is the same rung at which `M`'s own `F_2` pair stops carrying the budget's tightness (3 of 3 below it, 0 of 3 above)" (L312-316, L657-661). mechanism: open for the rung.
- c6. Suppression against the rarity null at 34 of 35 top-band cells with mean deficit growing `-1.0, -2.5, -3.3, -6.8, -7.1, -6.3, -8.4` (L247-253). A mechanism is stated only for the record itself (L496-501).
- c7. Record words come in mirror pairs at every rung (L328, L791): measured, mechanism: open here.
- c8. "at the last three rungs the middle is the **short** letter, and only at 31->37 does a padded middle appear" (L326-327).
- c9. Six exceptions to the gear-5 end-buying, all at `{5..23}` (L517-518): not explained.
- c10. Gear 5 "is the leading sole striker at 7 of the 8 machines ... the exception is `{5..19}`, where gear 7 leads 6 to 5" (L525-527).
- c11. Slack of the record's own 2-run non-decreasing along the ladder `10, 10, 12, 18, 24, 29, 32, 39` (L567).
- c12. `m(F) = 4, 12, 20, 20, 4, 2, 4, 2` (L499) - the record's multiplicity is tiny at the deeper machines; mechanism: open.
- c13. "a thin cap of five sizes sitting above a full spectrum, and the cap grows thinner with the machine" at `{5..37}` (L412-415); holes at 41, 42 of `{5..29}` have "no local mechanism" (L442-463).
- c14. `F_2` lineage "is also a *deeper* fusion than the record's -- four pieces at rungs 17, 19, 29 and 31 and six at rung 23" (L350-352).
- c15. `D_rec` "breaks away at the top: `1, 0, 0, 1, 0, 10, 5`" (L225-226).
- c16. The band's `c` runs `4, 5, 7, 6, 5, 12, 7, 2`: "it is not a law, it is a number that moves" (L439-440).

## Construction arguments

- g1. Theory T (pre-registered): "a gap can be long, or it can have a long neighbour, but the two ends of a long gap are bought from gears that are then unavailable to close a long neighbour. The profile `n1(v)` should therefore fall roughly like `C - v` near the top" (L59-63).
- g2. "THE REPULSION AT THE TOP, stated as a mechanism. A record configuration has no movable gear. Re-phasing any gear `g` opens a column inside the record and destroys it. So the two neighbour gaps are not chosen -- they are whatever the frozen configuration leaves, and `n1(F)` is a maximum over exactly `2 m(F)` determined numbers." (L496-499). Rests on the measured saturation law (L485-487).
- g3. Gear 5 at the ends: "gear 5 has `u_5 = 1`, so it strikes the columns `k = 1, 4 (mod 5)` and leaves `k = 0, 2, 3`; the admissible classes come in the blocks `{2, 3}` and `{0}`, so **gear 5 strikes at least one of any three consecutive columns**. A record gap's ends sit in the admissible classes, and the record is long, so gear 5 has used its full quota inside ... and its next tooth falls immediately outside." (L522-528).
- g4. Enumerator bijection: "a class `lam_g` per gear is one column of the period by CRT, so the solutions of 'offsets 0 and `F` open, every offset between them struck' are in bijection with the record gaps of the period. There are `m(F)` of them and the enumerator finds them all." (L468-470). Used, not stopped.
- g5. Lineage by dropping the top gear: "Dropping the top gear from a record configuration of `M + q'` and re-reading which offsets are open gives that occurrence's fusion word, so the enumerator returns **every** attaining word" (L297-298). Used, not stopped.
- g8. Budget at the record's own 2-run: "At `a = F` it is `Rest(F) <= q'`, and by the top law `Rest(F)` is `n1(F)` (or `N(F)` ...)" (L552-553). Ends at the slack table (L555-568): "The record's own 2-run carries no part of the budget's difficulty".
- g9. Spare-gear lemma applied to `(L, F)`: "no gear is *free* in the whole run: each gear is obstructed at the middle opening or is a sole striker somewhere" (L489-493); the measurement "says each gear is a sole striker inside the record **half alone**" - the step from the lemma to the measured law is not argued (L493-494).
- g10. P1's reason: "`n1(v) <= N(v) - 1` ... (a neighbour on the other side is at least 1)" (L92-93).
---

## The owner's words

No sentence in this document is attributed to the owner/human by name. The document quotes or paraphrases "the brief" (author not stated in the document) and the parent node's closing line:

## Open leads

- f1. `F_2({5..37})`: `>= 90`; "the more likely reading is that the `F_2` pair of `{5..37}` sits *below* 55, i.e. that `D_top` has not only left zero at `{5..31}` but has grown. Deciding it needs the cells `v in [45, 54]`" (L430-436). Not done in this document.
- f2. `F_2` lineage at rung 31->37: "untested because `F_2({5..37})` is not known" (L349-350).
- f4. "The enumerator built here decides such words scan-free at `{5..37}` and one machine beyond." (L740) - "one machine beyond" not run here.
- f5. `D_top` after `{5..31}`: "there is reason: open on record for it to return" (L605-606) - open.
- f7. The single top-band saturation failure `v = 35` at `{5..29}` (L783) - recorded with its coincidences, nothing further.
- f8. The six `{5..23}` exceptions to gear-5 end-buying (L517-518) - listed, not followed.
- f9. "Outside the project: not checked (no web access)." (L681).
- f10. "there is reason: open for the ladders `43, 58, 88` and `45, 58, 77` to stay together, and at rung 37->41 they do not" (L369-370) - the growth asymmetry is named, not derived.
