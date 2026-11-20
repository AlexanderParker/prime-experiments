# Lane 18 - reader report (document review 2026-11-14)

## Read log

File list: `research/proof/review_2026-11-14/lists/lane_18.txt` (8 documents).

| # | file | listed range | read |
|---|---|---|---|
| 1 | research/proof/record_2run.md | 1-794 | 1-794, every line |
| 2 | research/proof/record_bound_attempt.md | 1-70 | 1-70, every line |
| 3 | research/proof/record_frame.md | 1-374 | 1-374, every line |
| 4 | research/proof/recursive_walk.md | 1-311 | 1-311, every line |
| 5 | research/proof/rich_half.md | 1-665 | 1-665, every line |
| 6 | research/proof/runs_gain_2026-09-26.md | 1-393 | 1-393, every line |
| 7 | research/proof/second_moment.md | 1-743 | 1-743, every line |
| 8 | research/proof/self_feeding.md | 1-400 | 1-400, every line |

Coverage statement: every line of every listed range was read, in the listed order, with the Read tool in consecutive chunks (no skimming, sampling or searching in place of reading). Nothing in the list was left unread. No file outside the list was opened (the list file itself excepted); none of the excluded items (fresh_eyes_2026-11-14.md, theory_tree.md node R5.f.xxxv.c.xl and its 2026-11-14 log line, research/stack/r9/) was read; no web search or outside literature was used.

Conventions in this report: `Lnnn` is the source line number in the document of that section.
Items are numbered per letter per document (a1, a2, ... ) so they can be counted. Readers report
what is written; nothing here is evaluated.

---

# 1. research/proof/record_2run.md (lines 1-794 read)

Title (L1): "Node 4.i.a.i.a.1.a.i - THE RECORD GAP AS A 2-RUN: the top of the spectrum as pairs".
Parent node 4.i.a.i.a.1.a (L3). Node status FACT (L685).

## a. OBJECTS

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

## b. EXACT LAWS (with stated status)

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
- b14. TOP-BAND ATTAINMENT LAW `D_top = 0`: 6 of 7 machines, "REFUTED at `{5..31}`, `D_top = 3`"; 51 of 60 family members (L280-288, L793). "the law is not a real-teeth law either" (L286-287).
- b15. `Sig(v) <= F + 3` on the top band: "0 of 7 -- REFUTED everywhere (`c = 4..12`); true at `{5..37}` alone (`c = 2`)" (L794).
- b16. Top law `Rest(F) = n1(F)` (or `N(F)` at the two interior-legal rungs): cited from `frontier_collapse.md` 2.4 (L552-553, L672-673).
- b17. Merge law "Every gap of `M + q'` is a run of consecutive gaps of `M`": docs/proofs/05, cited (L296).
- b18. Out of sample `{5..37}`: "`m(88) = 2`, `n1(88) = 2`, `N(88) = 4`", enumerated scan-free "in 34 seconds and 76.6 million nodes" (L532-536); "no gap of size 89 or 90 (24.3M and 58.1M nodes)" so `F({5..37}) = 88` "is not merely a lower bound from a witness" (L543-545); the only two fusion words `(28,37,12,11)` and mirror (L538-541).
- b19. `F_2({5..37}) >= 90`: `max_{v >= 55} Sig(v) = 90 = F + 2`, attained at `v = 88, 85, 62` (L430-431).
- b20. Lineage rank-fraction switch: largest piece rank fraction `0.143, 0.000, 0.000` at rungs 13, 17, 19 and `0.348, 0.303, 0.268, 0.327` from rung 23 on; measured, every word enumerated (L312-316).
- b21. At rung 29->31 the largest pieces `30` and `25` of the four record words "are exactly the two minimisers `a* = 30, 25` of the frontier's slack" (L328-332).
- b22. `M`'s own `F_2` pair is the tightness-carrying run at rungs 13 and 19, sits inside it at rung 17, and never is from rung 23 on (3 of 3) (L585-587).
- b23. Instrument gate: enumerator vs sieve "24 of 24 cells, 0 mismatches" (L187); the same gate is given as "20 of 20 cells" at L646 and L792 (both figures are in the document).
- b24. Spectrum of `{5..37}` from 55 up, scan-free, with thirteen certified holes `73, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 86, 87` and `89, 90` above the record (L409-411, L422-426).
- b25. Spare-gear lemma (cited, `pinned_letter.md` 3.1): for the 2-run `(L, F)` "each gear is obstructed at the middle opening or is a sole striker somewhere in `(x_0 - L, x_0 + F)`" (L489-493).

## c. UNEXPLAINED REGULARITIES

- c1. Record saturation, 68 of 68 (L485-487): given as measured; the document derives consequences from it but gives no derivation of why it holds.
- c2. `iso_1 = 3` three machines running, one out of sample (L389-390); "the isolation is real, its mechanism is not local" (L713-714).
- c3. Top-band saturation 20 of 21, the one failure "is exactly that machine's `F_2` maximiser, the top-band cell with the longest neighbour (`n1 = 20`) and the weakest suppression (`-3`)" (L783). Coincidence recorded, no mechanism.
- c4. `D_top = 0` at six machines then 3 at `{5..31}`; 51 of 60 family members (L275-288). No mechanism; "there is no reason on record for it to return" (L605-606).
- c5. The sharp switch at rung 19->23 (largest piece from top of spectrum to rank fraction 0.27-0.35), "and it is the same rung at which `M`'s own `F_2` pair stops carrying the budget's tightness (3 of 3 below it, 0 of 3 above)" (L312-316, L657-661). No mechanism for the rung.
- c6. Suppression against the rarity null at 34 of 35 top-band cells with mean deficit growing `-1.0, -2.5, -3.3, -6.8, -7.1, -6.3, -8.4` (L247-253). A mechanism is stated only for the record itself (L496-501).
- c7. Record words come in mirror pairs at every rung (L328, L791): measured, no mechanism stated here.
- c8. "at the last three rungs the middle is the **short** letter, and only at 31->37 does a padded middle appear" (L326-327).
- c9. Six exceptions to the gear-5 end-buying, all at `{5..23}` (L517-518): not explained.
- c10. Gear 5 "is the leading sole striker at 7 of the 8 machines ... the exception is `{5..19}`, where gear 7 leads 6 to 5" (L525-527).
- c11. Slack of the record's own 2-run non-decreasing along the ladder `10, 10, 12, 18, 24, 29, 32, 39` (L567).
- c12. `m(F) = 4, 12, 20, 20, 4, 2, 4, 2` (L499) - the record's multiplicity is tiny at the deeper machines; no mechanism.
- c13. "a thin cap of five sizes sitting above a full spectrum, and the cap grows thinner with the machine" at `{5..37}` (L412-415); holes at 41, 42 of `{5..29}` have "no local mechanism" (L442-463).
- c14. `F_2` lineage "is also a *deeper* fusion than the record's -- four pieces at rungs 17, 19, 29 and 31 and six at rung 23" (L350-352).
- c15. `D_rec` "breaks away at the top: `1, 0, 0, 1, 0, 10, 5`" (L225-226).
- c16. The band's `c` runs `4, 5, 7, 6, 5, 12, 7, 2`: "it is not a law, it is a number that moves" (L439-440).

## d. OWNER'S WORDS

No sentence in this document is attributed to the owner/human by name. The document quotes or paraphrases "the brief" (author not stated in the document) and the parent node's closing line:

- d1. Parent closing line (a document, not the owner): "The next child branch should be about that comparison: **the record gap itself as a 2-run** -- which sizes sit at the two ends of the record, whether the record's decomposition ever contains an `a_L`-gap, and why the record's jump to 88 is a `J = 4` fusion while the letter's row is stuck at 2." (L7-10). Followed through: this branch.
- d2. "the brief's pre-registration": "For `v >= 0.8 F`, `n1(v) <= F + c - v` with `c = 3`" (L103-105); restated L693-694 "the top of the spectrum is pinned to `F` as pairs, `n1(v) <= F + c - v` with a small `c` for `v >= 0.8 F`". Tested; "REFUTED at all seven scanned machines: the measured `c` is `4, 5, 7, 6, 5, 12, 7`" (L694-695); "holds at `{5..37}` with `c = 2` on the top band" (L437-438).
- d3. "The brief asks which of two mechanisms attains `F(M + q')`: a fusion of the top of `M`'s spectrum, or a fusion of ordinary sizes." (L356-357). Answered: "both, in that order, with the switch at rung 23" (L357).
- d4. "the `n1(F)` values `2, 2, 3, 5, 7, 5, 5, 2` quoted in the brief" (L83-84); the measurement agrees at the six in range (L213-216).
- d5. "the mechanism the brief asks for" (L494-495) - answered by "THE REPULSION AT THE TOP" (L496-501).
- d6. Brief items 1-6 are referenced by number in headings ("item 1" L192, "item 3" L294, "item 4" L372, "item 2" L465, "item 5" L547, "item 6" L776); each has a verdict line in section 8 (L690-724).

## e. CLOSINGS

- e1. "The top of the spectrum is pinned to `F` as pairs, `Sig(v) <= F + c` with a small `c`" - class (i). "At `{5..29}` the size `v = 35` has `n1 = 20` and `Sig = 55 = F + 12`" (L744-747).
- e2. "The record repels its neighbours, so the `F_2` pair is an interior pair" (P2) - class (i). "`F + n1(F) = F_2` exactly at `{5..13}`, `{5..17}` and `{5..23}`" (L748-751).
- e3. "The top band falls short of `F_2` and the deficit grows" (P3) - class (i). "`D_top = 0` at six machines" (L752-754).
- e4. "The record is the extreme point of the profile on its top band" (P4) - class (i). "`n1(10) = 4 < n1(11) = 5`" at `{5..13}`, "`n1(33) = 2 < n1(34) = 5`" at `{5..23}` (L755-757).
- e5. "`n1` is non-increasing near the top" (P6) - class (i). Rises of `+3, +4, +4` at `{5..23}`, `{5..29}`, `{5..31}` (L758-759).
- e6. "One gear buys each end of the record, and it is one of the top three" (P10 b, c) - class (i). "a single striker at 68 of 130 first-outside columns, and a top-three gear at 60 of 130 against gear 5's 124" (L760-762).
- e7. "The multiplicity increases as one goes down the top of the spectrum" - class (i). "`4, 4, 22` at `{5..11}`, `4, 34, 34` at `{5..31}`" (L763-764).
- e8. "`M`'s own `F_2` pair never carries the budget's tightness" (P9 blind clause) - class (i). Rungs 11->13 "`(5,6)` is both" and 17->19 "`(7,18)` is both" (L765-767).
- e9. "A counting or local certificate for the spectrum's holes at the top" - class (i). "capacity margin `+21, +22` at the empty sizes 41, 42 against `+21` at the record 43, and the shortest uncoverable window is 36 of 40 and 39 of 41 columns" (L768-770); in the body: "no counting argument can separate them" (L457-458) and "emptiness at the top is a global covering fact of the whole machine, not a local arithmetic one" (L462-463).
- e10. "The drop-one-gear test as a probe of a hole's mechanism. Withdrawn as meaningless, not refuted: removing a gear makes covering strictly harder, so a hole stays a hole in every sub-machine and the test carries no information." (L771-774) - closed by an argument inside the document (closest class (ii)); no refuting instance.
- e11. The top-band reduction of the pair statement: "it is **not sufficient**, because `D_top` has just left zero at m31 and there is no reason on record for it to return" (L603-606) - class (i), instance `D_top = 3` at `{5..31}`.
- e12. The whole branch as a route: "**No CANDIDATE is claimed.** Nothing here is a route to the root: the two laws that survive (record saturation; `iso_1 = 3` three machines running) are facts about the record's rigidity and its isolation, and neither bounds `F(M + q')`." (L726-728); "the record as a 2-run is not where the difficulty lives. Its slack against the budget is 29 at 29 -> 31 and 39 at 37 -> 41" (L616-617). Closed on measured slack numbers, not on a refuting instance of the surviving laws.
- e13. Pre-declared stop rules: "Anything that reduces to the merge/chain law (docs/proofs/05), the tooth rule (02), ... or the LP windowed dictionary vehicle, is stopped in one line and cited." (L139-144) - closing by internal label, declared in advance; "Prior art inside the project, handled in a line each" (L670-681). Class closest to (iii), the labels being the repo's own names.
- e14. `Sig(v) <= F + c` at `{5..37}` (holds with `c = 2`): "it is not a law, it is a number that moves" (L439-440) - closed on the sequence `4, 5, 7, 6, 5, 12, 7, 2`.
- e15. `F_2({5..37})` left undecided: "Deciding it needs the cells `v in [45, 54]`, which the enumerator can reach but this lane did not (`m(55)` is already 9,910 and 539M nodes)" (L435-436) - class (v) with a cost remark.

## f. LOOSE ENDS

- f1. `F_2({5..37})`: `>= 90`; "the more likely reading is that the `F_2` pair of `{5..37}` sits *below* 55, i.e. that `D_top` has not only left zero at `{5..31}` but has grown. Deciding it needs the cells `v in [45, 54]`" (L430-436). Not done in this document.
- f2. `F_2` lineage at rung 31->37: "untested because `F_2({5..37})` is not known" (L349-350).
- f3. "**The child branch this names.** ... The next object is therefore **the letter's neighbour SUM profile `N(l)` as a 3-run, at the rungs where the 3-run form fails**, i.e. what the padded middle `q'` buys that a letter middle cannot" (L732-739). Not picked up inside this document.
- f4. "The enumerator built here decides such words scan-free at `{5..37}` and one machine beyond." (L740) - "one machine beyond" not run here.
- f5. `D_top` after `{5..31}`: "there is no reason on record for it to return" (L605-606) - open.
- f6. The residual band `[15, 35]` at 29 -> 31 (the `J >= 3` half): "in any case it does not reach the band `[15, 35]` at 29 -> 31" (L606-613) - named as where the record is made; not worked here.
- f7. The single top-band saturation failure `v = 35` at `{5..29}` (L783) - recorded with its coincidences, nothing further.
- f8. The six `{5..23}` exceptions to gear-5 end-buying (L517-518) - listed, not followed.
- f9. "Outside the project: not checked (no web access)." (L681).
- f10. "there is no reason for the ladders `43, 58, 88` and `45, 58, 77` to stay together, and at rung 37->41 they do not" (L369-370) - the growth asymmetry is named, not derived.

## g. CONSTRUCTION ARGUMENTS

- g1. Theory T (pre-registered): "a gap can be long, or it can have a long neighbour, but the two ends of a long gap are bought from gears that are then unavailable to close a long neighbour. The profile `n1(v)` should therefore fall roughly like `C - v` near the top" (L59-63). Stopped at: P2, P3, P5, P6 refuted (L151-155); "the pre-registered picture -- the record repelling its neighbours down to an unremarkable pair -- is wrong at the small machines" (L222-224).
- g2. "THE REPULSION AT THE TOP, stated as a mechanism. A record configuration has no movable gear. Re-phasing any gear `g` opens a column inside the record and destroys it. So the two neighbour gaps are not chosen -- they are whatever the frozen configuration leaves, and `n1(F)` is a maximum over exactly `2 m(F)` determined numbers." (L496-499). Rests on the measured saturation law (L485-487). Stopped at: "neither bounds `F(M + q')`" (L728).
- g3. Gear 5 at the ends: "gear 5 has `u_5 = 1`, so it strikes the columns `k = 1, 4 (mod 5)` and leaves `k = 0, 2, 3`; the admissible classes come in the blocks `{2, 3}` and `{0}`, so **gear 5 strikes at least one of any three consecutive columns**. A record gap's ends sit in the admissible classes, and the record is long, so gear 5 has used its full quota inside ... and its next tooth falls immediately outside." (L522-528). Stopped at: 124 of 130, six exceptions at `{5..23}` (L517-518).
- g4. Enumerator bijection: "a class `lam_g` per gear is one column of the period by CRT, so the solutions of 'offsets 0 and `F` open, every offset between them struck' are in bijection with the record gaps of the period. There are `m(F)` of them and the enumerator finds them all." (L468-470). Used, not stopped.
- g5. Lineage by dropping the top gear: "Dropping the top gear from a record configuration of `M + q'` and re-reading which offsets are open gives that occurrence's fusion word, so the enumerator returns **every** attaining word" (L297-298). Used, not stopped.
- g6. Holes: "Does a size just below the record fail because it 'would need a configuration the record's uniqueness forbids'?" (L444-445). Stopped at: "The answer is no ... The capacity margin is *larger* at the two empty sizes than at the record itself ... There is no local certificate for a spectrum hole" (L456-460).
- g7. Drop-one-gear: "removing a gear makes covering strictly harder, so a hole stays a hole in every sub-machine and the test carries no information" (L772-773). Stopped there (test withdrawn).
- g8. Budget at the record's own 2-run: "At `a = F` it is `Rest(F) <= q'`, and by the top law `Rest(F)` is `n1(F)` (or `N(F)` ...)" (L552-553). Ends at the slack table (L555-568): "The record's own 2-run carries no part of the budget's difficulty".
- g9. Spare-gear lemma applied to `(L, F)`: "no gear is *free* in the whole run: each gear is obstructed at the middle opening or is a sole striker somewhere" (L489-493); the measurement "says each gear is a sole striker inside the record **half alone**" - the step from the lemma to the measured law is not argued (L493-494).
- g10. P1's reason: "`n1(v) <= N(v) - 1` ... (a neighbour on the other side is at least 1)" (L92-93).

---

# 2. research/proof/record_bound_attempt.md (lines 1-70 read)

Title (L1): "A proof of the record bound from the paint mechanism: what it gives, where it stops (2026-09-13)".

## a. OBJECTS

- a1. The m-line record `R_y`: "the m-line record R_y of the wheel of the gears 5..y (the longest run of consecutive k with every column (12k - 1, 12k + 1) struck by some gear up to y)" (L4-5).
- a2. Paint: "Gear h paints two classes, so it paints at most 2 ceil(R/h) of the R columns" (L10-11).
- a3. The budget: `R <= sum over the gears of 2 ceil(R/h)` for a fully painted run of R columns (L13-14).
- a4. The budget bound: "the largest R with sum 2 ceil(R/h) >= R, a finite number" when `2 sum(1/h) < 1` (L17-18).
- a5. Paint per column of the true runs: "the true runs use the paint tightly (1.00 to 1.38 per column)" (L37).
- a6. The teeth as "close pairs (-+12^-1 mod h)" (L57-58).

## b. EXACT LAWS (with stated status)

- b1. Lemma 1 (paint per gear): "In R consecutive integers k, the number of k in a given residue class mod h is at most ceil(R/h)." PROVED (L9-11, L67).
- b2. Lemma 2 (the budget): "If R consecutive columns are all painted by the gears 5..y then R <= sum over the gears of 2 ceil(R/h)." PROVED (L13-15, L67).
- b3. Theorem (the budget bound): PROVED (L17-18, L67). Values: y=5 bound 2 (true 2); y=7 bound 8 (true 4); y=11 bound 36 (true 7); y>=13 "none" (L20-28).
- b4. `R_5 < 25/12`: PROVED ("2 < 2.08, tight") (L30, L67).
- b5. `R_y` for `y <= 29`: EXACT "by full-period computation": 2, 4, 7, 9, 17, 34, 43 at y = 5, 7, 11, 13, 17, 23, 29 (L20-28, L68).
- b6. `2 sum 1/h` = 0.400, 0.686, 0.868, 1.021, 1.139, 1.331, 1.400; exceeds 1 from y = 13 (L20-28, L31-32).
- b7. Pair overlaps: "the teeth of different gears fall on the same column exactly as the Chinese remainder theorem places them, 4 R/(h h') columns per pair, and so on for triples" (L39-41).
- b8. "the total paint equals R plus the overlap" - "exact and useless" (L50-51).
- b9. Sieving limit quoted: lower-bound sieves "for two residues per prime (sieve dimension 2) ... are positive only for stretches of length at least y^4.27 (the sieving limit for dimension 2, already recorded on the tree at IV.1 of the earlier document ...)" (L44-47). Cited, not proved here.
- b10. OPEN: "R_y < y^2/12 for y >= 7 (true to 29 by computation)" (L69).

## c. UNEXPLAINED REGULARITIES

- c1. True runs use paint at 1.00 to 1.38 per column, "far below what the budget allows"; "overlaps are forced by something the budget does not see" (L37-39).
- c2. "the record grows like y^2 with constant between 1/20 and 1/12 in reach; the certified records F(q) of the full machine sit at 0.28 to 0.42 of q^2/6" (L60-61). No mechanism: "A proof must produce a structural reason the constant stays below 1/12" (L61-62).
- c3. "the record run sits where 5 and 7 interleave without slack and each larger gear places one double tooth" (L59-60) - listed as a fact available, no derivation here.
- c4. `R_y < y^2/12` "true to 29 by computation" (L69).

## d. OWNER'S WORDS

- d1. "Owner: given the mechanism for growth, make a proof for the bound." (L3; written as a report of the owner's instruction, not in quotation marks). "The bound wanted: for every prime y, the m-line record R_y ... is below y^2/12." (L3-5). Followed through: attempted with the paint mechanism. What happened: "the mechanism proves R_y < y^2/12 at y = 5 (2 < 2.08, tight), proves finite bounds at 7 and 11 that are weaker than y^2/12, and proves nothing from 13 on" (L30-31); standing "OPEN: R_y < y^2/12 for y >= 7" (L69).

## e. CLOSINGS

- e1. The paint budget as a proof of the bound from y = 13: "from there 2 sum(1/h) exceeds 1 and the gears bring more paint to any stretch than its length, so counting paint cannot exclude a full run of any length" (L31-33). Class (iv) (closed as a count), with the in-document table as the reason (budget bound "none" at y >= 13, L25-28).
- e2. Counting with overlaps: "Correcting the count for overlaps gives the sieve ... Lower bounds on that count ... are the province of lower-bound sieves, and for two residues per prime (sieve dimension 2) they are positive only for stretches of length at least y^4.27 ... Between exponent 2 and 4.27 no counting of teeth, with or without overlaps, decides." (L41-48). Class (iii): closed by an outside label (the sieving limit), no refuting instance in the repo's data; cited to "IV.1 of the earlier document".
- e3. "The other direction, the budget with the true overlap, is exact and useless: the total paint equals R plus the overlap, and nothing bounds the overlap from below without knowing where the teeth fall, which is the record itself." (L50-52). Closed by a circularity remark; class (iv).
- e4. "What a proof of the bound would have to be. Not a count." (L54-56). Class (iv).

## f. LOOSE ENDS

- f1. "OPEN: R_y < y^2/12 for y >= 7 (true to 29 by computation), which is the one open statement of the proof document in the sub-machine's coordinates." (L69-70).
- f2. "A reason, from the teeth themselves, that the union of the two-class progressions of the gears 5..y cannot contain y^2/12 consecutive k." (L56-57) - named as what is needed; not produced.
- f3. The "Facts available" list (close pairs; symmetry about every multiple of every gear; 5 and 7 interleave without slack and each larger gear places one double tooth; constant between 1/20 and 1/12) (L57-61) - listed, not used further in this document.
- f4. "the only mechanism read so far (the paint budget) does not reach past y = 11" (L62-63).

## g. CONSTRUCTION ARGUMENTS

- g1. Lemma 1: "the class members are spaced exactly h apart" hence at most `ceil(R/h)` per class and `2 ceil(R/h)` per gear (L9-11). Complete.
- g2. Lemma 2: "every column is painted by at least one gear, so the total paint is at least R, and Lemma 1 bounds each gear's paint" (L14-15). Stopped at: "proves nothing from 13 on: from there 2 sum(1/h) exceeds 1" (L31-32).
- g3. Overlaps by placement: "overlaps are forced by something the budget does not see: the teeth of different gears fall on the same column exactly as the Chinese remainder theorem places them" (L39-41). Stopped at: "Between exponent 2 and 4.27 no counting of teeth, with or without overlaps, decides." (L48).
- g4. True-overlap budget: "nothing bounds the overlap from below without knowing where the teeth fall, which is the record itself" (L51-52). Stopped there.
- g5. "the wheel is symmetric about every multiple of every gear, so runs come in mirror pairs" (L58-59). Stated as available; not continued.

---

# 3. research/proof/record_frame.md (lines 1-374 read)

Title (L1): "Branch 5d.i - the record as a frame of three gears". Parent node 5d (L3). Verdict: "DEAD as a route; two FACTs kept." (L336).

## a. OBJECTS

- a1. Frame: "the residues of the stretch's start column under gear 5, gear 7 and the top gear q" (L13-14).
- a2. Filling: "the residues of the middle gears, which cover whatever offsets the frame leaves open" (L14-15).
- a3. Vocabulary: "window = the certified range (q, q'^2], never a sliding run; stretch = a sliding run; record F(M) = the longest opening-free stretch. A record stretch after the opening x is the set of blocked columns x+1 .. x+F-1; its **start** is s = x+1 and an **offset** j means column s+j" (L20-24).
- a4. Top-gear corridor: the residues mod 35 occupied by the top gear's strike columns in a record stretch (L28-29).
- a5. Word: the offsets between the top gear's consecutive strikes inside a record, "differ by 2u' or q'-2u' (the two letters)" plus the first strike's offset (L32-34).
- a6. `R`, completion, `n_g`: "let R be the offsets of the record length that the three frame gears do not strike, let a **completion** be a choice of middle-gear residues covering all of R (equivalently: a column of the period with the frame's residues whose whole record-length stretch is blocked), and let n_g be the number of residues of middle gear g that strike at least one offset of R" (L45-49).
- a7. Break: from a window frame column "the forward run of blocked columns is walked and the first open column (the break) recorded" (L52-53).
- a8. `L*`: "the longest blocked run of {5..q} starting inside the window -- the window's best attempt at a record, with no frame condition at all (an open window column is a twin pair, so L* is the largest twin gap below q'^2 in column units)" (L204-206).
- a9. Coverage `c_g(s)`, `m_g(L)`: "gear g strikes c_g(s) of them and m_g(L) is the maximum of c_g over the g phases" (L245-246).
- a10. Independence expectation: "N (1 - pi)^|R| with pi = prod (1 - 2/g) over the middle gears" (L182); frame columns `N = P/(35q)` (L173).
- a11. PINNED gear: distinct start residues over all record stretches, quotiented by the mirror, equal to 1 (L118-119).
- a12. The record set: the record stretches of a machine per period (L134-135).

## b. EXACT LAWS (with stated status)

- b1. Number of record stretches: "2, 4, 12, 20, 20, 4, 2, 4 at m7..m31: it peaks at m17-m19 and collapses" (L134-135). Exact, full periods.
- b2. m29 record unique up to mirror: "the two record starts are 200,906,186 and 877,375,978 = P - 200,906,186 - 41, mirror images, so every one of the eight gears is pinned" (L272-274). FACT kept under 5d (L345-346).
- b3. m31: "gears 5, 7, 11, 13, 17, 19, 23 take one residue each (3, 1, 1, 4, 10, 7, 2 on one mirror side) and only gears 29 and 31 have a choice, two apiece" (L274-275). FACT kept (L345-346).
- b4. Pinned-gear table m13..m31 (L121-128); (5, 7, top) frames "8, 8, 4, 2, 2, 4 at m13..m31" (L139-140).
- b5. Corridors up to mirror 4, 3, 2, 1, 1, 2 and words up to reversal 1, 2, 2, 1, 1, 2 at m13..m31 (L147-154). "P1 and P2 both hold at exactly the two machines where the record set IS a single mirror pair, and fail everywhere else" (L156-157).
- b6. Letter values: "the known kernel-checked two-teeth spacing law (TwoTeeth.kill_spacing ...): every observed word is over the alphabet {a, b} with a = 2u', b = q' - 2u', with no padding letter at any machine because the record is shorter than 2q at all eight" (L160-163). Kernel (cited).
- b7. Filling vs independence: completions 1, 2, 2, 2, 1, 1; actual/expected 2.75, 0.48, 0.24, 0.118, 0.060, 0.0087 at m13..m31 (L173-180); "the deficit doubles every rung: by m31 a record-length filling is 115 times rarer than independent middle gears would make it" (L183-184); C/prod n_g = 1.0e-4 at m23, 4.8e-8 at m31 (L186). Measured, exact counts.
- b8. Survivor counts at m31 on frame (1,6,2): 30,808,063 columns, 14,313,915 break at first open offset, 8,478,540 at the second; survivors past offsets 31, 32, 36, 39, 41, 46, 47, 54 are 2430, 768, 340, 79, 24, 14, 2, 1 (L188-190).
- b9. Window frame count: "the expected number of frame columns in a window is q/210"; measured expected 0.078..0.206, actual 2, 0, 0, 0, 0, 0, 1, 1 at m7..m31 (L196-202).
- b10. `L*` table q = 11..53; "Maximum of L*/(F-1) over the ladder = 0.727, at m23, and monotone downward after it" (L208-223); `L*` = 104 at q = 401, 153 at 601, 241 at 1009, 251 at 1801 (L224-225); `L*` = 24 from q = 23 through q = 43 ("the run from column 111, i.e. no twin pair between 665 and 805") and 27 from q = 47 (L301-303).
- b11. Restricted to the record's own (5, 7) class the window's best run is "4, 4, 4, 4, 4, 9, 24 at m11..m31" (L228).
- b12. Break statistics (P6): mod-35 top class "1.65x its fair share (q = 1009: 1613 of 14,646 against 976)"; share within two columns of a gear square 0.0076 at q = 1009, median distance 168; mean break offsets 1.88, 7.21, 6.62, 10.92, 15.64, 20.02 at q = 23, 31, 101, 211, 503, 1009 (L234-241).
- b13. Coverage-maximality: "In a record (L = F-1), gear 5 is at its maximum in **every record of every machine** m13..m31, and gear 7 from m19 on; the top one or two gears are never at their maximum" (L246-248); table L250-257. FACT kept under 5d (L347-348).
- b14. Ledger: "sum c_g = 11, 22, 33, 46, 61, 85 against sum m_g = 12, 22, 34, 48, 63, 88, with 3-7 of the gears at maximum out of 4-9"; control (20,000 uniform phase vectors) 0.063, 0.014, 0.019, 0.015, 0.121, 0.313 (L261-264). The control is "the only non-exact number in the document" (L111-112).
- b15. Density of record starts 12/5005, 20/85085, 20/1.6e6, 4/3.7e7, 2/1.1e9, 4/3.3e10 at m13..m31; expected record starts in a window 1.1e-1 .. 2.7e-8 (L276-278).
- b16. m31 coverage: "gear 5 alone covers 23 of the record's 57 offsets, gears 5 and 7 together 35, gears 5, 7 and 11 together 39, and the bottom four gears 43 of 57" (L284-285).
- b17. Known laws named and not re-derived: "the corridor law (12 of 24 gcd classes forbidden), corridor resonance ..., the two-teeth kill-spacing law, the two-n-gap reordering, L4 (every gear is a sole striker in an above-record stretch)" (L82-84).

## c. UNEXPLAINED REGULARITIES

- c1. The record set peaks at 20 (m17, m19) and collapses to 4, 2, 4 (L134-135): no mechanism for the collapse.
- c2. The filling's deficit against independence "doubles every rung" (0.48, 0.24, 0.118, 0.060, 0.0087) (L183, L318-319): the factor of two is not derived.
- c3. Survivors: "thins by roughly a half at each of the frame's open offsets and then falls off a cliff in the last third of the stretch" (L191-192).
- c4. Gear 5 at coverage maximum in every record of every machine; "The sharpest entry is m23 gear 5: one phase in five attains the maximum and every record uses it" (L260-261); "always the bottom of the machine, never the top" (L265).
- c5. `L*/(F-1)` peaks at 0.727 at m23 and is monotone downward after (L223).
- c6. "At **m31 the free gears are the TOP TWO (29 and 31) ...** -- the reverse of the parent's split" (L132-134).
- c7. "at m23 the record's (5, 7) class does not even contain the window's best attempt (24 sits on (1,6), while the m23 record frames are (4,4) and (4,6))" (L229-230).
- c8. m31's two corridors: the second "(5,9,26,30)" is "self-mirror and comes from records with four top-gear strikes, the first from records with three" (L354-356).
- c9. Break column residue mod 35 "occupies all 15 open classes with the top class at 1.65x its fair share" (L235-236): below the pre-registered 3x, not explained.

## d. OWNER'S WORDS

None attributed to the owner. The root question appears in quotation marks without attribution: "does an opening land in the window" (L17). "Vocabulary as the project fixes it" (L20) is stated without attribution.

## e. CLOSINGS

- e1. "One corridor per machine, up to mirror" (P1) - class (i): "m31 has two, (2,12,16) and (5,9,26,30), and they are not mirror images of each other" (L354-356).
- e2. "One legal word per machine, up to reversal" (P2) - class (i): "m17 has (6) and (11); m19 has (6) and (6,13); m31 has (10,21) and (21,10,21)" (L357-358).
- e3. "The frame set is one up to mirror" (P3) - class (i): "8 frames at m13 and at m17, 4 at m19 and at m31" (L359).
- e4. "A nameable decider of the break offset" (P6) - class (i) by measured numbers: "mod-35 concentration 1.65x against the 3x pre-registered; 0.0076 of breaks within two columns of a gear square; the per-gear near-miss test degenerate" (L360-362); "the honest answer, as pre-registered, is that the middle gears' phases in the window are what they are, and the branch stops there" (L349-350).
- e5. "The window contains every (5, 7, top) frame" (the branch's own premise) - class (ii), arithmetic inside the document: "a window contains q/210 of them, so none at any rung below q = 210 -- and the frames are only known to m31" (L363-364).
- e6. The theory "a record is a frame of three gears plus a filling" - class (i): "REFUTED at m29 and m31 ... there is no frame/filling split at the top machines because the record is pinned modulo every gear but the top one or two" (L338-340).
- e7. The non-vacuous window test: "the longest blocked run actually starting in the window -- is the largest twin gap below q'^2, a classical object the machine does not illuminate here" (L342-344); prior art: "L* is the largest twin-prime gap below y^2, a classical object (Polignac / Ziller-Morack Conjecture 6 territory), which is where the window half of this branch runs out of new ground" (L373-374). Class (iii): outside name, no refuting instance.
- e8. "Nothing in the window 'prevents' a record: the record is one column in ten billion and the window is two hundred columns long." (L278-280); "the branch establishes that the record's own structure gives no obstruction to look for in the window, because the record is one column mod P and the window is q^2/6 columns" (L331-332). Class (iv): closed on a density/count.
- e9. Verdict "DEAD as a route; two FACTs kept." (L336); "(2) and (5) are the branch's contribution and they are a measurement of the margin, not a route to it. Nothing here bounds the largest twin gap below q'^2, which is what the root needs" (L329-331).
- e10. "Mean break offsets rise ... i.e. like the local twin density and nothing else." (L239-241). Closed by a label (local twin density); class (iii)/(iv).
- e11. The "gears within one column of striking the break" test: "degenerate -- gear 5 scores 100% by construction, because an open column's residue mod 5 is always at distance 1 from a tooth" (L238-239). Closed by an in-document argument (closest class (ii)).
- e12. "Known and not to be re-derived" list (L82-84) and "the letter-value half will be recorded in one line and not re-derived" (L37-38): closed in advance by internal labels.
- e13. The count of gears at maximum: "the COUNT is unremarkable and the IDENTITY of the maximal gears is the content" (L264-265), on the 20,000-vector control.

## f. LOOSE ENDS

- f1. Coverage-maximality FACT: "a mechanism for the known position fact 5e ... and it extends the same statement to gear 7 and gear 11" (L320-324). Kept; no next step named.
- f2. The factor-two-per-rung filling deficit (L318-319): reported, nothing later in the document picks it up.
- f3. `L*` past the known-F range (q = 401..1801) "moves in long plateaus" (L224-226): reported only.
- f4. "the frames are only known to m31" (L364).
- f5. "Nothing here bounds the largest twin gap below q'^2, which is what the root needs" (L330-331).
- f6. P5b pre-registered the (5, 7)-only test "at every rung up to q = 5000" (L60-61); the setup says the window test "runs at every prime rung q = 11 .. 1999" (L107). The difference is not commented on.
- f7. P6's first alternative, "one middle gear carries more than half the breaks" (L62-63): the scorecard and section 5 report instead a "gear within one column" test and call it degenerate (L78, L238-239); no per-middle-gear share of breaks is given.
- f8. m31's two free gears (29 and 31, "two apiece", L275) - no follow-up on why the top two.

## g. CONSTRUCTION ARGUMENTS

- g1. The theory: "the frame decides *where* a record can sit and the filling decides *whether* it does" (L15-16). Stopped at: "It does not survive one more rung. At m29 the record is unique up to mirror ... So the 'frame of three gears' is not a structure of the machine; it is what a record set of twenty members looks like when only three gears have enough teeth to constrain twenty starts." (L131-137).
- g2. "the completions are the record stretches themselves: a blocked run of F-1 columns cannot be extended, so every completion is flanked by openings" (L169-171). Complete as stated.
- g3. Window vacuity: "about q^2/6 columns; a (5, 7, top) frame repeats every 35q columns; so the expected number of frame columns in a window is q/210, and a window holds one only from q of order 210 upward" (L196-199). Stops the exact test.
- g4. Top gears below maximum: "The top one or two gears are always BELOW their maximum, because what the record needs from them is not bulk but the two or three offsets nobody else covers; putting them at maximum coverage would move their teeth onto columns gear 5 already has. That is the size-graded form of L4's sole-striker requirement" (L285-288). Stopped at the identification with L4 and with "the top gear wastes 99% of its hits" (L288-290).
- g5. Covering harder than independent: "the gears' strikes are two teeth 2u' apart with period g, and inside a stretch of length under 2g a gear can place at most two or three strikes, at a spacing it does not choose" (L296-298). Stopped there; the 115x is measured, not derived.
- g6. Rarity as full-modulus CRT: "From m23 on it is a single residue class modulo the whole period, up to the mirror ... The record's rarity is therefore a CRT statement of full modulus ... Nothing in the window 'prevents' a record" (L271-280). Stopped at the density count.
- g7. No padding letter "because the record is shorter than 2q at all eight" (L162-163).
- g8. Degenerate test: "gear 5 scores 100% by construction, because an open column's residue mod 5 is always at distance 1 from a tooth" (L238-239).
- g9. P3's pre-registered doubt: "the top gear strikes the m19 record once, so its phase has many places to be" (L41-42).
- g10. `L*` "moves in long plateaus, changing only when a new maximal twin gap is passed, while F grows at every rung" (L225-226).

---

# 4. research/proof/recursive_walk.md (lines 1-311 read)

The file holds six dated blocks: "The recursive walk, as parts" (L1-167, 2026-09-14), "The primorial descent, as parts" (L169-224, 2026-09-14), "The settle walk: piece 1, the walk is in the window" (L226-243, 2026-09-16), "The settle walk: piece 2, the residues" (L245-258), "The settle walk: piece 2, the free regime" (L260-292), "The walk's theorem, with its one hypothesis named" (L294-311).

## a. OBJECTS

- a1. Origin: "The home pair (-1, 1): column 0, open to every gear" (L11).
- a2. Levels: "Bounds b_0 = q, b_1 = floor sqrt q, b_2 = floor sqrt b_1, ... while b_k >= 5" (L15); later level rule "levels continue while b_k >= 11" (L81).
- a3. Base and gears of a level: "base_k = the lowest gears with product at most b_k / 2, always holding 2 and 3 (product P_k, 6 | P_k), and gears_k = the primes in (b_{k+1}, b_k] outside base_k, taken descending" (L16-18).
- a4. One level's spiral: "From the previous landing n, one flip per gear g of the level about the mirror {base_k, g}, first flip up, alternating. Each flip moves the column by 2 P_k g in its direction." (L23-24); `A_k` "the alternating sum of the level's gears" (L25).
- a5. Landings: "E_1 = -1 + sum over levels j >= 1 of 2 P_j A_j" (L38); "E_0 = E_1 + 2 P_0 A_0 (gears above sqrt q)" (L39).
- a6. The final flip: "From a landing E, one flip about {3, h}, h a gear, landing (E + 6h, E + 6h + 2) (or E - 6h)" (L45).
- a7. Target zone: "The machine's window (q, q^2]; one level down, the sub-machine's window (b_1, b_1^2]" (L59).
- a8. Rows over the columns of h: "Row g paints the columns of h in two classes, a_g = -E_1 6^{-1} and b_g = -(E_1 + 2) 6^{-1} modulo g" (L107-108); the stretch (q, 7q] (L100).
- a9. The pattern "(h, E_1 + 6h, E_1 + 6h + 2) in place of (n, n + 2)" (L119-120).
- a10. Locating flip: "Candidates n = E + 2kMd, h'' every gear of the sub-machine from 5; accepted when n is a gear of q in range and E + 6n a twin" (L140-141).
- a11. Two chained flips: "n = E_1 + 6 d1 h1 + 6 d2 h2" with mirrors {3, h}, or {2, 3, h} with 12h steps (L157-158).
- a12. Primorial descent, up flip: "Mirror = every gear of the machine, size q#; one period; landing (2 q# - 1, 2 q# + 1)" (L182).
- a13. Primorial descent, down flips: "Mirror = the partial primorial q#/q, then q#/(q q'), ..., each a real primorial axis, k_i periods each, direction down. Landing after the list: -1 + 2 (q# - sum k_i P_i)"; "The descent stops at P_s, the first primorial above q/2"; "the landing is 2 t P_s - 1 for an integer t" (L188-192).
- a14. The t-line and stripes: "A gear g above the base strikes the left member iff 2 P_s t = 1 (mod g), the right iff 2 P_s t = -1 ...: two teeth per gear, t_0 and -t_0 ..., gap between them P_s^{-1} mod g" (L200-203); "One drawing per primorial P_s serves every machine 2 P_prev <= q < 2 P_s" (L207-208); "the first gap of the stripes" (L213).
- a15. The settle walk: "the full-memory settle walk (descending, K = 15, flex rule, no repairs)"; a step's moves are "the thirty (fifteen periods, up and down, inside the range)"; "The walk takes the move with the fewest gears on a tooth" (L247-252). Keeping move: one "that keeps every visited gear off its teeth" (L249-250).
- a16. Free regime: "the mirror shrunk to {2, 3, g} at every step (5 and 7 visited as gears) and forty periods each way" (L263); "the eighty spaced columns L +- 12 g k" (L266); "the free regime (the top i gears all above 2i)" (L285).
- a17. `cand c s k = c + s k` ("the candidate columns of a step (s = 2 g columns for the mirror {2, 3, g}, either sign)") and `StepOpen G c s K P`: "some candidate within K periods is a column of the window (1 <= m, 6m + 1 < P^2) that no gear of G strikes" (L297-300).

## b. EXACT LAWS (with stated status)

- b1. `home_open` (MirrorWalk.lean): the home pair is open to every gear. Kernel (L11, L178).
- b2. "Exact: base_{k+1} is contained in base_k, so P_{k+1} | P_k" (L19).
- b3. `spiralP_eq` (MirrorWalkLevels.lean, round 53): "the landing is n + 2 P_k A_k". Proved (L25-26).
- b4. `spiralP_modEq`: "the landing is congruent to n modulo P_k". Proved (L27).
- b5. `spiralP_left_member`: "a left member lands on a left member, since 6 | P_k". Proved (L28).
- b6. `spiralP_le` (from `altSum_le_head`): "the landing is at most n + 2 P_k g_1". Proved (L31-32).
- b7. "Deepest level (base {2, 3}, gears {5} or {5, 7}): landing 59 or 23. Exact, both twins." (L36).
- b8. E_1 "in the sub-window (sqrt q, q] at 288 of 294 machines to 2000; itself a twin at 99 of 294 (measured)" (L37-38).
- b9. E_0 "in the window at 299 of 299, itself a twin at 25 (measured). E_0 = E_1 (mod P_0)" (L39-40).
- b10. `strikes_landing_iff`, `final_step_twin`, `own_landing_iff` (MirrorWalkFinal.lean). Proved (L46-48).
- b11. `final_flip_below_square` ("from E <= q with h <= q the landing stays below q^2 once q >= 8"), `final_flip_above_q` ("it enters the window iff 6h > q - E"). Proved (L49-50).
- b12. Measured final flip: "from E_1 directly with h above sqrt q: a passing h at all 294 machines with a sub-machine"; "From E_0 with h above sqrt q: all 299 machines"; "From E_1 with a sub-machine gear h at most sqrt q, landing in the sub-machine's window: 292 of 294 (the two failures have b_1 = 5 ...)" (L51-55).
- b13. With the level rule b_k >= 11, machines 11 to 2000: "top-level final flip passes at all 299; of the 273 machines with a sub-machine, E_1 lies in the sub-window at 273, is itself a twin at 113, the final step one level down ... passes at 273, and the direct final flip from E_1 with h above sqrt q passes at 273. No failure of any part at any machine tested." Measured (L84-88).
- b14. Fields reading at q = 499 (E_1 = 71): painted h listed with row and field id; "9 of 87 pass"; q = 1999 (E_1 = 239): "16 pass" (L89-95).
- b15. "The landings E_1 + 6h are at most 7q, in the first stretch of the window, where the products:j orders are 2 and 3 only and the painting rows are the small gears 5, 7, 11, 13" (L96-98).
- b16. "A composite member of a landing at most 7q has its smallest gear at most sqrt(7q) ... Larger rows appear only as the cofactor of a smaller row's kill (the lower:g reading), never as the first painter." (L103-106).
- b17. "the final flip from E_1 is exactly: a gear h in ((q - E_1)/6, q] standing in none of the two classes of any row up to sqrt(7q)" (L115-116).
- b18. Pattern one level down: "a valid h for q located at 25 of 273 machines" (L126-127); sub-machine as locator "135 of 273; with the mirror {2, 3, h''} ... 232 of 273" (L129-130). Measured.
- b19. Wider mirrors: "{3, h''} k = 1: 135; k = 1..3: 242. {2, 3, h''} k = 1: 232; k = 1..3: 254. ... {base_0, h''} (P_0 = 210): 0 ... Any of these: 264 of 273; the nine failures are 127, 131, 137, 139, 149, 151, 157, 163, 167"; "From E_0 ...: 0 for every mirror" (L142-147). Measured.
- b20. Two chained flips: {3, h}: "264 of 273, the failures again 127 to 167. With {2, 3, h} (12h steps): 263, failures 367 to 421 instead. Either family: 273 of 273"; "From the deeper landing E_2: none exists below q = 14641"; "From E_1 with the top machine's three smallest high gears as h'', k up to 3: 63" (L157-161). Measured.
- b21. Kernel MirrorWalkDescent.lean ("round 54, built, 0 sorries, standard axioms"): `descent_open_base`, `descentEnd_eq`, `descentEnd_form`, `descent_in_window`, `descent_strikes_iff`, `descent_teeth_symmetric`, `descent_reflect`, `descent_gap`, `descent_gap_one` (L173-203).
- b22. "every t in the window's range is reachable (exact: choose the k_i greedily)" (L192-193).
- b23. Primorial descent, measured: "A twin among the landings at all 299 machines 11 to 2000" (L212).
- b24. "The first gap of the stripes at t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 for P_s = 5# to 37#, against reaches at the smallest machine of 2, 8, 38, 355, 3534, 53740, ..." (L213-214). Measured.
- b25. "Below the first gap every painter is a gear whose tooth sits exactly at t, a prime factor of 2 t P_s +- 1 above the base; no periodic tooth reaches before the first gap at any primorial to 31#" (L215-217). Measured.
- b26. Kernel MirrorWalkInWindow.lean ("round 56, built, 0 sorries, standard axioms"): `in_range_move`, `window_move`, `base_fits`, `stays_in_range` (L229-240).
- b27. Settle defects: "on 210 machines to 3947. At 27 machines some step has NO move among the thirty ... that keeps every visited gear off its teeth: q = 11, 13, 17, 23, 61, 67, 73, 79, 83, 89, 127, then 431 (7 such steps), 443, 461 (8), 479, 499 (6), 521, 547, 569, ..."; "the landing is a twin at all but the three smallest of those machines" (L248-253). Measured.
- b28. Free regime, measured: "the walk never lacks a keeping move at any step of any machine 29 to 2000, and every landing is a twin (294 machines)" (L264-265).
- b29. Kernel MirrorWalkSettleFree.lean ("round 57, built, 0 sorries, standard axioms"): `strikes_iff_offA`, `resA_card_le`, `keeping_move_free` ("if every gear of G exceeds 2 |G| (and is coprime to s), some k at most 2 |G| gives a candidate open to every gear of G") (L269-276).
- b30. Coverage of the free regime: "q = 101: 15 of 24 steps (down to gear 37); 499: 64 of 93 (to 131); 997: 117 of 166 (to 239); 1999: 219 of 301 (to 439); 4999: 501 of 667 (to 1009); 9973: 940 of 1227 (to 1889). About three quarters of the steps are proved" (L285-288).
- b31. Kernel MirrorWalkConditional.lean ("round 58, built, 0 sorries, standard axioms"): `walk_twin_of_stepOpen`: "with G holding every prime from 5 below P, StepOpen gives a twin prime pair inside the window" (L296-302).
- b32. "StepOpen at the last step: measured at every machine to 2000, margin four to fourteen of eighty candidates; not proved" (L307-308).

## c. UNEXPLAINED REGULARITIES

- c1. The final flip's h exists at every machine tested: 294 of 294 / 299 of 299 (L51-53), 273 of 273 under the level rule (L87, L134). No mechanism: "Part 5, existence ... Not proved" (L65-68).
- c2. E_1 lies in the sub-window at 273 of 273 (L85); itself a twin at 99 of 294 / 113 of 273; E_0 itself a twin at 25 of 299 (L38, L40, L86).
- c3. Two-flip locating walk works at 273 of 273 "but the mirror family that works differs by machine" (L164-165).
- c4. Failure clusters: the nine failures 127..167 "where the sub-machine is {5, 7, 11} over {2, 3}" (L144-145); with {2, 3, h} "failures 367 to 421 instead" (L158-159). The second cluster has no stated reason.
- c5. Primorial descent: a twin among the landings at all 299 machines (L212).
- c6. First gap of the stripes at t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 against reaches 2, 8, 38, 355, 3534, 53740 (L213-214).
- c7. "no periodic tooth reaches before the first gap at any primorial to 31#" (L216-217).
- c8. The settle walk "succeeds by recovering, not by never failing" - one or two gears left on a tooth and "later steps re-settle them; the landing is a twin at all but the three smallest of those machines" (L251-255).
- c9. Free regime: never lacks a keeping move at any step of any machine 29 to 2000 (294 machines), including the unproved tail "with eighty candidates against up to three hundred visited gears: far beyond what the free-regime count gives ... which means the struck classes overlap heavily there" (L289-292).
- c10. StepOpen margin "four to fourteen of eighty candidates" at every machine to 2000 (L307-308).
- c11. Pass counts of the final flip: 9 of 87 gears at q = 499, 16 at q = 1999 (L93-95).

## d. OWNER'S WORDS

- d1. Section heading: "Wider mirrors for the locating flip (owner: keep going; 2026-09-14, later)" (L138). Followed through: pattern_one_down3 (264 of 273, L144) and then two chained flips (273 of 273 with either family, L159). Result: "a two-flip walk from the sub-machine's landing with small mirrors finds the final flip's gear at every machine to 2000, but the mirror family that works differs by machine; no single rule." (L164-166).
- d2. "2026-09-14, owner's construction: a walk that carries every residue from an open pair (the primorial does) and still converges in the window: flip on the machine's primorial, then flip back on partial primorials." (L171-173). Followed through: written as parts with kernel MirrorWalkDescent.lean (L173-174); measured "A twin among the landings at all 299 machines 11 to 2000" (L212). What happened: left open as "That the stripes of P_s have a gap at some t at most (q^2 - 1)/(2 P_s)" (L221).
- d3. "Owner: one piece at a time; the walk needs to be proven in the window." (L228). Followed through: piece 1 proved in kernel MirrorWalkInWindow.lean, round 56 (L229-240). Piece 2 (residues): the one-step local lemma measured false at 27 machines (L248-255); in the free regime `keeping_move_free` proved for "About three quarters of the steps" (L287-288); the tail and `StepOpen` at the last step "not proved" (L307-308).

## e. CLOSINGS

- e1. "The pattern one level down, by the same walk: tested, does not close" (L122) - class (i): "a valid h for q located at 25 of 273 machines (q = 997: E_m = 2399 > q, no candidate at all)" (L126-127).
- e2. The sub-machine as locator: "fails cluster at the small machines 127 to 233 where the sub-machine has few gears. Not a closing rule." (L132-133) - class (i): 135 of 273, 232 of 273.
- e3. A single mirror rule for the locating flip: "no single mirror rule covers every machine, and the failures are the machines whose sub-machine has three gears" (L151-152) - class (i): nine failures 127..167 (L144-145).
- e4. `{base_0, h''}` mirror: "0, the reach overshoots q" (L143-144); "From E_0 ...: 0 for every mirror, since n = E_0 + ... exceeds q" (L146-147) - closed by an in-document arithmetic reason (closest class (ii)).
- e5. A fixed rule for the two-flip walk: "no single rule. The same shape as the network result of 2026-09-13: short walks exist, a fixed rule does not appear." (L165-167) - class (i) (failures 127..167 for one family, 367..421 for the other, L158-159) plus an appeal to an earlier result.
- e6. The deeper landing E_2: "none exists below q = 14641 (needs sqrt q at least 121)" (L160) - out of the tested range; class (v) with a range reason.
- e7. Levels at b = 7 and b = 5 removed by the level rule: "at b = 7 the window (7, 49] is shorter than 6 * 5 from the landing 23, at b = 5 the level over the single gear 5 overshoots" (L82-83) - in-document arithmetic reason (closest class (ii)).
- e8. The one-step lemma of piece 2: "the local lemma 'from a settled column, one of the thirty spaced columns is settled' is false as stated" (L254-255) - class (i): 27 machines listed, e.g. "431 (7 such steps)" (L249-251).
- e9. "Piece 2 cannot be a one-step lemma; it is the statement that the walk's final column is off every gear's teeth, which is the twin statement for the walk's own family." (L255-257) - class (iii). (The next block reopens it: "the missing keeping moves were the affordability wall", L262.)
- e10. The free-regime tail: "there the eighty candidates span several periods of the small gears, each of which strikes more than two, and the count of struck classes alone no longer leaves a free candidate. That tail is where the measured walk still succeeds and the proof does not reach: the twin statement's own territory" (L280-283); "that overlap is the joint behaviour the twin statement asserts" (L292) - class (iii), reached where a count (class (iv)) runs out.
- e11. "StepOpen is the window statement restricted to one arithmetic progression of modulus 84 (or 60 for a {2,3,5} step): the whole construction is a reduction of the window statement to that." (L310-311) - class (iii).
- e12. Primorial descent: "it is the window statement restricted to the columns open to the base, and the descent proves that every such column is reached" (L223-224) - class (iii).
- e13. Recursive walk: "the final flip is the window statement of the machine of size about 2.6 sqrt q, with the pattern (h, E_1 + 6h, E_1 + 6h + 2) in place of (n, n + 2)" (L118-120); "The same statement one level down is the sub-machine's window statement ... Not proved. No counting." (L66-68) - class (iii).
- e14. "From E_1 with the top machine's three smallest high gears as h'', k up to 3: 63." (L161) - reported with no further line; class (v).

## f. LOOSE ENDS

- f1. "Part 5, existence: that from the level landing some gear h of the level above gives a landing no gear strikes. ... Not proved." (L65-68).
- f2. "no walk of the level below locates it by a fixed rule yet. The open item is unchanged in content: existence of a gear h in ((q - E_1)/6, q] outside the two classes of every row up to sqrt(7q)." (L134-136).
- f3. Which mirror family works at which machine (L164-166): not characterised.
- f4. The deeper landing E_2 for q >= 14641 (L160): not tested.
- f5. Primorial descent: "That the stripes of P_s have a gap at some t at most (q^2 - 1)/(2 P_s)" (L221-222). Open.
- f6. The first-gap values and "no periodic tooth reaches before the first gap" (L213-217): measured, nothing later in the file picks them up.
- f7. Piece 1: "What the piece does not cover: the gears g with 2g + 3 > q (the top few, visited first from home, where the column is low and the up move fits anyway)" (L241-242) - the parenthesis is the only treatment.
- f8. "the remaining quarter, the gears below roughly q / 4.5 down to 5, is the unproved tail" (L288-289).
- f9. "the struck classes overlap heavily there; that overlap is the joint behaviour the twin statement asserts" (L291-292) - the overlap in the tail is named, not measured or worked.
- f10. "StepOpen at the last step: ... not proved" (L307-308).
- f11. E_0: "the machine's base gears 5, 7 do NOT see column h at the final flip here (E_0 is not -1 mod P_0); the walk passes without that" (L40-41) - noted, not followed.

## g. CONSTRUCTION ARGUMENTS

- g1. "a left member lands on a left member, since 6 | P_k ... This is why 2 and 3 must sit in every level's base: without 3 in the deepest base the landings came out as right members and no final flip passed (measured ...)" (L28-30). Proved (`spiralP_left_member`).
- g2. "The base gears of the machine no longer need E = -1 mod P_0; the alignment needed is only E = 5 mod 6, carried by 2 and 3 at every level (proved)." (L76-77).
- g3. "The landings are low: E_1 <= q, so the final flip's landing E_1 + 6h sits in the first sixth of the window's length and the flip enters the window iff 6h > q - E_1 (proved)." (L74-75).
- g4. Final flip: "gear g strikes the landing iff 6h = -E or -(E + 2) mod g ...; a landing every gear up to q misses, below q^2, is a twin prime pair" (L46-48). Stopped at: "Part 5, existence ... Not proved. No counting." (L65-68).
- g5. Level rule: "a level needs a window long enough for a flip of 6h with h a gear of the level above: at b = 7 the window (7, 49] is shorter than 6 * 5 from the landing 23, at b = 5 the level over the single gear 5 overshoots" (L81-83).
- g6. Rows of the stretch: "A composite member of a landing at most 7q has its smallest gear at most sqrt(7q) ... The rows that decide a column are therefore the gears up to sqrt(7q)" (L103-105), giving "Three conditions on h per row g of the sub-machine (h itself not 0 mod g, since h is a gear; h not a_g; h not b_g), two per row between sqrt q and sqrt(7q)" (L116-118). Stopped at: "the final flip is the window statement of the machine of size about 2.6 sqrt q" (L118-119).
- g7. The recursion: "The same statement one level down is the sub-machine's window statement, reached by the same walk, which is where the recursion would close if the final flip's existence were proved from the parts." (L66-68). Stopped at: "tested, does not close" (L122) and "no walk of the level below locates it by a fixed rule yet" (L135).
- g8. "a locating flip has to start from a landing at most q" because from E_0 "n = E_0 + ... exceeds q" (L146-147).
- g9. Primorial descent: the up flip "Carries every residue: open to every gear of the machine" (L182-183); "Every P_i and q# are multiples of P_s, so the landing is 2 t P_s - 1 for an integer t" (L191-192); "the residues of the base are carried from home to the landing by construction" (L197-198); teeth "Fixed by g and P_s alone" (L203). Stopped at: "What is open - That the stripes of P_s have a gap at some t ... No landing, no E, no walk-dependent residue is in this statement" (L221-223).
- g10. Piece 1: "if the mirror fits (4 P g <= q^2 - 2) then one period up or one period down stays in [0, q^2 - 2]" and `window_move`: "the walk can always end inside the window" (L230-235). Stopped at: "the residue condition, which is the next piece" (L242-243).
- g11. Piece 2: "the walk succeeds by recovering, not by never failing. Piece 2 cannot be a one-step lemma" (L255-256).
- g12. Free regime: "each gear strikes at most two of 2|G| + 1 consecutive candidates because its period exceeds their span" (L275-276). Stopped at: "Not covered: the later steps, where the small gears enter and the visited set's size exceeds the smallest gear's half; there the eighty candidates span several periods of the small gears, each of which strikes more than two, and the count of struck classes alone no longer leaves a free candidate." (L279-282).
- g13. The walk's theorem as one implication: "[the walk stays in the window: proved, round 56] + [every step of the free prefix has a keeping move: proved, round 57, a fraction ln q / (ln q + 2) of the steps] + [StepOpen at the last step: measured ...; not proved] => a twin prime pair in (q, q^2]" (L303-309). Stopped at the StepOpen hypothesis (L307-308).

---

# 5. research/proof/rich_half.md (lines 1-665 read)

Title (L1): "Node R4.c.ii - THE RICH HALF OF THE RECORD". Parent: the unstick pass `dead_branches_reopened_3.md`, section "The engine's skip half" (L3-4). Verdict line L604-605.

## a. OBJECTS

- a1. ENGINE ("Vocabulary (owner's, canonical)"): "the primes up to `q` in the anchored column coordinate (column `k = (6k - 1, 6k + 1)`; gear `g` strikes `k` iff `k = +-u_g mod g`, `u_g = 6^-1 mod g`)" (L16-17).
- a2. The ladder `M -> M + q'`; letters "`a = 2u mod q'` reduced to `min(d, q' - d)`, `b = q' - a`; the skip half (letters `2q'`, `a + q'`, `b + q'`)" (L18-19).
- a3. The PULLBACK `M^(q')`: "the machine with the same gears and separations `2 u_g q'^-1 mod g`, whose openings in `n` consecutive multipliers are what a word of `M + q'` along the new gear's tooth progression sees" (L19-21); exactly: "the multiplier `m` is OPEN iff the column `x_0 + s_j + m q'` is open in `M`; gear `g` forbids the two residues `m = (+-u_g - x_0 - s_j) q'^-1 mod g`" (L32-35).
- a4. Twisted arc `a'_g = min(s'_g, g - s'_g)` (L35); "`a'_g = min(+-(3 q')^{-1} mod g)`" (L232).
- a5. `Omega^full(n)`: "the most openings of the pullback of `M` in `n` consecutive multipliers (slots `0, q', 2q', ..., (n-1) q'`) over all translates `x_0 mod P(M)`" = "the largest subset `O` of the `n` slots such that every gear `g` has a phase avoiding `O`" (L38-41); the corridor value `Omega_{5,7}(n; q' mod 35)` "is the same object with gears 5 and 7 only" (L45-46).
- a6. The joint two-class value `Omega^(2)(T; q', s)` = "the largest feasible subset of the slot set `{m q' : 0 <= m <= T} u {s + m q' : 0 <= m <= T_1}`" (L47-49).
- a7. The record's windows: fusion `(f_L, w_1, ..., w_L, f_R)`; class-`j` window `W_j`, `n_j = |W_j|`; `Omega_slots` "the largest feasible subset of the slot set `W_0 u W_1`"; "The **deficit** is `Omega_slots - (L + 1)`; the **rank** of the record's translate is the fraction of the `P(M)` translates whose opening count on those slots is `>= L + 1`" (L50-60).
- a8. Collision deficit `c(g, h; L) = max_g(L) + max_h(L) - joint_max(g, h; L)` with the twisted separations (L61-62).
- a9. `min_g(n)` "the fewest of `n` consecutive multipliers gear `g` must strike", `joint_min`, and the coincidence `k(g, h; n) = min_g(n) + min_h(n) - joint_min(g, h; n) >= 0` (L63-65).
- a10. Stacking deficit `D(n) = (n - Omega^full(n)) - max_g min_g(n) >= 0`: "zero iff every gear's forced strikes can be stacked on the strikes of the most-constrained gear" (L65-67); the pair's own `D_{5,7}(n) = joint_min(5, 7; n) - max(min_5, min_7)` (L515).
- a11. `T = floor((F(M+q') - 2)/q')`; per-class cap `2 Omega^full(T+1) - 1`; joint cap `max_s Omega^(2)(T; q', s) - 1`; E3's `CC` (L276-278).
- a12. The prefix chain `Omega_{5}, Omega_{5,7}, Omega_{5,7,11}, Omega_{5..13}, ...` (L242-243).
- a13. Argmax set and admissible phases per gear (the start class) (L541-542).

## b. EXACT LAWS (with stated status)

- b1. Only the gears `g <= 2n` bite: argued in 0.1 (L41-44); measured "at 180 of 180 `(n, rung)` cells" (L238-239).
- b2. "Gears 13 and above lower nothing. The prefix chain ... is constant from gear 11 on at 180 of 180 cells. To `n = 20` the pullback's rich function is `Omega_{5,7,11}(n; q' mod 385)`." Measured (L242-244).
- b3. "Gear 11 lowers the corridor value at six rungs, never by more than 2: first at `n_0 = 11, 19, 15, 17, 20, 10` at m23, m29, m37, m41, m47, m53, and not at all to `n = 20` at m19, m31, m43." Measured (L245-247).
- b4. "The argmax patterns are gear 5's. Every richest window to `n = 20` is a union of runs of three consecutive multipliers on the three open residues mod 5 ..., thinned by 7 and 11" (L251-253). Measured.
- b5. Stacking deficit: "`D(n) = 0` for `n <= 6` at 9 of 9 rungs and first becomes positive at `n = 7` (m29, m41, m47, m53), `n = 11` (m19, m23, m31, m43) or `n = 12` (m37); by `n = 20` it is 3 at every rung. Its smallest forcing subset is the pair `{5, 7}` at 96 of 101 positive cells" (L254-258). Measured.
- b6. Per-class cap at `T = 2`: "`2 Omega_5(3) - 1`, which is **3 if `q' = +-1 (mod 5)`** ... and **5 if `q' = +-2 (mod 5)`**"; "E2's per-class form with its true modulus, 5 and not 35" (L294-300). Slack `1, 2, 0, 2, 1, 3, 3, 1, 0`, tight at m29 and m53 only (L293-294).
- b7. "The joint two-class form reproduces E3 exactly at 9 of 9 rungs, `3, 2, 3, 4, 3, 3, 3, 5, 3`, and gears `>= 11` change none of the nine values" (L301-302). Measured.
- b8. Cap tables for `T = 1..9` (L314-325): "Every form is linear in `T = F(M+q')/q'`; the pullback with all gears changes the constant, not the shape" (L329-330).
- b9. Record-translate table, 7 rungs: deficits `0, 0 | 1, 0 | 0 | 1 | 1, 1 | 2 | 0` at 13->17 .. 37->41 with ranks and exact translate counts (L342-363).
- b10. "`n_j <= 3` at every fusion" (14 of 14) (L144, L372).
- b11. "The deficit is always a struck tooth slot inside a flank, and gear 5 is among its strikers wherever the position is known to 29 -> 31" (L374-379); at 31->37 "`x_0 + 37` (the pad slot) is struck by **23 alone**" (L378). Measured.
- b12. E4 (the arc floor, any separations): "Let `g, h >= 5` be two-class gears with any separations ... `c(g, h; L) = 0` for every `3 <= L <= max(a_g, a_h)`, and `c(g, h; 2) = 0` unless exactly one of the arcs is 1." Proved in the document (L448-465), four steps; exhaustive check 0 exceptions in 2,473,871 instances with both arcs `>= 2`, 10,846 exceptions with an arc equal to 1, "all at `L = 2`" (L443-446). Not in the kernel: "belongs in the kernel" (L659-660).
- b13. On the pullbacks the floor's exception count is "`(number of arc-1 gears) x (number of other gears)` at 9 of 9 rungs"; real-teeth control 0 exceptions (L437-439).
- b14. Shared-arc law (file 21 Theorem 2): "proved for any separation; on the pullbacks it holds at every shared-arc pair (0 exceptions in 44 pairs)" (L476-477).
- b15. Shared twisted arc condition: "`3 q' a = +-1 (mod g)` and `(mod h)` together, so `gh` divides `(3 q' a)^2 - 1`" (L478-479). Twin pairs share a twisted arc at 5 of 9 rungs (L485-486).
- b16. E5 (the coincidence law): "For any two gears with any separations, `k(g, h; n + gh) = k(g, h; n) + 4`, and `joint_min(g, h; n + gh) = joint_min(g, h; n) + 2g + 2h - 4`." Proved in the document by file 21's Theorem 1 argument (L497-502); "0 violations in 47,603 instances" (L503-504).
- b17. `D_{5,7}(n)` agrees with `D(n)` at 20, 10, 18, 20, 14, 16, 20, 19, 15 of 20 lengths at m19..m53 (L518-528).
- b18. Start class: argmax fixes "a residue SET of density 1 to 2 %"; "Exception count for 'the record's start lies in the argmax classes': 3 of 7 rungs" (L551-552, L563-564).
- b19. Record occurrences per period: "13 -> 17 has 20 record stretches per period, 17 -> 19 has 20, 19 -> 23 has 4, 23 -> 29 has 2, 29 -> 31 has 4, 31 -> 37 has 2" (L355-357).
- b20. The 37->41 record slot set: "`Omega_slots = 3`, attained by exactly two subsets, `{0, 41, 55}` (the record's own openings) and `{0, 14, 55}`" (L410-412).
- b21. The onset of coincidence: the working assumption "fails at 5, 3, 11, 6, 11, 4, 1, 10, 7 pairs per rung" - "A measured fact; no law." (L506-511).
- b22. Instrument gates (L171-179), including "`(5, 6, 7)` at 13 -> 17 which the witness list omitted" (L174).
- b23. Twisted separation: "the twisted separation is `(3q')^{-1} mod g` because `2 u_g = 3^{-1} mod g`" (L232-233).

## c. UNEXPLAINED REGULARITIES

- c1. "The three rungs with no drop are exactly the three with `a'_5 = a'_7 = 1` (`q' = +-2 mod 5` and `q' = 2, 5 mod 7`: 23, 37, 47), 3 of 3 against 0 of 6; a correlation on nine rungs, not a law" (L247-249). Filed under "Measurement with no structural content" (L649-651).
- c2. Gears 13..37 lower nothing at 180 of 180 cells (L242-244). A mechanism paragraph is given (L260-270) but ends "some phase does it at every cell computed"; "This is a description of the computed tables, not a proof that 13 and above stay silent at larger `n`" (L536-537).
- c3. "the two tight rungs are the two with `q' = +-1 (mod 5)` and `L = 3`" (L298).
- c4. "The record's word is the bare letter `a` alone at the three deficit rungs ... or begins with `a` ..., and contains `b` or the pad at the deficit-0 rungs ... Seven rungs; a reading, not a law." (L391-394).
- c5. Gear 5 among the strikers of the struck flank slot at 4 of 4 known positions to 29->31 (L374-377, L587-588).
- c6. `D(n)` "by `n = 20` it is 3 at every rung" (L255-256).
- c7. The forcing subset is `{5, 7}` at 96 of 101 positive cells (L256-258).
- c8. Joint cap "grows like `T` (about one letter per unit of `T`, against `(6/7) x 2` per class)" (L327-328).
- c9. "the fraction of translates at the maximum is 1.6 %, 0.63 %, 1.2 %, 0.07 %, 1.1 % ... while the record occurs 1 or 2 times per period" (L403-405).
- c10. The pullback floor exceptions equal `(arc-1 gears) x (other gears)` at 9 of 9 rungs (L437-438) - explained by E4 step (iv) (L462-464); listed here because the document states the count first as a measurement.
- c11. The onset of coincidence being later than "both forced" at 1 to 11 pairs per rung (L506-508): one instance explained, "no law" (L511).

## d. OWNER'S WORDS

- d1. "Vocabulary (owner's, canonical). ENGINE = ...; the PULLBACK ...; `Omega(n)` = the rich-interval function ..." (L16-23). Used throughout.
- d2. "From the unstick file (the owner's brief; adopted as the scorecard)" (L88): "**P1.** `Omega^full(n) < Omega_{5,7}(n)` (the corridor value) first at some `n_0(q') <= 12` at every rung m19..m53, decided by the gears 11..23 whose pullback arcs exceed `n_0/2`." (L90-91). Tested; "**REFUTED** - `n_0 = -, 11, 19, -, 15, 17, -, 20, 10` at m19..m53 ...; the deciding gear is **11 at every drop**, gears 13..37 lower no value at any rung" (L140).
- d3. Same source: "**P2.** The sharpened cap `L + 1 <= 2 Omega^full(T + 1)` is tight at `>= 5` of 9 corpus rungs." (L93-94). Tested; "**REFUTED** - tight at 2 of 9 (m29, m53) in both the per-class and the joint form" (L141).
- d4. Same source: "**P3.** The record stretch sits at a richest translate (`L + 1 = Omega_slots`) at every rung from m23 on." (L95-96). Tested; "**REFUTED at 3 of 4** - deficit 1, 1, 2 at 23 -> 29, 29 -> 31, 31 -> 37; deficit 0 at 37 -> 41" (L142).

(The author's own predictions P4-P8 are marked "My own, written before computing", L98.)

## e. CLOSINGS

- e1. "all gears sharpen E2 on the corpus" - dies at "every corpus rung": "`T + 1 <= 3 < 7 = 2 x 5 - 3`: only gear 5 bites" (L634). In-document arithmetic (closest class (ii)).
- e2. "the sharpened cap as a law tighter than E3" - class (i): "joint cap = `CC` value for value" at 9 of 9 rungs (L635).
- e3. "records at richest translates (P3)" - class (i): "`(23, 10, 10)`: the slot `x_0 - 19` is struck by 5, 7, 11, 17; deficit 1" (L636).
- e4. "the start class from `Omega`'s argmax" - class (i): "26,208 classes at the maximum for 2 records per period" (L637); "The start class in the pullback's modulus is therefore not computable from `Omega`; thin place 3 of the wall is unchanged in this coordinate" (L561-563).
- e5. "the twin collision `(g+4)/3` on the pullback" - class (i): "m29, m47, m53 - no twin pair shares a twisted arc" (L638).
- e6. "the arc floor as a real-teeth property" - class (ii): "it is a theorem (E4); only arc 1 breaks it" (L639), proof L454-465.
- e7. "the stacking deficit as a pure `(5, 7)` object" - class (i): "m23, `n = 11`: `D = 1`, `D_{5,7} = 0`, forcing subset `{5, 11}`" (L640).
- e8. "the coincidence onset 'at the window's end'" - class (i): "`(7, 13)` at m19: both forced at `n = 10`, first shared strike at `n = 13`" (L641).
- e9. ROOT: "**ROOT, honestly.** `Omega` is a maximum over translates and every cap it yields is linear in `T = F(M + q')/q'` (3.2); the existence of a richest translate is a free-phase (CRT) fact that says nothing about the poorness of the interval around it ... Nothing here bounds `F(M + q')` without a count; the rich half is the record's cap restated in the pullback's coordinate" (L618-623); also "ROOT, exactly as `pad_cap.md` 4.3 said" (L330); pre-declared stop rule "Anything reducing to a bound on `F(M + q')/q'` is stopped in one line and marked ROOT" (L132-133). Class (iii) (label ROOT) together with class (iv) ("without a count").
- e10. "**Root question in disguise.** Any cap on `L` through `Omega` (per class, joint, all gears): linear in `T = F(M+q')/q'`; the record's position as the poorest interval among the richest translates." (L652-654). Class (iii).
- e11. "**Measurement with no structural content.** The rank distributions; the argmax pins; the first-coincidence table; the correlation 'no drop below the corridor iff `a'_5 = a'_7 = 1`' (3 of 3 against 0 of 6, nine rungs)." (L649-651). Closed by that label; no refuting instance (class (iii)/(v)).
- e12. The rank: "The rank is a property of the slot set's size and residues, and it says nothing about the record" (L402-403). Closed on the numbers of L403-405.
- e13. P1 - class (i): `n_0 <= 12` at two rungs only; deciding gear 11, never 13..23 (L249-250).
- e14. P7's `D(n) = 0` to `n = 9` - class (i): "`D(7) = 1` at m29, m41, m47, m53" (L146).
- e15. P8 - class (i): "15.5 % for `(23, 10, 25)` at 29 -> 31" (L147).
- e16. "Not a law" closings on small counts: "a correlation on nine rungs, not a law" (L249); "Not a law in either direction" (L371); "Seven rungs; a reading, not a law" (L394); "A measured fact; no law." (L511).
- e17. Outside-name closings: "`Omega` with two classes per prime is the two-class admissible-tuple function noted in the unstick file (not searched further ...)" (L597-599); "the statement is elementary" (L469-470, L599). Class (iii).
- e18. Section 12 addendum: "Not filled: the 33,263-copy scan of m37 was killed by the session limit of 2026-09-07 before completion" (L665). Class (v) with an operational reason.

## f. LOOSE ENDS

- f1. "(i) Whether gears `>= 13` ever lower `Omega^full(n)` at some `n > 20` (... the computation is `2^n` masks and is cheap to `n = 26`; a proof would be a covering statement about runs of three mod 5 and the teeth of a gear `g` with `a'_g` arbitrary)." (L655-659).
- f2. "(ii) Formalisation: E4 is four elementary steps about residues in an interval and belongs in the kernel beside file 20's Lemma 2; E5 is file 21's Theorem 1 with `max` replaced by `min`." (L659-661).
- f3. Addendum not filled: "`results/positions_37.json` does not exist. The 37 -> 41 record's translate rank stays unmeasured; positions to 31 -> 37 stand." (L665); the table cells "see 4.3" (L353) and "see section 12" (L547) point at it.
- f4. "What would make it a law, exactly. Two things, neither in hand: (a) deficit 0 at every rung (refuted at 3 of 7), and (b) a second condition selecting, among the `~1 %` of translates at the argmax, the one whose surrounding interval is poor" (L559-561).
- f5. The regime `T >= 3` "reached at no corpus rung" (L311): "The gears above 5 first matter at `T = 3`" (L104-105).
- f6. "Which trade wins is decided by the machine's gaps near the teeth (the flank lengths available with the slot struck), not by the pullback" (L386-387). Not followed.
- f7. The correlation "no drop iff `a'_5 = a'_7 = 1`" (L247-249): filed as measurement, not followed.
- f8. The word reading (`a` alone at deficit rungs; `b` or the pad at deficit-0 rungs) (L391-394): "a reading, not a law", not followed.
- f9. The two-class admissible-tuple function: "not searched further" (L598).
- f10. 31->37: the pad slot "struck by **23 alone**" (L378) against gear 5 elsewhere; recorded, not followed.

## g. CONSTRUCTION ARGUMENTS

- g1. Only gears `<= 2n` bite: "A gear `g >= 2n + 1` can always be phased off `n` slots (the complement of `n` residues has `g - n >= n + 1` residues, a cyclic interval long enough to hold any arc `<= (g - 1)/2`), so **only the gears `g <= 2n` of `M` bite**, and `Omega^full(n)` depends on `n` and on `q' mod (gears <= 2n)` alone." (L41-45). Completed; checked 180 of 180.
- g2. Why the large gears are invisible: "A gear `g` in `(n, 2n]` is forced to strike at least one multiplier of the window (`min_g(n) >= 1` iff `n >= g - a'_g`), and a gear `g <= n` at least `2 floor(n/g)`; the union of the strikes of 5 and 7 at their optimum already covers `n - Omega_{5,7}(n) >= 4n/7 - 1` multipliers. A gear with one or two forced strikes has `g` phases to place them and needs only that its teeth land on the struck set; with more than half of the window struck and the teeth at an arbitrary twisted separation, some phase does it at every cell computed." (L260-266). Stopped at: "at every cell computed" (L265-266) and "not a proof that 13 and above stay silent at larger `n`" (L536-537).
- g3. P4: "no gear above 5 bites a window of `<= 3` multipliers (`2n + 1 = 7`)" (L101-102); at `T = 2` "twisted arc 2: the two free residues of three consecutive multipliers are adjacent and cannot hold the teeth" (L295-296). Completed.
- g4. E4's proof, steps (i)-(iv): "(i) A run of `L <= a_h` columns has all its pairwise distances `<= L - 1 < a_h <= h - a_h`, so gear `h`'s two teeth ... cannot both lie in it: `h` strikes at most one column of the run, and it can strike any chosen column (its phase is free) ..." (L454-465). Completed (QED).
- g5. E5's proof: "a window of length `n + gh` is a window of length `n` plus one full period, which carries exactly `|U| = 2g + 2h - 4` marks of the union pattern and `2h`, `2g` marks of the single patterns, whatever the start" (L500-502). Completed (QED).
- g6. The trade-off: "A stretch of length `G` holds about `2G/q'` tooth slots. At a richest translate the word opens `Omega_slots` of them and the flanks are short ... At the other rungs the record takes a long flank that swallows a tooth slot ..., i.e. it trades one opening of the pullback for `f_L` or `f_R` columns of poor interval." (L380-386). Stopped at: "Which trade wins is decided by the machine's gaps near the teeth ..., not by the pullback" (L386-387).
- g7. Twins on the pullback: "the shared arc is `3 a = g -+ 1`, destroyed by the factor `q'^{-1}`" (L638); "the head collision's content ('5 and 7 are twins') does not survive the twist" (L487-488).
- g8. Start class: "the other 26,206 classes at 19 -> 23 open the same three slots and are not records because the interval around them is not poor" (L553-555). Stopped at: "(b) a second condition selecting ... the one whose surrounding interval is poor, which is the record's own definition" (L560-561).
- g9. ROOT argument: "the existence of a richest translate is a free-phase (CRT) fact that says nothing about the poorness of the interval around it, and the record is the poorest interval whose openings are on the teeth, a condition `Omega` does not see" (L619-621).
- g10. Onset of coincidence: "gear 7's two forced strikes (adjacent teeth, arc 1) must sit in the window's middle (`{3,4}, {4,5}, {5,6}`) while gear 13's single forced strike must sit within its arc of an end (`{0,1,2,7,8,9}`)" (L509-511). One instance; "no law".
- g11. P5's pre-registered mechanism: "the richest translate would put an opening of `M` on a tooth slot inside a flank, which shortens the stretch" (L109-110). Outcome: "the mechanism is as predicted" (L144), deficit `>= 1` at 3 of 6 rungs.
- g12. Theory T: "The record of `M + q'` is a two-coordinate object: poorest along the column ... and rich along the new gear's stride" (L78-81). Stopped at the verdict "the record does not sit at the richest translate as a rule" (L604-605).

---

# 6. research/proof/runs_gain_2026-09-26.md (lines 1-393 read)

Title (L1): "RECORD OF RESULTS: range line, kernel batch 4 and two maths lanes (assembled 2026-09-26)". Tags (L3-5): "rechecked" = recomputed by the assembler that day; "lane-checked" = "rests on the lane's own check. I did not recompute it." Several symbols (`StrikesCopy`, `S_Q`, `S_q`, `U−`, `ρ`, `Loss_q`, `Revealed_q`, `a`, `a_p`, `t_p`, `σ_g`, `M`) are used but not defined in this document.

## a. OBJECTS

- a1. `def Acts (g j : ℕ) : Prop := g ^ 2 ≤ 30 * j + 1` (L17).
- a2. Mirror: "mirrorM q = primorial q / 30, mirrorLo q d = (M − d)/2 (this is s), mirrorHi q d = (M + d)/2 (this is s')" (L36).
- a3. "P j = Nat.minFac(900j²−1), the global RangeLine.P from RangeRegion" (L85).
- a4. The copy window of `range_copy_iff`: `j` with `1 ≤ j ∧ q < 30j−1 ∧ 30j+1 ≤ primorial q` (L88); "The window excludes copies at or below q" (L97).
- a5. One-gear N-run: "x + R, with offsets 0 = R[0] < … < R[−1] = r_N, is a one-gear N-run of gear G at machine q iff" the four conditions of formula (1) (L114-118); equivalently "the set of q-survivors inside a stretch [x, x+r] struck by (7..q)+{G}, with survivors at both ends, 1 ≤ x, x + r ≤ M − 1 and G² ≤ 30x + 1" (L159).
- a6. Lane: the copies `x + c + kG`; teeth "{i ≡ 0 or ±t_G (mod G)}" (L115, L120).
- a7. `f(K)` and `K(n)`: "With K = 7a + r, at most f(K) = K − 2a − max(0, r − 5) of any K consecutive same-class teeth escape gear 7. The least K with f(K) ≥ n is K(n) = n + 2⌊(n−1)/5⌋" (L122).
- a8. Consecutive-teeth run (L122-124).
- a9. Ladder objects: `H = h(q+{G}) ≤ h2(G)`; comb `c_g(L) = 2⌊L/g⌋ + min(L mod g, 1) + [L mod g > σ_g]`; least span `τ_g(N) = ⌊(N−1)/2⌋·g + [N even]·σ_g` (L126-130).
- a10. `h2(q)`: "the longest stretch of copies all struck by 7..q" (L164).
- a11. `B_1(q)`: "One gear on consecutive survivors" (L109); values L171, L200.
- a12. Relaxed class vs placed run: "placement: whether the class mod M·G lands in [1, M−1]" (L219); "The relaxed maximum" (L197).
- a13. Band `B = {h prime : ρ < h² < 2ρ} = primes in (Q, Q*], where Q* is the largest prime ≤ √(q#)` (L245).
- a14. `G_q = Gain_q ∩ S_Q = {j ∈ [(M+1)/2, M−1] : gcd(900j²−1, Q#/30) = 1 < gcd(900j²−1, ∏_{h∈B} h)} = (S_Q \ S_{Q*}) ∩ high` (L246-248); `Gain_full` "the same, with the condition imposed only for 7 ≤ p ≤ q" (L250).
- a15. Pair form: `G_q = ⋃_{h∈B, ε=±1} {(hc−ε)/30 : c prime, h ≤ c ≤ (q#−29)/h, c ≡ εh⁻¹ (mod 30), c ≢ 0 and c ≢ 2εh⁻¹ (mod p) for 7 ≤ p ≤ Q}` (L249); d-form `d = (hc−ε)/15 − M` (L251).
- a16. Reflection `R: j ↦ M − j` (L256).
- a17. Tooth cofactor and `κ_g`: "15σ_g = κg ± 1, κ = 1, 2, 4, 7 by g mod 30" (L259, L299).
- a18. Mirror trichotomy cases (a), (b), (c) for the mirror `x` of a `G_q` copy (L330-333).
- a19. Shared-class band gear: a band gear `h` dividing `q# − 2`, with `c + c* = (q#−2)/h` at odd `d ≡ 0 (mod h)` (L313-314).

## b. EXACT LAWS (with stated status)

Kernel (all "sorry: none"; "I did not rebuild any Lean", L13; none of the three is in defaultTargets, L12):

- b1. `distance_law`: `g ∣ (y − x) * (225 * (y − x) ^ 2 − 1)` for two copies struck by prime `g ≥ 7`. RangeActPair.lean; "Built RangeActPair (133s)" (L20, L25).
- b2. `acting_pair_law`: `(StrikesCopy g j ∧ StrikesCopy g (j + D) ∧ Acts g j) ↔ (g ∣ 225 * D ^ 2 − 1 ∧ g ∣ 2 * j + D ∧ g ∣ 900 * j ^ 2 − 1 ∧ Acts g j)` (L21). Reviewer: "faithful"; "g ∣ 900j²−1 is implied by the other two conjuncts, and the backward proof never uses it" (L28-30).
- b3. `acts_mono` (L22).
- b4. RangeMirror.lean, 22 theorems (L39-70): `legs_sum`, `legs_diff` (L52-53); `shared_striker_cases`, `shared_striker` ("g∣Q−2 ∨ g∣Q ∨ g∣Q+2. Any g."), `shared_striker_off`, `strikesCopy_iff_leg`, `shared_striker_copy(_off)`, `shared_striker_above` (L56-61); `height_split : (30s+1)+(30s'+1) = Q+2`, `acts_on_at_most_one (Q+2 < 2g²)` (L64-65); `half_primorial_eq`, `four_leg_product(_nat)` (L68-70). "Built RangeMirror (14s)" (L73).
- b5. RangeWindowForm.lean: `range_copy_iff`, `copy_range_implies_rangeStatement`, `no_copy_blame` (L88-90). "Built RangeWindowForm (12s)" (L93). Scope note: "copy_range_implies_rangeStatement goes one way only, and no_copy_blame does not imply ¬RangeStatement q" (L99).

Maths lane A:

- b6. A1, run characterisation (formula (1)): "At q=37, exactly one run lands in range: 93761988719 + {0,30,41}, gear 41, maximal." Instance rechecked; residue counts lane-checked (L134-137).
- b7. A2, lane rule (formula (2)): "Proved by hand" (L139).
- b8. A3, gear-7 lane law (formula (3)): "an exact extremal statement on residues, not a density"; rechecked "0 mismatches for K ≤ 60 ... K(n) has 0 mismatches for n ≤ 40"; "921 = (K(4) − 1)·307, which is the span of the q=293 run" (L141-144).
- b9. A4, consecutive-teeth cap (formula (4)): "Consecutive-teeth runs have N ≤ 10. N = 10 forces G ≡ ±1 and T ≡ 0 (mod 7). A single gear p alone caps the run at 2(p − 2)." (L124); single-prime caps rechecked "10, 18, 22, 30, 34, 42 for p = 7..23"; scan of primes 53..20000 lane-checked (L146-150).
- b10. A5, ladder (formula (5)): rechecked 0 mismatches for G in {41,43,47,53,59,97,307}, H = 1..2999; `c_g(L)` and `τ_g(N)` match brute force for every prime g < 200 plus 223, 307 (L152-154); "2G + 1 > h2(G) for every G = 13..53, so no gear ≤ 53 carries a 5-run" (L157).
- b11. A6, equivalence; "Without the placement condition the converse is false." Instance q=43, G=53, x' = 6170896952088426, rechecked (L159-162).
- b12. A7, `h2(q)` = "4, 5, 7, 12, 18, 25, 31, 38, 49, 59, 69, 86 at q = 11, 13, …, 53"; "The transfer from Jacobsthal's j(q#) is proved"; unbounded growth "rests on a cited Rankin-type bound"; rechecked q = 11..41; "q = 43, 47, 53 are lane-checked only" (L164-169).
- b13. A8, "B_1(37, 41, 43, 47, 53) = 3, 3, 3, 4, 4"; lower-bound instances rechecked; upper bounds "lane-checked only" (L171-182).
- b14. A9, long runs (q = 89, 97, 101, 137, 293), "Rechecked by raw gcd"; "The q=293 run has 7 elements, so no bound B_1(q) ≤ c with c ≤ 6 holds for all q" (L184-193).
- b15. A10: "h(43+{53}) = 66, and τ_53(4) + 1 = 61 ≤ 66, so the ladder does not exclude a 4-run of gear 53 at q=43. Yet no residue class mod M carries one. The relaxed maximum is 3 ... 23 residues each (flagged), and 0 of these land in range." Lane-checked (L197-198).
- b16. A11: "B_1(q) = 2 at q = 11..31, 3 at q = 37, 41, 43, and 4 at q = 47, 53"; q = 11..29 rechecked by full-range brute force with "consecutive survivors share an upper gear G iff G ∣ gcd(225D²−1, 2s+D)"; "The maximum one-gear run is 2 at every q, acting or not. There are 0 one-gear 3-runs."; "q=31 rests on the given run facts" (L200-207).
- b17. Two-gear 5-run at q=37: "2749631283 + {0,9,29,30,41}, with gear 41 striking {0,30,41} and gear 43 striking {9,29}", rechecked (L208).

Maths lane B:

- b18. B1: "G_q = S_Q ∩ high ∩ ⋃_{h∈B}{±a_h} = (S_Q \ S_{Q*}) ∩ high. On each leg of a G_q copy, some h ∈ B divides the leg iff the leg is composite, and the cofactor is then prime."; "Revealed_q = Loss_q ∪ ((S_Q ∩ [1, M−1]) \ G_q)"; "PROVED: a high leg in S_Q has every prime factor above √ρ, and legs < q# < ρ^{3/2}"; rechecked q = 7..23, "the leg law has 0 violations" (L263-266); flagged counts table (L269-275).
- b19. B2: "Gain_full = {high j ∈ S_q : some leg divisible by some h ∈ B and by no p ∈ U−}"; rechecked with instances (L277-282).
- b20. B3, pair enumeration: gives exactly `Gain_full` / `G_q`; "c < 2h always"; rechecked q = 7..23, "0 cases with c ≥ 2h" (L284-285).
- b21. B4: "A copy arises from exactly two pairs iff both legs are products of two primes above √ρ. Otherwise it arises from one pair." Rechecked; maximum multiplicity 2 (L287-289).
- b22. B5: "For a composite leg hh' with h ≤ h', h acts, and h' does not act when h' > h. Proved." (L295).
- b23. B6, tooth cofactor law: "For consecutive teeth σ_g apart the cofactor step is 2κ_g, and across g − σ_g it is 30 − 2κ_g. 'Acts iff c ≥ g' holds on teeth. Proved."; κ table 0 violations for all primes 7 ≤ g < 20000; raw tooth scan lane-checked (L298-300).
- b24. B7, repaired band-gear teeth law; "Rechecked: 0 mismatching gears at q = 7..23" (L302-303).
- b25. B8, low band lemma and per-copy equivalences: "On low S_q copies: a U− strike ⇔ not revealed or in Loss, and an acting U− strike ⇔ not revealed. On high S_q copies: a U_q strike ⇔ not revealed." Lane-checked (L308-311).
- b26. B9, shared-class band gear at q=23 (h = 11617): "REPAIRED form: if the low member is in S_q, every prime factor of c* is a U− gear acting on it. Proved."; rechecked "320 odd multiples, 0 failures of either identity, and 0 survivor pairs without an acting U− strike" (L313-316).
- b27. B10, mirror facts and the not-Range equivalences (formulas L252-258): "Lane-checked at q = 7..23. Range holds at q = 7..23, so both sides of each not-Range form are false there." (L320-321).
- b28. B11, mirror acting inequality: "p² + hc ≤ q# + 1 + ε ... and p² + h² < q# + 2 (equality excluded mod 8)"; rechecked 0 violations at q = 7..23 (L323-324).
- b29. B12, three-class rule: "The classes 0, 2εh⁻¹, h⁻¹q#, h⁻¹(q#+2ε) (mod p) are distinct iff p ∤ q# ± 2. Proved." (L326).
- b30. B13, mirror trichotomy: "Exactly one of three cases holds, proved"; tally table (L330-345).
- b31. B14: "The least-copy instances of (9) stand as measured instances only." Lane-checked (L347-354).

## c. UNEXPLAINED REGULARITIES

- c1. A10: the ladder allows a 4-run of gear 53 at q=43, "Yet no residue class mod M carries one" (L197). No mechanism; "(v) There is no general lemma aligning a relaxed pattern into [1, M−1]" (L236).
- c2. A1 at q=37: patterns (0,11,41) and (0,30,41) "hold for 8 residues mod M each" and "exactly one run lands in range" (L135).
- c3. A11: "The maximum one-gear run is 2 at every q, acting or not. There are 0 one-gear 3-runs" at q = 11..29 (L202).
- c4. A8: at q=47, "113 four-patterns of which only 2 are nonzero, and 252 five-patterns all zero; at q=53, 354 five-patterns all zero" (L182).
- c5. q=53 gear 59: 792 aligned starts on "47156 residues mod M, the other 28 patterns zero, and 97 wider patterns (steps ≤ 118) zero" (L212-215).
- c6. A9: "No run with N ≥ 8 was found" (L232); the longest found is 7 at q=293 (L184).
- c7. B3: "c < 2h always" - rechecked "0 cases with c ≥ 2h" (L284-285); no derivation written in this document.
- c8. B13 tally: "non-acting only" is 1, 0, 1, 0, 1 at q = 11..23 against "acting" 0, 8, 56, 724, 9731 (L339-345).
- c9. B12: the band gears dividing `q# ± 2` are only "13 (q=7) and 11617 (q=23)" (L328).
- c10. Unfinished item 3: "For other band gears the direct and mirror classes are disjoint, and no forced relation was found." (L380).

## d. OWNER'S WORDS

None. The document is written in the first person by the assembler ("I recomputed the item myself today", L4) and contains no instruction, idea or prediction attributed to the owner.

## e. CLOSINGS

- e1. "At q=53, gear 59 has 53 aligned 4-runs ..." - class (i): "there are 792 aligned starts ... all 792 entries are distinct and every one passes the raw check" (L211-213).
- e2. "Removed: the density remark 'G strikes about 2H/G·(5/7) of copies'. It is an estimate, not a result." (L216). Class (iv).
- e3. "(7) check, '113 survivor pairs have d ≡ 0 (mod h) … 21 of them have the high member in G_q.'" - class (i): "Rechecked: 113 / 23 / 23" (L357-359).
- e4. "the original (5) band-teeth law" - class (i): "q=11, j=58: 1739 = 37·47 (h = 47, c = 37 < 47) and 1741 prime"; "q=11, h=47, c=97: 4559 = 47·97 gives j = 152 > 76, outside the range" (L304-306, L361).
- e5. "the unrestricted 'twice iff both composite'" - class (i): "q=11, j=56: 23·73 and 41²" (L290-293, L362).
- e6. "S_q ∩ high ∩ ⋃{±a_h} = Gain_full for q ≥ 13" - class (i): "q=13, j=505: 15149 is prime and 15151 = 109·139, with 109 ∈ U− and 139 ∈ B" (L280-282, L363).
- e7. "the original trichotomy wording, where x=1 at q=11 is struck by U−" - class (i): "q=11, j=76 → x=1 (29, 31), strikers {29, 31}, none acting" (L336, L364).
- e8. "the shared-class lemma off S_q" - class (i): "d = 2288549, x = 2573940, 77218199 = 17²·23·11617" (L317-318, L365).
- e9. A6 converse without placement - class (i): q=43, G=53, x' = 6170896952088426, "x'/M = 14.1504"; the in-range representative has the same survivor offsets "and 53 strikes none of them" (L160-162).
- e10. A bound `B_1(q) ≤ c` with `c ≤ 6` for all q - class (i): the q=293 run of 7 elements (L184, L193).
- e11. The ladder as a sufficient criterion - class (i): A10, q=43 gear 53 (L197).
- e12. Acting as leverage (lane A): "USES ACTING. Not essentially. Acting enters only as the one-copy filter G² ≤ 30x+1 on a run's start." (L218-219); (lane B): "Nothing that stands uses acting beyond trial division on one copy." (L370). Closed by classification.
- e13. "COUNTING AND LOCATING ... Nothing bounds the height of a revealed copy, reduces to a window, or uses a tower." (L221-224); "No counting result stands." (L373); "None of these is locating." (L375). Closed by classification (class (iv) wording).
- e14. Outside-literature reliance: "(6) imports the Jacobsthal/Rankin literature bound, as a ladder ceiling only." (L225); "That h2(q)/q grows without bound rests on a cited Rankin-type bound." (L166). Outside label, used not closed.
- e15. Searches stopped on time limits: "My search at q=43, L=59 was stopped at 100 s" (L169); "My covering search at L=66 was stopped at 100 s" (L198); "No covering at L=92, q=59 was found in 170 s (68M nodes), so h2(59) is unresolved rather than refuted" (L229). Class (v) with an operational reason.
- e16. "q ≥ 29 was not run. The full sieve is over the memory budget, and the class forms were not run." (L379). Class (v) with an operational reason.
- e17. B14 / (9): "stand as measured instances only" (L347); "(9) reports heights of specific copies, which stand only as instances" (L374).

## f. LOOSE ENDS

- f1. "Lower bounds from local search: h2(59) ≥ 92, h2(97) ≥ 192, h2(127) ≥ 300, h2(199) ≥ 556, h2(293) ≥ 900 ... h2(59) is unresolved rather than refuted" (L228-231).
- f2. "(i) There is no construction of an N-run for every N, so unboundedness of B_1 is not established. It needs a covering of the G−2 non-tooth lanes with prescribed holes on the two tooth lanes. From N = 11 on, span ≥ 7G is also required. No run with N ≥ 8 was found." (L232).
- f3. "(ii) The first q with B_1 ≥ 5 lies in 59..89 and is not pinned down ... Exact B_1 for q ≥ 59 was not computed." (L233).
- f4. "(iii) At q=53 the N=4 search for gears other than 59 was not finished, so the total count of 4-runs is unknown." (L234).
- f5. "(iv) Exact h2(q) for q ≥ 59 is unknown." (L235).
- f6. "(v) There is no general lemma aligning a relaxed pattern into [1, M−1]. It fails at thresholds (q=43, gear 53)." (L236).
- f7. "(vi) Whether consecutive-teeth runs of length 8–10 occur is open." (L237).
- f8. Lane B 1: "The two-sided covering in the not-Range rule, part (e), was not attempted for general q. At q = 7..23 it fails only by instance." (L378).
- f9. Lane B 2: "q ≥ 29 was not run." (L379).
- f10. Lane B 3: "Coupling between the direct and the translated placement of U− was found only at the shared class d ≡ 0 of gears dividing q# ∓ 2. For other band gears ... no forced relation was found." (L380).
- f11. Lane B 4: "How band lines spread over S_Q^hi is described only (1 or 2 composite legs per copy). There is no law." (L381).
- f12. Lane B 5: "No Lean for this lane." (L382).
- f13. Items resting on the lane's check only: A1 residue counts (L137); A4 scan (L150); A7 at q = 43, 47, 53 (L169); A8 upper bounds (L182); A10 (L198); B6 raw tooth scan (L300); B8 (L311); B10 (L321); B14 (L354); "q=31 rests on the given run facts" (L207).
- f14. Kernel: "I did not rebuild any Lean" (L13); none of the three libraries is in defaultTargets (L12).
- f15. Data kept outside the repository: "The start values x are in scratchpad/adjb1/inst.py" (L195); the 792 aligned starts "listed in scratchpad/adjb1/al_q53_G59_0-4-59-63.json" (L212); "Lane scripts are in scratchpad/b1/ and scratchpad/adjb1/" (L238).

## g. CONSTRUCTION ARGUMENTS

- g1. Lane rule: "Gear p strikes x + c + kG iff k ≡ G⁻¹(u_p − c) or G⁻¹(u_p + t_p − c) (mod p). These are two distinct slots." - "Proved by hand: x + c + kG ≡ ±a_p (mod p), and G is invertible mod p. The two slots differ because a_p ≢ −a_p." (L120, L139). Complete.
- g2. Gear 7 on one lane: "at most f(K) = K − 2a − max(0, r − 5) of any K consecutive same-class teeth escape gear 7 ... So a consecutive-teeth run of N elements has span ≥ (K(⌈N/2⌉) − 1)·G." (L122). Complete for gear 7.
- g3. Consecutive-teeth cap: "Consecutive-teeth runs have N ≤ 10 ... A single gear p alone caps the run at 2(p − 2)." (L124). Stopped at: "(vi) Whether consecutive-teeth runs of length 8–10 occur is open." (L237).
- g4. Ladder: "N ≤ 2⌊(H−1)/G⌋ + 1 + [(H−1) mod G ≥ σ_G], for N ≤ 10" (L127); "2G + 1 > h2(G) for every G = 13..53, so no gear ≤ 53 carries a 5-run" (L157). Stopped at: A10, "the ladder does not exclude a 4-run of gear 53 at q=43. Yet no residue class mod M carries one." (L197).
- g5. Placement: "What does work beyond trial division is placement: whether the class mod M·G lands in [1, M−1]. That is what separates relaxed classes from actual runs (A6, A10)." (L219). Stopped at: "(v) There is no general lemma aligning a relaxed pattern into [1, M−1]." (L236).
- g6. What an unbounded `B_1` would need: "a covering of the G−2 non-tooth lanes with prescribed holes on the two tooth lanes. From N = 11 on, span ≥ 7G is also required." (L232). Not built.
- g7. B1: "a high leg in S_Q has every prime factor above √ρ, and legs < q# < ρ^{3/2}" hence the cofactor of a band factor is prime (L263-265). Proved.
- g8. B5: "For a composite leg hh' with h ≤ h', h acts, and h' does not act when h' > h." (L295). Proved.
- g9. B6: "consecutive teeth σ_g apart differ in cofactor by 2κ_g, and teeth g − σ_g apart by 30 − 2κ_g"; "'Acts iff c ≥ g' holds on teeth" (L259, L298). Proved.
- g10. Kernel mirror: from `legs_sum`/`legs_diff`, a gear striking both mirror copies divides `Q−2`, `Q` or `Q+2` (L52-58); `height_split` with `acts_on_at_most_one (Q+2 < 2g²) : ¬(g² ≤ 30s+1 ∧ g² ≤ 30s'+1)` (L64-65). Proved in kernel.
- g11. B9 repaired: at odd `d ≡ 0 (mod h)`, "c + c* = 19204 and 1 < c* < √ρ"; "if the low member is in S_q, every prime factor of c* is a U− gear acting on it" (L314-315). Proved; "Off S_q, the low member has no U− strike at all at k = 197, 459, ..." (L317).
- g12. B13: the mirror `x` of a `G_q` copy falls in exactly one of (a) no U− strike: revealed, not in Loss; (b) U− strikes, none acting: revealed, in Loss; (c) an acting U− strike: not revealed (L330-333). Proved.
- g13. Acting across the mirror: "(7) and (8)(e) link two copies only through legs(M − j) = q# − legs(j), and the acting test is still made on one copy." (L369). Stopped at: "Nothing that stands uses acting beyond trial division on one copy." (L370).
- g14. Window form: a copy `j` in the window is a twin iff `30j+1 < (P j)^2` (`range_copy_iff`, L88); stopped at the scope note "the window covers only twin pairs of the form 30j±1, while RangeStatement also accepts pairs such as (41,43) and (59,61)" (L99).
- g15. A11's criterion: "consecutive survivors share an upper gear G iff G ∣ gcd(225D²−1, 2s+D)" (L201); kernel counterpart `distance_law` / `acting_pair_law` (L20-21).

---

# 7. research/proof/second_moment.md (lines 1-743 read)

Title (L1): "Branch R2.a.i.a.1.a.2 - THE SECOND MOMENT OVER q". Parent node R2.a.i.a.1.a (L3). Verdict (L690): "FACT for the measurements, DEAD for the route."

## a. OBJECTS

- a1. The arc `d(q) = 2 u_q (mod q)`: "the top gear's forward tooth arc: `(q+1)/3` if `q = 5 (mod 6)` - the SHORT arc; `(2q+1)/3` if `q = 1 (mod 6)` - the LONG arc" (L21-23).
- a2. The island set: "`I(q) = { i : i = 12 (mod 35), 1 <= i < d(q) }`, `m(q) = |I(q)|`" - "the ONE-CLASS witness set of N-I2 and the FULL arc" (L25-29).
- a3. Open: "Island `i` is OPEN at `q` iff no gear `g` prime with `7 < g <= q` divides `q^2 + 6i - 2` or `q^2 + 6i`" (L37-38).
- a4. The count `N(q) = #{ i in I(q) : i open }`; the witness `N(q) >= 1`; the band `A(X) = { q in [X, 2X] : gcd(q, 30) = 1 }` (L46-50).
- a5. `chi_g(i)` in `{0, 1, 2}` "counts how many of the two targets `-6i`, `2 - 6i` are NONZERO quadratic residues mod `g`"; `a_g(i) = 2 chi_g(i) / (g - 1)` (L60-62).
- a6. The overlap `o_g(i, j) = # classes of q mod g that strike BOTH i and j` (L64-66).
- a7. Densities `rho_2(i, j)`, `rho_1(i)` (L70-73); `C(i,j) = rho_2(i,j) - rho_1(i) rho_1(j)` (L298).
- a8. Per-gear log correction `L_g(i, j) = log[(1 - a_i - a_j + o/(g-1)) / ((1 - a_i)(1 - a_j))]` (L110, L264).
- a9. `mu-hat(q) = m(q) prod_{7 < g <= q}(1 - 2/g)` (L122); `mu* = mu-hat / (4 e^{-2 gamma})` "the mean-rate model with the `s = 2` correction" (L372); `B(X) := (1/|A|) sum_{q in A} (N(q) - mu*(q))^2 / mu*(q)^2` (L447; pre-registered with `mu-hat` at L123).
- a10. `Var_model(q) = mu + sum_{i != j} rho_2 - mu^2 = mu - sum_i rho_1(i)^2 + sum_{i != j} C(i,j)` (L326).
- a11. The equidistributed core: the largest set of gears above 7 with product `<= X` (L129-132).
- a12. The divisor family `g | delta` and the two separation families `g | 3 delta -+ 1` (L95-97, L272-273).
- a13. The version restricted to `q` coprime to 210 (L194-196).
- a14. The twin-certified object: "Take `q = 5 (mod 6)` and `gcd(q, 7) = 1`; then `d = (q+1)/3` ... An open island is then a pair of integers below `(q+1)^2` with no prime factor at most `q`: both are prime, and they are twins." (L474-478); band `A''`.
- a15. `F(X)`: "the number of `q = 5 (mod 6)`, `gcd(q, 7) = 1`, in `[X, 2X]` with no open island of class `12 (mod 35)` in `[1, (q+1)/3)`" (L559-560).

## b. EXACT LAWS (with stated status)

- b1. N-M1 (the overlap law): `o_g(i,j)` is `2 chi_g(i)` if `g | delta`; `2` if `g | 3 delta - 1` or `g | 3 delta + 1` and the shared target is a nonzero QR; `0` otherwise; "`o_g` is NEVER odd, and the gears that correlate two islands at separation `delta` are exactly the prime factors above 7 of `delta`, `3 delta - 1` and `3 delta + 1`" (L205-214). Derived in 0.2 (L75-84); exhaustive check "359,712,683 cells", 0 exceptions on four checks (L216-224).
- b2. N-M2 (joint density): `rho_2(i, j) = prod_{7 < g <= q} ( 1 - a_g(i) - a_g(j) + o_g(i, j)/(g - 1) )`, "CRT, one factor per gear, exact" (L68-71); "630 checks, worst deviation 1.11e-16" (L249); derived variance matches the full-period variance, worst `dVar` 5.44e-12 (L254-259).
- b3. Doubling law (N-R6, cited): "gear `g` strikes offset `i` for exactly `2 chi_g(i)` classes of `q mod g`" (L60-61).
- b4. Expansion `L_g = o/(g-1) - a_i a_j + O(1/g^3)` (L266-268); measured at `q = 65003`: "The generic deficit is `-4.05/g^2` to within 1% for every gear from 31 to 983"; repayment "89% to 94% while `g` is well below the island count, then falls to exactly 50.0% at `g = 619 = m` and to 32-39% above it" (L283-285).
- b5. "`sum C` is LINEAR in `mu`": `sum C / mu` = -0.1491, -0.1541, -0.1571 at `q` = 15259, 30307, 60727 (L315-321). Measured (exact model sums).
- b6. N-M3: "`Var_model/mu` in [0.7625, 0.8147], never once above 0.82, and split cleanly by arc - 0.802 to 0.815 on the short arc, 0.762 to 0.793 on the long arc" at 42 sampled `q`; "`Var_model/mu = 1 - (mean opening density) - |sum C|/mu`" (L340-348).
- b7. Band moments, every `q` coprime to 30 in `[1000, 128000]` (33,868 machines): table L362-370; failures 52, 37, 12, 3, 0, 0, 0. Exact.
- b8. First moment: `mu*` "lands on the truth to 2% at every band (and to 0.3% once the multiples of 7 of 1.1 are removed) - the `4 e^{-2 gamma} = 1.26190` handicap ... confirmed on 33,868 machines" (L372-375). Measured.
- b9. "`Var/E^2` tends to a positive constant near 0.145" (L387-390); "By `X = 64000`, 85% of the measured variance is the systematic run of `mu(q)` across the band ... and only 12% is fluctuation" (L412-414). Measured.
- b10. `Var[N - mu*]` against the CRT prediction: ratios 0.875, 0.940, 0.835, 0.944, 0.893, 0.926, 0.953 (L423-431). Measured: "it is a measurement, not a bound" (L436).
- b11. Identity: "`#{ q in A(X) : N(q) = 0 } / |A(X)| <= B(X)` ... with no hypothesis at all" (L444-450).
- b12. "`B(X) = 11.4 (ln X)^2 / X` to within 6% over a 64-fold range in `X`"; "falls by a factor 0.58 +- 0.04 per doubling" (L466-468). Measured.
- b13. Twin-certified object: "Same law, `B(X) = 14.2 (ln X)^2 / X`"; failures 37, 29, 11, 2, 0, 0, 0 (L480-490). Measured.
- b14. Equidistributed core: "2, 2, 3, 3, 3, 3, 4 gears - four out of 11,983 at the top band"; gear pairs with `g h <= 2X` are `1.9e-4` of all pairs at `X = 64000`; `ln(2X)/theta(2X)` = `9.2e-5` (L505-518).
- b15. N-M6: "If `F(X) < |A''(X)|` for infinitely many `X` ... then there are infinitely many twin primes." Proved in the document (L559-568).
- b16. N-M5: "The complete failure list of the one-class witness over `[1000, 128000]` is 104 machines, the last seven being 5129, 5429, 5477, 6341, 10403, 11663, 11921"; "the threshold over the integers coprime to 30 is `q = 11921` and over the integers coprime to 210 is `q = 11663`" (L636-639); 0 exceptions in 30,955 / 26,591 / 13,295 machines above (L631-633).
- b17. The `7 | q` degeneracy: "gear 7 divides `q^2 + 6i - 2` at EVERY island of the class"; `sum N / sum mu*` = 1.1189 for least prime factor 7, 0.9898-1.0128 for every other class (L182-193).
- b18. `Var_model(q) < mu(q)` at 42 sampled `q`, 0 exceptions; `Var_model/mu` larger on the short arc than on the long arc, "7 bands, 21 short/long comparisons", 0 exceptions (L629-630).
- b19. Separation profile at `q = 30307`: "those whose smallest correlating gear is 11 (`k = 2, 9, 11, 33`) are the only POSITIVE ones; the most negative (`k = 4, 10, 15, 32, 56, 60`) are exactly those for which `delta`, `3 delta - 1` and `3 delta + 1` have no prime factor above 7 below a few hundred" (L306-309). Measured, "among the separations inspected".
- b20. Twin-product families at `q <= 10^7`: 0.79241 (81 twin products), 0.79362 (88 cousin products), 0.79295 (441 balanced semiprimes) against the matched control 0.79283, `z = -0.10, +0.21, +0.09` (L735-741). Measured.
- b21. "at `X = 64000` the mean of the certified object is 32.0 open twin pairs per machine with standard deviation 7.3, so a failing machine would sit 4.4 standard deviations below the mean" (L578-580). Measured.
- b22. Chebyshev looseness: "loose by a factor 2.6 at `X = 1000` rising to 85 at `X = 8000`" (L469).

## c. UNEXPLAINED REGULARITIES

- c1. "a free island of class `12 (mod 35)` exists in `[1, d)`" at every `q` coprime to 30 in `(11921, 128000]` (30,955 machines), every `q` coprime to 210 in `(11663, 128000]` (26,591), and on the twin-certified object (13,295 machines above 11,663): 0 exceptions (L631-633). No mechanism (the document identifies it with the target, L570-574).
- c2. "The real fluctuation is 5-17% BELOW the CRT prediction, and the ratio rises monotonically over the last three bands (0.893, 0.926, 0.953) toward 1" (L433-434). No mechanism for the shortfall.
- c3. The repayment below `g = m` is 89-94%, not 100% (L281, L284). The document explains the drop to 50% at `g = m` (L285-287) but not the residual 6-11% below it.
- c4. Generic-only mean `x g^2` is -9.08, -7.73, -6.05 at `g` = 11, 13, 17 and settles at -4.05 only from `g = 31` (L279, L283). Not discussed.
- c5. `sum C / mu` near -0.15 at three `q` (-0.1491, -0.1541, -0.1571): "what survives is a per-island constant of about `-0.15`" (L321-322). The constant is not derived.
- c6. "the only POSITIVE separations are those correlated by gear 11" (L306-307, L667-669).
- c7. `Var_model/mu` "rising slowly with `q` in both" arcs (L341-342).
- c8. `E[N]/E[mu*]` = 1.0077, 1.0315, 1.0188, 1.0189, 1.0210, 1.0175, 1.0175 (L364-370): a steady 2% above the model, attributed to the multiples of 7 ("to 0.3% once the multiples of 7 ... are removed", L373).
- c9. The last failures are `10403 = 101 x 103`, `11663 = 107 x 109`, `11921 = 7 x 13 x 131` (L382): two are twin-prime products; tested and closed as "Small-sample artefact" (L742-743).
- c10. On the twin-certified object `Var/E` runs 0.906, 1.017, 0.950, 0.962, 1.068, 1.323, 1.682 (L482-488); not discussed separately.

## d. OWNER'S WORDS

None attributed to the owner. The document refers to "the brief" ("The brief's definition sifts by the gears in `(7, q]` only", L180; "as the brief defines it", L194-195; "The brief's split by gear pairs `g h <= X`", L516) and to numbered brief items in headings ("item 2" L201, "item 1" L355, "item 3" L494, "items 4, 5" L538, "item 6" L599, "item 7" L622), and quotes `the_wall.md`: "Thin place 5 ... prove that a VANISHING FRACTION of `q` fail" (L8-9); "Thin place 5 said 'a theorem-shaped statement no branch has yet written down'" (L703-704). Outcome recorded for thin place 5: "the statement can be written down, and writing it down shows it is the target wearing a fraction" (L704-705).

## e. CLOSINGS

- e1. "Thin place 5 (moments over `q` as a weaker target). Closed by N-M6. The failing set of the object IS the set of squares with no twin pair above them; any nontrivial statement about its density is the twin prime conjecture." (L719-721). The implication is proved inside the document (L564-568; class (ii) for the implication); the closing itself is of the form "this is the conjecture" (class (iii)).
- e2. "The first moment as the easy half. Refuted: `sum_q N(q)` is itself a twin count in short intervals above squares." (L722-723); "A lower bound for it is a lower-bound sieve of dimension 2 at sifting level `s = 2`, which is the parity obstruction (face A of `the_wall.md`, and Iwaniec's exponent 4.27 in branch 3a)" (L550-552). Class (iii).
- e3. "The pairwise-correlation cancellation as exact. Refuted (2.3): the coincidence families repay 89-94% of the disjointness deficit below `g = m` and only 32-50% above it." (L724-726). Class (i), table L277-281.
- e4. "`N` as Poisson. Refuted (2.5): `Var_model/mu` never exceeded 0.815 at any of 42 sampled `q`." (L727). Class (i).
- e5. "Raw Chebyshev over a band. Dead: `Var/E^2` tends to 0.145, not 0, because the band mixes short and long arcs and a factor 2 in `q`." (L728-729). Class (i), table L362-370.
- e6. "The large sieve for the big-gear pairs. Not opened, and stated why: the pairs with `g h > 2X` are 99.98% of all gear pairs at `X = 64000` and the moduli exceed the range by `10^{55,000}`; the large sieve is silent above the range." (L730-732). Class (iii) (an outside tool named, not run).
- e7. "Twin-prime products `q = p(p+2)` as bad machines." Class (i): "the control ratio falls to 0.79283 and every family lands on it (`z = -0.10, +0.21, +0.09`) ... there is no twin-product effect" (L733-743).
- e8. M7 ("exactly 0 at `X >= 8000`") - class (i): "`q = 10403 = 101 x 103`, `11663 = 107 x 109` and `11921 = 7 x 13 x 131`" (L380-383).
- e9. M3 (cancellation to `O(1/g^3)`) - class (i): "`|mean L_g| g^3` runs from 8.97 to 2644" (L290-292).
- e10. The Legendre expansion: "The trivial counting bound for the non-equidistributed part is vacuous ... `2^{11983} ~ 10^{3607}` against a main term of order `X = 6.4 x 10^4`. This is the same '+1 per class' obstruction as the parent's" (L530-534). Class (iv).
- e11. "The honest summary: the model is right and unprovable, which is exactly face D." (L528); "It is face D in its exact form: ... no equidistribution statement - not Bombieri-Vinogradov, not Elliott-Halberstam, not the large sieve - reaches a modulus above `q^2`." (L608-612). Class (iii).
- e12. Third moment / Janson-Suen and the large sieve: "Neither is worth opening while 6.2 stands." (L595). Class (v) with a stated reason (N-M6).
- e13. Verdict: "And the route is dead, for two reasons that are independent and each fatal. The first moment is itself a count of twin primes in `(q^2, (q+1)^2)` ... And the conclusion is not weaker than the target" (L700-703). Section 11 is headed "Dead ends and closed clues (do not re-enter)" (L717).
- e14. Alternatives to the object (arc fraction `0.152 d`; fixed cap 2,392): "strictly smaller sets and would only weaken every moment bound; they are recorded as alternatives, not used" (L31-35). Class (v) with a stated reason.
- e15. Isolating the big-gear-pair contribution: "There is no way to isolate ... as a separate positive quantity, because the open-island event is a single product over all gears, not a sum over gear pairs." (L522-524). In-document reason.
- e16. The upper bound on `sum N^2`: "available in principle (an upper-bound sieve of dimension 4) but is never reached, because the chain is already broken" (L553-555). Class (v)/(iii).

## f. LOOSE ENDS

- f1. "the exact pair law (N-M1, N-M2) is a new handle on the island process that is not a rate and not a count - it says WHICH gears couple two islands - and the one thing on the tree it feeds is face A's opening ('proofs that use which residues')" (L707-709). Named, not followed here.
- f2. "The sub-Poisson mechanism (N-M3) says the machine's own arithmetic makes openings MORE evenly spread than chance, which is the good direction for the root and is the first measured statement of that kind." (L709-711); "both are inputs to the adversarial covering line, where the same coincidence families (`g | delta`, `g | 3 delta -+ 1`) are what makes covering harder than counting" (L712-713). Named, not followed here.
- f3. "the third moment, or a Janson/Suen inequality on the island indicators ...; the pairwise data of section 2 is already the input Suen needs, and the correlation is NEGATIVE (`sum C = -0.15 mu`), which is the good direction" (L588-591). Not opened.
- f4. "Filed, not claimed: the balanced-semiprime measurement of section 10." (L684) - the measurement is written in section 11 (L733-743).
- f5. The 5-17% shortfall of the real fluctuation below the CRT prediction (L433-436): reported, no follow-up.
- f6. The repayment's residual below `g = m` (89-94%) and the small-gear generic deficits (L279-281): no follow-up.
- f7. The gear-11 positive separations (L306-307): no follow-up.
- f8. The long-arc identification's "negligible exception class (a member could be a product of two primes both in `(q, q+4)`); it is reported, not used" (L55-56).
- f9. The separation profile is given for `q = 30307` and "among the separations inspected" (L299-309); the limit of `Var_model/mu` ("rising slowly", L341) is not determined.
- f10. Slack: "a failing machine would sit 4.4 standard deviations below the mean - and none of the 7,315 machines in that band is even close" (L579-580). Stated as the slack "a proof would have"; nothing follows.

## g. CONSTRUCTION ARGUMENTS

- g1. The overlap law from the targets: "Gear `g` strikes `i` at `q^2 in {-6i, 2-6i}` and `j` at `q^2 in {-6j, 2-6j}`. With `delta = j - i`: if `g | delta` the two target pairs coincide ...; else the pairs meet iff ... `3 delta = -+1 (mod g)` ...; else `o_g = 0`. So `o_g` is 0, 2 or 4 - never odd" (L75-84). Complete; exhaustively verified (L216-224).
- g2. Joint density by one factor per gear: "Over a full period of `prod_{7 < g <= q} g` (CRT, one factor per gear, exact)" (L68-71). Complete; verified (L240-259).
- g3. Theory T: "a gear cannot strike two islands at once, which correlates the two islands NEGATIVELY by `-a_g(i) a_g(j) ~ -4/g^2`" and this "is cancelled, to leading order, by the two coincidence families" (L93-97). Stopped at: "for `g > m` no pair separation `delta = 35k` with `k < m` is divisible by `g`, so the divisor family is empty and precisely half the repayment - the `+2/g^2` half - disappears. That is the mechanism confirmed at a number, and it is why the cancellation is not exact." (L285-288).
- g4. An open island is a twin pair: "For `q = 5 (mod 6)` (short arc) `6i < 2q`, so an open island is a pair of integers in `(q^2, q^2 + 2q) subset (q^2, (q+1)^2)` free of every prime factor `<= q`: both members are PRIME" (L52-54); certified form L474-478. Complete.
- g5. Gear 7 at `7 | q`: "`q^2 = 0 (mod 7)` and `i = 12 (mod 35)` gives `i = 5 (mod 7)`, so gear 7 divides `q^2 + 6i - 2` at EVERY island of the class"; "the cofactor `M ~ q^2/7` is sifted at a smaller size, so the open count runs above the model by `ln(q^2)/ln(q^2/7)`" (L182-186).
- g6. Chebyshev per `q`: "For every `q` with `N(q) = 0` the quantity `(N(q) - mu*(q))^2 / mu*(q)^2` equals exactly 1" hence the failing fraction is `<= B(X)` (L444-450). Complete.
- g7. Equidistribution: "a condition modulo `P` is equidistributed only while `P <= X`. The event 'island `i` is open at `q`' is a condition modulo `P_q = prod_{7 < g <= q} g` ... every class contains 0 or 1 machines, and density says nothing about which." (L498-502). Stopped there ("face D", L528).
- g8. The theorem attempt: "Chebyshev needs `sum_q (N - mu*)^2` bounded ABOVE and `mu*` bounded BELOW, both a priori. The second is where it stops, and it stops before the second moment is reached" - the first moment is "a count of twin prime pairs in the intervals `(q^2, (q+1)^2)`" (L542-550). Stopped at: "which is the parity obstruction" (L551-552).
- g9. N-M6's proof: "`F(X) < |A''(X)|` gives a `q` in `[X, 2X]` with an open island `i` ... both are prime; they differ by 2 ... all distinct because `q^2 -> infinity`" (L564-568). Complete.
- g10. Arc difference: "The long arc is more sub-Poisson than the short arc for a stated reason: it has twice as many islands, so each island has more partners inside the correlation range, and `|sum C|/mu` is larger." (L350-351).
- g11. Raw Chebyshev: "`mu(q)` itself runs over a factor of about 2 inside the band (short arc against long arc) and over a further factor 2 from `q = X` to `q = 2X`" (L118-119); "Raw Chebyshev on `N` therefore cannot vanish, and any bound that is to vanish must normalise by `mu(q)`" (L414-415).
- g12. "the open-island event is a single product over all gears, not a sum over gear pairs" (L523-524) - why the big-gear-pair part cannot be isolated.
- g13. Separation profile: the most negative separations "are exactly those for which `delta`, `3 delta - 1` and `3 delta + 1` have no prime factor above 7 below a few hundred, so the disjointness deficit is unpaid" (L307-309).
- g14. "`sum C` is LINEAR in `mu`, not quadratic: the `m^2` generic pairs very nearly cancel and what survives is a per-island constant of about `-0.15`. That is why the variance stays positive." (L321-322).

---

# 8. research/proof/self_feeding.md (lines 1-400 read)

Title (L1): "R2.a - The machine feeds on itself". Branch of R2 (L3). Verdict (L380): "FACT, not a route."

## a. OBJECTS

- a1. The column of a twin pair: "`u_g = (g+1)/6` ... `u_g` is a **column**: its members are `6 u_g - 1 = g` and `6 u_g + 1 = g + 2`"; "`u_g` is the **shared first tooth** of the two gears `g` and `g+2`" (L18-22).
- a2. `L(g)` = "the set of primes `y` with `sqrt(g+2) <= y < g`" (L28).
- a3. (C) The correspondence: "For every prime `y`, the openings of the machine `{5..y}` lying in its window `(y, y^2]` are exactly the columns `u_g` of the twin prime pairs `(g, g+2)` with `y < g` and `g + 2 <= y^2`." (L30-34).
- a4. The level map: "`lev(g)` = the smallest prime `y` with `y^2 >= g + 2`"; "'Level n to level n+1' means `y -> Y` with `Y` the largest prime `<= y^2`" (L36-39).
- a5. The four pinned double-kill classes "`+-u_g, +-u_g(g+1)` mod `g(g+2)`" (L60-61); "the twin-product column `c_2 = 6u_g^2 = (g+1)^2/6`; `c_3 = g(g+2) - u_g` and `c_4 = g(g+2) - c_2`" (L173-174).
- a6. The chain of landings: "`g_0 = q`; `g_{n+1}` = the landing of the layered walk from the column holding `g_n^2` under the machine `{5..g_n}`, which is the column of the first twin pair at or above `g_n^2`" (L78-79).
- a7. The top hop layer `T_n`: "the largest gear whose hit moved the landing" (L91-92); walk length `L` (`L_n`).
- a8. Flanking strikers: "For machine `{5..q}` and each opening `k` of its section `(p^2, q^2]`, the **flanking strikers** are the gears striking `k-1` and `k+1`" (L102-103); the free flank = "The flank gear 5 leaves free" (L236).
- a9. The square gate: "`g_n^2 - 2` is prime" (L85).
- a10. `N(y)` = "openings in the window" (L145).
- a11. The strike lattice of a pair about its birth column `k` (`g = 6k-1`, `g+2 = 6k+1`, "teeth `+-k` in both gears") - the straddle ladder (L182-189); the protected multiples `t*k`, `2 <= t <= g-2` (L192-193).
- a12. The walk's start and arc: `k0 = -c (mod q)` where `6c = 1 (mod q)`; `d = 2c mod q` (L206-207).
- a13. `k_0' = k(g-1) = 6k^2 - 2k`: "the first column of that pair's own walk one level up" (L257-258).
- a14. What counts as a rule: "(i) a statement about **positions or residues**, not a rate; (ii) checkable with an exact exception count over a stated range; (iii) **uniform across levels**" (L49-51).

## b. EXACT LAWS (with stated status)

- b1. The correspondence (C): machines run directly for `y = 5..199` against the twin pairs, "0 mismatches" (L160-161). Argued in 0.1 (L23-26). Filed as "the branch's frame, not a finding" (L327-328).
- b2. `N(y)` = 2, 4, 7, 9, 15, 17, 21, 28, 30, 41 at `y = 5..37`; `N(101) = 201`, `N(1009) = 8278`, `N(4999) = 130343`; "The minimum over all primes `y <= 5000` is `N(5) = 2`" (L161-162). Exact.
- b3. P1.1: for all 2,159 twin pairs with `g <= 200000`, none of the other three pinned classes "has a representative at or below `(g^2-1)/6`, the top of *every* lower machine's window (0 exceptions)" (L170-172).
- b4. P1.2 (no cross-pair coincidence in a lower window): "CONFIRMED, proved, 0 exceptions" (L124). No proof text for it appears in the document.
- b5. N5 (the straddle ladder): `t = 6m+1 : g strikes t*k - m, g+2 strikes t*k + m`; `t = 6m+5 : g strikes t*k - (m+1), g+2 strikes t*k + (m+1)`; "0 mismatches at 26 pairs over 400,000 columns; and the pair strikes no multiple `t*k`, `2 <= t <= g-2`, 0 failures" (L186-193, L281-282). Mechanism given (L315-317); "elementary" (L331).
- b6. N1 (the one-strike rule): the walk from `q^2` "begins on a tooth of the top gear" (667 walks, 0 exceptions); the next strike is `d = 2c mod q` higher (667, 0 exceptions); "`L < d` ... 667, **1** (`q = 53`: `L = 27`, `d = 18`)" (L206-208, L246-251). Measured, every prime gear 5..4999.
- b7. N2 (the square-gate top layer): "the largest layer that hops is the top gear itself if and only if `q^2 - 2` is prime. Exceptions over the same 667 walks: **zero** in both directions (153 walks with the gate open, all with `T = q`; 514 with it shut, none with `T = q`)" (L253-255). Measured; mechanism L298-304.
- b8. N3 (the transfer rule): "A gear `h` that strikes column `k + j` at the birth level strikes column `k_0' + i` if and only if `h | (6j)^2 + 6i - 2` or `h | (6j)^2 + 6i` (h hit the LOWER member at k+j); `h | (6j+2)^2 + 6i - 2` or `h | (6j+2)^2 + 6i` (UPPER member)"; "Exceptions in 832,915 checks (341 pairs, `|j| <= 8`, `i <= 40`): **zero**"; at `i = 0`, `j = +-1` "the entire admissible set is `{7, 17, 31}`, and the census on real machines produced exactly those three gears and no other (3,093 carry-overs of 50,906)" (L257-271; census `{7: 1663, 17: 1149, 31: 281}` L242). Derived by substitution (L306-309).
- b9. N4 (the pair's own frame): "the two newest gears each strike the next level's walk interval **once**, at `k_0'` (gear `g`) and at nothing until `k_0' + 2k` (both gears), i.e. `(g+1)/3` columns on. Checked at all 667 landings (identity and spacing), with the whole `2k` gap brute-forced at the 30 smallest: **0 failures**. At the 17 landings whose own walk was also computed, `L(g) < 2k` in every case." (L273-279).
- b10. N6 (gear 5 owns a flank): "Every opening has at least one neighbour struck by gear 5, and both exactly when `k = 0 mod 5`. 8,309 openings, 0 exceptions." (L284-285). Mechanism L319-320; "the gear-5 lock (node 5g) read at a single column" (L285-286).
- b11. Walk statistics, 667 walks: "length min 1, median 19, max 265 (at `q = 4637`)"; "gear 5 makes 7,564 of 18,743 (40.4%), gear 7 makes 3,273 (17.5%), gears above `sqrt(q)` make 2,827 (15.1%). Distinct layers used per walk: min 1, median 9, max 44 - a median of 3.2% of the machine's gears" (L199-202). Measured.
- b12. "Above `q = 53` the tightest walk is `q = 137` with `L = 24` against `d = 46` (ratio 0.5217); median `L/d = 0.0231`, 90th percentile 0.1086" (L211-212). Measured.
- b13. Chain: "`g_{n+1} - g_n^2 = 6 L_n - 2` exactly at every level (0 exceptions), which is just the landing column read as a number" (L217-218); 97 levels from 46 starting primes (L216).
- b14. P2.3: "over 827 (level, hop gear) pairs the landing's only residue constraint modulo a hop gear is non-divisibility" (L220-221).
- b15. P2.4: "`T_n` takes 53 consecutive-pair values with 23 conflicting successors"; "`T_n > sqrt(g_n)` at 85 of 97 levels; `T_n = g_n` at 23 (the square-gate share, 23.7% against 22.9% of primes with `q^2-2` prime)" (L222-224).
- b16. P2.5: "walk lengths increase along 33 of 44 multi-level chains, not all; `L_n <= g_n` at every level" (L225-226).
- b17. P2.6: "nine `g` values are reached by two chains, and every one is chain inclusion" (L227-229).
- b18. The free flank: "smallest striker min 7, median 11, max 907; struck by no gear of the machine at 340 of 5,567 free flanks - those are the 170 prime quadruplets in the range, each counted from both ends" (L236-238).
- b19. Frame consequence: "level n's window is the top part of level n+1's pre-window, and a machine has no opening below its own window" (L43-45). Argued; called "a restatement of the horizon lemma" (L329-330).
- b20. "`{5..q}` has a twin gear pair `(g, g+2)` with `sqrt(q) < g` for every prime `q >= 7`" in the computed range (L164-165); "That count is `N` of the level below, so it is the same statement, not a second one" (L165-166).
- b21. Cited kernel law: "the two-teeth kill-spacing law, kernel `TwoTeeth.kill_spacing`" (L291-292).
- b22. Protected multiples' openness: "`t=5`: ratio 1.62 against `5/3 = 1.667`; `t=7`: 1.35 against `7/5 = 1.4`; `t = 2,3,4,6`: 0.91-1.00" (L194-195). "A rate, and an old one".

## c. UNEXPLAINED REGULARITIES

- c1. `L < d` at 666 of 667 walks, one exception `q = 53`; above 53 the worst ratio is 0.5217 and the median `L/d` is 0.0231 (L208-212). The document: "not forbidden by anything ... Both rules therefore rest on the same unproved size statement" (L372-376).
- c2. `N(y) >= 2` at every prime `y <= 5000` (L162).
- c3. "`L(g) < 2k` in every case" at the 17 landings whose own walk was computed (L278-279).
- c4. "`L_n <= g_n` at every level" of the chains (97 levels) (L226).
- c5. "at `q = 53` the second `q`-strike happens to carry a smaller striker, so N2 survives it" (L303-304).
- c6. Hop shares: gear 5 40.4%, gear 7 17.5%; "a median of 3.2% of the machine's gears do all the work of any one walk" (L200-202, L360-361).
- c7. `T_n > sqrt(g_n)` at 85 of 97 levels (L223).
- c8. Walk lengths increase along 33 of 44 multi-level chains (L225).

## d. OWNER'S WORDS

- d1. "The self-similarity the human asked about is real and is now stated exactly: an opening of level `n` is a gear pair of level `n+1` whose teeth are its own birth column, the window of level `n` is the top of the pre-window of level `n+1`, and the pair's only coincidence visible at its birth level is the birth column itself." (L385-388). The question is carried by the title and the parent observation: "the gears of a machine are primes, so a twin gear pair of a large machine IS an opening of a small machine inside that small machine's window; each level's openings are the next level's gears" (L3-5; not attributed by name there). Followed through: the whole branch. What happened: "What the recursion does **not** do is carry structure: N3 shows the transfer between a birth neighbourhood and the pair's own working region is governed by a congruence with no level in it." (L388-390); verdict "FACT, not a route" (L380).
- d2. "A density, a fitted curve, or an average is not a rule (project standing direction)." (L51-52). Applied: rates are "recorded, not pursued" (L195) and listed as dead ends (L396).
- d3. "Standard results these resemble, named after the mechanism as the directions require" (L346). Applied in L346-350.

## e. CLOSINGS

- e1. "Cross-pair coincidences inside a machine's own window: the CRT and nothing else (stopped at the pre-registered stop line)." (L394-395); stop line: "the moment the answer is 'the CRT classes intersect', the sub-question stops" (L71-72); body: "That is the CRT and nothing else; stopped." (L178). Class (iii): a label, no refuting instance.
- e2. "Openness of the protected multiples `t*k`: entirely the shield of the gear dividing `t`; a rate." (L396); "A rate, and an old one; recorded, not pursued." (L195). Class (iv).
- e3. "Chain structure - residues of `g_{n+1}` modulo the hop gears, `T_n` against `T_{n+1}`, walk lengths along a chain, chain confluence: all null, as pre-registered." (L397-398). Class (i) on the measured counts: "23 conflicting successors" (L222), "33 of 44" (L225), nine joins all inclusion (L227).
- e4. "'Where an opening is born predicts what it does as a gear': closed by N3 - the relation is exact and level-free, hence carries nothing." (L399-400). Class (ii): N3's derivation L306-313.
- e5. Verdict: "**FACT, not a route.**" (L380); "None of this bounds a length ... no size lever" (L365-369).
- e6. N1's failure condition: "it is a statement of the same kind as the root itself, only at scale `q/3` instead of `q^2/6`, and proving it would prove twin-Bertrand" (L372-374). Class (iii).
- e7. "the chain's absence of structure is what one expects of consecutive prime-counting problems and matches the Hardy-Littlewood null" (L349-350). Class (iii).
- e8. Walk-length growth: "a *rate* would quadruple per level; that is a rate, not a rule, and is recorded only to say what the null is" (L96-97). Class (iv).
- e9. Pre-declared exclusions: "A rule that only restates the definition of an opening, the tooth rule ..., the self-blocking law, the neighbour-of-hit law, the CRT double-kill classes ..., the Hardy-Littlewood count, or the `6ab +- a +- b` form of twin columns is **not** a finding; it is noted in one line and the sub-question stops." (L52-55). Closing by label, in advance.
- e10. Filed as restatements: N6 "should be filed there [node 5g], not as a new law" (L285-286); (C) "the branch's frame, not a finding" (L327-328); the frame "a restatement of the horizon lemma; recorded in one line only" (L329-330); N5 "one line of algebra and should be presented as such" (L332-333).
- e11. O3 as a route: P3.1 "(predicted TRUE, and if true it closes O3 as a route)" (L105); "CONFIRMED, and it is what makes N3 level-free" (L133).
- e12. P3.2: "One line, stop." (L112) - the known neighbour-of-hit law.
- e13. The twin-gear-pair count: "That count is `N` of the level below, so it is the same statement, not a second one." (L165-166).

## f. LOOSE ENDS

- f1. N1's exception `q = 53` and whether `L >= d` recurs above 4999: "That happens once in range (`q = 53`) and is not forbidden by anything" (L371-372).
- f2. "Both rules therefore rest on the same unproved size statement" (L375-376) - the statement `L < d` is not taken further.
- f3. P3.3's second half - "whether the openings with an unusually large smallest flanking striker are distinguished in any positional way at the next level" (L113-115): the scorecard's answer gives N6 and "median 11, max 907" (L135-136); no next-level result is reported.
- f4. N4's `L(g) < 2k` is checked at only "the 17 landings whose own walk was also computed" (L278-279).
- f5. P1.2 is marked "proved" (L124) and no proof is written in the document.
- f6. "the question 'does the walk from `q^2` land soon' is decided by the *old* gears: 40% of hops are gear 5, 58% gears 5 and 7" (L359-361). Stated; not followed.
- f7. Filing instructions not shown as done in this document: N6 to node 5g (L286), N5 "should be presented" as one line of algebra (L333), (C) "to the route" (L381-382).
- f8. Free flanks struck by no gear are "the 170 prime quadruplets in the range" (L237-238): noted only.
- f9. Chains are iterated only "while `g_n < 10^6`" (L149).

## g. CONSTRUCTION ARGUMENTS

- g1. The correspondence: "a gear `q <= y` strikes column `u_g` iff `q | g` or `q | g+2`, and `g`, `g+2` are primes greater than `y`", so `u_g` is an opening of `{5..y}` for every prime `y < g` (L25-26). Complete.
- g2. The frame: "a machine has no opening below its own window (every column `k <= q/6` has a member `<= q+1`, hence a member that is either a gear or has a prime factor below `sqrt(q)`)" (L43-45). Complete.
- g3. P3.1: "a gear pair's entire action is a function of its birth column alone - the teeth of `6k-1` and `6k+1` are `+-k`, so nothing but `k` crosses from level `n` to level `n+1`" (L105-107). Completed by N3.
- g4. N1/N4: "the column holding `q^2` has `6k_0 + 1 = q^2`, so `6 k_0 = -1 (mod q)` and `k_0 = -c` - the walk begins standing on one tooth. It therefore has a whole tooth arc of room before the top gear can interfere again, and the arc is `d = 2c mod q`, one third or two thirds of `q`" (L292-295). Stopped at: "whenever `L < d`" (L249-250); "it says nothing about the other `pi(q)` gears, and the walk is exactly what they do" (L366-367).
- g5. N2: "Gear `q` is its smallest striker iff nothing below `q` divides `q^2 - 2`, i.e. iff `q^2 - 2` is prime ... For `q` to be the smallest striker of a *later* traversed column `x`, one member must be `q m` with `m` free of primes below `q`, hence `m >= q` and, `m = q` being the start, `m >= q + 2`: that column is at least `d` further on. So the only way to break N2 is a walk with `L >= d`" (L298-303). Stopped at: "that needs `L >= d` again" (L375).
- g6. N3: "If `h` strikes `k+j` on the lower member then `6(k+j) - 1 = 0 (mod h)`, so `g = 6k - 1 = -6j (mod h)` and `g^2 = (6j)^2 (mod h)`. The members of column `k_0' + i` are `g^2 - 2 + 6i` and `g^2 + 6i`. Substituting removes `k` and `g` entirely." (L306-308). Complete; conclusion "this recursion has no memory: the only datum that crosses a level is the birth column `k`, and even that enters the next level only through `g = 6k-1` as a modulus" (L311-313).
- g7. N5: "`k` is invertible modulo both `6k-1` and `6k+1` (`6k = 1` and `6k = -1` respectively), so `t k = +-k` forces `t = +-1` modulo the gear" (L315-316). Complete.
- g8. N6: "Gear 5's teeth are `+-1 mod 5`, so an opening is at `k = 0, 2, 3 mod 5`; each of those puts at least one of `k+-1` on `+-1 mod 5`, and `k = 0` puts both." (L319-320). Complete.
- g9. P1.3: "moduli `g_1(g_1+2)` and `g_2(g_2+2)` are coprime, so the intersection is a CRT class, non-empty once the window exceeds `g_1^2 g_2^2` columns" (L177-178). Stopped at the stop line.
- g10. N4: "`k_0' = 6k^2 - 2k`, which is `2k` columns below the pair's twin-product column `6k^2`; both are strikes of the pair, and they are consecutive strikes of each member. So the two newest gears each strike the next level's walk interval **once**" (L273-276).
- g11. Interpretation: "The newest gears are almost inert where they are needed ... So the question 'does the walk from `q^2` land soon' is decided by the *old* gears" (L357-360). Stopped at: "None of this bounds a length." (L365).
- g12. P3.2: "the new pair never strikes `k-1` or `k+1` (teeth are never adjacent ...); so flanking strikers are always old gears" (L111-112).

---

## Totals (items per letter, all eight documents)

| doc | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1 record_2run.md | 18 | 25 | 16 | 6 | 15 | 10 | 10 |
| 2 record_bound_attempt.md | 6 | 10 | 4 | 1 | 4 | 4 | 5 |
| 3 record_frame.md | 12 | 17 | 9 | 0 | 13 | 8 | 10 |
| 4 recursive_walk.md | 17 | 32 | 11 | 3 | 14 | 11 | 13 |
| 5 rich_half.md | 13 | 23 | 11 | 4 | 18 | 10 | 12 |
| 6 runs_gain_2026-09-26.md | 19 | 31 | 10 | 0 | 17 | 15 | 15 |
| 7 second_moment.md | 15 | 22 | 10 | 0 | 16 | 10 | 14 |
| 8 self_feeding.md | 14 | 22 | 8 | 3 | 13 | 9 | 12 |
| total | 114 | 182 | 79 | 17 | 110 | 77 | 91 |

Note on d: the counts include items attributed in the documents to "the brief" or to a parent document where the document does not name the owner (doc 1: all six; doc 5: d2-d4 are "the owner's brief"). Items that name the owner or the human directly: doc 2 d1; doc 4 d1-d3; doc 5 d1-d4; doc 8 d1-d3.

LANE 18 COMPLETE
