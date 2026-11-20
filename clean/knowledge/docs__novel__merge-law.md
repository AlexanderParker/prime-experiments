# docs/novel/merge-law.md

## Objects

1. Machine M(y) - "the set of "gears" q = 5, 7, ..., y (odd primes), acting on slot space: slot k stands for the pair (6k-1, 6k+1), and gear q blocks slot k exactly when k = +-6^{-1} mod q (its two "teeth")" (L5-7).
2. Openings / exposed set E and period P - "The unblocked slots ("openings") repeat with period P = product of the gears" (L7-8); "exposed (opening) set E" (L16).
3. F(M) - "the largest gap between consecutive openings - the paired / twin Jacobsthal function in the 6k+-1 frame" (L8-9).
4. Gap word g_1, g_2, ... - "the cyclic sequence of differences of consecutive openings" (L16-17).
5. Teeth of the new gear - "q' be a prime coprime to P with teeth {c, q'-c} mod q', c = 6^{-1} mod q'" (L17-18).
6. E' (the new exposed set) - "E' = { x in [0, Pq') : x mod P in E, x mod q' not a tooth }" (L18-19).
7. Lap l - "Lap l covers [lP, (l+1)P) and is E with two residue classes mod q' deleted (the teeth as seen from lap l); the deleted pair shifts by -P mod q' per lap" (L21-23).
8. Chain / run of k consecutive openings deleted together, with "padded" and "literal" links - "0 mod q' = both kills on the same tooth, a "padded" link; +-2c mod q' = opposite teeth, a "literal" link" (L27-31).
9. F2(M) - "the largest sum of two adjacent old gaps" (L35).
10. span(w) and FS_max(w; M) - "for a word w (a chain's interior-gap sequence), span(w) = its sum and FS_max(w; M) = the largest sum of the two flanking gaps over occurrences of w in the old gap word" (L35-37).
11. Adjacent frame - "gear 3 included, teeth {o, o+1} mod q, all lengths x3; there the tooth-difference set is {0, +-1} mod q'" (L47-48).
12. Merged window / qualifying spectrum Q_j - "every gap of M+q' is a window sum of old gaps whose interiors are killed (merged window), hence residue-qualifying" (L74-76); "the old machine's `F_2` and qualifying-spectrum scan" (L95).
13. The ladder - "a LADDER of FOUR CONSECUTIVE STEPS, all hypothesis-free (proofs/Ladder.lean ...)" (L83-85), collected as `Ladder.D_ladder` (L92).
14. `f_next` - "Production reimplementation: `rust3/src/machine.rs` `f_next` (returns F(M+q') plus a witness Merge)" (L117-118).

## Laws, each with its status

1. (a) Lap structure: "every phase of gear q' occurs in exactly one lap, and **each opening of M is deleted in exactly 2 of the q' laps** (once per tooth)" (L23-25). Status: paper proof, `docs/gear-recursion.md` sections 3-4a (L105-106); "the lap structure and chain-condition exactness are NOT formalised" (L124-125).
2. (b) Chain condition: a run of k consecutive openings is deleted together in some lap iff "the partial sums of the k-1 interior gaps all lie in {0, +-2c} mod q'"; Status: paper proof (L105-106); "verified against the transform in 15 cases spanning gear sets to 19 and added gears to 31 - exact agreement every time" (L111-112); at scale "predicted F(M+q') = 58 (29->31), 88 (31->37), 90/91 (37->41 probes), 92 (q = 53)" (L115-116); not formalised (L124-125).
3. (c) The law: "F(M+q') = max( F2(M),  max over compatible w of [ span(w) + FS_max(w; M) ] )" (L39), "an identity, not a ceiling" (L41). Status: "**PROVED (elementary paper proof) + SCRIPT-VERIFIED (finite, exact); the law itself is not kernel-checked**" (L69-70); "verified exactly at all six consecutive steps 11->13 .. 29->31, and consistent with the padded winner at 31->37" (L113-114).
4. "the word list and compatibility depend on q' mod 210 alone, only occurrences and flanks come from M" (L41-42). Status: cited to constructor.md R21; no separate status given here.
5. "The k = 1 case (no interior gaps, always available) gives F(M+q') >= F2(M) unconditionally." (L44-45). Status: part of the paper-proved law.
6. Same statements "hold verbatim in the adjacent frame" (L47-48). Status: stated; no separate verification cited.
7. Bound form, kernel: `MergeLaw.newgap_le` / `newgap_le_max` / `D_of_qualmax` (proofs/MergeLaw.lean): "`F(M+q') <= max(F2, max_j Q_j)` - merge law + residue necessity, abstract in the machine" (L72-77), with `interior_gap_mod`, `floor_of_mod` (L75-76). Status: "KERNEL-CHECKED since round 21".
8. `Machine23.g23_le` "(every machine-23 gap <= 47)" and `Machine23.D_at_19_23` "((D) at alpha=3, no hypotheses)" (L78-79). Status: kernel.
9. Ladder rungs, kernel, "all hypothesis-free" (L83-90): `Ladder.D_at_11_13` g13 <= 20 = F(11)+13 "(criterion 20, TIGHT)"; `Ladder.D_at_13_17` g17 <= 28 = F(13)+17 (criterion 26); `Ladder.D_at_17_19` g19 <= 37 = F(17)+19 (criterion 35); `Machine23.D_at_19_23` g23 <= 48 = F(19)+23 (criterion 47); collected as `Ladder.D_ladder` (L92).
10. `MergeLaw.newgap_le_step` - "locate both endpoints of a new gap in the old enumeration, check the interior is killed, telescope" (L93-94). Status: kernel.
11. Hypothesis-explicit rungs: `Ladder.D_at_23_29` "(Mechanic's corrected F_2(23)=39, max_j Q_j(23;10)=60, budget 63)" and `Ladder.D_at_37_41` "(F_2(37)=90, max_j Q_j(37;41)=91, budget 129)" (L95-98). Status: kernel, conditional on stated hypotheses.
12. Transform equals direct construction "for four extensions (gears to 7 plus 11, to 11 plus 13, to 13 plus 17, to 17 plus 19), matching not only the maximum but the **entire gap histogram**" (L108-110). Status: script-verified (`research/gear_recursion.py`), 4 cases, 0 exceptions.
13. `rust3` `f_next`: tests `merge_law_matches_known_ladder` (5 ladder steps) and `merge_law_agrees_with_direct_construction` (brute-force cross-check at 4 steps); "24 gearsuite tests green" (L117-120). Status: tested.
14. `proofs/Spectrum.lean` - `merged_eq` ("a merged run of l interior gaps plus two flanks spans exactly l+2 consecutive gaps, i.e. merged length IS a window sum"), `merged_le_spectrum`, `merged_le_of_shallow`; "These formalise "new gap = window sum of old gaps" and F(M+q') <= F_{k_max+1}(M)" (L121-125). Status: kernel-checked fragment.
15. "literal chains have at most 6 members, every gear, forever - constructor.md R20" (L133). Status: cited, no status given in this document.
16. Tolerance theorem (constructor.md R14): the increment statement "F(M+q') - F(M) <= alpha*q'" ... "closes the route for any fixed alpha at the measured scale" (L129-131). Status: cited as a theorem of another document.

## Regularities whose mechanism is open

1. The four ladder rungs each satisfy g_{q'} <= F(M)+q' (L87-90), and only 11->13 is marked "TIGHT" (criterion 20 = bound 20) while the others have criterion below the bound (26/28, 35/37, 47/48). Each rung is a separate kernel scan; mechanism: open for the bound holding at every rung is given, and L100-103 records that the law "is ONE-STEP".
2. "the word list and compatibility depend on q' mod 210 alone" (L41-42) - stated with a pointer to constructor.md R21; mechanism: open.
3. "consistent with the padded winner at 31->37" (L113-114) - the winner at 31->37 being a padded chain is stated, not explained here.

## Construction arguments

1. "Adding a gear only deletes openings, deletions merge the gaps either side" (L12-13), hence "every new gap is a sum of consecutive old gaps" (L27-28). Carried to: kernel `merged_eq` "merged length IS a window sum" (L121-123). Does not stop.
2. "Since gcd(P, q') = 1 the shift generates, so every phase of gear q' occurs in exactly one lap, and **each opening of M is deleted in exactly 2 of the q' laps**" (L23-25).
4. "The k = 1 case (no interior gaps, always available) gives F(M+q') >= F2(M) unconditionally." (L44-45). Complete as stated.
5. "the law is ONE-STEP. It consumes an F_2 and a qualifying spectrum and produces neither, so rungs cannot be chained without a fresh scan of each machine in turn" (L100-102).

## Open leads

1. "the law itself is not kernel-checked" (L69-70); "The exact-computation form of the law (the full histogram transform) remains paper+script only." (L80-81).
2. "the lap structure and chain-condition exactness are NOT formalised" (L124-125).
3. Rungs above the scannable range are "recorded hypothesis-explicitly" - `Ladder.D_at_23_29`, `Ladder.D_at_37_41` (L95-98); the hypotheses are not discharged in this document.
4. "the one open link (a proved bound on the aggregate increment constant C)" (L144-145).
5. One-tooth specialisation: "the identical argument with one tooth instead of two computes the ordinary Jacobsthal g(p_{k+1}#) from the gap word of p_k# - which, as far as searched, no published algorithm does either" (L138-140; again L148-149). Stated as an implication; no run of it is reported here.
7. "Polignac gap questions: the same machinery runs for any even difference class (see the project's polignac-cap and twin-percentile entries)" (L150-151) - pointer only.
8. "90/91 (37->41 probes)" (L116) - two values from "probes", not resolved to one here.
9. 31->37 checked only as "consistent with the padded winner" (L114), not listed among the exactly verified steps (L113).
