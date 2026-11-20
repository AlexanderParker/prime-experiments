# docs/chain-conditions.md

## Objects

- Stride: "The stride (gap to the next joint opening) from any open slot is the **mex of the union of the gears' tooth schedules** - the walk ends at the first forward offset no tooth reaches." (L9-10).
- Stride certificate: "complete and per-slot", every interior slot listed with its blocker, e.g. gears {5,7,11,13}, 11 slots from slot 122: "123:[11] 124:[5] 125:[7] 126:[5] 127:[7] 128:[13] 129:[5] 130:[11] 131:[5] 132:[7,13]" (L10-14).
- Chain (k-frame): "adding gear q merges k+1 old strides into one exactly when the k interior openings all lie in **{phi, phi + s} mod q, with s = 3^{-1} mod q** - the two teeth of the new gear at their true separation." (L23-25).
- F_k(M): the maximum stride of machine M in the k-frame; used at L26 ("F_k(17), F_k(19), F_k(23)"), L45, L61, L73 ("F_k = 34"), L76 ("F_k = 43"). Not defined in this document.
- The two frames: adjacent window "{phi, phi+1}" versus the k-frame teeth at separation s (L28-31).
- The census: counts of k=2 and k=3 chains per machine (gears<=13, <=17, <=19) and candidate gear q in 17..43 (L36-40).
- Saturation threshold: "Chains die entirely once (q +- 1)/3 > F_k(M)" (L45).
- Interior distance word of a chain: "(s, q-s) = (8,15) or its mirror (15,8) - residues a -> a+s -> a, span exactly q" (L51-52).
- Gap word of a machine (L25, L63-66); "segmented sieve, gap word as uint8" (L71).
- Chain-extending words: "the exact consecutive gap word (s, q-s, s), span q+s, or a distance = 0 mod q (a single gap of exactly q) adjacent to the pattern" (L53-55).
- Fuel: "the complete inventory of 3-gap words that would permit k=4 - all orientations, all 0-step variants, fifteen word shapes" (L74-75); "k=3 fuel pairs", "k=4 fuel triples" (L86-87); "the fuel table of the current gap word" (L95).

## Laws, each with its status

- Stride = mex of the union of the gears' tooth schedules (L9-10). Status: "Established here ... as working code" (L105); "Everything below is exact and deterministic" (L4).
- One-kill lemma: "gear q contributes at most 2(floor(L/q)+1) teeth to a stretch of L" (L16-17). Status: named lemma, cited. Instance: "in the maximal stride above, gears 11 and 13 sit exactly at their ceilings" (L17).
- Chain condition (L23-25). Status: "(gear-recursion.md section 4a), verified here in the k-frame from an independent implementation"; "Verified exactly: predictions 18, 25, 34 for F_k(17), F_k(19), F_k(23) against their true values." (L22-26).
- Frame-trap count: with the adjacent window, "Its k=2 count came out exactly prod(q-4) - the domino count - for every q" (L28-29). Status: measured, every q tested.
- k-frame teeth never adjacent: "s = +-1 mod q would need q | 2 or q | 4" (L30-31). Status: argued in line.
- k-frame deletion-spacing law: "Qualifying interior distances are = 0 or +-s (mod q), so the **minimum qualifying distance is min(s, q-s) = (q +- 1)/3**" (L42-43). Status: "the adjacent-frame version, >= q-1, proved in gear-recursion.md section 4; divide by 3" (L43-44); listed under "Established here" as "the k-frame deletion-spacing constant (q +- 1)/3" (L105-106).
- Saturation: "Chains die entirely once (q +- 1)/3 > F_k(M) - the saturation threshold, visible as the zeros." (L45). Status: stated; zeros in the census table (L37-40).
- Census table (L36-40): gears<=13, k=2: 72, 60, 20, 12, 12, 0, 0 for q = 17, 19, 23, 29, 31, 37, 41; gears<=17, k=2: 1088, 494, 380, 380, 64, 12 for q = 19..41; gears<=19, k=2: 11488, 9452, 9492, 2836, 632, 632 for q = 23..43; gears<=19, k=3: 62, 0, 4, 0, 0, 0. Status: exact enumeration.
- "The 62 at (gears<=19, q=23) reproduces the corpus's census number independently." (L46).
- "Maximum k observed anywhere: 3. New data point: k=3 also occurs at q=31 (4 runs)." (L47). Status: measured at these sizes; superseded by the addendum (L80).
- Anatomy: "All 62 k=3 runs at (gears<=19, q=23) have interior distance word **(s, q-s) = (8,15) or its mirror (15,8)** ... 31 of each orientation." (L51-52). Status: measured, 62 of 62.
- Span law: "same-residue openings are >= q apart, and alternating distance pairs sum to >= q, so a run of k openings has **span >= floor((k-1)/2) * q**" (L59-60). Status: "Provable by pigeonhole on the two residue values" (L59).
- gears<=23: "(7.95M openings, F_k = 34): for every candidate q in {29..43}, the complete inventory of 3-gap words that would permit k=4 ... is **empty**." (L73-75). Status: exhaustive over one period.
- gears<=29: "(214.7M openings, F_k = 43) ... At q = 31 there are exactly **four** qualifying triples - all the same word `(10, 21, 10)`, the minimal alternation `(-s, +s, -s)` with span 41 = q + 10 - forming two mirror pairs about the period midpoint (the four starting positions sum pairwise to exactly P)." (L76-79). "**k = 4 chains exist** at (gears<=29, q=31)" (L80). Status: exhaustive over one period.
- gears<=31 fuel table "(period 3.34e10, streamed)": k=3 fuel pairs 70964, 2, 0, 0, 224 and k=4 fuel triples 216, 0, 0, 0, 0 for q = 37, 41, 43, 47, 53 (L83-87).
- "gap 16 next to 31 (the q=47 requirement) never occurs, while 18 next to 35 (q=53) occurs 224 times" (L90-91). Status: measured at gears<=31.
- "there is no universal bound k <= 3." (L97). Status: by the instance at L76-80.
- "at gears<=29 the k=4 fuel is 4 occurrences among 214.7M gaps, and the k=3 fuel counts collapse with q (13000 at q=31, 374 at q=37, zero from q=41 on)" (L99-101). Status: measured.

## Regularities whose mechanism is open

- Maximal chains are only the minimal alternation: "Maximal chains are the minimal alternation, nothing else occurs." (L52-53); 62 of 62, 31 per orientation. mechanism: open for why no other word occurs.
- The four k=4 triples at (gears<=29, q=31) are "all the same word `(10, 21, 10)`" in "two mirror pairs about the period midpoint" (L76-79). The mirror pairing is stated; mechanism: open for all four being the same word.
- Fuel "sharply non-monotone in q" at gears<=31: 70964, 2, 0, 0, 224 (L83-87); "adjacency of the specific lift values is pure word-arithmetic" (L90). Why 16|31 never occurs and 18|35 occurs 224 times is not given.
- "Fuel explodes one machine after first appearing (4 triples at y=29/q=31, then 216 at y=31/q=37)" (L89). mechanism: open.
- k=3 at gears<=19 is non-monotone in q: 62 at q=23, 0 at q=29, 4 at q=31 (L40, L47). Recorded as a "New data point"; mechanism: open.
- Visible in the census table and not remarked on by the document: equal counts at neighbouring q - 12 and 12 (gears<=13, q=29, 31), 380 and 380 (gears<=17, q=29, 31), 632 and 632 (gears<=19, q=41, 43), while gears<=19 gives 9452 and 9492 at q=29, 31 (L37-39).

## Construction arguments

- Stride as mex: "the walk ends at the first forward offset no tooth reaches. The certificate is complete and per-slot" (L10-11). Stated complete for a fixed machine (Level 1).
- Supply cap: "Supply is capped by the one-kill lemma: gear q contributes at most 2(floor(L/q)+1) teeth to a stretch of L ... Long strides require near-maximal efficiency from every gear (the corpus's section 37b, reproduced at slot level)." (L16-18).
- Chain condition: "adding gear q merges k+1 old strides into one exactly when the k interior openings all lie in {phi, phi + s} mod q ... The new maximum stride is then computable from the old gap word alone." (L23-25). Continued into the census;
- Teeth never adjacent: "the k-frame teeth are never adjacent (s = +-1 mod q would need q | 2 or q | 4)" (L30-31). Complete.
- Saturation: "Qualifying interior distances are = 0 or +-s (mod q), so the minimum qualifying distance is min(s, q-s) = (q +- 1)/3" and "Chains die entirely once (q +- 1)/3 > F_k(M)" (L42-45). Complete as stated.
- Span law: "same-residue openings are >= q apart, and alternating distance pairs sum to >= q, so a run of k openings has span >= floor((k-1)/2) * q. Combined with 'consecutive openings <= F_k(M) apart' this bounds k only when F_k(M) < q/2 - and the regime that matters has F_k(M) >> q.
- k=4 requirement: "A k=4 run would require the exact consecutive gap word (s, q-s, s), span q+s, or a distance = 0 mod q (a single gap of exactly q) adjacent to the pattern - enumerable conditions on the gap word" (L53-55).

## The owner's words

none (the document is headed "Session of 2026-08-17, following the openings/slip line", L4; no instruction or statement of the human is quoted)

## Open leads

- "**does the word (s, q-s, s) ever occur in the gap word of a machine, and how often?**" (L64-65). The "ever" half is answered in the addendum (L76-80); "how often" is carried to the Status block (L109-110) and not answered.
- "a distance = 0 mod q (a single gap of exactly q) adjacent to the pattern - enumerable conditions on the gap word, none present at this size" (L54-55). The 0-step variants are included in the gears<=23 inventory (L74-75); no later statement on whether the gap-of-exactly-q variant occurs at gears<=29 or <=31.
- "A hypothesis this data supports: the corpus's unexplained gear-37 anomaly (increment +90 = 2.432q, section 5.4) is the fuel-rich case ... while the tiny +9 increment at gear 41 matches its near-empty fuel ... The lumpy increments of the gear recursion would then be readable in advance from the fuel table of the current gap word." (L91-95). Stated as a hypothesis; no test in this document.
- "Any aggregate bound for pathway 7.1 must therefore handle growing k, weighted by the extreme rarity of the fuel words" (L98-99). Nothing later in this document.
- "Open, sharpened: bound the occurrences of the chain-extending words ((s, q-s, s) and gap = 0 mod q adjacent to an (s, q-s) alternation) in the gap word of a machine. Each such word is a forced configuration in the sense of forbidden-configurations.md, so the minimal-size law and the factorisation law apply to it - that is the natural next tool to bring to bear." (L109-112). Last lines of the document; not picked up here.
- "the joint distribution of adjacent gaps modulo q - the same object pathway 7.1 needs, now reduced to specific forbidden/required words" (L66-67). Not picked up beyond the fuel tables.
