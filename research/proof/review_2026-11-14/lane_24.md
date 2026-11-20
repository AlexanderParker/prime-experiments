# Lane 24 reader report (review 2026-11-14)

Reader for lane 24. Fresh context. Reports what is written in the listed files; no evaluation, no outside knowledge.

## Files and line ranges read

READING STATUS: COMPLETE. Every line in the lane 24 list was read, in the order listed, with the Read tool. Nothing in the list was left unread. Nothing outside the list was read (the list file itself excepted).

1. docs/band-attribution.md : lines 1-54 (whole file) - read
2. docs/chain-conditions.md : lines 1-112 (whole file) - read
3. docs/class-tree.md : lines 1-260 (whole file) - read
4. docs/covering-bound-route.md : lines 1-1537 (whole file) - read (reported as stretches 4A lines 1-767 and 4B lines 768-1537)
5. docs/forbidden-configurations.md : lines 1-555 (whole file) - read
6. docs/gap-without-lattice.md : lines 1-85 (whole file) - read
7. docs/gear-at-infinity.md : lines 1-111 (whole file) - read
8. docs/gear-recursion.md : lines 1-415 (whole file) - read
9. docs/pair-anatomy.md : lines 1-143 (whole file) - read
10. docs/state-walk.md : lines 1-62 (whole file) - read
11. docs/twin-prime-program.md : lines 1-1202 only - read (reported as stretches 11A lines 1-636, 11B lines 637-997, 11C lines 998-1202); lines 1203-3169 belong to another lane and were not read

Total: 11 documents, 4,536 lines.

Note on cross-references: where an item says another document "picks up" a loose end, that document is one of the eleven above. No claim is made about documents outside this lane.

Conventions: "L12" = source line 12 of the document named in the section heading. Quotes are verbatim from the source. Each item is one top-level bullet.

---

## 1. docs/band-attribution.md (lines 1-54, whole file)

### a. OBJECTS

- Bands: "Bands are `B_h = (p_h^2, p_{h+1}^2]` over consecutive primes" (L4).
- Candidate pair and its band: "a candidate pair `(6k-1, 6k+1)` lives in the band containing its midpoint" (L4-5).
- Root gear of a composite member: "each composite member is attributed to its root gear `q = lpf(m)` (unique by law L2), and `q` to the band containing it" (L5-6).
- The attribution matrix: band (of the pair's midpoint) by band (of the root gear), "Computed over all 10^6 candidate pairs to midpoint `6*10^6` (168 bands)" (L3-4); printed to band <=53^2 at L13-21, columns cand / twin / dead / root-gear bands <=3^2, <=5^2, <=7^2, <=11^2.
- Fresh blocks: "in any band, gear `q`'s fresh blocks sit at `q*r` with `r` running over the *primes* in `band/q`" (L7-8).
- Fresh semiprimes / fresh-kill census: "fresh semiprimes `q*r` with `r` prime; the rest decompose recursively. The fresh-kill census pairs gear bands with cofactor bands far above them" (L34-36).
- One-away dead pair and lone killer: "'one-away' - exactly one composite member" (L37-38); "The lone killer's band distribution" (L38).
- Tower-half: "the band containing `sqrt` of band `h`'s numbers" (L24).

### b. EXACT LAWS

- Root gear uniqueness: "its root gear `q = lpf(m)` (unique by law L2)" (L5-6). Status: cited as law L2.
- Lower-triangular cutoff: "deaths in band `h` draw root gears only from bands up to the tower-half ... a hard lower-triangular cutoff, exact by law L3" (L23-25). Status: cited as exact by law L3.
- Per-band ledger: "every band contributes, matching the exact `2/q` ledger per band" (L31); "The counts are consistent with (and implied by) the exact `E_q = 0` ledger" (L47-48). Status: called exact; no kernel name given here.
- Measured, to midpoint 6e6: "Gears `{5,7}` account for 39.60% of all 1,587,153 member-kills; `{11..23}` for 24.57%; band `<=7^2` (gears 29..47) for 9.41%" (L29-30).
- Measured, to 6e6: "50.5% of composite members are fresh semiprimes `q*r` with `r` prime" (L33-34).
- Measured, to 6e6: "Of 962,085 dead pairs, 337,017 were 'one-away'"; lone killer's band distribution "`{5,7}` 45.9%, `{11..23}` 23.2%, then a fat tail with ~15% from bands `<=11^2` upward" (L37-39).
- Measured, to 6e6: "from band `<=13^2` on, the lone-killing member is a semiprime in essentially every case (from `<=19^2` on: every case without exception)" (L39-40). Exception count from <=19^2 on: 0; from <=13^2 on: "essentially every case" (no number given).
- Matrix rows (L14-21), e.g. band <=53^2: cand 100, twin 13, dead 87, root-gear bands 63 / 37 / 19 / 1. Status: computed by `research/band_attribution.py`.

### c. UNEXPLAINED REGULARITIES

- Lone killers in high bands are semiprimes without exception from band <=19^2 on (L39-40). The document names it ("high-band killers act *exclusively* through fresh semiprime re-entry - the 'coprime blocking' mechanism", L41-42) but gives no derivation of why the exception count is zero.
- "the shares decay slowly - every band contributes ... No band is negligible" (L31-32). Tied to "the exact `2/q` ledger per band" by the word "matching"; no further mechanism.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- The matrix as a route to a bound: "The matrix quantifies the cascade; it does not bound anything. The counts are consistent with (and implied by) the exact `E_q = 0` ledger. Its value is locational" (L47-48); "This sharpens where the open bound lives; it does not move it." (L53-54). Class (iv): closed as counts implied by a ledger. No refuting instance quoted.

### f. LOOSE ENDS

- "Any by-construction argument for the persistence of twins must therefore control the placement of the products `q*r` against the 1,5 slots - a bilinear statement about pairs of machine outputs, not a per-gear statement." (L51-53). Nothing later in this document picks it up.
- "the fragile, invisible-from-below cases of section 23b" (L42-43): pointer to twin-prime-program.md section 23b; nothing further here.
- "(shown to band <=53^2; full matrix from the script)" (L11): the remaining rows up to band 168 are not in the document.

### g. CONSTRUCTION ARGUMENTS

- Feedback argument: "in any band, gear `q`'s fresh blocks sit at `q*r` with `r` running over the *primes* in `band/q`, so the machine's blockers in each band are its own output from lower bands, re-entered as structure (the concrete form of the feedback loop of `twin-prime-program.md` section 17d)" (L7-9). Stopped at L47 "The matrix quantifies the cascade; it does not bound anything." and L51-54 (the "bilinear statement" sentence; "it does not move it").
- Cutoff argument: "deaths in band `h` draw root gears only from bands up to the tower-half (the band containing `sqrt` of band `h`'s numbers) - a hard lower-triangular cutoff, exact by law L3" (L23-25). Stated as complete; not continued.
- Locational argument: "volume pressure on twin candidates comes from the small gears, whose lattices any window sees in full; the *deciding* pressure at the margin comes from semiprime re-entry of primes from far-away bands, which is precisely the bounded-depth-invisible mechanism" (L48-51). Stopped at L53-54 "This sharpens where the open bound lives; it does not move it."

---

## 2. docs/chain-conditions.md (lines 1-112, whole file)

### a. OBJECTS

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

### b. EXACT LAWS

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

### c. UNEXPLAINED REGULARITIES

- Maximal chains are only the minimal alternation: "Maximal chains are the minimal alternation, nothing else occurs." (L52-53); 62 of 62, 31 per orientation. No mechanism given for why no other word occurs.
- The four k=4 triples at (gears<=29, q=31) are "all the same word `(10, 21, 10)`" in "two mirror pairs about the period midpoint" (L76-79). The mirror pairing is stated; no mechanism for all four being the same word.
- Fuel "sharply non-monotone in q" at gears<=31: 70964, 2, 0, 0, 224 (L83-87); "adjacency of the specific lift values is pure word-arithmetic" (L90). Why 16|31 never occurs and 18|35 occurs 224 times is not given.
- "Fuel explodes one machine after first appearing (4 triples at y=29/q=31, then 216 at y=31/q=37)" (L89). No mechanism.
- k=3 at gears<=19 is non-monotone in q: 62 at q=23, 0 at q=29, 4 at q=31 (L40, L47). Recorded as a "New data point"; no mechanism.
- Visible in the census table and not remarked on by the document: equal counts at neighbouring q - 12 and 12 (gears<=13, q=29, 31), 380 and 380 (gears<=17, q=29, 31), 632 and 632 (gears<=19, q=41, 43), while gears<=19 gives 9452 and 9492 at q=29, 31 (L37-39).

### d. OWNER'S WORDS

none (the document is headed "Session of 2026-08-17, following the openings/slip line", L4; no instruction or statement of the human is quoted)

### e. CLOSINGS

- The adjacent-window version of the chain condition (L28-32). Class (i) with an in-line argument: "A first version used the adjacent window {phi, phi+1}. Its k=2 count came out exactly prod(q-4) - the domino count - for every q, which exposed the error: dominoes fit an adjacent window trivially, but the k-frame teeth are never adjacent (s = +-1 mod q would need q | 2 or q | 4)."
- The bound k <= 3 (L97). Class (i): "At q = 31 there are exactly **four** qualifying triples ... Each gives four consecutive openings in one window of gear 31, so **k = 4 chains exist** at (gears<=29, q=31)" (L76-80); "Consequence: there is no universal bound k <= 3." (L97).
- Bounding k by gap structure alone (L59-63). The span law "bounds k only when F_k(M) < q/2 - and the regime that matters has F_k(M) >> q. So gap structure alone cannot bound k (consistent with the corpus's section 5.5)". Nearest class (ii): an in-document argument that the tool gives no bound in the regime; no refuting instance quoted at this point (the k=4 instance comes later, L76-80).

### f. LOOSE ENDS

- "**does the word (s, q-s, s) ever occur in the gap word of a machine, and how often?**" (L64-65). The "ever" half is answered in the addendum (L76-80); "how often" is carried to the Status block (L109-110) and not answered.
- "a distance = 0 mod q (a single gap of exactly q) adjacent to the pattern - enumerable conditions on the gap word, none present at this size" (L54-55). The 0-step variants are included in the gears<=23 inventory (L74-75); no later statement on whether the gap-of-exactly-q variant occurs at gears<=29 or <=31.
- "A hypothesis this data supports: the corpus's unexplained gear-37 anomaly (increment +90 = 2.432q, section 5.4) is the fuel-rich case ... while the tiny +9 increment at gear 41 matches its near-empty fuel ... The lumpy increments of the gear recursion would then be readable in advance from the fuel table of the current gap word." (L91-95). Stated as a hypothesis; no test in this document.
- "Any aggregate bound for pathway 7.1 must therefore handle growing k, weighted by the extreme rarity of the fuel words" (L98-99). Nothing later in this document.
- "Open, sharpened: bound the occurrences of the chain-extending words ((s, q-s, s) and gap = 0 mod q adjacent to an (s, q-s) alternation) in the gap word of a machine. Each such word is a forced configuration in the sense of forbidden-configurations.md, so the minimal-size law and the factorisation law apply to it - that is the natural next tool to bring to bear." (L109-112). Last lines of the document; not picked up here.
- "the joint distribution of adjacent gaps modulo q - the same object pathway 7.1 needs, now reduced to specific forbidden/required words" (L66-67). Not picked up beyond the fuel tables.

### g. CONSTRUCTION ARGUMENTS

- Stride as mex: "the walk ends at the first forward offset no tooth reaches. The certificate is complete and per-slot" (L10-11). Stated complete for a fixed machine (Level 1).
- Supply cap: "Supply is capped by the one-kill lemma: gear q contributes at most 2(floor(L/q)+1) teeth to a stretch of L ... Long strides require near-maximal efficiency from every gear (the corpus's section 37b, reproduced at slot level)." (L16-18). Stopped at L18; no bound is drawn from it.
- Chain condition: "adding gear q merges k+1 old strides into one exactly when the k interior openings all lie in {phi, phi + s} mod q ... The new maximum stride is then computable from the old gap word alone." (L23-25). Continued into the census; stopped at L62-63 (next item).
- Teeth never adjacent: "the k-frame teeth are never adjacent (s = +-1 mod q would need q | 2 or q | 4)" (L30-31). Complete.
- Saturation: "Qualifying interior distances are = 0 or +-s (mod q), so the minimum qualifying distance is min(s, q-s) = (q +- 1)/3" and "Chains die entirely once (q +- 1)/3 > F_k(M)" (L42-45). Complete as stated.
- Span law: "same-residue openings are >= q apart, and alternating distance pairs sum to >= q, so a run of k openings has span >= floor((k-1)/2) * q. Combined with 'consecutive openings <= F_k(M) apart' this bounds k only when F_k(M) < q/2 - and the regime that matters has F_k(M) >> q. So gap structure alone cannot bound k" (L59-63). Exact stopping line: L62-63; what the document says remains: "the arithmetic of which specific gap words occur" (L63-64).
- k=4 requirement: "A k=4 run would require the exact consecutive gap word (s, q-s, s), span q+s, or a distance = 0 mod q (a single gap of exactly q) adjacent to the pattern - enumerable conditions on the gap word" (L53-55). Stopped at L109-112 ("Open, sharpened: bound the occurrences of the chain-extending words").

---

## 3. docs/class-tree.md (lines 1-260, whole file)

### a. OBJECTS

- The class tree: "**A node at level i** = a residue class mod P_i = a spot description under every umbrella so far." (L7). "The tree the umbrella picture suggests is a real object (the turn-law tree of `twin-prime-program.md` section 17e; the nested classes of section 1h)" (L3-5).
- Children: "**Adding gear q** splits each node into q children - the q phases the new gear can present, one per lap of the old machine. The turn law kills exactly 2 of them (the children landing on the new gear's teeth, positions closed-form from the slip); q-2 survive, the shield-child (= 0 mod q) among them." (L8-11).
- Fully-shielded branch: "k = 0 mod everything (slot 0, primorial multiples); generic twins are all-umbrella branches." (L13-14).
- Smallest-representative-first search: "the constructor, tree-shaped" (L27-28).
- The sideways step: "When a branch dies and the search steps to a sibling, the sibling class's smallest representative can jump by primorial-scale amounts (the CRT-dial lesson: changing one level's residue moves the representative by that level's idempotent)." (L31-33).
- Sufficient sub-set / graded window: "gears <= z are exact on slots whose members stay below nextprime(z)^2. The subset needed depends on where in the window you look, not on the window top." (L48-50).
- Depth needed for a twin: "depth = isqrt(twin member + 2)" (L52).
- Event horizon: the top gear's "whole unique contribution is the boundary: its self-pair at the bottom edge and its square at the horizon" (L72-73).
- Nudge home: "nudge home 595 of the {5,7,11,13} machine is (3569, 3571)" (L78-79). Not defined further here.
- Layer: "one layer = one prime retiring into the working set, horizon advancing y^2 -> y'^2." (L81-82).
- Pseudo-twin: "a pseudo-twin like (209,211) = (11*19, prime) that only q can unmask" (L96); "PT = pseudo-twin (partner prime, the deciding kills)" (L175).
- Minimal subset: the smallest gear set that is exact on the window (L93-105).
- Fragile slot: "'q is necessary' = 'q owns a lone-killer fragile slot in the window'" (L108-109); "fragile (degree 1 - the deciding pseudo-twin slots)" (L196-197).
- Square gate: "descending exclusion halts at the first q with q^2 - 2 prime, because a gear's square is its first root kill" (L131-133). Floor-setters: "Gears with q^2 - 2 prime are permanent floor-setters, each owning an eternal square pseudo-twin." (L146).
- Coprimes of a gear (the second killer category after squares): catalogued per gear for the 23-window, with pseudo-twin count and in-set/out-set split (L153-164); "in-set coprimes are the crossed teeth of the pair machines (143, 221, 437)" (L167-168).
- Territory map: "Per gear: shadow zone (< q^2, always covered by smaller gears), then the root-kill territory [q^2, 169)." (L174-175).
- Overlap map / degree census: twins (degree 0), fragile (degree 1), double, hub (L196-199). Hub: "slot 24 = (143,145): the 11x13 product plus gear 5 on the partner - a pair-lattice act landing inside a lower gear's lattice" (L198-199).
- Joint umbrella and umbrella-jumping: "a twin IS a slot whose joint umbrella exists over the certifying set (graded depth: gears <= sqrt(member)). Umbrella-jumping - next joint umbrella, read its interval in closed form, hop past" (L214-216).
- Stack certificate: "per-gear rooms, minima = the binding gears" (L221); example slot 23 = (137,139) "pinched to width 1 from three directions" (L221-223).
- Stride/window ratio (L227-232, L249-254).

### b. EXACT LAWS

- Turn law on children: kills exactly 2 of q; q-2 survive (L9-10). Status: cited (turn law).
- "**The tree is never extinct**: every node has >= q-2 >= 3 children (prod(q-2) >= 1, proven)." (L12). Status: proven.
- "**Sound prune (proven, section 17e):** the level-i ancestor of slot k is k mod P_i <= k, so discarding branches whose smallest representative exceeds the search bound never loses an answer within the bound." (L25-27). Status: proven, cited to twin-prime-program.md section 17e.
- "The tree provably always has open branches, and one within F_k(y) of any point" (L33-34). Status: "provably".
- "**No subset covers the whole window.** Every gear's square is an in-window root kill on a candidate (q^2 = 1 mod 6 always - squares of gears are always right members), so dropping gear q falsely opens slot (q^2-1)/6 whenever q^2-2 is prime." (L44-46). Instance: "Drop 13 from the y=13 set and slot 28 = (167, 169) reports as a twin." (L46-47).
- Graded window (L48-50). Status: stated as a "one-line fact".
- First-twin depth table (L54-58): y = 41, 109, 197, 389; first twins (59,61), (137,139), (227,229), (419,421); depth 7, 11, 15, 20; gears kept 2/11, 3/27, 4/43, 6/75. Status: measured, four rows. "Needed depth averages 0.42*sqrt(6y)" (L60). "(17,19) needs zero gears >= 5" (L61).
- "'the first twin sits close above y' is an empirical input (corpus 12a: within 169 of y for all y <= 3163)" (L61-63). Status: measured, y <= 3163, no exceptions stated.
- "**Event-horizon theorem** (two lines, verified y = 13..79): any composite member strictly inside (y, y^2) has a prime factor <= sqrt(M) < y, so the top gear is never the root cause of an interior kill - gears STRICTLY BELOW y decide the open interior exactly." (L70-72). False positives "precisely when y^2 - 2 is prime (167, 359, 839, 1367, 1847, 2207, 3719, 5039 across the tested range)" (L74-75). "The exclusion works exactly once per window: the second gear's square lies strictly inside." (L75-76).
- "the primorial-scale unwind does NOT always yield twins - nudge home 595 of the {5,7,11,13} machine is (3569, 3571) with 3569 = 43*83." (L78-79). Status: instance.
- "**Layer law** (verified for the nine layers 13->17 .. 43->47)": the newly activated gear's entire novel workload is "1. retro-closing the old horizon square y^2 (owed iff y^2-2 prime), and 2. the slots y*c for primes c in (y, y'^2/y) - one to three explicit numbers per layer (Bertrand: y'^2/y < 4y) - each owed iff its partner member is prime." (L81-86). "Seven of nine tested layers owe nothing in-band at all; the exceptions are 221 = 13*17 (beside prime 223) and 437 = 19*23 (beside prime 439)." (L88-90). Status: verified on nine layers, 2 exceptions named.
- "Necessity law: gear q is needed iff one of its root kills pairs with a PRIME partner in the window ... Verified exact for y = 13..59" (L95-96); table L98-105 (y=13 minimal {5,7,13}, dropped 11; y=17 dropped 17; y=23 dropped 23; y=31 dropped 31; y=41 dropped 41; y=47 dropped 41; y=59 dropped 53, 59).
- "The minimal set is all gears minus the newest one or two, and droppability is transient (11 returns at y=17 when the window reaches (209,211); 41 survives dropped through y=47)." (L107-108). Status: read from the table, y = 13..59.
- 13-set downward exclusion: "{5,7} alone reproduce every twin in the window, recovering (11,13) itself, with only the conceded horizon slot (167,169) false. 11's five window kills, accounted: 11 = real twin; 55, 77 caught on the member side (by 5, by 7); 121, 143 caught on the partner side (119 = 7*17, 145 = 5*29)." (L115-118). Status: worked example.
- "The floor: gear 7 is indispensable - (47,49) and (77,79) each pair a 7-root-kill with a prime." (L124-125).
- Square gate (L129-146): "descending exclusion halts at the first q with q^2 - 2 prime, because a gear's square is its first root kill (q^2 < q*r), met before any coprime." Table L135-141 (windows 13 to 47..59, stop gears 7, 13, 19, 29, 37, 43/47). "The governing sequence is the primality of q^2 - 2 down the gear list (prime at 5, 7, 13, 19, 29, 37, 43, 47; composite at 11, 17, 23, 31, 41, 53, 59 in range). Exclusion depth = the run of consecutive composites from the top" (L143-145). Status: "Corrected by exact computation" (L130); stopper "virtually always" the square (L130).
- Coprime census laws for the 23-window (L166-170): "coprimes appear exactly one step below the top (horizon theorem in coprime language); counts fan downward like pi(y^2/q) - pi(q); in-set coprimes are the crossed teeth of the pair machines (143, 221, 437); the pseudo-twin fraction rises as q falls". Table L157-164 (gear 23: 0; 19: 1 coprime, 1 pseudo-twin; 17: 4, 3; 13: 6, 4; 11: 10, 6; 7: 17, 10; 5: 24, 18). Status: catalogued for one window.
- Territory map of the 13-set (L177-184): gear 5, 9 kills (8 PT); gear 7, 6 kills (5 PT); gear 11, 2 kills (0 PT); gear 13, 0 interior kills, square 169 at the horizon. Status: exact listing.
- Degree census of slots 2..28: "9 twins (degree 0), 10 fragile (degree 1 ...), 7 double (5 pair products + 2 crossed ...), 1 hub" (L196-199). Status: exact listing.
- "**Composite root law (verified):** every squarefree product of set gears acts unshadowed exactly once per window - at its own value - if it fits at all." (L201-202); "six pairs, six products, no more ... no triple product fits (385 > 169), so zero same-member triples" (L203-205). Status: verified in the 13-window.
- Umbrella-jumping "pinpointed all 55 twins of the 47-window, every one verified prime, with the six prime quadruplets of the range appearing automatically as width-2 umbrellas" (L216-219). Status: verified, one window.
- Scale table to y = 2003 (L227-232): twins 202, 574, 2557, 8087, 26870; max stride 35, 83, 154, 242, 252; stride/window 2.1% down to 0.04%. "All twins verified prime" (L234).
- "Full-set sieving is provably equivalent to graded inside a window (below its square a gear's bites are always shadowed; no member > y can be a bare gear)" (L246-247). Status: "provably".
- Table to y = 100003 (L249-254): max stride 365, 478, 634, 882, 1005; stride/window 8.8e-5 down to 6.0e-7. Status: measured, members to 10^10.
- "The stride itself tracks ~ 0.45-0.49 * log^3(member)/6 slots across the whole range" (L257-258). Status: measured.
- "Quadruplet share (width-2 umbrellas) holds near 1.7% throughout." (L236). Status: measured, y = 101..2003.

### c. UNEXPLAINED REGULARITIES

- "Needed depth averages 0.42*sqrt(6y); the kept fraction collapses toward zero." (L60). No mechanism.
- First twin "within 169 of y for all y <= 3163" (L62-63). Called "an empirical input".
- "Seven of nine tested layers owe nothing in-band at all" (L88-89). The two exceptions are named; no mechanism for the seven.
- "The minimal set is all gears minus the newest one or two" for y = 13..59 (L107). Tied later to runs of composite q^2-2 from the top (L143-145); why the run is one or two is given only as "the q^2-2 primes are too dense for that in this range" (L150-151).
- Square gate stops the descent before any coprime stopper "in every window from 17 up" (L149-150). Reason given: "the q^2-2 primes are too dense for that in this range" (L151); no mechanism for that density.
- "the pseudo-twin fraction rises as q falls - gear 5's first six coprimes (35,55,65,85,95,115) all sit beside primes (37,53,67,83,97,113)" (L168-169); "gear 5 has 8 of 9 kills beside primes, gear 7 has 5 of 6" (L191). No mechanism.
- "the three composite partners in the whole map (119, 121, 145) are precisely the mutual-coverage slots" (L191-192). Observed in the 13-window; no mechanism.
- "Near-balance observed: 9 twins vs 10 fragile slots - the window's thin margin between real twins and pseudo-twins" (L209-210). No mechanism.
- "Quadruplet share (width-2 umbrellas) holds near 1.7% throughout." (L236). No mechanism.
- "The stride itself tracks ~ 0.45-0.49 * log^3(member)/6 slots across the whole range - the twin-Cramer cube-of-log shape." (L257-258). A named shape; no mechanism.
- Stride/window ratio "collapses from 2.1e-2 (y=101) to 6.0e-7 - five orders of magnitude across three orders of y" (L256-257). Measured; described as "Reduction A's slack, measured" (L260).

### d. OWNER'S WORDS

No statement is attributed to the human by name in this document. The following are quoted or reported hypotheses whose source the document does not state.

- "Hypothesis tested: exclusion iterates down until the first gear with a coprime in the window." (L129); called "the coprime guess" (L131) and "the coprime instinct" (L148). Followed through: tested by exact computation; outcome "the stopper is virtually always the gear's own SQUARE" (L130-131), with the remark "a coprime stopper is possible in principle" (L148).
- "the recursion 'lower lattice is just primes and coprimes' made exact" (L206-207). Followed through as the composite root law (L201-207), verified in the 13-window.
- "The tree the umbrella picture suggests is a real object" (L3-4). Followed through: the tree is built and its mechanics listed (L7-14); it ends at "The obstruction, stated in tree terms" (L30-36).

### e. CLOSINGS

- The tree as a route (L30-38): "following open branches controls openness, not position ... bounding the sideways distance to the nearest open branch inside the window is Reduction A itself." and "Every route in the programme is an attempt to bound the sideways step." Class (iii): closed by a label ("is Reduction A itself"); no refuting instance.
- "proving that closeness would be stronger than Reduction A." (L63), about "the first twin sits close above y". Class (iii).
- Half-winding (L65-66): "the mirror fixes a subset's behaviour in half its primorial - true, but the mismatch under attack is e^y against y^2, so the factor 2 is conceptual rather than asymptotic." Nearest class (iv): closed on a size comparison; no refuting instance.
- A gear subset covering the whole window (L44-47). Class (i): "Drop 13 from the y=13 set and slot 28 = (167, 169) reports as a twin."
- Primorial-scale unwind as a twin source (L78-79). Class (i): "nudge home 595 of the {5,7,11,13} machine is (3569, 3571) with 3569 = 43*83. Openness beyond the horizon is not twinhood."
- The coprime-stopper hypothesis (L129-133). Class (i): "Corrected by exact computation - the stopper is virtually always the gear's own SQUARE"; table L135-141, e.g. "17/19 ... stop gear 13 ... (167, 169)".
- Joint umbrella extended with its first slot's certifying set (L238-242). Class (i): "one false twin per large window, exposed by full verification. The fix judges every slot at its own graded depth".

### f. LOOSE ENDS

- "proving that closeness would be stronger than Reduction A" (L63): the closeness of the first twin above y stays an empirical input; nothing later.
- "Unification: 'q is necessary' = 'q owns a lone-killer fragile slot in the window' - the one-away census of docs/band-attribution.md and the minimal-subset question are the same object." (L108-110). Nothing later in this document uses the unification.
- "droppability is transient (... 41 survives dropped through y=47)" (L107-108). No rule for when a dropped gear returns beyond the two cases.
- "a coprime stopper is possible in principle (11's 209 = 11*19 beside prime 211) ... Coprime stoppers need a run of square-luck directly above them, and the q^2-2 primes are too dense for that in this range." (L148-151). Not tested beyond the range y <= 59.
- "The governing sequence is the primality of q^2 - 2 down the gear list" (L143). Nothing later about that sequence.
- "Near-balance observed: 9 twins vs 10 fragile slots" (L209). Observed in one window; nothing later.
- "the tower's complexity lives in the number of layers, never inside one" (L91). Nothing later in this document takes the layer count further.
- The stride/window measurements (L235-236, L256-260) are measurements of "Reduction A's slack"; the document ends there.

### g. CONSTRUCTION ARGUMENTS

- Tree never extinct: "Adding gear q splits each node into q children ... The turn law kills exactly 2 of them ... q-2 survive" so "every node has >= q-2 >= 3 children" (L8-12). Exact stopping line: L30-35, "following open branches controls openness, not position ... bounding the sideways distance to the nearest open branch inside the window is Reduction A itself."
- Sound prune: "the level-i ancestor of slot k is k mod P_i <= k, so discarding branches whose smallest representative exceeds the search bound never loses an answer within the bound" (L25-27). Complete.
- Sideways jump: "changing one level's residue moves the representative by that level's idempotent" (L32-33). This is the stated reason the tree argument stops (L33-35).
- Squares are always in-window root kills: "q^2 = 1 mod 6 always - squares of gears are always right members ... so dropping gear q falsely opens slot (q^2-1)/6 whenever q^2-2 is prime" (L44-46). Complete.
- Event horizon: "any composite member strictly inside (y, y^2) has a prime factor <= sqrt(M) < y, so the top gear is never the root cause of an interior kill" (L70-72). Exact stopping line: L75-76, "The exclusion works exactly once per window: the second gear's square lies strictly inside."
- Layer law: the newly activated gear's "entire novel workload" is the old horizon square and "the slots y*c for primes c in (y, y'^2/y) ... (Bertrand: y'^2/y < 4y)"; "Everything else in the fresh band is closed by the old gears." (L82-88). Stopped at L90-91: "the tower's complexity lives in the number of layers, never inside one."
- Necessity: "gear q is needed iff one of its root kills pairs with a PRIME partner in the window" (L95-96). Stopped at the unification sentence L108-110.
- Square gate: "a gear's square is its first root kill (q^2 < q*r), met before any coprime" (L132-133). Stopped at L150-151: "Coprime stoppers need a run of square-luck directly above them, and the q^2-2 primes are too dense for that in this range."
- Coprimes one step below the top: "coprimes appear exactly one step below the top (horizon theorem in coprime language)" (L166). Complete as stated.
- Composite root law: "Same-member joint hits of a pair are qr*j with j = +-1 mod 6; j = 5 already overflows the window (5*35 = 175 > 169), so each pair scores exactly one product coincidence ... and no triple product fits (385 > 169) ... Beyond its product, a coprime's multiples carry a smaller cofactor and fall into that gear's lattice" (L202-206). Stated for the 13-window; stops at L207.
- Flat sieving: "below its square a gear's bites are always shadowed; no member > y can be a bare gear, so big windows sieve flat" (L246-247). Complete.
- Graded-depth bug as construction fact: extending a joint umbrella rightward "claims slots where the tower has activated a NEW gear inside the interval (a square crossing mid-umbrella)" (L239-241). Resolved by judging "every slot at its own graded depth" (L242).

---

## 4. docs/covering-bound-route.md (lines 1-1537, whole file)

This document is reported in stretches. Each stretch carries the seven letters. Loose ends that a later stretch picks up are marked where they are listed.

## 4A. docs/covering-bound-route.md, stretch lines 1-767 (sections 1 to 14)

### a. OBJECTS

- Covering: "an assignment of one offset per gear that blocks a whole run as long as the window" (L14-15); "Coverings are offset vectors, and there are only `P = prod q` of them in total" (L19).
- The frame: "In halved coordinates each odd prime `q <= y` blocks the adjacent residue pair `{o_q, o_q + 1} mod q`, one offset chosen per prime - this is the frame of `maxgap.rs`, and it is exact, since by CRT every combination of offsets is realised by some absolute position." (L26-28).
- Q, P, d: "Q = {3, 5, ..., y}  P = prod_{q in Q} q  d = prod_{q in Q} (1 - 2/q)" (L30); "`d` is the chance a single position escapes every prime" (L32).
- N(L) and F_h: "`N(L)` be the number of offset vectors covering all of `[0, L)`. Then `F_h(y)` is the least `L` with `N(L) = 0`." (L32-34).
- L_0(y) = "ceil( log P / -log(1 - d) )" (L45).
- t-space: "The positions gear 3 leaves open form an arithmetic progression of difference 3; reindexing those by `t`, gear `q` blocks two residues mod `q` separated by `s_q = 3^{-1} mod q`." (L118-120). N'(M), P', d' are the same quantities for the reduced set (L126-128).
- Step law: "N(L) / N(L-1) <= 1 - d" (L195); "covering the earlier positions must not make covering the next one *easier*" (L197-198).
- Tooth separation and helpers: "Gear `q` blocks `{r, r + s_q}`, so it covers both `i` and `i + delta` from a single offset precisely when `delta = +/- s_q mod q`. Those are the gears that 'help' at distance `delta`" (L202-205).
- Disfavoured and favoured offsets: "o_q = i blocks i and i+s - contributes nothing earlier, so it is DISFAVOURED; o_q = i - s blocks i-s and i - dual use, so it is FAVOURED" (L253-256).
- Spread: the range, over the q offsets of a gear, of the number of run positions blocked (L334-338).
- M_n(S), B_n: "`M_n(S)` counts offset vectors of gears `q_1..q_n` covering the set `S`, and `B_n(o_n)` is what gear `n` blocks" (L458-459).
- U(v): "the number of uncovered positions of `[0,L)` for offset vector `v`" (L486).
- Smallest-gear-first splitting: "Removing the smallest gear `q_1` splits `[0,L)` into the `q_1 - 2` residue classes it leaves open. Each class reindexes to an interval of length `L/q_1` ... the remaining gears act on the shorter interval with **separations rescaled to `s_q q_1^{-1} mod q`**." (L516-519). f(L), f' (L527-528).
- Uniform adjacency: "all gears share tooth separation 1" (L553).
- Separation vector: an assignment of a tooth separation to every gear; searched exhaustively (L609-614, L624-635).
- Bernoulli slack (L657-663); kappa and E(m): "max E(2) = 1.06747 against the available slack kappa^2 = 1.06100" (L709); "the sub-problem excess `E(m)`", "available slack `kappa^m`", "`kappa - 1 = d'^2 (9 - d')/27`" (L759-764).
- Needed rate: "a decay rate of about 2 log P / y^2 ~ 2/y" (L413).

### b. EXACT LAWS

- The lemma: "**Lemma (conjectured).** For a gear set containing 3, `N(L) <= P (1 - d)^L`." (L38). Status: conjectured. Measured: exhaustive over all offset vectors for {3,5} to {3,...,19}, worst ratio 1.0000, violations 0 (L78-85); "up to `P = 4.8` million and `L = 80`" (L178); "verified exhaustively at `y = 19, 23, 29, 31` over 4.8 million, 111 million, 3.2 billion and 100 billion offset vectors, with worst ratio exactly `1.000000` throughout" (L748-749).
- Conditional consequence: "Given the lemma ... F_h(y) <= L_0(y) = ceil( log P / -log(1 - d) ) which is of order `theta(y)/d(y)`, that is `y log^2 y` up to constants." (L43-47).
- Single-prime pair factors: distance >= 2 gives "1 - 4/q", adjacent gives "1 - 3/q" (L54-57). Status: exact, stated.
- Gear 3 and adjacency: "of any two adjacent positions at least one is always blocked by gear 3 alone" (L62-63). Measured table L68-72: Pr[adjacent both escape] = 0.000000 for {3,5,7} and {3,5,7,11}; 0.166234 against d^2 = 0.122955 for {5,7,11}.
- Exact F_h: "6, 15, 21, 33, 54, 75" for top gear 5..19, matching "the independent covering search exactly at every size" (L88-89); 102 at y=23, 129 at y=29, 309 at y=43 (L106-108). "Exact values settle `y <= 43`" (L101).
- Without 3 the bound breaks: {5,7} worst ratio 1.1375, 1 violation; {5,7,11} 1.1026, 2; {7,11,13} 1.2941, 3 (L93-97). Status: measured.
- Bound against window: L_0 = 190 > 180.5 at y=19; 251 < 264.5 at y=23; 55222 < 509040.5 at y=1009 (L103-111). "**The two ranges overlap on `23 <= y <= 43`, so their union is every `y`.**" (L113). Status: conditional on the lemma.
- No adjacent teeth in t-space: "Adjacency in `t` would need `s_q = +/-1`, that is `q | 3 -/+ 1`, so `q = 2` - impossible for a gear. Checked for every gear from 5 to 199" (L120-122). Status: argued and checked.
- The gear-3 reduction: "N(L) = sum over o_3 of N'(M), M approx L/3 ... (1 - d')^{L/3} <= (1 - d'/3)^L = (1 - d)^L since 0 <= d'^2 (9 - d')/27 ... so the `t`-space bound implies the lemma" (L126-130). Status: "The reduction is valid" (L124).
- t-space bound: zero violations for {5,7}, {5,7,11}, {5,7,11,13}, {5,7,11,13,17} (L133-138). Status: measured.
- M = 2 criterion: "at `M = 2` the bound reads `1 - 2d + Pr[both escape]` against `1 - 2d + d^2`, so it holds precisely when the distance-1 escape probability is at most `d^2`" (L141-142). Status: exact.
- t-space pair correlations: "for gears `5, 7, 11, 13`, five of the twelve distances `1..12` are positively correlated - distances 2, 5, 7, 10, 12, corresponding to gears dividing `3 delta -/+ 1` - and the bound holds regardless" (L144-146). Status: measured.
- Small-L confinement: "The adjacent-teeth ratio exceeds 1 only at `M = 2, 3`, and is below 1 from `M = 4` onward; the ratio then decays roughly geometrically, reaching 0.08 by `M = 10`." (L150-151). Status: measured.
- Step identity: "A vector covers `[0, L+1)` exactly when it covers `[0, L)` **and** covers position `L`" so the lemma "follows by induction from the single step" (L189-195). Status: exact reduction; the step law itself unproved.
- Residue condition: "gear `q` helps at `delta` iff `3^{-1} = +/- delta mod q`, that is **q | 3 delta - 1 or q | 3 delta + 1** ... Verified with zero mismatches over gears 5 to 299 and `delta` 1 to 39." (L209-215). Helper count "at most `omega(3 delta - 1) + omega(3 delta + 1)`, which is at most `2 log_2 (3 delta + 1)`" (L217-218).
- Step law, measured (L225-237): t-space sets {5,7}..{5,...,17}: 10 to 20 steps, 0 violations; sets with 3 at separation 1 up to {3,...,17}: 18 to 40 steps, 0 violations; sets without 3 at separation 1: 1 violation each, at L=2, ratios 1.13750, 1.10264, 1.29408. "The worst ratio is exactly `1 - d` in every passing case, attained at `L = 1`" (L239).
- Conditional blocking per gear: "`Pr[gear q blocks the new position | [0,L-1) covered]` against the unconditional `2/q` - shows it almost always **below** `2/q`" (L245-247). Aggregate escape probabilities for gears 5,7,11,13: "0.368, 0.356, 0.387, 0.522, 0.448, 0.552, 0.423, 0.400, 0.667, 1.000 against `d = 0.297`" (L249-250). Status: measured.
- "**Lemma A (proved).** If `i < q` and `s_q < q - i`, then `Pr[o_q = i | [0,i) covered] <= 1/q`." (L264-265), proof L267-271. "Verified: 20 applicable cases, zero failures, and every violation of the inequality occurs exactly where the hypothesis fails - `q = 7, s = 5` at `i = 2, 3, 7`; `q = 13, s = 9` at `i = 4, 5, 8`." (L273-274).
- "`s_q = 3^{-1} mod q` equals `(q+1)/3` or `(2q+1)/3`" (L276-277). Status: stated.
- "`F_h` behaves like `0.165 y^2`" (L283-284). Status: stated as behaviour, no range given here.
- "**Spread lemma.** ... every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions - **a spread of at most 2, whatever `i` and `q`. When `q` divides `i` the spread is exactly 0**" (L334-338). Status: "The spread lemma is proved and exact." (L369). Measured for q = 5, 7, 11, 29 (L340-341).
- Step ratios at y = 29, "3.2 billion offset vectors enumerated exhaustively": 0.933626 at L=1, 0.920303 at L=10, 0.884753 at L=30, 0.861040 at L=60, 0.724816 at L=90, 0.642857 at L=120; "Zero step-law violations" (L351-363).
- Sub-multiplicativity "N(a+b) * P <= N(a) * N(b)": "**It is false.** For gears `{3, 5, 7}` at `a = b = 6`: N(6) = 24, N(12) = 6, P = 105; N(12) * P = 630 > N(6) * N(6) = 576, ratio 1.09375" (L392-398). "this is the only violation among the sets tested" (L400).
- Needed decay rate table (L417-426): d / needed = 0.92 (short) at y=19, 1.02 at y=23, 1.27 at y=29, 1.35 at y=43, 2.18 at y=101, 9.14 at y=1009, 49.5 at y=10007, 2184 at y=10^6. "The slack grows like `y / (2 log^2 y)`" (L428). "at `y = 29` the measured maximum step ratio is `0.933626` against a permitted `0.947926`" (L429-430).
- Gear recursion: "M_n(S) = sum over o_n of M_{n-1}( S \ B_n(o_n) )" exact (L454-456); the step needs "(1 - a)^t <= 1 - a t ... exactly Bernoulli's inequality and holds - verified over 25 `(a,t)` pairs with zero violations" (L462-465).
- Size-only bound false: gears 3,5 with S = 5 multiples of 5: M(S) = 6 against target 4.915; gears 3,5,7 with 12 multiples of 7: 30 against 16.513 (L471-477).
- Second moment: "N(L) <= P/(L d)" under "all covariances are at most zero"; at y=29, L=129 "N <= 3.23e9 / 8.57 = 3.8e8, against the truth N = 0" (L486-492).
- Step law status: "verified and unproved: zero violations across every gear set tested, 100 billion offset vectors at `y = 31`" (L508-509).
- Recursion closes under one assumption: "f(L) <= f'(L/q_1)^{q_1 - 2} [sub-problem negative correlation] ... <= (1 - d)^L [Bernoulli]" (L530-533). Measured in t-space, gear 5 removed, {7,11,13} remaining: ratios 0.588, 0.441, 0 at m = 1, 2, 3; "Zero violations, also for `{7,11,13,17}` and for removing gear 7 from `{11,13,17}`" (L541-547).
- Forced separation 1: "`{7,11,13}` gives ratio `1.2065` at `m = 1`, and `{11,13,17}` gives `1.1064`" (L551-552).
- Divisor law: "**gear q becomes adjacent at level q_1 <=> q | 3 q_1 - 1**. Verified with zero mismatches for every `q_1` up to 60 against all gears to 200." (L569-571); "the last is proved" (L600); "correct as arithmetic" (L619).
- Separation-vector search without 3: {5,7,11}: 240 vectors, bound fails for 56, of those 55 not uniformly adjacent; {5,7,11,13}: 2880, 512, 511 (L611-614). "`{5,7,11}` with separations `(1, 1, 2)` fails at ratio `1.0534`" (L616).
- Separation-vector search with 3: {3,5} 8 vectors, {3,5,7} 48, {3,5,7,11} 480, {3,5,7,11,13} 5760: 0 failures, worst ratio 1.000000; without 3: 4 of 24 (17%), 56 of 240 (23%), 512 of 2880 (18%) (L627-635).
- "**Gear-3 lemma (conjectured).** For any gear set containing 3, and *any* assignment of tooth separations, `N(L) <= P (1 - d)^L`. **REFUTED - see section 14.**" (L637-640).
- Bernoulli slack against worst t-space failure: {5,7}: 1.1375 against 1.2145 at L=6; {5,7,11}: 1.1026 against 1.1250 at L=6 (L660-663).
- Counterexample: "gears {3, 5, 7, 11, 13, 17}, separations (1, 3, 3, 3, 3, 3), L = 6; P = 255255 ... N(6) = 148485; P (1-d)^6 = 147584.435; ratio = 1.006102 BOUND FAILS" (L692-697). "Verified twice" (L699).
- Cross-check: "`max E(2) = 1.06747` against the available slack `kappa^2 = 1.06100` ... 1.06747 / 1.06100 = 1.006099 which matches the direct counterexample's ratio of `1.006102` to six significant figures" (L709-713).
- Machine against counterexample at the same set and length: "separations (3,3,3,3,3,3) -> ratio 1.006102 fails; separations (1,1,1,1,1,1) -> ratio 0.873913 holds" (L729-730).
- Status table (L734-738): bound at the machine's separations "verified to 100 billion offset vectors, `y <= 31`, no counterexample"; bound for any separations with gear 3 "**false**"; without gear 3 "**false** - 17 to 23 percent of separation vectors".
- Machine t-space excess: "`E(m)` was measured at `0.907, 0.943, 0.961, 0.971, 0.977` of the available slack `kappa^m`, covered in every case but with the margin narrowing as gears are added" (L759-761); "at `m = 1` the ratio is exactly `1/kappa`" (L763).

### c. UNEXPLAINED REGULARITIES

- The bound at the machine's separations holds with zero violations and worst ratio exactly 1.000000 (L78-89, L748-749). Each mechanism offered for it in this stretch is later withdrawn (section 4 at L140-147; section 8b at L243-262; section 12c at L605-620; section 13 at L685-704). Final wording: "The machine's configuration is special rather than generic" (L741).
- The step law holds with zero violations and "the margin grows monotonically in trend" with L/q (L363-365, L508-510). "the final implication is still a conjecture" (L375).
- The t-space bound holds for {5,7} to {5,...,17} although "five of the twelve distances `1..12` are positively correlated" (L133-147).
- Violations of the bound sit only at L = 2 or 3; "From `L = 4` onward the ratio is below 1 in every case measured, adjacent teeth included, and decays roughly geometrically" (L165-167).
- Sub-problem negative correlation in t-space: zero violations in the three sets tested (L539-547). No proof.
- Conditional blocking probability per gear "almost always **below** `2/q`" (L246). A reason is stated ("an offset spent at the far end of the run contributes nothing to covering the rest of it", L248); Lemma A proves it only for i < q, s_q < q - i.
- Bound holds for every separation vector with gear 3 through five gears (0 failures in 8, 48, 480, 5760 vectors) and fails at six gears (L627-632, L692-704).
- Sub-multiplicativity fails at exactly one (set, a, b) among those tested (L400-402).
- "`F_h` behaves like `0.165 y^2`" (L283-284).
- E(m) fractions "0.907, 0.943, 0.961, 0.971, 0.977" rising toward 1 as gears are added (L759-761).

### d. OWNER'S WORDS

none (no statement of the human is quoted or attributed in lines 1-767)

### e. CLOSINGS

- Section 4's account that adjacency is the sole source of positive correlation (L140-147). Class (i): "Measured in `t`-space for gears `5, 7, 11, 13`, five of the twelve distances `1..12` are positively correlated - distances 2, 5, 7, 10, 12 ... and the bound holds regardless. So the bound is not a pairwise consequence".
- Correlation-inequality tools (L159-163): "negative association, Harris, FKG and the like are the wrong tools; the escape indicators for one prime come from a *cyclic shift* of a fixed pattern, and cyclic-shift families are not negatively associated in general." Class (i), resting on the measured positive correlations of L144-146.
- Section 8b's helper account as the governing effect (L243-262). Class (i): "shows it almost always **below** `2/q`, not above ... the step law holds with a wide margin, and for the opposite reason to the one section 8b gives."
- Lemma A as a route (L276-279). Class (ii): "the hypothesis `s_q < q - i` requires roughly `q > 3i` - gears *larger* than the run. In the target regime the run has length `L` of order `y log^2 y` while gears go only to `y`, so no gear qualifies."
- Sub-multiplicativity (L387-406). Class (i): "N(12) * P = 630 > N(6) * N(6) = 576 ... one counterexample settles it."
- The relaxed decay target (L445-450). Class (iii): "'prove decay rate `rho`' at `L = y^2/2` is equivalent to `N(y^2/2) < 1`, which is the goal itself."
- Size-only induction on gears (L467-482). Class (i): "3, 5 | 5 multiples of 5 | 6 | 4.915 | **fails**". Its continuation ("spread-aware") is closed by a label, class (iii): "which is the sieve setting, and that is where the difficulty relocates."
- Second moment (L484-498). Class (iv): "Valid but far too weak ... To reach `N < 1` it would need `L d > P`"; with a label: "closing it needs control of all moments - the sieve again."
- "Fails only under uniform adjacency" (sections 12c, 12d, 12e) (L605-620). Class (i): "`{5,7,11}` with separations `(1, 1, 2)` fails at ratio `1.0534`. So uniform adjacency was pattern-matching on the handful of cases tested".
- Gear-3 lemma (L685-704). Class (i): "gears {3, 5, 7, 11, 13, 17}, separations (1, 3, 3, 3, 3, 3), L = 6 ... ratio = 1.006102 BOUND FAILS".
- Any separation-independent generalisation (L740-743). Class (i), both directions (L737-738): "there is no separation-independent generalisation, and the attempt to find one has now failed in both directions."
- Closing the gear-3 reduction by a uniform bound on the sub-problem (L756-757). Class (i): "the sub-problem's bound genuinely fails for some induced separations".

### f. LOOSE ENDS

- "A proof of geometric decay - `N(L+1) <= c N(L)` for some `c <= 1 - d` once `L` exceeds a small threshold - would suffice" (L172-175). Picked up as the step law (section 8, L189-195); the step law stays unproved (L508).
- Section 8d: "Show that a set of at most `2 log_2 (3L)` gears cannot do so." (L293-294). Not done; the premise is withdrawn by 8c-bis ("It does **not** govern the general step", L261).
- Section 8c-ter: "the conjecture is unverified where `L/q` is large" (L286). The checks reach "`L/q` of about 4" (L285).
- Section 9e: "What is not proved is the implication offsets nearly equally useful => step ratio at most 1 - d" (L369-371).
- Section 10b: the loose inequality "N(L)/N(L-1) <= 1 - 2 log P / y^2 ... A far weaker statement about the mechanics of section 9" (L435-441). Section 11a then says it "does not reduce the problem" (L445).
- Section 11b: "the inductive hypothesis must be **spread-aware** - it has to record how `S` sits modulo each remaining gear, not just how large it is" (L479-480). No spread-aware hypothesis is written down in this stretch.
- Section 12b: "the entire bound follows from the one correlation statement" (L535-536): sub-problem negative correlation, measured with zero violations in t-space (L539-547), is not proved; it is not returned to after section 13 except through the gear-3 reduction.
- Section 14d: "That narrowing is the thing to watch ... a proof along these lines needs the `m >= 2` behaviour to compensate, which is where the measured ratios do fall away." (L763-766).

### g. CONSTRUCTION ARGUMENTS

- The contradiction frame (L12-22): the constructor "finds a twin in the window `(y, y^2]` unless every slot of that window is threatened ... a **covering** exists ... If the number of covering vectors is provably below 1, there are none". Stopped at L38: "**Lemma (conjectured).**"
- Gear 3 kills adjacency (L59-64): "Gear 3 blocks `{o, o+1}` of its three residues, leaving only `o+2`, so of any two adjacent positions at least one is always blocked by gear 3 alone. The positive correlation is annihilated by the 6-cycle itself." Stopped at L143-147: "it is **not** true that non-adjacent teeth make all pairs negatively correlated ... any proof needs more than a correlation inequality."
- No adjacent teeth in t-space (L120-122): "`s_q = +/-1`, that is `q | 3 -/+ 1`, so `q = 2` - impossible for a gear." Complete.
- The conspiracy cannot recur (L202-221): "no single distance is the tooth separation of more than a logarithmic number of gears." Restated as the remaining target at L293-299. Stopped at L258-262: "It does **not** govern the general step, because the general step involves every earlier position rather than one distance."
- Far-end offsets are disfavoured (L247-257) and Lemma A's proof: "the offset `o_q = i` blocks no position of `[0,i)`: the first tooth needs `i >= q` to wrap back into the run, and the second, at `i + s_q`, needs `s_q >= q - i`. So vectors carrying that offset require the remaining gears to cover `[0,i)` unaided" (L267-270). Stopped at L276-279: "**But Lemma A does not reach the regime that matters.** ... so no gear qualifies."
- Section 9, the mechanism as the contradiction (L308-347): "any slot they all leave open is a twin pair" (L310); "prevention requires the step ratio to exceed `1 - d`" (L325-326); "every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions" (L336-337); "no offset of any gear is materially more useful than another, and the conditioning cannot concentrate on the offsets that block the next position" (L343-345). Exact stopping line L369-375: "What is not proved is the implication ... *where* an offset blocks matters as well as how much, since overlaps with other gears differ."
- Induction on the number of gears (L454-465): "Gear `n` removes a `2/q_n` fraction of `S` on average ... The recursion delivers precisely `P_n (1 - d_n)^{|S|}`". Stopped at L467-469: "A size-only bound is false for arbitrary `S`: if `S` lies inside two residue classes mod `q_n` then gear `n` covers it alone", and L479-482.
- Smallest-gear-first recursion (L516-537): "`q_1 = 3` blocks two of three classes, so it leaves **exactly one** sub-problem" (L521); "each level consumes a gear and shortens the interval" (L536-537). Stopped at the assumption "If the sub-problems are negatively correlated" (L528), which is measured (L539-547) and not proved.
- Uniform adjacency cannot occur (L566-583, L594-598): "that would require every gear to divide the single number `3 q_1 - 1`." Stopped at L600-601: "The gap is the third: 'fails only under uniform adjacency' is an observed pattern across four independent routes, not yet a theorem", then refuted at L616-620.
- Gear 3's slack absorbs the failure (L650-668, L677-679): "gear 3 reduces the problem by a factor of 3 in length while reducing `d` by a factor of 3 in strength, and Bernoulli makes that trade favourable by a margin that grows with `L`". Stopped at the counterexample L692-697 and at L756-757.
- The machine's induced separations (L721-730, L753-766): "Any proof of the narrow statement must use the separations, not merely gear 3's presence." Exact stopping line L763-766: "The margin is strictly positive at every finite stage but shrinks, so a proof along these lines needs the `m >= 2` behaviour to compensate".

## 4B. docs/covering-bound-route.md, stretch lines 768-1537 (sections 15 to 27)

### a. OBJECTS

- Gaps of the exposed set, and the identity object: "`N(L)` counts the positions from which `L` consecutive slots are all blocked ... **N(L) = sum over gaps g of the exposed set of max(0, g - L)**" (L775-779).
- G(L): "`G(L)` counts gaps exceeding `L`, and `N(L) = sum over j >= L of G(j)`" (L801-802).
- Hazard rate: "**h(L) := G(L) / N(L) >= d for every L** - the *hazard rate* of the gap distribution is at least `d` everywhere" (L852-854).
- Block starts: "`G` is constant on the blocks `L in {1,2}, {3,4,5}, {6,7,8}, ...` while `N` keeps decreasing, `h` rises within each block, so **the minima sit at the block starts** `L = 1, 3, 6, 9, ...`" (L916-918).
- Section 18 notation: "A = prod_G (q-2), M = prod_G q, P = 3M, d = A/P, B = #{gaps = 3}, C = #{gaps = 6}, alpha = A/M = prod_G (1 - 2/q), beta = prod_G (1 - 4/q)" with G the gears at least 5 (L923-927).
- X and Y: "`X = #{m, m+6 both exposed}`" (L964); "`Y := #{m, m+3, m+6 all exposed}`" (L937).
- Per-gear factor / f(S): "`#{m : every position of m + S is exposed}` is a product of per-gear factors, `prod_q (q - |W_q(S)|)` with `W_q(S) = {s-1, s : s in S} mod q`" (L1002-1003).
- k-units: "Write gaps as `3k`, let `n_r = #{gaps = 3r}`, `A = sum n_r` (the gap count), `K = sum r n_r = P/3`" and "r = alpha^2/beta" (L1073-1076).
- D and gamma: "D = #{gaps = 9}" (L1271); "`gamma = f({0,3,9})/M`" (L1281).
- s_j, t_j: "s_j = (sum_{i<=j} n_i)/M, t_j = (sum_{i<j} (j-i) n_i)/M" (L1137).
- Threshold diagonal: "`L = 3j` is vacuous unless `F_h >= 3j` ... one base case per threshold, infinitely many" (L1169-1179).
- R_1, R_2, r_inf: "`R_1 = (2r + alpha)/3`" (L1316); "limit `2 r_inf/3 = 1.679767`", "`5 r_inf/11 = 1.145296`", "`r_inf = 2.519651`" (L1323-1329).
- The per-j recipe: four steps - write the condition in r, alpha and higher products; drop terms that only help; find a threshold y_0; check y < y_0 directly (L1334-1340).
- S_j, T_j in "3j A^2 >= P S_j + 3 A T_j" (L1445); not defined beyond the formula.
- New exact value: "F(2,47) = 354, F_k(47) = 118" (L831).

### b. EXACT LAWS

- Gap identity N(L) = sum max(0, g - L). Status: "By CRT"; "Verified with zero mismatches for `{3,5,7}`, `{3,5,7,11}`, `{3,5,7,11,13}` over all `L` up to and past `F_h`, against direct enumeration." (L775-783).
- Mod-3 law: "Gear 3 leaves exactly one residue class mod 3, so all exposed points are congruent mod 3 and every gap is a multiple of 3 ... Consequently `F_h(y) = 0 mod 3`, and all twelve known values comply: 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309." (L787-796). Status: argued (L931-933); "verified against all thirteen known values" (L1416).
- Step law as tail decay: "the step law `N(L+1) <= (1-d) N(L)` is exactly **G(L) >= d * sum over j >= L of G(j)**" (L802-804). "Verified with zero violations over every `L`" for four sets, "the last with 22275 gaps in a period of 255255" (L806-808). Status: equivalence exact; inequality measured.
- "F(2,47) = 354" from "The pruned covering search of `rust2/src/bin/maxgap.rs`, run from `L = 309`, completed" (L829-831). Exact table of thirteen: "y = 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47 giving F_h = 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309, 354" (L842-843). "`F_k = 118` against `y^2/6 = 368.2`, ratio `0.320` - inside the `0.31` to `0.61` band of the twelve earlier values, and consistent with the `0.055 y^2` fit, which predicts ... 121 against the true 118" (L836-838).
- h(1): "h(1) = d/(1 - d) > d always" (L860); proved in 18b: "h(1) = A/(P - A) = d/(1 - d) > d" (L944).
- Hazard not monotone: "`h` dips at `k = 3, 6, 8, 9` in every set tested. For gears to 19, by `k`: 0.0847 0.1014 0.0996 0.1074 0.1336 0.1132 0.1316 0.1023 0.1024" (L868-870). Status: measured.
- Minimum at k = 1 for gears to 7, 11, 13, 17, 19, 23, with F_k = 5, 7, 11, 18, 25, 34 (L876-887). Status: measured, six sets.
- "h(3)/d 1.400 1.418 1.362 1.313 1.275 1.247" for y = 7..23 (L893-894). Status: measured.
- "**Gear 3 blocks one of any two adjacent positions.** ... its two forbidden offsets for positions `m, m+1` are `{m-1, m, m+1}` - all three residues." (L931-933). Status: proved in line.
- "**Gear 5 blocks one of any three positions spaced 3 apart.** For `m, m+3, m+6` the forbidden offsets are `{m-1, m, m+2, m+3, m+5, m+6}`, which modulo 5 is ... all five residues. Hence `Y ... = 0`, verified directly for three gear sets." (L935-937). Status: proved in line.
- L = 3 proved: "`B = prod_G (q-4)` ... the condition `h(3) >= d` rearranges to **A^2 >= M B** ... which holds factor by factor, since (1 - 2/q)^2 / (1 - 4/q) = 1 + 4/(q(q-4)) > 1 for every q >= 5" (L948-956). Margin "2.143 ... 2.518 for gears to 7 ... 1009 - increasing to a limit near 2.52" (L958-959).
- "**`C = (8/3) B`**, verified exactly for five gear sets - `B, C` equal `3, 8` then `21, 56` then `189, 504` then `2457, 6552` then `36855, 98280`" (L969-970). Status: derived from per-gear factors (L964-967) and Y = 0.
- L = 6 proved: "`h(6) >= d` rearranges to 2 alpha^2 >= beta (alpha + 11/3)" (L972-977); numerical ratios "1.047 ... 1.355 for gears to 7 .. 1009" (L978-979).
- Gap counts in closed form: "#{gaps = L} = sum over subsets T of the interior multiples of 3 of (-1)^{|T|} * #{ {0} u T u {L} all exposed }" (L1006-1007). "Verified against direct enumeration for `{3,5,7}`, `{3,5,7,11}`, `{3,5,7,11,13}`: the predicted profile equals the measured one exactly." (L1010-1011).
- "N(3j) = P - 3j A + sum_{i<j} 3(j-i) * #{gaps = 3i}; G(3j) = A - sum_{i<=j} #{gaps = 3i}" (L1023-1024). Status: exact.
- Block-start table h(L)/d for y = 7..43, L = 3, 6, 9, 12, 15 (L1034-1043): "All hold. Every column decreases with `y` ... **the last column is the smallest in every row from `y = 11` onward**" (L1045-1046).
- "`D/B` is `2/3` at `y = 7` and `22/21` at `y = 11`" (L1053). L = 9 condition: "9 A^2 >= 14 A B + 11 M B + 3 M D" (L1059).
- "**h(3) >= h(1) <=> 2r + alpha >= 3**" and "**h(6) >= h(1) <=> 5r + (2/3) alpha >= 11**" (L1081-1082). Status: proved (L1089-1108). "`r = prod_G (1 + 4/(q(q-4)))` ... only increases as gears are added" (L1084-1085).
- Exact equality at {3,5,7}: "alpha = 3/7, beta = 3/35, r = 15/7; 5r + (2/3) alpha = 75/7 + 2/7 = 77/7 = 11 ... `h(6) = h(1)` there" (L1097-1100). Measured run "11.000, 11.505, ... 12.607 for gears to 7 ... 10^6" (L1110-1111).
- General block-start condition: "**(3j - 1) alpha^2 + alpha (s_j - 3 t_j) >= 3 s_j**" (L1141). Status: derived exactly; "Verified against the directly computed hazard for `y = 7 .. 29` and `j = 1 .. 5`, all holding." (L1145).
- Ratio table j = 1..5 by y = 7..37 (L1151-1157): "the minimum over everything tested is exactly `1.0000`, attained at gears `{3,5,7}` at `j = 2, 3, 5`. So for that set `h(1) = h(6) = h(9) = 1/6`" (L1159-1160).
- Thresholds: "j = 1..5 base {3,5,7} F_h = 15; j = 6..7 base {3,5,7,11} F_h = 21; j = 8..11 base {3,5,7,11,13} F_h = 33; j = 12..18 base to 17 F_h = 54; j = 19..25 base to 19 F_h = 75" (L1172-1176).
- Universal hazard bound: "**h(L) = G(L)/N(L) >= 1/(F_h - L)**. Verified for every `L` at gears `{3,5,7}` ... `{3,5,7,11,13,17}`. It is exactly tight where only the maximal gaps contribute" (L1202-1208). Status: derived in one line; quotes F_h.
- Every block start: gears to 19, P = 4849845, F_h = 75, 25 block starts, 0 failures; gears to 23, P = 111546435, F_h = 102, 34 block starts, 0 failures; "min h/h(1) 1.000000 at L=1" (L1256-1259). "the tightest genuine constraint is `L = 9` at `1.064`" (L1264).
- "**D = #{gaps = 9} = f({0,9}) - 2 f({0,3,9})**. Verified exactly for gears to 7, 11, 13, 17, 19, 23: `D = 2, 22, 238, 3374, 53690, 1060150`" (L1271-1273). Per-gear factors L1276-1277.
- L = 9 condition: "**8 alpha^2 >= beta (17 + 25 alpha/3) - gamma (6 - 2 alpha)**" with exact equality at {3,5,7}: "LHS = 72/49 ... RHS = ... 72/49" (L1284-1291). Margins "1.0000, 1.0449, 1.0798, 1.1007, 1.1174, 1.1288, 1.1361 for y = 7 .. 29" (L1292).
- Non-monotone ratios: "adding gear `q` changes it by `(2/3q)[4r/(q-4) - alpha]`, which turns negative once `alpha (q - 4) > 4r`" (L1316-1317); "`R_1` peaks at `1.705697` near `q = 83` and then falls to its limit ... `R_2` peaks near `q = 1009`" (L1323-1324). Status: derived and measured "over gears to 3 million" (L1317-1318).
- "**`r` itself is monotone**: every factor `1 + 4/(q(q-4))` exceeds 1 ... `r_inf = 2.519651`, `alpha -> 0`" (L1327-1329).
- L = 9 proved: sufficient condition "**8 r >= 17 + 25 alpha / 3**"; "For `y >= 19` ... `19.253968 >= 18.951995`. For `y = 7, 11, 13, 17` the full condition including `gamma` was verified directly ... So `L = 9` holds for every gear set. QED" (L1348-1356).
- "Proved unconditionally: `L = 1, 3, 6, 9`. Thresholds `y_0` were `none, 11, 19` respectively" (L1364). "`f_j/c_j` is `3/2 = 1.5`, `11/5 = 2.2` and `17/8 = 2.125` - all below `r_inf`" (L1369-1370).
- "**n_4 = #{gaps = 12} = f({0,12}) - f({0,3,12}) - f({0,6,12}) - f({0,9,12}) + f({0,3,9,12})**. Verified exactly for gears to 7, 11, 13, 17, 19, 23: `n_4 = 0, 6, 96, 1536, 26208, 539136`." (L1380-1382).
- j = 4 condition "holds throughout, with ratios `1.0659, 1.1121, 1.1482, 1.1749, 1.1975, 2139, 1.2250, 1.2537` for `y = 7 .. 43`" (L1384-1385; the sixth value is printed as "2139"); "`s_4 - 3 t_4 = -68/35` at `y = 7`" (L1386).
- Conditions needed: F_k = 5, 34, 103, 118 at y = 7, 23, 43, 47; last inclusion-exclusion 2^4, 2^33, 2^102, 2^117 terms (L1392-1397).
- Weaker target: "`h(3j) >= d` rearranges to 3j A^2 >= P S_j + 3 A T_j and at `{3,5,7}` this has slack ... ratios `2.143, 1.047, 1.015, 1.047` at `j = 1..4`, the only `1.000000` being `j = 5`, which is the vacuous case `L = F_h = 15`" (L1443-1449).
- min h/d table (L1464-1471): gears to 7..23, min h/d equals 1/(1-d) at L = 1 in every row (1.166667 ... 1.076763); max h/d 2.333333 ... 4.675720. "The minimum is `1/(1-d)` exactly, attained at `L = 1`, in every case - checked over every block start." (L1473).
- Log-concavity of N: "**False.** It fails at `L = 3` for gears to 11, 13, 17, 19, and at `L = 6` for `{3,5,7}`." (L1500).
- Tail-fraction bound: "holds at `L = 1, 3` and fails from `L = 6`: for `{3,5,7,11,13}` the tail fraction is `0.533` against a required `0.646` at `L = 6`, and `0.373` against `0.532` at `L = 9`" (L1510-1512).
- Multiset counter-instance: "for the multiset `{3, 3, 15}` ... `h(1) = 1/6`, but at `L = 3`, `G = 1` and `N = 12` give `h = 1/12 < 1/6`" (L1517-1518).

### c. UNEXPLAINED REGULARITIES

- "min_L h(L) = h(1)": the hazard minimum is at L = 1 at every block start for six gear sets, "up to 34 block starts at `y = 23`" (L1481-1485, L1534-1535). Three cases proved (L = 3, 6, 9); no argument for general L.
- {3,5,7} is exactly tight at three block starts: "`h(1) = h(6) = h(9) = 1/6`" (L1160); "At every block start proved or examined, the condition is an exact equality at `{3,5,7}` and strict beyond it" (L1296-1297). No mechanism given for the repeated equality.
- "`h` dips at `k = 3, 6, 8, 9` in every set tested" (L868). No mechanism.
- "the genuine cases sit above the free one, with the gap between them roughly constant" (L1047-1048). Called "the useful structural observation"; no mechanism.
- `D/B` not constant while `C/B = 8/3` is (L1052-1053). The per-gear factors are listed (L1276-1277); the document says "its small-`q` factors differ case by case" (L1063).
- "`F_k = 118` against `y^2/6 = 368.2`, ratio `0.320` - inside the `0.31` to `0.61` band", "the `0.055 y^2` fit" (L836-838). No mechanism.
- "`f_j/c_j` ... all below `r_inf`, but with no margin to spare at `j = 2`" (L1369-1370). No argument it stays below.
- Ratio table rows all increase with y for y = 7..37 (L1159) and are later found to peak and fall (L1323-1325); the peak positions ("near `q = 83`", "near `q = 1009`") are measured.
- Tail of h(L)/h(1) at y = 23: "end `1.897, 2.480, 1.854, 3.108, 2.546, 2.533, 2.605, 4.342`" (L1263-1264). Recorded only.

### d. OWNER'S WORDS

none (no statement of the human is quoted or attributed in lines 768-1537; "which is the signal I should have read", L1460, is the writer's first person)

### e. CLOSINGS

- Generalising the machine to other separations: "which failed three times in sections 12 to 14" (L770); "the three failed generalisations ... are seen to have been about a different object entirely" (L815-817). Class (i), instances in stretch 4A (L616, L692-697).
- Increasing hazard rate (L867-872). Class (i): "It is false: `h` dips at `k = 3, 6, 8, 9` in every set tested ... So the distribution is not IHR."
- A single product identity for all block starts (L1050-1055). Class (i): "`D/B` is `2/3` at `y = 7` and `22/21` at `y = 11`."
- The universal bound h >= 1/(F_h - L) as a proof step (L1217-1231, L1245-1247). Class (ii), by argument in the document: "**It presupposes `F_h`.** ... A step that quotes `F_h` cannot appear in that chain. Nor can it be rescued by contradiction."
- The "apparent completion of `{3,5,7}`" (L1227-1230): "hollow for the same reason ... the covering at `L = 9, 12` uses the value of `F_h` it is meant to bound." Class (ii).
- Monotonicity in the gear set (L1304, L1313-1325). Class (i): "`R_1` peaks at `1.705697` near `q = 83` and then falls to its limit `2 r_inf/3 = 1.679767` ... monotonicity is false."
- The per-j recipe for all j (L1388-1402). Class (iv): "The count of conditions grows like `F_k ~ 0.055 y^2`, and the inclusion-exclusion for `n_j` grows exponentially in `j` ... it is a method for finitely many small cases, not a proof schema."
- A uniform crude bound in place of the recipe (L1404-1408). Class (ii): "The crude bounds `s_j <= alpha` and `t_j <= (j-1) alpha` reduce the condition to `2 alpha^2 >= 3 alpha`, that is `alpha >= 3/2`, which is false."
- "no argument with slack to spare at `L = 6` can be correct" (L1125): withdrawn for the bound itself at L1126-1127 and L1447-1450 ("So an argument with slack to spare is not ruled out after all"). Class (i): ratios "2.143, 1.047, 1.015, 1.047".
- Margin collapse (L1452-1460). Class (i): "**That was an artefact of the normalisation.** ... The exact integer differences were *growing* - `51555900` at `y = 19` and `350759640` at `y = 23`".
- Log-concavity of N (L1495-1502). Class (i): "It fails at `L = 3` for gears to 11, 13, 17, 19, and at `L = 6` for `{3,5,7}`."
- Tail-fraction bound (L1504-1513). Class (i): "the tail fraction is `0.533` against a required `0.646` at `L = 6`".
- The claim as a general property of gap multisets (L1515-1520). Class (i): "`{3, 3, 15}` ... `h = 1/12 < 1/6`".
- Endpoint-adjacent pruning rule in the gap-count code (L1013-1017). Class (i): "`{0, 3, 9}` holds no three points spaced 3 apart - and the error produced negative gap counts (`-4` at `L = 21`)".
- Sampling at L = 3k-2 (L918-921): "which is not the block start for `k >= 2`; the conclusion that the overall minimum is at `L = 1` survives the correction". Class (v) for the old sampling: replaced, no instance quoted.

### f. LOOSE ENDS

- "**prove that `min_L h(L) = h(1)`**" (L1481). The document ends with it unproved (L1534-1537).
- "closing it needs an argument that treats all `j` at once" (L1430-1431). Nothing later supplies one.
- "the base cases along the threshold diagonal, which section 21c identified and which the circularity of section 22 leaves untouched" (L1308-1309); "The second is the harder half, since it concerns `L` close to `F_h`" (L1195-1196). Not returned to.
- Statement 1 of 23d: "the condition is exactly tight at the smallest admissible gear set for each `L`" - "verified at `L = 6, 9`" (L1303-1306). Not checked at the next bases ({3,5,7,11} for j = 6..7 and beyond).
- "whether for each `j` the conservative form has a finite threshold. That needs `f_j / c_j < r_inf` ... no argument yet that the ratio stays below it for all `j`" (L1367-1371). Section 25b closes the recipe on term count; the f_j/c_j question is not answered.
- "Whether the resulting inequalities all reduce to products bounded away from 1 ... is the open question." (L992-994). Picked up: 19d (no single identity, L1053-1055), 24c (L = 9 proved), 25b (recipe does not scale).
- "It also suggests the general `L = 3j` condition will have the form `c_j r + e_j alpha >= f_j` ... and that the tightest case will again be the smallest admissible gear set." (L1127-1129). Picked up in 21a-21b; the "tightest case" half is the monotonicity statement refuted at L1315.
- "that is extrapolation from six points" about h(3)/d (L896-898). Picked up: h(3) >= h(1) is proved in 20b.
- "Any proof must use the admissible pattern's actual gap counts." (L1519-1520). Nothing later.
- "at `y = 7` the full condition is an exact equality" (L1360) and "why `{3,5,7}` keeps appearing as the tight case" (L1161): recorded; the reason given is only that the minimum "is attained at three separate block starts".

### g. CONSTRUCTION ARGUMENTS

- Coverings are gaps: "By CRT, offset vectors correspond bijectively to positions in the period, so `N(L)` counts the positions from which `L` consecutive slots are all blocked. A position starts such a run exactly when the next exposed point is more than `L` away" (L775-777). Complete (exact identity).
- Mod-3 law: "Gear 3 leaves exactly one residue class mod 3, so all exposed points are congruent mod 3 and every gap is a multiple of 3." (L787-788); restated L931-933. Complete.
- Gear-5 law: for m, m+3, m+6 the forbidden offsets are "all five residues" (L935-937). Complete.
- Minima at block starts: "Because `G` is constant on the blocks ... while `N` keeps decreasing, `h` rises within each block" (L916-918). Complete.
- L = 3: "per-gear factor is `1` at `q = 3` and `q - 4` for `q >= 5`, giving `B = prod_G (q-4)` ... holds factor by factor" (L948-956). Complete.
- L = 6: "`Y = 0` by the gear-5 law ... Hence `C = (8/3) B`" (L964-979). Complete.
- The explicit method for every block start (L985-988): "express `#{gaps = 3j}` through inclusion-exclusion ... each a product of per-gear factors, then rearrange." Stopped at L990-994 ("What is not yet proved is the general block start `L = 3j`"), then L1053-1055 ("there is no single product identity covering them all"), then L1399-1402.
- Per-gear product for any position set: "gear `q` blocks position `s` exactly when its offset is `s - 1` or `s`" (L1002-1004); "A term vanishes exactly when its position set contains three points spaced 3 apart, by the gear-5 law" (L1009-1010). Complete as machinery.
- r only increases: "`r = prod_G (1 + 4/(q(q-4)))` is a product of factors each above 1, so it only increases as gears are added" (L1084-1085). Carries L = 3, 6, 9. Stopped for general j at L1367-1371.
- Monotonicity strategy: "If the ratio is monotone in the gear set, then for each `j` it suffices to verify the smallest gear set at which `L = 3j` is non-vacuous." (L1165-1166). Stopped at L1179-1181 ("one base case per threshold, infinitely many. So monotonicity alone does not close it") and refuted at L1315-1325.
- Universal bound: "`N(L) = sum_{g>L} (g - L)` has `G(L)` terms each at most `F_h - L`" (L1202). Stopped at L1219-1221: "**It presupposes `F_h`.**"
- Why ratios turn: "adding gear `q` changes it by `(2/3q)[4r/(q-4) - alpha]`, which turns negative once `alpha (q - 4) > 4r`, and `alpha` decays only like `1/log^2 q`" (L1316-1317). Complete.
- Degeneration at the top: "as `j` approaches `F_k`, `s_j -> alpha` and `t_j -> j alpha - 1`, making both sides equal `3 alpha` - the condition becomes `0 >= 0`, carrying no information exactly where `N(L)` vanishes" (L1406-1408). This is the stopping line for the polynomial form.
- The remaining gap as a statement about the pattern: "It is a single minimisation claim about the gap distribution of the admissible pattern." (L1487-1489). Exact stopping line of the whole document: L1534-1537, "a sharply stated, well-tested, unproved assertion ... five distinct routes to it have now been eliminated."
- Log-concavity route: "Since `N(L+1)/N(L) = 1 - h(L)`, the claim says the decay ratio is maximised at `L = 1`, which follows if the ratio is decreasing" (L1497-1498). Stopped at L1500 ("**False.**").
- Tail-fraction route: "From `N(L) <= N(1) - (L-1) G(L)`" (L1506). Stopped at L1512-1513: "discards too much, since the intermediate `G(j)` for `j < L` are much larger than `G(L)`."

### Document-level notes for covering-bound-route.md

The document's opening status line reads "**one unproved lemma away from a complete proof.**" (L3). Its last section reads "a sharply stated, well-tested, unproved assertion ... and five distinct routes to it have now been eliminated" (L1536-1537). Loose ends from stretch 4A that stretch 4B picks up: the step law is restated as the hazard condition (L802-804, L852); the spread-aware induction (4A, L479-482), sub-problem negative correlation (4A, L528-547) and the narrowing E(m) margin (4A, L763-766) are not returned to in lines 768-1537.

---

## 5. docs/forbidden-configurations.md (lines 1-555, whole file)

### a. OBJECTS

- W_q(S): "W_q(S) = { s-1, s : s in S } mod q" (L9), in the halved frame where "each odd prime `q <= y` blocks the adjacent pair `{o, o+1} mod q`" (L6-7).
- Forced gear / exposure criterion: "Gear `q` is **forced** to block one of `S` exactly when `W_q(S) = Z_q`, since then no offset avoids all of `S`. If `|W_q(S)| < q` there is an offset leaving every position of `S` exposed at once." (L11-13).
- Domino: "Each position contributes a domino `{s-1, s}` of at most 2 residues" (L17).
- Forbidden configuration of a gear and its minimal span (positions restricted to multiples of 3) (L41-49).
- Minimal forbidden words of a gear in the gap word (L59-66).
- w(S): "`w(S) = |{s-1, s : s in S}|` counted over the **integers**, so `w(S) = 2|S| - adj(S)`" (L70-71).
- c_j(L): "N(L) = sum_j c_j(L) * prod_{L < q <= y} (q - j), c_j(L) = sum_{T : w(T) = j} (-1)^{|T|} prod_{q <= L} ( q - |W_q(T)| )" (L94-95). "shape gears" = the gears q <= L (L100, L111).
- Factor-closed admissibility and minimally forbidden word: "a word is *minimally* forbidden exactly when it is forbidden while both of its length-`(n-1)` factors are admissible" (L117-120). Antidictionary = the set of minimal forbidden words (L140).
- The automaton: "state 'accumulated `W_q` per gear plus phase', though its size is `prod q 2^q`" (L145-146).
- rho(L): "`h(L) = 1 - rho(L)` with `rho(L) = N(L+1)/N(L)`" (L174).
- e: "`P(0 and 1 both exposed) = prod (1 - 3/q) =: e`" (L185).
- Usefulness of an offset: "`u(o) = n(o) + n(o+1)`" with n(r) = #{i in [0,L) : i = r mod q} (L211-212).
- A(L): "`A(L) = {m : m, ..., m+L-1 all blocked}`" (L251); hazard as "h(L) = P( position m+L exposed | m in A(L) )" (L254).
- Claims (M) and (N): "(M) the per-gear marginals do not rise ... (N) weak negative association" (L260-261).
- Tight block starts / tight list / tight core (L283-340).
- kappa: "kappa(L) = ( h(L)/d - 1 ) / d, so kappa(1) = 1/(1-d) exactly" (L349).
- v(T), n(L), A_L, B_L, psi: "v(T) = prod_q ( 1 - |W_q(T)|/q )" (L378); "A_L = sum_delta (L - delta) v(delta)", "B_L = A_{L+1} - A_L = sum_{delta <= L} v(delta)" (L383-384); "`psi(delta) = v(delta)/d^2`" (L387).
- C: "C = prod_{q >= 5} ( 1 - 4/(q-2)^2 ) = 0.396880415, 3C = 1.190641246" (L398).
- Repulsion form: "conditioning on an exposed position at 0 reduces the expected number of exposed positions in `(0, L]` by at least `d`" (L444-445).

### b. EXACT LAWS

- Minimal size law: "**Gear `q` can be forced to block one of `S` only if `|S| >= (q+1)/2`, and that bound is attained.**" (L23). Status: argued in line (L17-21); "Verified exhaustively for `q = 3` to `19`, and the explicit construction checked for all 45 odd primes below 200 - zero failures." (L29-30).
- Exposure form: "**any `(q-1)/2` positions can be simultaneously exposed to gear `q`**, whatever their spacing." (L25-26).
- "This subsumes the two known laws as its first two cases: `q = 3` gives `|S| >= 2` ... `q = 5` gives `|S| >= 3`" (L36-37).
- Minimal span: q = 5, 7, 11, 13, 17, 19, 23, 29, 31 give span 6, 12, 18, 24, 30, 36, 42, 54, 60, span/q from 1.20 to 1.94 (L44-46). Status: "exact minima, not search artefacts" by "a bitmask dynamic programme" (L48-49). "The span grows like `1.9 q`" (L49).
- "Gear 3 has **no** forbidden configuration inside a single class mod 3" (L51).
- Minimal forbidden words: "q = 5 10 words: 11, 13, 16, 24, 31, 42, 61, 121, 151, 222"; "q = 7 17 words ..."; "q = 11 170 words, lengths 5 to 9" (L63-66). Status: enumerated.
- Factorisation law: "**`|W_q(S)| = w(S)` for every gear `q > span(S) + 1`.**" (L73). Status: "Verified with zero exceptions for `L = 9, 12, 15, 18` against gear sets to 31 once the threshold was corrected." (L78-79).
- Decomposition: "N(L) = sum_{T subset of [0,L)} (-1)^{|T|} prod_q ( q - |W_q(T)| )" (L90); "**The `c_j(L)` do not depend on `y`.** Verified by computing them once and reassembling `N(L)` at `y = 13, 19, 23, 31`, matching direct inclusion-exclusion in every case" (L97-98); table of c_j for L = 2, 3, 4, 6, 9, 12 (L100-106); "`c_0(L) = prod_{q <= L} q` throughout" (L108).
- Factor-closedness: "if `S' ⊆ S` then `W_q(S') ⊆ W_q(S)`, so a configuration that fails to force has no sub-configuration that forces." (L117-118).
- Result 1: minimal forbidden words in a box of length 16, letters up to 6: 25060 (gears to 19), 25270 (gears to 23), then 25270 for gears to 29, 31, 37, 41, 47, "Zero new words from gear 29 onward, reproduced at a smaller box (length 12, letters 5), where the count settles at 1908 from `y = 23`" (L126-131). Status: measured in two boxes; "Gears from 37 up need 18+ letters and are untested at this width." (L134).
- Result 2: "At both box widths the longest minimal forbidden word equals the box length and the per-length count is still rising at the boundary (273 new at length 12, and 25270 total at length 16 with no sign of decay)." (L140-142). Status: measured.
- Letter frequencies, pattern against automaton, y = 7, 11, 13 (L155-161): e.g. letter 2: pattern 0.5333, 0.4148, 0.3394; automaton 0.1539, 0.1497, 0.1492.
- "**`G(L) = N(L) - N(L+1)`**" (L174). Status: argued (L171-172); "Verified for gear sets to 7, 11, 13" (L176).
- "rho(1) = (1 - 2d)/(1 - d) and h(1) = d/(1 - d), exactly." from "**`e = 0` always, because `3` is in the gear set**" (L192-195). Status: proved (listed L523); "Matches measurement to 8 digits at `y = 7, 11, 13, 17, 19`" (L198-199).
- One-gear usefulness threshold: "u(L-1) = 2a + 1, u(L) = 2a, sum = 4a + 1 against 2 * average = 4a + 4b/q. So those offsets are jointly below average only when `b >= q/4`." (L215-217). Status: exact.
- rho peaks at L = 1: "Checked exhaustively over **every** `L` up to `F_h`" for y = 7, 11, 13, 17, 19 (table L227-232); "The peak is at `L = 1` every time, with no near-ties elsewhere." (L234).
- (M) false: "at `y = 17` it fails at 36 of the 53 values of `L`, with the worst ratio `marg / (2/q) = 1.4875` at `L = 50, q = 7`, and at `y = 13` reaching `1.625` at `L = 27, q = 13`" (L263-265). Status: exact enumeration over [0, P).
- (N) false: "It fails once at `y = 17` (at `L = 2`, `h = 0.105717` against a product bound of `0.108535`, short by 2.6%) and twice each at `y = 11` and `y = 13`, always at small `L`, and holds at every other `L`." (L269-271).
- Tight block starts by (h/d, L) for y = 7..31 (L284-291). "`y = 23` was computed twice ... with identical results to four decimals. `y = 29` and `y = 31` are the Rust enumeration only - 3.2 billion and `10^11` vectors" (L293-295). "`F_h(29) = 129` and `F_h(31) = 174` in halved coordinates are new values from these runs." (L298).
- "The list is `1, 3, 6, 9, 21, 24` with `39` and `54` entering at larger `y`, while `L/F_h` for `L = 24` falls from `0.727` at `y = 13` to `0.32` at `y = 19`." (L302-304). "**The four tightest are `1, 6, 3, 9` - exactly the four cases already proved**" (L306).
- Ordering of block starts to L = 63 by h/d at y = 71, 101, 199, 401 (L334-337): "The order is frozen from `y = 199` on, and the first seven - `1, 6, 3, 21, 15, 9, 24` - are the same at every `y` measured from 13 upward." (L339-340).
- kappa table at y = 401, 1601, 6401, 25601, 100003 (L356-361): k(1) = 1.0233 down to 1.0063; k(3) 1.9402 to 1.8441; k(6) 1.7876 to 1.6747; k(9) 2.5323 to 2.3254; k(15) 2.4101 to 2.0852; k(21) 2.4093 to 2.1608. "Computed from the closed forms at 80-digit precision" (L351-352). "**`kappa(L) >= 1.1` for `L >= 3` would close it for every `y >= 13`**, since `1/(1-d) <= 1.1` there." (L370-371).
- Second-order expansion: "**`kappa(L) = L - sum_{delta <= L} psi(delta) + (small)`.**" (L389). Status: derived to second order; error term "currently only measured" (L548-549).
- Pair collisions: "the four values `t-1, t, t+delta-1, t+delta` collide mod `q` exactly when `q | delta` (two collisions, `|W_q| = 2`), or `q | delta-1` or `q | delta+1` (one collision, `|W_q| = 3`); otherwise `|W_q| = 4` ... **only `delta = 0 mod 3` contributes**" (L391-395).
- "psi(delta) = 3C * prod_{q | delta, q >= 5} (q-2)/(q-4) * prod_{q | delta^2-1, q >= 5} (q-3)/(q-4)" and "`psi(3) = 3C` exactly" (L397-400).
- Expansion against measured kappa at y = 100003, L = 3..63: diff 0.035 to 0.422 (L404-407). Tight ordering reproduced: "ranking `L - sum psi` gives `6, 3, 15, 21, 9, 24, 30, 45`" (L410-411).
- "**The mean of `psi` is exactly 3.**" Running means 2.6926, 2.9320, 2.9858, 2.9980, 2.99976 up to L = 63, 300, 3000, 30000, 300000 (L414-417). Status: stated as exact; the figures given are running means.
- Leading-order target: "**`sum_{delta <= L, 3 | delta} psi(delta) <= L - 1` for every `L >= 3`.** Verified with a smallest-prime-factor sieve over every block start to `L = 5 * 10^6` - 1.67 million cases" (L426-429); "**The minimum is `1.6343` at `L = 6` throughout, and no block start comes below 1.**" (L435). L - sum = 22.397, 30.089, 34.821 at 10^5, 10^6, 5*10^6 (L431-433).
- "`v(1) = v(2) = 0` outright, because `W_3({0,1})` and `W_3({0,2})` are both all of `Z_3`" (L448-449).
- C truncated at 10^4, 10^5, 10^6, 2*10^6: 0.396895950, 0.396881637, 0.396880471, 0.396880415 (L462-463).
- Pruned scan: visited subsets 2, 4, 10, 19, 61, 181, 289, 353, 721, 2548 at L = 1, 3, 6, 9, 15, 21, 24, 25, 30, 39 against 2^L (L486-488). Exact coefficients c_j for L = 1, 3, 6, 9, 15, 21, 24 (L493-499).
- Validity condition: "its condition is `y >= L + 1`" (L502-503); "the closed forms reproduce `N(L)` exactly at every tight `L` in range, checked against direct construction of the pattern at `y = 13, 17, 19, 23`" (L506-507).
- "every tight case verified from closed forms alone for `y = 23` through `199`, worst case always the proved `L = 1`" (L526-527).

### c. UNEXPLAINED REGULARITIES

- "The span grows like `1.9 q`" (L49). Exact minima; no mechanism for the constant.
- The forbidden set saturates: "Zero new words from gear 29 onward" in two boxes (L126-131). The stated reason, "a stretch of exposed positions that long has already violated a small gear" (L137-138), is given as a blockquote with no derivation; tested only for gears 29 and 31 at this width (L131-134).
- rho peaks at L = 1 "every time, with no near-ties elsewhere" for y = 7..19 (L234). Unproved (L539).
- "The tight `L` are fixed small numbers, not a fixed fraction of `F_h`" (L302); "The order is frozen from `y = 199` on" (L339). "The core is real; the arithmetic story about it was not." (L340). The pair expansion reproduces the ordering (L410-412); no reason is given for the particular list.
- Each individual gear becomes more likely to block under conditioning while the joint block probability falls: "The gears become strongly correlated under the conditioning, and the union of their blocking events is smaller than independence would predict even though each marginal has risen." (L273-275). No mechanism.
- (N) fails "only just" and "always at small `L`" (L269-271).
- "`kappa(1)` goes to 1 while every other `kappa(L)` settles on a constant comfortably above it - the smallest being `kappa(6)` at about `1.67`" (L363-364).
- "The minimum is `1.6343` at `L = 6` throughout" to L = 5*10^6 (L435).
- "The mean of `psi` is exactly 3" (L414): no derivation in the text, only running means.
- "`L - sum psi` rises and decelerates - `22.4, 30.1, 34.8` - consistent with logarithmic growth." (L435-436).
- The residual of the expansion: "small and growing slowly with `L`" (L409), 0.035 at L = 3 to 0.422 at L = 63.
- Pattern letter frequencies shift with y while the automaton's stay nearly static: "they move in opposite directions" (L163-164).

### d. OWNER'S WORDS

No statement is attributed to the human by name. The document refers to a session note:

- "idea 1's route through a finite antidictionary" (L143), and "**Why this closes idea 1 regardless.**" (L145), with "idea 1" coming from `ideas-from-the-session.md` (L55). Followed through: "The automaton question, settled two ways" (L115); outcome: the antidictionary is not finite (L140-143) and the transfer-matrix route "is circular" (L150); "What survives is Result 1" (L167).
- Claims recorded in that note and checked here: "`q >= 13`: none within span 27" (L55) - outcome "That is false - gear 13 has a forbidden configuration of span 24" (L56); "gear 5 as forbidding the single gap-word factor `11` and gear 7 as forbidding `121`" (L59-60) - outcome "Both are genuinely forbidden, but neither list is complete" (L60).

### e. CLOSINGS

- "`q >= 13`: none within span 27" (L55-57). Class (i): "gear 13 has a forbidden configuration of span 24, inside 27."
- Single-word forbidden lists for gears 5 and 7 (L59-66). Class (i): the full lists of 10 and 17 words.
- Factorisation threshold `span` (L75-79). Class (i): "for `S = {0, 12}` and `q = 13`, `W_13 = {0, 11, 12}` has size 3 while `2|S| = 4`."
- The c_j decomposition as a general method (L112-113): "once `L > y` there is no tail left and every gear carries shape, and the `L` that matter run up to `F_h ~ 0.055 y^2`, far past `y`." Nearest class (iv): closed on a range/size statement.
- Finite antidictionary (L140-143). Class (i): "the longest minimal forbidden word equals the box length and the per-length count is still rising at the boundary (273 new at length 12 ...)".
- Automaton / transfer-matrix route (L145-150, L163-165). Class (ii) by argument, with measured support: "Recovering `n_j` needs the automaton *weighted* by the CRT measure, and those weights are the `n_j`. So the transfer-matrix route is circular"; "The automaton counts which words *could* occur; `n_j` counts how often they *do*."
- One-gear usefulness argument (L208-220). Class (ii): "For `b < q/4` they are *above* average, and the conditioning pushes the wrong way for that gear ... a per-gear usefulness argument cannot work".
- Gear-exhaustion reading of the step form (L239-242, L266-267). Class (i): claim (M) fails, "at `y = 17` it fails at 36 of the 53 values of `L`".
- Claim (M) (L263-267). Class (i): "worst ratio `marg / (2/q) = 1.4875` at `L = 50, q = 7`".
- Claim (N) (L269-271). Class (i): "at `L = 2`, `h = 0.105717` against a product bound of `0.108535`".
- All one-gear-at-a-time and product-of-conditionals arguments (L275-276): "No argument that treats gears one at a time, or that multiplies per-gear conditional probabilities, can reach it." Class (i), resting on the (M) and (N) instances.
- The 3q / 6q^2 reading of the tight list (L316-327, L536-537). Class (i): "At `y = 71` ... `51` ranks 19th of 21 and `57` ranks 21st ... `L = 150` ... ranks **33rd of 58** with `h/d = 1.7596`."
- "margins drift downward and the slack cannot be assumed constant" (earlier version of section 10; L344-346, L552-555). Class (i): the kappa table (L356-361); "That was read off `h/d`, which tends to 1 for every `L` including the proved `L = 1`".
- Section 25b's judgement that the per-j recipe cannot scale (L481-491). Reopened, class (i): "At `L = 39` that is 2548 terms instead of `5.5 * 10^11`."
- Validity range `y >= L` for the closed forms (L501-506). Class (i): "at `y = 13, L = 21` the formula returns `406008` against a true `N(21) = 312`, and at `y = 29, L = 30` ... the hazard comes out at `h/d = -536`."
- Factoriser bug (L471-475). Class (i): "`odd_prime_factors(6)` returned `[6]`, injecting a spurious `(6-2)/(6-4) = 2` into `psi(6)`".

### f. LOOSE ENDS

- "Still open: `rho(L) <= rho(1)`, the whole of the remaining gap in one inequality - equivalently `kappa(L) >= 1/(1-d)` for `L >= 2`." (L539-540).
- "What remains is a lower bound on `kappa(L)` uniform in `L`" (L542-543); "**a crude bound `kappa(L) >= 1.1` for `L >= 3` closes it for every `y >= 13`**" (L541-542). No such bound is given.
- "The two ingredients still needed are the error term of the second-order expansion, currently only measured, and a lower bound on `L - sum psi`, which is an averaging statement about `psi`" (L548-550).
- "Gears from 37 up need 18+ letters and are untested at this width." (L134).
- "What survives is Result 1, which is about mechanics rather than counting, and is new." (L167). Result 1 ("Large gears force nothing new") is not used again in this document.
- "Any proof therefore has to use the gears jointly rather than one at a time" (L218-219); "the bound is a genuinely **joint** property" (L273). No joint argument is given.
- "This is what makes the tight list of section 8 actionable: each of those cases is a finite, explicit inequality between products over the gear set" (L509-510). The cases L = 15, 21, 24 (and 39, 54) are verified from closed forms for y = 23 through 199 (L526-527); they are not proved here.
- "If only a fixed finite list of `j` is actually tight, the rest need nothing better than a crude bound with a factor of `1.13` of slack" (L311-312). The crude bound for "the rest" is not supplied.
- "The falsification test is whether the tight list keeps growing with `y`; the measurement above says it has not through `y = 29`." (L313-314). Picked up: ordering to y = 401 (L332-340).
- "The mean of `psi` is exactly 3" (L414) and "consistent with logarithmic growth" (L436): no proof and no later follow-up.
- The Status list says the tight list is "stable through `y = 23`" (L524) while section 8 reports y = 29, 31 (L295-296) and section 8a reports y = 71 to 401 (L334-337).
- Not picked up from docs/chain-conditions.md L109-112 ("the minimal-size law and the factorisation law apply to it - that is the natural next tool to bring to bear"): this document does not mention the chain-extending words.

### g. CONSTRUCTION ARGUMENTS

- Exposure criterion: "Gear `q` is **forced** to block one of `S` exactly when `W_q(S) = Z_q`, since then no offset avoids all of `S`." (L11-12). Complete; "everything below is a consequence of it" (L13).
- Minimal size: "Each position contributes a domino `{s-1, s}` of at most 2 residues, so covering `Z_q` needs at least `ceil(q/2) = (q+1)/2` positions" (L17-18); "A gear only starts constraining once the configuration is half its circumference." (L26-27). Complete.
- Gear 3 inside its own class: "gear 3 is what forces the pattern into one class mod 3 in the first place, and inside that class it forces nothing further." (L52-53). Complete.
- Factorisation: "the extreme members of `{s-1, s}` are `min(S) - 1` and `max(S)`, which differ by `span(S) + 1` and so collide mod `q` exactly at `q = span(S) + 1`" (L75-76); "All placement dependence lives in the gears at or below `span(S) + 1`." (L83). Exact stopping line L112-113: "once `L > y` there is no tail left and every gear carries shape".
- Factor-closedness: "a configuration that fails to force has no sub-configuration that forces" (L117-118). Complete.
- Large gears force nothing new: "Gear `q` needs `(q+1)/2` exposed positions spread over a span of about `1.9 q` before it can force anything, and a stretch of exposed positions that long has already violated a small gear." (L136-138). Stopped at L134 ("Gears from 37 up ... untested at this width") and L167 ("What survives is Result 1"); not carried into a proof.
- Automaton is circular: "its letter statistics are the frequencies of letters across *admissible words*, a set whose size does not depend on `y`. The `n_j` are counts of shifts of one specific word ... and they scale with `P`." (L146-149). Stopped at L150.
- rho(1) is free: "gear `q` blocks position `i` exactly when `o_q in {i-1, i} mod q` ... for two adjacent positions gear `q` must avoid three offsets ... `e = 0` always, because `3` is in the gear set and contributes the factor `1 - 3/3 = 0`. Gear 3 cannot avoid two adjacent positions at all" (L183-193). Complete.
- The domino mechanism for the first step: "given position 0 blocked by gear `q`, position 1 comes free whenever that gear's domino points right - half of the offsets that block 0. No later position can share a domino with position 0, so no later step is cheap in the same way." (L204-206). Exact stopping line L208-210: "Turning that into a proof needs `P(L blocked | [0,L) blocked) <= 1 - d`, and the natural one-gear version of it ... is **false in general**", and L218-219.
- Gear exhaustion: "a gear whose one block per rotation has been spent inside the run is not available to block just past it" (L240-241). Stopped at L241-242: "section 7 measures exactly that and finds the opposite happens gear by gear. The statement is true jointly and false per gear."
- Hazard from per-gear events: "Unconditionally the per-gear events 'gear `q` blocks the next position' are independent with probability `2/q` ... So `h(L) >= d` would follow from two claims" (L256-261). Stopped at L263 ("**(M) is false, and badly.**") and L269 ("**(N) is false, but only just.**").
- Pair weight by collision counting: "Gear 3 divides one of the three, and if it divides `delta +- 1` the factor is `1 - 3/3 = 0`. So **only `delta = 0 mod 3` contributes** - the gear-3 law reappearing term by term rather than being imposed." (L393-395). Complete for pairs; triples and above are "neglected" (L409).
- Repulsion: "gear 3 blocks one of any two positions less than 3 apart. Those two vanishing terms are a deficit of `2 d^2` against the unconditional `L d^2`. The whole question is then whether the surviving multiples of 3 over-compensate" (L449-451). Exact stopping line L456-458: "closing the inequality needs control of the average of `psi`, which is an averaging argument rather than a mechanical one."
- Term annihilation: "`prod (q - |W_q(T)|)` is zero the moment **one** gear has `W_q(T) = Z_q`, and a depth-first scan that prunes on the first fully covered gear never visits the rest." (L483-484). Complete as a computing fact.
- Validity of closed forms: "`c_j(L)` is built from the gears `q <= L`, so it describes the machine only when the gear set contains all of them." (L501-502). Complete.

---

## 6. docs/gap-without-lattice.md (lines 1-85, whole file)

### a. OBJECTS

- First tooth: "With `R = ceil(sqrt(n))`: compute each gear's first tooth as `first(p) = (p - n mod p) mod p`" (L9-10).
- Eager lattice (version 1, `rust/src/main.rs`, `next_prime_any`): "mark the whole lattice `first(p), first(p)+p, first(p)+2p, ...` up to `R` for every gear, then scan for the first unmarked candidate offset" (L10-11).
- Lazy cursors (version 2, `rust2/src/main.rs`, `get_next_prime_gap`): "keeps one cursor per gear and advances each only as far as the candidate under test" (L14-15).
- Per-candidate test (version 3, `closedgap.rs`, `gap_by_candidates`): "Offset `t` is open exactly when no `p <= R` divides `n + t`, so walk the candidates and test each directly, exiting at the first gear that divides." (L23-25).
- The floor: "**There is a floor, and it is `pi(R)`.** Certifying that a slot is open means consulting every gear once" (L54).
- The gap: "least t >= 1 with n + t coprime to primorial(R)" (L74).
- The ledger: per-gear next tooth, per-offset openness, the gap (L81-85).

### b. EXACT LAWS

- "For odd `n` gear 2's teeth are all at odd offsets while the candidates are even, so gear 2 can never block one" (L18-19). Status: argued in line.
- "a gear with `p >= test_gap` can only reach `test_gap` on its first tooth, and the first teeth were already checked" (L20-21). Status: argued; qualified at L61-63.
- Agreement of the three versions: "All three return the same prime on every benchmark case, and on **28,000 consecutive odd `n`** across three ranges - from `10^6`, `10^10` and `999,999,000,000` - with zero disagreements." (L38-39). Status: measured, 0 exceptions.
- Operation counts (L30-36), e.g. n = 10^15: R 3.16e7, gap 37, lattice ops 98,360,900, cursor ops 39,039,200, cand ops 2,925,888. "`pi(R)` at the largest case is `1,951,958`." (L41).
- "**The lazy-cursor version is already 15 times faster than the eager lattice** at `n = 10^15`." (L45); "**A further 2.9 times is available**" (L48). Status: measured.
- "The candidate version costs `2.9M` against a floor of `1.95M`, so it is within `1.5` times optimal; the eager lattice was paying `log R * log log R` times the floor." (L55-56).
- Latent off-by-one: "The guard `divisors[i] < test_gap` should be `<=` ... For odd `n` this needs an even `p`, so only `p = 2`, and `2 | n` is false - the case is unreachable." (L61-63). Instance on even n: "`n = 1000008` returns `1000011 = 3 * 333337`" (L66).
- "Offset `t` is open iff `gcd(n + t, primorial(R)) = 1`" (L71-72).
- Ledger: "**per-gear next tooth** - closed form, in all three versions; **per-offset openness** - closed form ...; **the gap** - not closed form, and equivalent to the open problem." (L83-85).

### c. UNEXPLAINED REGULARITIES

none

### d. OWNER'S WORDS

- The question, reported without quotation marks: "Answering a direct question about the original algorithm: can the gap be obtained without iterating over the lattice?" (L3-4). Followed through: "The answer splits, and one half is yes." (L4); three variants implemented in `rust/src/bin/closedgap.rs` and checked against each other (L4-5, L38-39); the other half: "the gap itself has no closed form" (L69).
- The original algorithm's first step: "The first step is closed form and is the core insight." (L11-12). Followed through: kept "in all three versions" (L83).
- The second version of the algorithm: "This version **had already removed the lattice.**" (L14); "Removing the lattice was the right move and it was already done." (L45-46). Followed through: measured 15 times faster at n = 10^15 (L45); a further 2.9 times identified (L48-52).

### e. CLOSINGS

- A closed form for the gap (L69-79, L85). Class (iii): "locating the least element above a given point is precisely the localisation problem in `docs/handover.md` section 1. Anything producing the gap in time polynomial in `log n` would bound it and settle that question."; "**the gap** - not closed form, and equivalent to the open problem." No refuting instance.

### f. LOOSE ENDS

- "Replacing it with a direct per-candidate divisibility test, or with a bitset of first teeth, removes that term." (L51-52). The document does not say the change was made to `get_next_prime_gap`.
- "the guard is one character from being wrong if the function is ever reused on an even argument" (L65). No fix recorded.

### g. CONSTRUCTION ARGUMENTS

- Gear 2 cannot block a candidate for odd n (L18-19). Complete.
- Large gears reach a candidate only on their first tooth (L20-21). Complete as used; the exception is at L61-63: "a gear with `p == test_gap` can block `test_gap` on its *second* tooth when `p | n`, since then its first tooth is at 0".
- The floor: "Certifying that a slot is open means consulting every gear once, which is exactly the window identity." (L54-55). Complete as stated.
- No closed form for the gap: "By CRT the open offsets are a union of residue classes modulo the primorial, exponential in `R`, and locating the least element above a given point is precisely the localisation problem" (L76-78). Exact stopping line L78-79.

---

## 7. docs/gear-at-infinity.md (lines 1-111, whole file)

### a. OBJECTS

- Gear: "Each prime `q` is a wheel of circumference `q`, turning at the same rate as every other, carrying its blocking teeth." (L9-10).
- Machine state: "The state of the machine at a position is the vector of all gear phases at that position." (L13-14).
- Reset: "after the least common multiple - the primorial - every gear is simultaneously back where it began. Infinite rotation resets the machine to its state at 0." (L17-19).
- Slot 0, the complete-shield position: "every gear divides the midpoint, so none can reach either member" (L48-49).
- Base cycle: "Gears 2 and 3 make a 6-cycle leaving slots 1 and 5." (L24-25).
- The +/-1 walk: "Every gear and every combination of gears walks the 6-cycle at exactly `+/-1` per rotation" (L39-40).
- Admissible pattern: "the slots left open by gears up to `y`" (L94).
- Validity window: "the region in which those gears can decide primality is only `(y, y^2]`" (L75).
- Window identity: "`survivors(y, K) = T(6K+1) - T(y)`" (L97).
- Closed-form next-twin method: "each gear's distance to its next tooth is `min((u_q - m) mod q, (-u_q - m) mod q)`, which is exactly 'read the gear's phase'" (L57-58).

### b. EXACT LAWS

- The +/-1 walk law (step 5): "Successive multiples of `q` land in successive slots stepping by `q mod 6`, and every prime gear is `1` or `5 mod 6`, so the step is `+1` or `-1`. The same holds for composite sub-machines, since the units mod 6 are closed under multiplication." (L40-43). Status: "exactly right, and provable"; "Measured for every sub-machine of up to four gears from 5 to 59: periods mod 6 are always 1 or 5, never anything else" (L43-44); cited to `twin-prime-program.md` sections 26a, 32a, 18a.
- Step 4: "Slot 0 is exposed for every gear set, since a gear's teeth sit at `+/- 6^{-1} mod q` and `6^{-1}` is never `0`." (L47-48). Status: "right".
- Step 3: "The pattern is exactly periodic with period `P = prod q`, and the exposed set is a union of complete residue classes mod `P` ... the threat set is symmetric under `m -> -m`" (L51-53). Status: "right".
- Steps 1 and 2: "the correct model"; the closed-form next-twin method "(`research/jump_distance.py`, verified to `k = 10^16`)" (L55-56).
- "**gear 3 blocks one of any two adjacent positions**, so every gap in the admissible pattern is a multiple of 3 and `F_h(y) = 0 mod 3` - checked against all thirteen known values" (L62-63). Status: "proved in `covering-bound-route.md` section 18a" (L67).
- "**gear 5 blocks one of any three positions spaced 3 apart**, so exposed runs have length at most 2 and the pattern is exactly isolated points and dominoes." (L64-65). Status: proved, same citation.
- "The exposed set is never empty in a period, `prod (q-2) > 0` always" (L75-76).
- "`F_k(y) <= (y^2 - y)/6` ... holds with a factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L83-85). Status: measured.
- Window identity "verified exactly at `y = 11` through `1009` (section 17d)" (L97-98).
- "Four of the six steps are theorems in this programme" (L36).

### c. UNEXPLAINED REGULARITIES

- "It holds with a factor of 2.3 to 3 for every gear set measured, and the ratio is falling" (L84-85), about F_k(y) against (y^2 - y)/6. Measured; unproved.

### d. OWNER'S WORDS

The document does not name whose argument this is; it calls it "A conceptual frame for the machine, recorded because it is the source of several results in this programme" (L3-4). The six steps as recorded, with what the document says happened to each:

- "**The primes are gears joined sequentially.**" (L9) and "**The machine is fully constructed up to infinity.**" (L12). Outcome: "Step 1 and 2 are the correct model. Everything in the programme is built on them" (L55).
- "**Being integers, the gears return to their starting point.**" (L16). Outcome: "Step 3 is right." (L51).
- "**At 0 the machine is completely aligned.**" (L21). Outcome: "Step 4 is right." (L47).
- "**No gear can turn faster than the base cycle.**" (L24). Outcome: "Step 5 is exactly right, and provable." (L39); two results "found *because* of this frame" (L36-37): the gear-3 and gear-5 blocking laws (L62-65).
- "**Therefore the structure near 0 recurs.** ... To deny infinitely many twins is to claim the machine stops presenting a configuration it presents near 0, which contradicts its own periodicity." (L29-32). Outcome: "Step 6 is the gap, and the difficulty is **localisation, not existence**." (L72); "Its central claim ... is correct about the pattern. Making it correct about twins is the same thing as bounding the maximum gap inside the validity window, and that remains open." (L109-111).
- Assessment recorded in the document: "The frame has been more productive than any of the formal routes tried against the remaining gap, five of which are now closed" (L105-106).

### e. CLOSINGS

- Step 6 as a proof (L70-85, L93-99). Class (iii): "the difficulty is **localisation, not existence**"; "That last step is the whole content of `F_k(y) <= (y^2 - y)/6`". The supporting argument is general ("Beyond `y^2` a slot may be exposed to every gear up to `y` and still not be a twin, because a prime larger than `y` divides one of its members", L78-79); no refuting instance is quoted.
- "the formal routes tried against the remaining gap, five of which are now closed (`docs/ideas-from-the-session.md`, section 5)" (L106-107). Closings reported by reference; class not determinable from this document.

### f. LOOSE ENDS

- "Two routes to proving it. The covering route reduces it to a hazard claim ... The gear-recursion route reduces it to a bound on how far the maximum gap grows when one gear is added, where a crude constant suffices" (L87-91). Both are pointers; neither is advanced here.
- "that formulation is in adjacent-frame units and is stronger than needed, since the real frame only requires `h(L) >= d`" (L88-89). Nothing later in this document.
- "that divergence is where the argument needs the missing bound" (L98-99); "that remains open" (L111).

### g. CONSTRUCTION ARGUMENTS

- Return to start: "the phases are integers modulo integer circumferences, so after the least common multiple - the primorial - every gear is simultaneously back where it began" (L16-18). Stated complete (L51-53).
- Alignment at 0: "Every gear divides 0, so every gear shields rather than threatens. Slot 0 is exposed, in every gear set, always." (L21-22). Stated complete (L47-49).
- No gear outpaces the base cycle: "A later gear cannot outpace it, because a larger circumference means a slower walk across those slots. So the 1 and 5 slots keep being presented, forever, at the fastest rate in the machine, and the later gears can only ever sample them." (L25-27). Proved form at L40-43.
- Recurrence of the structure near 0: "If the machine's state recurs, so does its behaviour, and twins recur with it." (L30). Exact stopping line L72-79: "Step 6 is the gap ... its period is the primorial - about `e^y` for gears up to `y` - while the region in which those gears can decide primality is only `(y, y^2]` ... What is not established is that it presents it *inside the window where the gears in play are enough to certify it*."
- Pattern against twins: "membership in the pattern is certified only inside the window. The two coincide exactly on `(y, y^2]` ... Outside it they diverge" (L95-98). Stopped at L98-99.
- Blocking laws as step 5 asked of single gears: "both are statements about what the fastest gears do to the 1 and 5 slots" (L67-68). Complete as stated.

---

## 8. docs/gear-recursion.md (lines 1-415, whole file)

### a. OBJECTS

- The real frame (k-space): "A pair is `(6k-1, 6k+1)`. A prime `q >= 5` divides one member exactly when `k = +- 6^{-1} mod q`, so gear `q` blocks two residues separated by `2 * 6^{-1}`. Gear 3 never acts" (L12-14).
- The adjacent frame: "Each odd prime `q`, gear 3 included, blocks the adjacent pair `{o, o+1} mod q`. This is the frame of `maxgap.rs`, `coverbound.rs --adjacent`, `hazard.py` and everything in `forbidden-configurations.md`." (L16-18).
- F_adjacent and F_k: maximum gap in each frame (L24-26).
- The requirement: "**`F_k(y) <= (y^2 - y)/6`.**" (L52).
- Merge transform: "E' = { x in [0, Pq) : x mod P in E, x mod q not in {0, 1} }" (L71); laps: "Lap `l` covers `[lP, (l+1)P)` and holds the points `e + lP`" (L73-74).
- Deleted points and merges: "Deleting a point merges the two gaps either side of it; deleting `k` consecutive points merges `k+1` gaps." (L86).
- Chain: "A new gap merges `k+1` consecutive old gaps `g_i .. g_{i+k}` when the `k` exposed points between them are all deleted in one lap." (L110-111); `chain_max` (L125).
- F2(M): "the largest sum of two adjacent old gaps" (L146); "F2(y) = 1 + max length of a window coverable except for one interior position" (L258).
- The hole problem: covering a window with one position forced to stay uncovered; `rust2/src/bin/holegap.rs` (L242-248, L261-262).
- Excess: `F(M+q) - F2(M)` (L172, L335).
- Flanking gaps of a maximal gap; isolation (L208-219).
- Increment and C: "`F_adjacent(y) ~ C sum_{3<=q<=y} q`" (L301); C = F/sum of q (L299).
- The proof skeleton, three steps (L312-329).
- Real-frame kappa (L40-44).

### b. EXACT LAWS

- Frame scaling: "every adjacent-frame gap is 3 times a real-frame gap" (L21-22); F_adjacent = 3 F_k "**equal in all seven cases**" y = 7..29 (L24-28). Status: argued from the gear-3 law and measured. "`3 F2_k = F2_adjacent` for six gear sets" (L206).
- Hazard tables agree: min h/d adjacent at L = 6 equals real frame at L = 2 for y = 7..23: 1.1667, 1.2162, 1.2002, 1.1787, 1.1602, 1.1455 (L31-33).
- "The adjacent-frame case `L = 1` has **no counterpart in the real frame** ... In the real frame the minimum of `h/d` sits at `L = 2`, and `h(1)` is *not* the minimum there: `kappa(1) = 0.748` against `min kappa = 0.68`." (L37-40). Status: measured.
- Real-frame minimum of kappa: "`0.3889, 0.6167, 0.6749, 0.6824, 0.6840, 0.6805` at `y = 7 .. 23`" (L43-44).
- The requirement, measured y = 7..43 (L56-60): F_k = 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103; ratio to (y^2-y)/6 = 0.714, 0.382, 0.423, 0.397, 0.439, 0.403, 0.318, 0.374, 0.396, 0.333, 0.342. "holds with a factor of about 2.5 in hand, and the ratio is flat rather than climbing" (L54).
- "`F(2,37) = 264`, `F(2,41) = 273` and `F(2,43) = 309` are new" (L62); "`F` is non-decreasing in `y`" (L63).
- Merge transform: "**each lap is `E` with two residue classes mod `q` deleted, and the deleted pair shifts by `-P mod q` per lap.** ... each exposed point of `M` is deleted in exactly 2 of the `q` laps." (L78-81). Status: derived; "Verified against direct construction for four extensions ... matching not only the maximum gap but the **entire gap histogram**." (L83-84).
- "Every new gap is a sum of consecutive old gaps, so the maximum gap grows only by merging." (L87).
- Deletion-spacing lemma: "**Within one lap, consecutive deleted points are at least `q - 1` apart.**" (L91). Status: proved (L93-96); "Tight: the bound is attained, at `q = 13` and `q = 19`" (L98); measured minima "`12` vs `12`, `18` vs `16`, `18` vs `18`, `24` vs `22`" (L99).
- "a stretch of length `G` contains at most `1 + G/(q-1)` deleted points" (L101).
- Chain condition: "the partial sums of the interior gaps must all fall in `{0, 1} mod q`, or all in `{0, -1} mod q`" (L112); "**`F(M + q) = max over chains of the merged length`, computable from the old gap word and `q` alone.**" (L116). Status: "Verified against the transform in 15 cases spanning gear sets to 19 and added gears to 31 - **exact agreement every time**" (L122-123); table L125-134.
- "Along the consecutive chain, which is what `F(y)` actually is, every ratio measured is at most `1.29`." (L137-138). Status: measured at that point; the gear-37 step later reads 2.432 (L343).
- Saturation theorem: "**If `q - 1 > F(M)` then `F(M + q) = F2(M)`**" (L146). Status: proved (L148-150); "Checked over 48 pairs with zero violations." (L152). "**above the threshold the increment does not depend on `q` at all.**" (L152-153).
- Anatomy of maximising chains (L161-169): "Every interior gap is within 1 of a multiple of `q`, as required, and **`k` never exceeds 3** in any maximum observed. The excess `F(M+q) - F2(M)` is small where it is nonzero: `15, 6, 6, 0, 3, 9, 18`." (L171-172).
- Census: "by census `k <= 3` *everywhere* in the pattern, not merely at the maximum - for gears to 19 and `q = 23`, runs of one qualifying interior gap occur 11808 times, of two only 62 times, of three never" (L384-386). Status: measured at one (M, q).
- F2 table in k-units, y = 7..29 (L208-215): F_k 5, 7, 11, 18, 25, 34, 43; F2_k 7, 11, 16, 25, 31, 39, 55; F2-F 2, 4, 5, 7, 6, 5, 12; flanking pairs of a maximal gap (2,2) (2,3) (2,5) at y=19, (1,5) (3,3) (5,1) at y=23, (2,2) at y=29; best adjacent pair (21,10), (34,5), (30,25).
- "**Maximal gaps are strongly isolated.** The gaps immediately either side of a maximal gap are minimal - at `y = 29` the only flanking pair is `(2, 2)`" (L217-218). Status: measured.
- "`F_k` goes `43, 58, 88, 91` at `y = 29, 31, 37, 41`, so `F(41) - F(37) = 3` forces `F2(M_37) - F(M_37) <= 3`" (L234-235).
- The hole: "the hole buys exactly **one position** of slack in the sub-problem, at the cost of losing the choice of class and of every gear `>= 5` losing 2 of its `q` offsets" (L246-248). Status: argued.
- F2 values: "`F2 = 21, 33, 48, 75, 93, 117, 165` at `y = 7, 11, 13, 17, 19, 23, 29` - exact in all seven cases" (pattern against `holegap.rs` search) (L262-264). "`F2(31) = 204` against `F(31) = 174`" (L274). "`F2(2,37) = 270`" (L347).
- (F2-F)/y in adjacent units: 0.857, 1.091, 1.154, 1.235, 0.947, 0.652, 1.241 at y = 7..29 (L270-272); "at `y = 37` it drops to about `0.19`" (L276).
- Increment law (L285-299): increments 9, 6, 12, 21, 21, 27, 27 for q = 7..29, incr/q 0.545 to 1.286; C = F/sum of q: 1.000, 0.808, 0.846, 0.964, 1.000, 1.041, 1.016, 1.101, 1.354, 1.157, 1.108 at y = 7..43. "`C` measured between `0.81` and `1.354`" (L301-302). "`F_adjacent ~ 0.68 y^2 / log y` at these sizes" (L308).
- Skeleton step 2: "sum_{3 <= q <= y} q <= (y^2 + 2y - 3)/4" (L319). Status: elementary. Step 3: "**A bound `C <= 1.8` suffices for every `y >= 29`**" (L327-328).
- Increment split table (L337-345): add q = 11..43; increment 6, 12, 21, 21, 27, 27, 45, 90, 9, 36; F2-F 6, 12, 15, 21, 18, 15, 36, 30, 6; excess 0, 0, 6, 0, 9, 12, 9, 60, 3; incr/q up to 2.432 at q = 37 and 0.220 at q = 41.
- "Over `y = 13 .. 19` the excess never exceeded `0.581 q` across 24 `(M, q)` pairs, but at `(M_31, 37)` it is `1.622 q`." (L356-357).
- "the largest `C` measured is `1.354` at `y = 37` against a threshold of `1.85`, a margin of `1.37`" (L361-362).

### c. UNEXPLAINED REGULARITIES

- The ratio F_k / ((y^2 - y)/6) "is flat rather than climbing", 0.32 to 0.44 for y = 11..43 (L54-60).
- "the increments are lumpy - `+90` at gear 37, then `+9` at gear 41, then `+36` at gear 43" (L64). No mechanism in this document.
- "`k` never exceeds 3 in any maximum observed" (L171, L197) and "of three never" at gears to 19, q = 23 (L386). No mechanism: "no bound on `k` follows from the gap structure alone" (L188).
- "the running total tracks `sum_{q <= y} q`" with C in [0.81, 1.354] (L294-302); "At `y = 29`, `sum q / 3 = 42.3` against the true `F_k = 43`" (L302). No mechanism.
- "the measured minimum of `kappa` settles at about `0.68`" in the real frame (L42-44).
- Maximal gaps flanked by minimal gaps, "it strengthens with `y`" (L217-219). A reason is stated ("A long blocked run consumes the gears in its neighbourhood, so what follows it is dense", L218-219) and qualified ("That much the data supports").
- "`F2 - F` tracks `y`" through y = 31 and then drops (L268-277); "the two pieces trade off rather than each staying small" (L277); "what neither supplies is a reason the *sum* stays near `q` on average" (L280-281).
- "`C` rises to its peak at `y = 37` and falls back to `1.108` by `y = 43`, so the peak is a spike rather than a trend." (L302-303).
- Deletion-spacing bound attained exactly at q = 13 and q = 19 and not at the other two measured (16 against 18, 22 against 24) (L98-99).

### d. OWNER'S WORDS

No statement is attributed to the human by name. The document says what it is following:

- "This is the recursion on the gear set rather than on the run length - idea 4 of `ideas-from-the-session.md` - built exactly and mechanically, with statistics used only at the end to check the construction rather than to steer it." (L4-6). Followed through: merge transform (L69-81), deletion-spacing lemma (L91-96), chain condition (L110-116), saturation theorem (L146-150), F2 and the hole search (L255-266), the skeleton (L312-329). Outcome: "Open: step 1 of section 6, a proved bound on `C`." (L406).

### e. CLOSINGS

- The target `min_L h(L) = h(1)` as the thing to prove (L37-44, L392-393). Class (i): "an artefact of the finer grid. In the real frame the minimum of `h/d` sits at `L = 2`, and `h(1)` is *not* the minimum there: `kappa(1) = 0.748` against `min kappa = 0.68`."
- "increment `~ q`" as a law about q (L152-156). Class (ii) by the saturation theorem, with instance: "For the gears up to 7, adding 11, 13, 17, 19, 23, 29, 37, 41 or 53 all give `F = 21`, an increment of 6 every time."
- Bounding k from the gap structure (L174-190). Class (ii): "`(k-1)(q-1) <= (k-1) F(M)`, which is vacuous whenever `F(M) >= q - 1` ... The two inequalities are compatible for **every** `k`." The continuation is named: "That is a counting question, and it is the legitimate kind here" (L190-191).
- Isolation as the explanation of F2 (L221-225). Class (i): "At `y = 29`, `F2 = 55` is attained by the adjacent pair `(30, 25)` - two large-but-not-maximal gaps".
- "`F2 - F` ... bounded by the small constant that version claimed" (L227-230, L401-403). Class (i): "It reads `2, 4, 5, 7, 6, 5, 12` in `k`-units, doubling at `y = 29`".
- "`F2 - F` is a multiple of 3" as information (L252-253). Class (ii): "`F` and `F2` are both sums of gaps, and every gap there is a multiple of 3."
- C in [0.81, 1.10] (L305-308, L399-400). Class (i): "Filling in `y = 37` gives `C = 1.354`, above that range".
- Per-step increment bounds (L331-354). Class (i): "**The gear-37 step reaches `2.432 q`**, well above the `1.8` the chain needs, so no per-step bound of the form `increment <= 1.8 q` is true."
- (F2-F)/y as a per-step bound (L275-277). Class (i): "at `y = 37` it drops to about `0.19`, and the chain excess there rises to `1.622 q`".
- "`pi(y) < y/2`" as an ingredient (L321). Class (i): "false for `y = 3, 5, 7` anyway."

### f. LOOSE ENDS

- "Open: step 1 of section 6, a proved bound on `C`." (L406); "the constant has to be argued as a property of the running total or of the average increment" (L407-408). Nothing later.
- "what neither supplies is a reason the *sum* stays near `q` on average" (L280-281).
- "since `C` is not monotone its supremum is not established - **this is the weak point of the skeleton**" (L363-364).
- "It does not yet iterate on its own, because computing `F` two gears ahead needs the new gap *word* rather than its maximum" (L140-142).
- "Bounding `k` needs the *arithmetic* of which gaps fall within 1 of a multiple of `q`, that is the joint behaviour of consecutive gaps modulo `q`." (L189-190). Picked up in docs/chain-conditions.md (census and fuel tables; k = 4 found at gears<=29, q = 31).
- The Status statement "by census `k <= 3` *everywhere* in the pattern" (L384) is for gears to 19 and q = 23 only; docs/chain-conditions.md L80 reports k = 4 at a larger machine. This document is not updated for that.
- "Isolation is real; what it explains is not `F2`." (L403-404). What it does explain is not stated.
- The gear-37 step (+90, 2.432 q, excess 1.622 q) (L64, L343-345). No explanation here; docs/chain-conditions.md L91-95 states a hypothesis.
- "Using the sharp `sum_{q <= y} q ~ y^2/(2 log y)` instead gives more room" (L366-367). Not developed.
- "the ratio is falling" (L391, Status) against "the ratio is flat rather than climbing" (L54): both wordings are in the document.

### g. CONSTRUCTION ARGUMENTS

- Gear 3 in the two frames: "Gear 3 never acts: `6k +- 1` is never divisible by 3." (L13-14); "Gear 3 in the adjacent frame blocks one of any two adjacent positions, which confines the exposed set to a single class mod 3, so every adjacent-frame gap is 3 times a real-frame gap." (L20-22). Complete.
- The requirement: "Slot `k = 0` is always exposed, and gaps of the exposed pattern are at most `F_k(y)`, so there is an exposed slot in `(y/6, y/6 + F_k(y)]`. For it to lie inside the certified window, `F_k(y) <= (y^2 - y)/6`." (L48-52). Stopped at L54 ("Measured, this holds").
- Merge transform: "Since `gcd(P, q) = 1` that shift generates, so across the `q` laps every phase of gear `q` occurs exactly once. Adding a gear is `q` copies of the old pattern, each thinned at a different phase, laid end to end" (L79-81). Complete.
- Growth only by merging: "Every new gap is a sum of consecutive old gaps, so the maximum gap grows only by merging." (L87). Complete.
- Deletion spacing: "Deleted points lie in two residue classes `{phi, phi+1}` mod `q` ... Old gaps are at least 3 ... So `delta >= q - 1`." (L93-96); "long merges are rare, and the growth of the maximum gap is governed by `q` rather than by the old maximum. That is the mechanical reason an increment law in `q` is possible at all." (L101-103). Stopped at L183-186 (next item but one).
- Chain condition: "Since every exposed point is deleted in exactly 2 of the `q` laps, every chain meeting that condition is realised in some lap." (L113-114). Stopped at L140-142: "It does not yet iterate on its own".
- Saturation: "No gap of `M` reaches `q - 1`, so only `k = 1` chains exist, and their maximum is `F2(M)`." (L149-150). Complete above the threshold.
- Bounding k: "the span `p_k - p_1` contains exactly `k` exposed points and its interior gaps are genuine gaps of `M`" (L177-178). Exact stopping line L183-186: "`(k-1)(q-1) <= (k-1) F(M)`, which is vacuous whenever `F(M) >= q - 1` - and that is precisely the regime the consecutive chain lives in ... the argument has exactly the reach already obtained and no more."
- Isolation: "A long blocked run consumes the gears in its neighbourhood, so what follows it is dense." (L218-219). Stopped at L221: "**But isolation does not explain `F2`**".
- No geometric growth: "Since `F(M+q) >= F2(M)`, a persistent ratio of `0.28` would give `F -> 1.28 F` per gear and hence superpolynomial growth. Instead the measured increments are lumpy" (L233-234). Rests on measurement.
- The hole: "In the hole problem gear 3 must *avoid* the hole `h`, which leaves it exactly one admissible offset out of 3, so the class left to gears `>= 5` is forced to be `h mod 3` - and the hole itself is one position of that class which no longer needs covering." (L244-246). Exact stopping line L249-250: "It is not an argument for boundedness, and the `y = 29` value shows why one should not claim boundedness from it."
- The skeleton (L312-329): steps 2 and 3 complete; step 1 "is the one open link" (L315). Exact stopping lines L351-354 ("no per-step bound ... is true ... the skeleton has to be argued in aggregate") and L363-364.
- Forced value: "the increment `F(41) - F(37) = 9` forces `F2(M_37) <= 273`, and the search had already passed 268, so only `269 .. 273` was possible" (L347-349). Complete.

---

## 9. docs/pair-anatomy.md (lines 1-143, whole file)

### a. OBJECTS

- Slot and joint machine: "Slot k = pair `(6k-1, 6k+1)`. For a pair of gears (q, r) the joint machine has period qr and every slot carries a role-pair." (L3-4).
- Map symbols: "`O` = open to both, `5`/`7` = blocked by that gear only, `X` = blocked by both" (L8).
- Role-pair census: per gear, kills (2), shields (1), misses (the rest); joint counts by product (L21-26).
- Double-kill / coincidence: a slot blocked by both gears (L28).
- The four kinds of double-kill: own-pair share (slot 1 = (5,7)), both-left product block (slot 6, 35 = 5*7), both-right product block (slot 29, 175 = 5^2*7), crossed (slot 34, "7 kills the left ... 5 kills the right") (L33-38).
- Composite gear qr: "The pair's same-side kills ARE the composite gear qr" (L107).
- Family and low tooth: "qr mod 6 = product of the factors' +-1; family 5 -> both-left low, family 1 -> both-right low"; "low tooth = round(qr/6) = the slot whose pair contains qr" (L109-111).
- Crossed pair: "one member killed by each gear, mirror-summing to qr, positions governed by the slip inverse (X_crossed = 1 + q((-2q^{-1}) mod r), twin-prime-program.md section 28b)" (L111-113).
- Mixed lifts and the crossed cloud: "a machine of n gears = one composite gear (2 teeth, all classical laws lifted verbatim) + a crossed cloud of 2^n - 2 mixed lifts, mirror-paired with sign complement" (L135-136).
- Coincidence hubs / deep slots: "Many-factor slots are the coincidence hubs." (L130).
- Mirror at pair level: "fold at 17.5 and the map matches itself" (L18).

### b. EXACT LAWS

- 5 x 7: "15 openings = (5-2)(7-2). Gap word (cyclic): 2,1,2,2,3,2,5,1,5,2,3,2,2,1,2 - max gap 5 = F_k(7)." (L16).
- Mirror: openings pair 2<->33, 3<->32, 5<->30, 7<->28, 10<->25, 12<->23, 17<->18; X slots pair 1<->34, 6<->29 (L18-19). "exact mirror symmetry" for every pair (L87).
- Role-pair census: "exact, product rule by CRT" (L21); "Open-to-both = (1+2)(1+4) = 15. Double-kills = 2x2 = 4 - the 'pairwise coincidence is always exactly 4' law (twin-prime-program.md section 31b)." (L28-29).
- Four coincidences = "the four sign choices (+-u_q, +-u_r), which is the `2^n` law of the threat lattice (section 32b) at n = 2" (L42-43).
- 5 x 11: "27 openings = 3*9, max gap 4, mirror-symmetric" (L47). 7 x 11: "45 openings = 5*9, max gap 4" (L57). 11 x 13: "99 openings = 9*11, max gap 3" (L69).
- Taxonomy law: "every pair has exactly 1 both-left + 1 both-right + 2 crossed coincidences, and one *crossed* slot lands on the pair (q,r) itself precisely when q and r are twin gears" (L77-79). Status: stated as corrected; pair table L96-103 for six pairs.
- "Invariant for every pair: openings (q-2)(r-2); exactly 4 double-kills = the CRT lifts of the sign choices (+-u_q, +-u_r); exact mirror symmetry." (L86-87). "Counts are pair-independent theorems; placement is slip arithmetic" (L91).
- Lifted laws: "both-left tooth = 6^{-1} mod qr and both-right = its mirror, summing to qr; the family law extends by sign multiplication ...; self-blocking extends ...; joint shield at 0." (L108-111).
- Max gap by pair: "5, 4, 4, 4, 4, 3" (L114); by triple: "7,7,6,6" (L132).
- Triples: "All four triples from {5,7,11,13} have exactly 2^3 = 8 coincidence slots: 2 all-same-side teeth ... plus 6 mixed lifts" (L118-121); listings L123-126.
- "slot 141 = (845,847) = (5*13^2, 7*11^2) has teeth of 5, 7, 11 and 13 all present, so every triple drawn from them coincides there; likewise slots 24 and 596." (L128-129).
- "**The accumulation model, verified to n = 3**" (L135).
- "The {5,7} window is slots <= 8 (6k+1 <= 49). Openings there: 2, 3, 5, 7 -> (11,13), (17,19), (29,31), (41,43) - every twin in the window" (L142-143).

### c. UNEXPLAINED REGULARITIES

- "5x7 has max gap 5 while 5x11 and 7x11 both max at 4 - same tooth inventory, different bunching." (L90-91). Assigned to the slip ("What the slip controls is the interleaving only"); no rule for the bunching.
- "Max gap falls as the pair grows: 5 (5x7) -> 4 (5x11, 7x11) -> 3 (11x13)" (L81) and then "resumes growing under accumulation: pairs 5,4,4,4,4,3 but triples 7,7,6,6" (L132). A reason is stated for the first half (L81-82); none for the triple values.
- Deep slots 24 and 596 recur across triples (L129). Slot 141 is explained by its factorisation; 24 and 596 are listed with "likewise".

### d. OWNER'S WORDS

No statement is attributed to the human by name. Two section titles record predictions being confirmed, source not stated:

- "11 x 13 (period 143): the twin-gear collapse confirmed" (L67). Outcome: "Teeth {2,9} and {2,11} - shared tooth residue 2, the collapse itself." (L69); "slot 2 = (11,13): the own-pair share - twin gears killing themselves at birth" (L72).
- "Triples: the 8-lift prediction confirmed" (L116). Outcome: "All four triples from {5,7,11,13} have exactly 2^3 = 8 coincidence slots" (L118).

### e. CLOSINGS

- The first taxonomy of the 5 x 7 double-kills (slot 1 as "both teeth on their own shared pair", one crossed kill; L33-43) is replaced: "Taxonomy law (corrected below in 'The pair table'): every pair has exactly 1 both-left + 1 both-right + 2 crossed coincidences" (L77-78); the table lists 5x7 crossed as "1!, 34" (L98). Class (v): no reason for the correction is stated. The older wording remains at L87-89 ("for twin gears the (+,+) lift collapses onto their own shared pair").
- Placement of the coincidences (L91-92, L137). Class (iii): "placement is slip arithmetic - the pair-level preview of the programme's single open question"; "The cloud doubles per gear; its placement is the programme's single open question."

### f. LOOSE ENDS

- "its placement is the programme's single open question" (L137). Nothing later in this document.
- "same tooth inventory, different bunching" (L90-91). No rule is given for max gap as a function of the slip.
- The accumulation model is "verified to n = 3" (L135); n = 4 is not reported here.
- Two descriptions of the twin-gear own pair stand side by side: a "(+,+) lift" that "collapses onto their own shared pair" (L88-89) and a "*crossed* slot" (L78-79, L105).
- "Many-factor slots are the coincidence hubs." (L130). Picked up in docs/state-walk.md L51-53.

### g. CONSTRUCTION ARGUMENTS

- Counts by product rule: "Role-pair census (exact, product rule by CRT) ... Double-kills = 2x2 = 4" (L21-29). Complete.
- Four coincidences from sign choices: "the four sign choices (+-u_q, +-u_r)" (L42). Complete.
- "A lone pair of bigger gears covers less; gaps grow only through accumulation of gears, never through the size of one pair." (L81-82). Stated from six pairs.
- Lifting: "The pair's same-side kills ARE the composite gear qr, so every single-gear law lifts verbatim" (L107). Exact stopping line L111-113 and L91-92: "The genuinely new object is the crossed pair ... positions governed by the slip inverse"; "placement is slip arithmetic - the pair-level preview of the programme's single open question."
- Deep slots: slot 141 "has teeth of 5, 7, 11 and 13 all present, so every triple drawn from them coincides there" (L128-129). Complete.
- Accumulation model: "a machine of n gears = one composite gear ... + a crossed cloud of 2^n - 2 mixed lifts" (L135-136). Exact stopping line L137: "The cloud doubles per gear; its placement is the programme's single open question."

---

## 10. docs/state-walk.md (lines 1-62, whole file)

### a. OBJECTS

- State annotation: "Each slot is annotated with one letter per gear - `L`/`R` killing tooth (left/right member), `S` shield, `s` short umbrella, `U` long umbrella - and every kill names its member." (L3-5).
- `mex_jump`: "reproduces the stride with no stepping (mex of the gears' tooth offsets)" (L5-6).
- The walked object: "The maximal stride of the y=19 machine ... 25 slots from open slot 110 to 135, all 24 blocked slots with named killers" (L19-21).
- Anchors: entry anchor (slot 111, triple kill), mid anchor (slot 119, "deep hub, 715 = 5*11*13"), exit anchor (slot 134, triple kill) (L23, L31, L46).
- Single-point failure: a blocked slot that dies "to exactly one gear" (L60).

### b. EXACT LAWS

- `mex_jump` "verified to agree with the walk" (L6).
- The walk listing, slots 111 to 135 with state words and killers (L23-47); slot 135 = (809,811) "ALL UMBRELLAS -> (809,811), twins" (L47).
- "Gear 5 kills 9 of the 24 slots - exactly its 2-per-5 rhythm, the extremal-efficiency law (twin-prime-program.md section 37b)" (L54-55). Status: read from the listing.
- "Twelve of the 24 blocked slots have some gear shielding while another kills" (L57-58).
- "18 of 24 slots die to exactly one gear" (L60).
- "Entry (111) and exit (134) are triple kills, and the mid-run slot 119 = (713,715) is the recurring deep hub 715 = 5*11*13" (L51-52).

### c. UNEXPLAINED REGULARITIES

- "**Maximal strides are bracketed by coincidence hubs.** ... Long strides anchor on many-factor slots." (L51-53). One stride shown; no mechanism.
- "**Most of the stride is single-point failure.** 18 of 24 slots die to exactly one gear" (L60). No mechanism.

### d. OWNER'S WORDS

none

### e. CLOSINGS

none

### f. LOOSE ENDS

- "Long strides anchor on many-factor slots." (L53). Stated from the one y = 19 stride; no other machine is walked in this document.
- "the same shape the chain-condition/fuel analysis found from the gap-word side (docs/chain-conditions.md)" (L61-62). A pointer; no joint statement is made.

### g. CONSTRUCTION ARGUMENTS

- Shields: "a shield protects its pair from one gear only. The picture of why isolated shields never make twins and only full umbrella stacks do." (L58-59). Stops there.
- Gear 5's load: "Gear 5 kills 9 of the 24 slots - exactly its 2-per-5 rhythm" (L54-55). Stops there.
- Stride with no stepping: "mex of the gears' tooth offsets" (L6). Complete as a tool.

---

## 11. docs/twin-prime-program.md (lines 1-1202 only; the file has 3169 lines and the rest belongs to another lane)

Reported in stretches, each with the seven letters.

## 11A. docs/twin-prime-program.md, stretch lines 1-636 (State of play; sections 1 to 4)

### a. OBJECTS

- The blocked-slot rule (the next-prime algorithm): "one running bucket per trial divisor, holding that divisor's next blocked gap, advanced only when the gap under test passes it. No window, no cycling bound, nothing looked at ahead of the starting number." (L10-12).
- Twin version: "blocks two residues per divisor ... r_q = -n mod q (kills n + g); s_q = -(n + 2) mod q (kills n + g + 2)" (L81-87).
- B(n, y) and F(n, y): "`B(n, y) = { g >= 0 : some prime q <= y has g = -n mod q or g = -(n+2) mod q }`; `F(n, y)` = the complement, the *survivor* slots." (L97-98).
- Root block and redundant block: "**`k >= q`.** A *root* block: `q` is the least prime factor of `m`"; "**`k < q`.** ... The block is *redundant*" (L118-120).
- Validity range: "the pattern seeded by the primes up to `y` is exact throughout `(y, y^2]`" (L125).
- Canonical configuration: "every prime blocking residues `0` and `-2` - not the worst case over all configurations" (L147-149).
- Blocking ledger: "Assign each dead candidate pair to `kappa = min(lpf(m), lpf(m+2))` - the prime whose root block killed it first." (L161-162).
- Rules A_q, B_q: "`A_q`: `q | m` - kills the left member; `B_q`: `q | m + 2` - kills the right member" (L215-216). Root-active against inert (L230-235).
- Capacity: "`2 sum 1/q` over the root-active `q >= 5`" (L262).
- Laws L1 to L11 (L320-369) and dual laws S1 to S10 (L395-406).
- The tree of admissible classes and its limit: "the infinite paths of the tree are therefore *profinite* integers rather than integers" (L419-420).
- The diagonal: "a twin pair is admissible up to level `sqrt(m+2)` and then blocked at level `m` by itself" (L432-433).
- Invariant reach: the level z to which a window provably contains an admissible candidate (L473-499).
- S(y): "S(y) = product over odd primes q <= y of (q - 2)" (L518).
- Halved coordinates: "the half-gap `h = g / 2`"; "each odd prime blocks exactly **one** residue `d_q(n)`" (L531-538); "next twin = avoid one blocked *pair of adjacent points* mod each odd prime" (L550).
- S(L, y) and F(L, y): "S(L, y) = { h : h mod q is not in [0, L) for every odd prime q <= y }"; "Write `F(L, y)` for that largest gap." (L567-570).
- The window hypothesis: "a survivor inside `(y, y^2]` for arbitrarily large `y`" (L601).
- The three regimes: next prime (`prod (q - 1) > 0`), consecutive primes `c(c-1)` (0 survivors at q = 2), twins `c^2 - 1` (`prod (q - 2) > 0`) (L54-58).
- The factorial witness: "`y !` survives every divisor up to `y`" (L60-61).

### b. EXACT LAWS

- "**Proved and machine-checked** (`proofs/BlockedSlots.lean`): the algorithm's correctness in cursor form; the twin extension exact in both directions; the reduction as an *equivalence*; `E_q = 0` over a full period; lockstep `O(1)` loss per divisor; survivors always exist, with the explicit `y !` witness; `6 | c` forced at `q = 3`; the `c(c-1)` filter any candidate proof must fail; the per-divisor counting bound." (L19-23). "`lake build` clean, no `sorry`" (L50).
- Kernel names: `exists_gapOK` "search provably terminates" (L56); `consecutive_primes_subset_two` "provably finite" (L57); `exists_centreSurvivor` "survivors provably exist; reaching one inside the window is the open hypothesis" (L58); `centreSurvivor_factorial` (L60); `twins_infinite_iff_survivor_in_window` (L145, L603).
- "**Computed exactly**: `F(2,y)` for the twelve values `y = 5 .. 43`, by two independent methods below `y = 31`. `F(2,47) >= 354`." (L25-26).
- Algorithm port "checked against direct division on all 17,983 primes below 200,000 - exact" (L12-13).
- Twin version: "Verified exact against direct division on 180 values of n from `10^3` to `10^8` and spot-checked to `10^13`, and the cursor form checked against direct division on a further 348 bases - 0 mismatches anywhere" (L90-93).
- "**Lemma 1 (no false positives).**" (L100-104) and "**Lemma 2 (no false negatives).**" (L106-108). Status: proved in line; machine-checked per L49. "Checked directly for all `y` from 5 to 71: the survivor set inside `(y, y^2 - 2]` equals the twin starts in that range, with no exceptions." (L111-112).
- "each prime's first root block is its own square" (L124). Status: argued (L116-122).
- Seeding table (L130-135): y = 7, 13, 23, 43; cycle 210, 30030, 2.2e8, 1.3e16; twins in range 4, 9, 21, 50; first twin above y at 4, 4, 6, 16.
- Ledger over (1000, 10^6], 999,000 slots, 8,134 surviving pairs: q = 3, 5, 7, 11 take shares 0.6667, 0.4000, 0.2857, 0.1818 of the survivors before them, equal to 2/q (L162-171). "the recursion `A_q = A_prev (1 - 2/q)` is not an approximation; it is observed to the digit" (L174-175). Status: measured.
- Ratio of survivors to the product model, N = 10^6: "1.000 at `z = 3, 7, 13, 31`, then 1.002 at 61 and 127, 0.962 at 251, 0.900 at 509, 0.941 at 997" (L179-180).
- Onset: "The cutoff where the ratio first leaves 1% is `q = 71, 173, 191` for `N = 10^5, 10^6, 10^7`, giving `log q / log N = 0.370, 0.373, 0.326`" (L182-183). Status: measured.
- Pricing: "hence `theta > e^(-1/2) = 0.607`, i.e. `u < 3.30`" (L198).
- "**No combination of blocking rules, of any size, can eliminate every twin candidate.**" (L226-227). Status: by class count `prod (q - 2) >= 1`.
- "**Rules external to the divisor set cannot root-block inside `W`.**" (L237-241). Status: argued.
- Rule capacity: "For 75 values of `y` between 6 and 88 there is a `T <= y^2` where the candidates outnumber the maximum possible kills, so a twin pair must exist in `(y, T]` - proved by counting rules ... The largest is `y = 88`, with window `(88, 115]`: 5 candidates against at most 4 kills." (L250-253). Successful y: "6 to 64, then 67 to 70, 73 to 76, 79 to 82, 85 to 88" (L257-258).
- Capacity table: 0.686 (root-active up to 7), 0.868 (11), 1.021 (13), 1.244 (19), 1.331 (23) (L264-270).
- At y = 1000: T = 10^4, 10^5, 10^6 give candidates 1,500 / 16,500 / 166,500 against max kills 2,908 / 39,243 / 454,461 (L291-295). Capacity "about `2 ln ln m`": "1.94 at `y = 10^2`, 3.30 at `10^4`, 4.11 at `10^6`" (L307).
- L1 Sole mechanism (L320-322); L2 Unique root (L324-327); L3 Square threshold (L329-331); L4 External impotence (L333-336); L5 Residue-class scale invariance (L338-341); L6 Class-count floor (L343-347); L7 Independence (L349-352); L8 Pair coupling (L354-357); L9 Periodicity (L359-362); L10 Monotone refinement (L364-366); L11 No last prime (L368-369). Status: "Each is stated with its proof and its verdict" (L317-318).
- S1 to S10, survivor corollaries (L397-406), e.g. "**S6** admissible classes always exist, and consecutive admissible positions are at most `F(2,y)` apart"; "**S5** survivors are whole classes: one survivor implies an infinite progression of them, spaced exactly `P(y)`".
- "**Every integer is eventually blocked by itself.**" (L418).
- Per level: classes multiply by y' - 2 and the window by (y'/y)^2: 5 against 1.960 (5 -> 7), 9 against 2.469, 11 against 1.397, 17 against 1.249, 21 against 1.465 (L439-445).
- Pigeonhole: "holds only for `y = 2` and `y = 3`; by `y = 31` the modulus exceeds the box 2 x 10^8-fold" (L450-451). Route table: pigeonhole to y = 3; rule-capacity to y = 90; sieve theory "nowhere: `f(2) = 0`" (L455-459).
- Corrected reach: "window contains a candidate admissible to level z whenever |W| >= F(2,z)" (L481); "every window tested from `y = 18` upward contains a candidate admissible against all fourteen primes up to 43, sitting only 9 to 41 above `y`" (L493-494).
- "S(y) ... never zero, strictly increasing (`S(10) = 15`, `S(30) ~ 2.1e8`, `S(100) ~ 4.4e34`)" (L518-522).
- Halved identities: "The two blocked residues are **adjacent**." (L547); "verified in `research/halved_coordinates.py` (4,035 primes for the prime form, 2,504 bases for the twin form, exact agreement)" (L554-556).
- "S(2, y) = S(1, y) intersect (S(1, y) + 1)" (L577).
- "**Reduction.** If `2 * F(2, y) < y^2 - y - 2` for infinitely many `y`, the twin prime conjecture holds." (L597-598); "equivalent to the conjecture (`twins_infinite_iff_survivor_in_window`, machine-checked)" (L602-603).
- "`F(2,y) / y^2` for the exact points from `y = 17` to 43 lies between 0.153 and 0.208, with no trend" (L620-625).

### c. UNEXPLAINED REGULARITIES

- "the first twin above `y` sitting 2 to 16 above it, never near `y^2`" (L141-142). No mechanism.
- Product model exact to z = 31, then "fluctuating by a few percent - not decaying" (L179-180); onset "is a fixed power of the window", about N^(1/3) (L182-185). No mechanism for the exponent.
- "the observed constant is about 0.17" for F(2,y)/y^2, "with no trend" (L620-627).
- Candidates admissible to level 43 sit "only 9 to 41 above `y`" in every window tested from y = 18 (L493-494).

### d. OWNER'S WORDS

No statement is attributed to the human by name in lines 1-636. The following are stated as starting points or as arguments under test, source not named:

- The premise: "Everything here is derived from the next-prime algorithm in the README - the blocked-slot rule - and nothing else. No sieve, no outside primality test, no imported result is used in any of the code" (L3-5). Followed through: Lemmas 1 and 2, the halved form, the reduction and its equivalence (sections 1 to 4), machine-checked. Sections 1c, 1i and 1j do bring in sieve constants ("asserted from memory", L507).
- "A tempting argument: the windows `(y, y^2]` tile the integers, so if nothing in a window can block twins, and windows keep growing, twins occur everywhere." (L283-284). Followed through in section 1f; outcome: "The premise is the problem." (L284); "window growth propagates a property that has ceased to exist" (L308-309).

### e. CLOSINGS

- "plain counting | `sum 2/q > 1` from `y = 11`, inequality vacuous | 14a" (L35). Class (ii) as stated here (an inequality computed inside the repo); detail is in section 14a.
- "CRT constructions | modulus must carry every prime, so witnesses are `exp(z)` while certification needs `exp(z/2)` control | 14b" (L36). Nearest class (iv): closed on a size comparison; also carries the label "CRT".
- "two-scale counting, conditional | needs equidistribution where survivors are fewer than residue classes - not merely unproven but meaningless at that scale | 14c" (L37). Class (ii) as stated.
- "two-scale counting, rigorous | side condition `u < 1/(2F(2,z))` fails at every step and worsens with `z` | 14c" (L38). Class (i)/(ii) as stated; section 1c (L189-192) says this verdict "is wrong for the *window* statement of section 4".
- "closed-form extremal construction | extremal offsets are irregular; all divisors used, no pattern across `y` | 14d" (L39). Closed on "no pattern"; no refuting instance or impossibility proof is quoted here. Nearest class (v).
- "more computation | the two candidate laws differ by 1.32 at `y = 43` and need `y ~ 90` to separate, far past the frontier | 14e" (L40). Nearest class (iv): closed on size.
- "single-to-twin transfer | `F2/F1` climbs (3.00 to 5.61) with no ceiling; the quadratic transfer gives `y^2` times logs squared | 14e" (L41). Class (i): the measured ratios.
- "reflection symmetry, subgroup structure, `q = 3` pinning, self-reference | each shown inert | 13a, 14, 15a" (L42). Class (ii) as stated ("shown inert"); details in those sections.
- "**What remains**: no identified route. ... every mechanism this framework supplies has been shown to fail for a stated reason, and the failures share one cause - certifying the *absence* of a covering in a window far shorter than the pattern's period." (L44-47). A general closing; the cause is stated as a size mismatch, nearest class (iv).
- Bounding F(2,y) as the target (L141-149). Class (i): "`F(2,43) = 309` against an actual first gap of 16, roughly 20 times stronger than needed ... Work aimed at bounding `F(2,y)` was therefore aimed at a strictly harder target than the conjecture requires."
- Density as a way past the mismatch (L151-157). Nearest class (iv): "`(y, y^2]` occupies a fraction `y^2 / P(y)` of the period, which tends to 0 ... not excluded by density, which is exactly why the question is hard".
- The counting side after pricing (L202-209). Class (iii): "What remains is a lower bound for a **dimension-2 sieve at depth `u = 3.3`**, while the classical positivity threshold in dimension 2 is near `u = 4.8` ... That is the classical shape of the twin-prime obstruction".
- Rule-capacity counting beyond y = 88 (L259-273). Class (ii): "Past 88 it never succeeds again: 11 becomes root-active once the window reaches 121, and no window can stay above `y` while below 121"; "13 | 1.021 | crosses 1, counting no longer decides".
- The earlier figure "every `y` from 6 to 90" (L255-258). Class (i): "That floor division undercounts candidates".
- The window-growth argument (L281-312). Class (ii) with measured table: "Growth strictly favours the blocker" (L297); ended with a label: "Their positions are simply not tied to the window, and that gap is the conjecture itself." (L311-312).
- The mechanics of L1 to L11 (L383-387). Class (v) at this point: "Position is the one thing the laws are silent about, which is why the mechanics stop here." Section 1h withdraws it: "That was too strong." (L391-392).
- Upgrading the survivor guarantee to the conjecture (L411-427). Class (ii): "**Every integer is eventually blocked by itself.** ... the infinite paths of the tree are therefore *profinite* integers rather than integers."
- Pigeonhole / lattice (L449-451). Nearest class (iv): "the ratio diverges as `e^y / y^2`".
- Sieve theory (L459-464). Class (iii): "nowhere: `f(2) = 0`"; "it dies at a parity endpoint rather than at a size threshold".
- All three routes together (L466-469). Class (iv): "All three reduce to one inequality in different clothing, `y^2` against `e^y`."
- "the provable admissible reach inside a window is logarithmic in `y`" (L473-482). Class (i): "admissible positions recur with maximum spacing `F(2,z)`, which is vastly smaller than `P(z)` - 174 against 2 x 10^11 at `z = 31`."
- A better reduction (L608-611). Class (ii), machine-checked equivalence: "no statement strictly weaker than the window hypothesis can imply the conjecture, and no stronger one is needed".
- The exponent as decisive (L616-618): "that was needlessly strong, and it makes the slope estimates of section 12a much less important than they looked." Class (ii): the reduction needs only C < 1/2.

### f. LOOSE ENDS

- "The sharper object is the canonical configuration - every prime blocking residues `0` and `-2` - not the worst case over all configurations." (L147-149). Section 4 (L587-635) still states the target as a bound on F(2,y), the worst case.
- "Only primes in `(y^(2/3), y]` misbehave." (L185). Used for the pricing in 1c (L200-201); no study of those primes follows in this stretch.
- "What remains is a lower bound for a **dimension-2 sieve at depth `u = 3.3`**" (L202-203). Not pursued in this stretch.
- "**S3** ... near the bottom of the window the admissibility pattern is periodic mod `P(sqrt y)`, far shorter than `P(y)`" (L399). Not used after it is stated.
- "The question is whether each level's class set has a representative inside that level's window." (L433-434). Left as the question.
- "The reach is provable only where `F(2,z)` is known, which computation caps at `z = 43`." (L501-502).
- "the 4.83 figure should be read as approximate until checked against a source" (L508). No check recorded.
- "`F(2,47) >= 354`" (L26). docs/covering-bound-route.md L829-831 records F(2,47) = 354 as completed; this line is not updated.
- "the twin conjecture says its gap sequence hits the value 1 infinitely often" (L582-583), the self-correlation form. Stated; not developed in this stretch.

### g. CONSTRUCTION ARGUMENTS

- No false positives or negatives: "Neither number has a prime factor `<= y`: such a factor `q` would give `g = -n mod q` or `g = -(n+2) mod q`, putting `g` in `B(n, y)`." (L102-103). Complete (Lemmas 1 and 2).
- Why the validity range is y^2: "any new prime in that range contributes nothing until its square, which lies beyond it" (L125-126). Complete.
- Square against exponential: "Each round the validity *squares* while the cycle length *exponentiates*. The mismatch is structural." (L138-139). This is the stated reason later arguments stop.
- What falsity would require: "The conjecture fails only if there is a `Y` such that for every `y >= Y` the canonical pattern's admissible classes all miss `(y, y^2]`." (L151-152). Exact stopping line L155-157: "'All admissible classes miss this particular vanishing window' is therefore not excluded by density".
- Blocking cannot kill everything: "Every prime's pair removes 2 of its `q` classes (1 of 2 at `q = 2`), so the full rule set leaves `prod (q - 2) >= 1` classes mod `P(y)` - never zero ... The conjecture cannot fail by blocking. It could only fail by the surviving classes lying outside the window." (L225-228). Exact stopping line L228.
- External rules: "`k >= 2` forces `k < y`, so `k` carries a prime factor at most `y` and `m` was already blocked" (L238-239). Complete.
- Rule capacity: "Since only root-active rules can kill, count them against the candidates." (L245). Exact stopping line L272-273: "The mechanism dies exactly when the sixth odd prime becomes root-active, at `sqrt(T)` near 13, i.e. `y` near 90."
- Growth does not help: "`A_q` kills one candidate in every `q`, a constant *fraction* of any long window ... a larger window *recruits* rules" (L286-288); "There is no configuration with a large window and a small rule set, because the window's lower edge is `y` and every prime up to `sqrt(y)` is automatically root-active in it." (L302-303). Exact stopping line L311-312.
- What the laws jointly permit: "since no fixed law set can produce eventual failure, the conjecture can only fail through the *unbounded accumulation* of laws ... responsibility must pass to ever-larger primes, sharing the work" (L373-377); "the laws permit exactly one shape of failure: **survivors continue to exist, in ever fewer classes, while every window's candidates are covered by an ever-growing cast of primes each doing a vanishing share of the work.**" (L383-385). Exact stopping line L385-387: "Nothing in L1 to L11 forbids that shape ... Position is the one thing the laws are silent about, which is why the mechanics stop here."
- The tree: "every node has at least one child, because `q - 2 >= 1` at every level" (L413-414). Exact stopping line L418-420: "For any `m`, at level `y >= m` the prime `q = m` divides `m`, so `m` is blocked. No integer is admissible at all levels", and L425-427: "the tree is nonempty at every level and its limit points are not numbers."
- The diagonal: "Every new prime makes the needle rarer faster than it makes the box bigger, and the net factor grows." (L447). Stopped at L466-469.
- Reach: "admissible positions recur with maximum spacing `F(2,z)`" so a window of length at least F(2,z) contains a candidate admissible to level z (L477-482). Exact stopping line L501-504: "Extending it requires precisely the upper bound on `F` ... The barrier is therefore *one* thing - bound `F`".
- Survivors always exist: "Modulo 2 the two blocked residues coincide (both twin members are odd), so 1 class in 2 survives; modulo each odd `q` they are distinct, so `q - 2` classes survive." (L512-514). Stopped at L524-526: "It is only a question of **how early the first survivor appears**."
- Halved coordinates: "The divisor 2 drops out of the system completely and each odd prime blocks exactly **one** residue" (L537-538); "That single change - a blocked point widened to a blocked interval of length `L = 2` - is the entire difference" (L552-553); "every realisable state is the CRT image of one integer" (L562-563). Complete as identities.
- The reduction: "The survivors have largest gap `2 * F(2, y)` in unhalved coordinates, so the window `(y, y^2 - 2]` contains a survivor as soon as 2 * F(2, y) < y^2 - y - 2" (L588-592). Exact stopping line L633-635: "What remains is a bound on the worst-case position of the first survivor of a system that blocks one adjacent pair of residues per prime."

## 11B. docs/twin-prime-program.md, stretch lines 637-997 (sections 5 to 11)

### a. OBJECTS

- J2: "Unhalved worst-case gap `J2(y) = 2 F(2, y)`" (L652).
- The covering search: "A gap of size `G` is a run of `G - 1` consecutive blocked positions, and each odd prime blocks one pair of adjacent residues with its offset chosen once, so `F(2, y) = 1 +` the longest coverable run." (L675-677).
- Translation symmetry: "`t` can be chosen to put the divisor 3 at offset 0" (L702-704). Reflection symmetry: "the involution `R(o) = (L - 2 - o) - s (mod q)` where `s = (L - 2) mod 3`", broken "by pre-assigning the divisor 5 and keeping only offsets with `o5 <= R(o5)`" (L722-724).
- The resisting-L signature: "the value turned out to be exactly the `L` whose negative check resisted longest" (L716-717).
- A_y(X) and E_q(X): "`A_y(X)` be the number of adjacent survivor pairs of `S(1, y)` in `[1, X]`" (L825); "A_q(X) = A_prev(X) * (1 - 2/q) + E_q(X)" (L832).
- The three forms of the obstruction: gap form, counting form, growth form (L895-909). "`A(y) = k y^2 d(y)` with `d(y) = (1/3) prod (1 - 2/q)`" (L906).
- Lockstep: "running the window and the divisor set forward together the way the algorithm does" (L967-968); the gain side is "the window's leading edge `(y^2, y'^2]`" (L987).
- The notebook version: "`calculate_next_known_prime` in `notebooks/test11.ipynb` cycles each divisor's blocked slots only as far as `ceil(sqrt(p))`" (L945-946).

### b. EXACT LAWS

- F(1,y) and F(2,y), exact over the full period, y = 5..29 (L641-650): F(1) = 3, 5, 7, 11, 13, 17, 20, 23; F(2) = 6, 15, 21, 33, 54, 75, 102, 129; F(2)/F(1) = 2.00, 3.00, 3.00, 3.00, 4.15, 4.41, 5.10, 5.61; headroom 6, 10, 66, 88, 162, 190, 300, 552.
- J2 table y = 3..31 (L655-666): J2/y^2 from 0.667 down to 0.307 (y=29), 0.362 (y=31); survivors per period 1, 3, 15, 135, 1485, 22275, 378675, 7952175, 214708725, 6441970875.
- "The `y = 31` row is exact: the full period of 100,280,245,065 positions was scanned in three resumable slices ... giving `F(2,31) = 174`" (L668-669).
- Covering search "validated against the period scans for `y = 5, 7, 11, 13, 17, 19, 23`" (L679).
- "choosing an offset for every prime `q <= y` *is* choosing a residue class mod `P(y)`, by CRT, so the search space and the period are the same object (6.47e9 either way at `y = 29`)" (L682-684).
- `maxgap.rs` "reproduces `F(2,13) = 33`, `F(2,23) = 102` and `F(2,29) = 129` in seconds ... so the whole table below `y = 31` now has two independent exact confirmations" (L693-696).
- Table y = 29..43 (L708-714): F(2,y) = 129, 174, 264, 273, 309; 2F = 258, 348, 528, 546, 618 against y^2-y-2 = 810, 928, 1330, 1638, 1804; "search only" from y = 37.
- Reflection break: "All eleven values from `y = 5` to 41 were recomputed from `L = 1` with the break in place and every one matched" (L726-727).
- Fit: "Over the twelve exact points `y = 5 .. 43` the log-log slope is 1.801"; windows give 1.779, 1.867, 1.771 (L735-744). "The exponent is unresolved at roughly 1.8 plus or minus 0.1." (L750-751).
- "the `y ln^2 y` model predicts a local slope of `1 + 2 / ln y`, about 1.54 near `y = 40`, and every window here sits well above that"; "The normalised band `F / (y ln^2 y)` spans 0.332 to 0.566" (L753-756).
- Margins `2F / (y^2 - y - 2)`: "0.405 at `y = 23`, 0.319 at 29, 0.375 at 31, 0.397 at 37, 0.333 at 41, 0.343 at 43, and 0.328 at 47 on the provisional value" (L758-760).
- "`F(2,47) >= 354`: runs to 353 are coverable and the `L = 354` check does not finish in 560 seconds." (L762-763).
- Actual twin gap over 10,000 consecutive bases: max 629, 1,091, 2,009, 2,177 and mean 117, 229, 436, 489 at n = 10^6, 10^8, 10^10, 10^12 (L799-804).
- "`sum 2/q ~ 2 log log y > 1`, so counting alone never rules out a total cover of a short window" (L808-809).
- "`A_3(X) ~ X/3` with an error of at most 1" (L828).
- "**Claim.** ... over one full period of `P * q` the pairs of `S` are distributed exactly uniformly across the residues mod `q`, so `E_q = 0` exactly. *Proof.* `q` does not divide `P`, so by CRT the residue of `h` mod `q` is independent of `h mod P`." (L866-873). Status: proved; machine-checked per L21 of the same document.
- Measured E_q (L879-882): X = 10^6, 167 divisors, max |E_q| 69.9, relative 0.00251, final count / product model 1.0392; X = 10^8, 1,228 divisors, 786.9, 0.00044, 0.9790. "Signs are mixed (65 of 167 negative at `10^6`, 527 of 1,228 at `10^8`)" (L886-887).
- Growth form: "balancing gain against loss gives `k = 1` identically" (L907). Leak: "The trivial bound overshoots by exactly `1/d(y)`, a factor of order `log^2 y`." (L913-914).
- Notebook defect: "The first failure is `p = 113`: `sqrt(113)` is about 10.6, the real gap is 14, and slot 12 - blocked by 5, since `113 + 12 = 125` - is never marked, so the rule returns 125 as the next prime." (L947-949); the early exit makes "the returned gap always 2. Starting from `p = 7` that appends 9" (L954-955). `_extend_known_primes` "generates all 9,592 primes below `10^5` correctly" (L959-961).
- Lockstep: "**Claim.** At most one surviving pair is destroyed." with proof (L974-978). Status: proved; "lockstep `O(1)` loss per divisor" is in the machine-checked list (L21). "Measured for every consecutive divisor pair up to `y = 499`: the number killed is 1 in the steps where `y'` or `y' - 2` was itself a surviving member, and 0 otherwise. Never more." (L980-982).
- Gain side: "over the 429 divisor steps up to `y = 3000`: total survivors entering the leading edge = 53,831, and the number of steps with zero gain = **0**." (L990-992). Status: measured, 0 exceptions.

### c. UNEXPLAINED REGULARITIES

- Zero-gain steps: none in 429 divisor steps to y = 3000 (L990-992). "What is missing is any reason it must stay that way." (L994).
- "At `y = 37`, 41 and 43 the value turned out to be exactly the `L` whose negative check resisted longest, so that signature is a reliable guess" (L716-717). No mechanism.
- The margins "wander without trend" between 0.319 and 0.405 (L758-760).
- F(2)/F(1) is exactly 3.00 at y = 7, 11, 13 and then climbs (table L644-650). Visible in the table; not remarked on in this stretch.
- E_q: "The relative error per divisor falls as the window grows, roughly like `1/sqrt(X)` in these two data points"; signs mixed "so the errors partly cancel rather than accumulate" (L884-888). No mechanism inside the window.
- "step sizes as irregular as 9 then 36" (L780).
- "`J2/(y ln^2 y)` sits flat near 0.8" (L792), from the older fit text; L753-755 says the y ln^2 y model "is not well supported".

### d. OWNER'S WORDS

No statement is attributed to the human by name in lines 637-997. Section 10 reports two features of the notebook version of the algorithm (`notebooks/test11.ipynb`):

- The cycling bound: blocked slots cycled "only as far as `ceil(sqrt(p))`" (L945-946). Outcome: "sound only if the gap after `p` never exceeds `sqrt(p)`. The first failure is `p = 113`" (L946-947). "implementation faults, not faults in the blocking rule" (L957).
- The early exit: "`if all_blocked_slots_are_odd: break`" (L951-952). Outcome: as placed it makes "the returned gap always 2"; and "The 'all blocked slots odd implies gap 2' observation is itself correct - it just has to be evaluated after the odd divisors have been cycled, not after the divisor 2." (L961-963).

### e. CLOSINGS

- Beating the period scan with a covering search (L682-684). Class (ii): "the search space and the period are the same object".
- Meet-in-the-middle (L685-686). Nearest class (iv): "gives 1155 x 2.8e6 pairs, the same count".
- Two-stage matching (L686-689). Class (ii): "matching needs each remaining prime to cover at most 2 positions, i.e. `q > L`, whereas `L` is about 130 and every divisor is at most 29".
- Reading a trend from the fit (L746-751). Class (i): the slope table 1.801 / 1.779 / 1.867 / 1.771; "Any claim of a trend - in either direction - is an artefact of the window choice."
- The y ln^2 y model (L753-755). Class (i): "every window here sits well above that. So that particular model is not well supported". The older text at L791-794 ("The second is the honest model") remains in the document.
- More computation (L770-777). Nearest class (iv): "going further needs a better algorithm than pruned depth-first search, not more patience ... further grinding of this kind has low value - the open inequality is asymptotic and the computation is nowhere near asymptotic."
- Counting alone (L808-809). Class (ii): "`sum 2/q ~ 2 log log y > 1`, so counting alone never rules out a total cover of a short window."
- Gap-counting to force a gap of 1 (L814-818). Class (ii): "only forces `|S(1, y) cap [1, y^2]| <= y^2 / 2` - true anyway ... No contradiction. Gap-counting cannot force a gap of 1."
- A union bound over the larger divisors (L911-921). Class (ii), stated as a size: "the primes above that contribute `sum 2/q ~ 2 log log y > 1`, so a union bound over them cannot close"; "That is the wall".
- The removal side as the difficulty (L984-986). Closed by proof, class (ii): "in the lockstep formulation **there is no sieve leak at all** ... contributes `O(1)` per divisor."
- The gain side (L994-996). Class (iii): "the gain term is where circularity lurks: counting the survivors entering the leading edge is counting twins in that interval."
- The notebook's sqrt(p) bound and early exit (L945-957). Class (i): "the rule returns 125 as the next prime"; "appends 9 to the known primes".

### f. LOOSE ENDS

- "What is missing is any reason it must stay that way." (L994), about every divisor step supplying at least one new survivor. Not picked up within lines 637-997.
- "Progress requires cancellation among the larger divisors' removals rather than a bound on each one. Section 8 proves the cancellation is total over a period; the open problem is accessing it inside a window of width `y^2`." (L921-924).
- "**Reflection pairing.** ... ask whether a single prime can kill both members of a mirror pair disproportionately often. If not, the trivial bound halves and ... the argument becomes about the mirror orbit structure" (L929-933). Not tested in this stretch; the State of play lists "reflection symmetry ... shown inert | 13a" (L42).
- "**Window-and-divisor lockstep.** ... If the bias has a fixed sign, the growth form closes." (L934-937). Picked up by section 11 (loss at most 1 per step, gain measured); the sign of the bias is not stated.
- Section 7 step 3: "Extend the `F(2, y)` table to `y = 31, 37` to pin the growth model." (L859). Done (L708-714); the growth model is then called "unresolved" (L750).
- "going further needs a better algorithm than pruned depth-first search" (L771-772). No algorithm proposed here.
- "The `y = 41` negative check does not finish ... so 273 is likely the value there too." (L731-733), while the table lists 273 at y = 41 without qualification (L713) and L716 speaks of "y = 37, 41 and 43" values. Not reconciled in the text.
- "Any proof must use the fact that the blocked residues are not free parameters: by 3(a) they are one integer seen through CRT, and by 3(b) the second blocked residue is always the first shifted by exactly 1." (L809-812). Stated as a requirement.
- Two fit paragraphs stand side by side: L735-760 (twelve points, "unresolved") and L783-794 (eight points, "The reduction needs the exponent below 2 asymptotically", "the honest model"); section 4 (L613-618) says the exponent is not decisive.

### g. CONSTRUCTION ARGUMENTS

- Gaps as coverable runs (L675-677). Complete.
- Search space equals period (L682-684). Complete; it is the stated reason the search "cannot beat the period scan asymptotically".
- Translation symmetry: "Shifting every offset by the same `t` maps coverings to coverings of a translated run ... so `t` can be chosen to put the divisor 3 at offset 0." (L702-704). Complete.
- Reflection symmetry: "Reversing the run maps `q`'s blocked pair `{o, o+1}` to `{L-2-o, L-1-o}`, another adjacent pair, so coverability is reversal invariant." (L720-722); "Pre-assigning is what makes this sound: every configuration has an offset for 5 whether or not the search would have used it" (L724-726). Complete.
- Where a proof must bite: "the blocked residues are not free parameters" (L810). Stops at that statement.
- Sequential single-prime removal: "Adding the next divisor `q` destroys a pair `(h, h+1)` only when `q | h` or `q | h + 1`" (L828-829); "If the error terms `E_q(X)` are controlled the induction closes immediately" (L835). Continued by section 8's proof (L870-873). Exact stopping line L876-877: "**Every bit of `E_q` is a boundary effect** from measuring inside a window `[1, X]` that is a tiny fraction of the period."
- Growth form: "the bookkeeping is self-sustaining, with `A(y) ~ y^2 / log^2 y`. The only leak is the error term in 'the new prime removes `2/q` of them'." (L907-909). Exact stopping line L914-917: "the exactness of section 8 is only available for divisors small enough that a full period fits inside the window, i.e. `q` up to about `log(y^2)`, and the primes above that contribute `sum 2/q ~ 2 log log y > 1`, so a union bound over them cannot close."
- Lockstep: "Write that member as `y' * r`. It is at most `y^2`, so `r <= y^2 / y' < y`. Every `r > 1` therefore has a prime factor `<= y`, which would have killed the pair already. So `r = 1` and the dead member is `y'` itself" (L975-978). Exact stopping line L986-988: "The entire difficulty has moved to the *gain* side: whether the window's leading edge `(y^2, y'^2]` keeps supplying new survivors."
- Notebook early exit: "For an odd `p` the divisor 2 blocks only odd slots, so the flag is set on the very first divisor and the loop breaks before any odd divisor is used" (L952-954). Complete.

## 11C. docs/twin-prime-program.md, stretch lines 998-1202 (sections 12, 13, 12a, 13a, 14, 15)

### a. OBJECTS

- Centred coordinates: "A twin pair is `(c - 1, c + 1)` for even `c` ... The two blocked residues are `+1` and `-1` **for every divisor**." (L1002-1010).
- C(y): "C(y) = { c : c != +1 and c != -1 (mod q) for every prime q <= y }; C(3) contains C(5) contains C(7) contains ..." (L1015-1016).
- The diagonal: "`c` is in `C(sqrt(c+1))` exactly when `(c-1, c+1)` is a twin pair, so the twin prime conjecture says the diagonal `c -> C(sqrt(c+1))` is hit infinitely often." (L1021-1022).
- Roughness form: "`(c-1, c+1)` is a twin pair iff `c^2 - 1` has no prime factor at or below `sqrt(c + 1)`" (L1037-1038).
- Polynomial view: "the same blocked-slot rule, same cursors, applied to a quadratic instead of a linear sequence, where the number of cursors per divisor is the degree of the polynomial and the cursor offsets are its roots mod `q`" (L1044-1047).
- The c(c-1) filter: "Run the same rule on `f(c) = c(c-1)` ... the survivors are only `c = 3`, because modulo 2 the two roots `0` and `1` cover everything." (L1051-1053).
- Density model: "`N * (1/2) * prod (1 - 2/q)` over odd `q <= y`, `N = y^2`" (L1066).
- First survivor above y, "with the divisor set growing alongside `y`" (L1085-1087).
- The q = 3 pinning and the k-system: "Substituting `c = 6k` ... 6k = +-1 (mod q) <=> k = +- 6^{-1} (mod q)" (L1115-1119).
- Order form: "`(c-1, c+1)` is a twin pair iff, for every prime `q <= sqrt(c+1)`, either `q | c` or `ord_q(c) >= 3`." (L1136-1137); "The excluded set `{+1, -1}` is precisely the unique order-2 subgroup of `(Z/q)^*`" (L1139-1140).
- The split at z: "u = sum of 1/q over primes z < q <= y" and inclusion-exclusion depth K (L1163-1174).
- Self-reference: "the divisor set `q <= y` is itself the output of the same algorithm, generated by the same rule that defines the survivors" (L1199-1200).

### b. EXACT LAWS

- Centred membership: "Verified on all 99,998 even midpoints below `200,000`: membership in `C(floor(sqrt(c+1)))` and twinhood agree with no exceptions." (L1024-1025).
- "`C(y)` is invariant under `c -> -c`, since the blocked set `{+1, -1}` is." (L1029-1030).
- Roughness form "Checked to `c = 20,000` with no exceptions." (L1042); it is "the *single*-residue algorithm - the one already proved total in `proofs/BlockedSlots.lean` - run on the sequence `c^2 - 1`" (L1040-1041).
- Filter: "The survivor count per period is `prod (q - r_q)` where `r_q` is the number of roots mod `q`, and for `c(c-1)` the factor at `q = 2` is zero." (L1053-1055).
- Survivors in (y, y^2] against the density model (L1068-1074): y = 100, 300, 1,000, 3,000, 10,000; survivors 197, 1,097, 8,134, 53,785, 440,107; ratio 1.029, 0.971, 0.940, 0.925, 0.899.
- First survivor (L1089-1094): y = 5, 11, 13, 3163 give 12, 18, 18, 3168. "The worst ratio over `5 <= y <= 3163` is 0.48, attained at the *smallest* `y` ... the first survivor sits at most **169** above `y` across the whole range" (L1096-1099). Status: measured.
- "every midpoint is divisible by 6 (`six_dvd_succ_of_survivor`, machine-checked)" (L1114-1115).
- The k-system: "verified for all `q <= 60`; every blocked set is `{u, -u}` with `u = 6^{-1}`" (L1124).
- "Modulo 5 the allowed residues are `{0, 2, 3}`, and `2 * 3 = 6 = 1`, which is blocked." (L1148-1149).
- Mirror: "`P - t` survives if and only if `t` itself survives" (L1154-1155).
- Split table (L1176-1182): y = 10^3 .. 10^7; z ~ 2 ln y = 13, 18, 23, 27, 32; 2u = 1.708, 2.160, 2.413, 2.777, 2.952; depth K needed 5, 7, 8, 9, 9; z needed for 2u < 1 = 61, 251, 1049, 4273, 17477 (y^0.60 to y^0.61).

### c. UNEXPLAINED REGULARITIES

- "the first survivor sits at most **169** above `y` across the whole range, never out near `y^2`: survivors crowd the lower edge of the window" (L1099-1100). No mechanism: "nothing certifies their presence from inside the window" (L1103).
- "The ratio drifts down slowly and shows no sign of collapsing." (L1076): 1.029 down to 0.899 between y = 100 and 10,000. No mechanism.

### d. OWNER'S WORDS

none (no statement of the human is quoted or attributed in lines 998-1202)

### e. CLOSINGS

- The q = 3 pinning as a descent (L1126-1129). Class (ii): "Pinning needs `q - 2 = 1`, which happens only at `q = 3`; the next divisor `q = 5` leaves 3 classes out of 5 ... Recorded as a closed lead."
- A semigroup structure on survivors (L1147-1149). Class (i): "Modulo 5 the allowed residues are `{0, 2, 3}`, and `2 * 3 = 6 = 1`, which is blocked."
- Reflection symmetry as a position constraint (L1151-1156). Class (ii): "`P - t` survives if and only if `t` itself survives. The mirror of the survivor set is the survivor set, and the symmetry constrains nothing about position. Closed."
- The elementary split-at-z route (L1158-1196). Class (ii), by two inequalities: "exactness needs `z` at most about `2 log y`; a depth-1 union bound needs `z` at least about `y^0.6`; and no `z` satisfies both"; "Raising the depth does not rescue it either". A label is attached: "In sieve language the level is `y = N^(1/2)` while the depth needed corresponds to a level of at most `N^(1/K)`." (L1193-1194).
- One fixed large divisor set for every y (L1105-1109). Class (i): "6 is a real twin midpoint but `5 | 6 - 1`."
- Any candidate proof that would go through for c(c-1) (L1057-1060). Class (ii): "If a candidate proof never uses the positivity of `prod (q - 2)` ... it is wrong".

### f. LOOSE ENDS

- "The one structural feature this program has surfaced that no sieve weight uses is the self-reference ... That is where the remaining effort should go." (L1198-1201). The State of play (L42) lists "self-reference" among routes "each shown inert", citing section 15a, which lies beyond line 1202 and was not read by this lane.
- "no argument yet certifies the ratio stays `Θ(1)`, or even stays above `1 / y^2`, from inside the window" (L1080-1081).
- "It is only that nothing certifies their presence from inside the window." (L1102-1103).
- The first survivor "at most **169** above `y`" (L1099): measured for y <= 3163; not carried further in lines 998-1202 (docs/class-tree.md L62-63 cites it as "an empirical input").
- The polynomial view ("the number of cursors per divisor is the degree of the polynomial", L1046) is used for the c(c-1) filter only.

### g. CONSTRUCTION ARGUMENTS

- Centring removes the state: "The two blocked residues are `+1` and `-1` **for every divisor**. They do not depend on the base, the position, or anything else. So the state disappears: what was a family of translated patterns is now a single fixed nested family" (L1010-1012). Exact stopping line L1021-1022 (the diagonal statement).
- One number's roughness: "`c != +-1 (mod q)` for all `q <= y` says exactly that no prime `q <= y` divides `c^2 - 1`." (L1034-1035). Complete as a restatement.
- The filter: "modulo 2 the two roots `0` and `1` cover everything ... So any argument that would prove the twin case must break when that product is zero." (L1053-1058). Complete as a test.
- Pinning: "At `q = 3` the count `q - 2` equals 1, so the survivor's residue is not merely restricted but *pinned*" (L1113-1114); "the system in `k` has exactly the same shape" (L1122). Exact stopping line L1126-1129: "But the reduction stops there ... quotienting by the pinned divisor returns a system of the identical form and buys nothing further."
- Avoid a subgroup: "the twin pattern is 'avoid a fixed 2-element subgroup in every coordinate'" (L1140-1141). Stopped at L1144-1145: "Both group-flavoured hopes this raises are dead".
- Mirror: "for `c = P - t` with `P` the primorial, `c = -t (mod q)` for every `q <= y`, so `c` is blocked exactly when `t = -+1 (mod q)`" (L1153-1154). Stopped at L1155-1156.
- Split at z: "Below `z` the accounting is exact, but only while a full period fits inside the window: `P(z) <= y^2`, i.e. `z <= about 2 log y` ... Above `z` the removals have to be bounded, and the union bound costs `2u`" (L1163-1166). Exact stopping line L1189-1190: "no `z` satisfies both, because `P(y^0.6)` is `exp(y^0.6)`, vastly beyond the window." The document's next step is stated at L1197-1201 ("Any proof must get its saving from somewhere the sieve weights cannot see ... the self-reference").
- Survivors against twins: "Survivors coincide with twins only above the divisor bound, which is exactly the `y < m` hypothesis in Lemma 2." (L1107-1109). Complete.

### Document-level notes for twin-prime-program.md (lines 1-1202)

Lines 1203-3169 of this file were not read; they belong to another lane. The State-of-play table (L33-42) cites sections 14a, 14b, 14c, 14d, 14e and 15a for its closings; those section headings do not occur in lines 1-1202 (the sections present are 1, 1a to 1j, 2 to 11, 12, 13, 12a, 13a, 14, 15), so the classes given for those rows in stretch 11A rest on the one-line reasons in the table only.

---

LANE 24 COMPLETE
