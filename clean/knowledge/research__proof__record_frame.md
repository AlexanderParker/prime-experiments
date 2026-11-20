# research/proof/record_frame.md

## Objects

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

## Laws, each with its status

- b1. Number of record stretches: "2, 4, 12, 20, 20, 4, 2, 4 at m7..m31: it peaks at m17-m19 and collapses" (L134-135). Exact, full periods.
- b2. m29 record unique up to mirror: "the two record starts are 200,906,186 and 877,375,978 = P - 200,906,186 - 41, mirror images, so every one of the eight gears is pinned" (L272-274). FACT kept under 5d (L345-346).
- b3. m31: "gears 5, 7, 11, 13, 17, 19, 23 take one residue each (3, 1, 1, 4, 10, 7, 2 on one mirror side) and only gears 29 and 31 have a choice, two apiece" (L274-275). FACT kept (L345-346).
- b4. Pinned-gear table m13..m31 (L121-128); (5, 7, top) frames "8, 8, 4, 2, 2, 4 at m13..m31" (L139-140).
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

## Regularities whose mechanism is open

- c1. The record set peaks at 20 (m17, m19) and collapses to 4, 2, 4 (L134-135): mechanism: open for the collapse.
- c2. The filling's deficit against independence "doubles every rung" (0.48, 0.24, 0.118, 0.060, 0.0087) (L183, L318-319): the factor of two is not derived.
- c3. Survivors: "thins by roughly a half at each of the frame's open offsets and then falls off a cliff in the last third of the stretch" (L191-192).
- c4. Gear 5 at coverage maximum in every record of every machine; "The sharpest entry is m23 gear 5: one phase in five attains the maximum and every record uses it" (L260-261); "always the bottom of the machine, never the top" (L265).
- c5. `L*/(F-1)` peaks at 0.727 at m23 and is monotone downward after (L223).
- c6. "At **m31 the free gears are the TOP TWO (29 and 31) ...** -- the reverse of the parent's split" (L132-134).
- c7. "at m23 the record's (5, 7) class does not even contain the window's best attempt (24 sits on (1,6), while the m23 record frames are (4,4) and (4,6))" (L229-230).
- c8. m31's two corridors: the second "(5,9,26,30)" is "self-mirror and comes from records with four top-gear strikes, the first from records with three" (L354-356).
- c9. Break column residue mod 35 "occupies all 15 open classes with the top class at 1.65x its fair share" (L235-236): below the pre-registered 3x, not explained.

## Construction arguments

- g1. The theory: "the frame decides *where* a record can sit and the filling decides *whether* it does" (L15-16).
- g2. "the completions are the record stretches themselves: a blocked run of F-1 columns cannot be extended, so every completion is flanked by openings" (L169-171). Complete as stated.
- g3. Window vacuity: "about q^2/6 columns; a (5, 7, top) frame repeats every 35q columns; so the expected number of frame columns in a window is q/210, and a window holds one only from q of order 210 upward" (L196-199). Stops the exact test.
- g4. Top gears below maximum: "The top one or two gears are always BELOW their maximum, because what the record needs from them is not bulk but the two or three offsets nobody else covers; putting them at maximum coverage would move their teeth onto columns gear 5 already has. That is the size-graded form of L4's sole-striker requirement" (L285-288).
- g5. Covering harder than independent: "the gears' strikes are two teeth 2u' apart with period g, and inside a stretch of length under 2g a gear can place at most two or three strikes, at a spacing it does not choose" (L296-298). Stopped there; the 115x is measured, not derived.
- g6. Rarity as full-modulus CRT: "From m23 on it is a single residue class modulo the whole period, up to the mirror ... The record's rarity is therefore a CRT statement of full modulus ... Nothing in the window 'prevents' a record" (L271-280).
- g7. No padding letter "because the record is shorter than 2q at all eight" (L162-163).
- g8. Degenerate test: "gear 5 scores 100% by construction, because an open column's residue mod 5 is always at distance 1 from a tooth" (L238-239).
- g9. P3's pre-registered doubt: "the top gear strikes the m19 record once, so its phase has many places to be" (L41-42).
- g10. `L*` "moves in long plateaus, changing only when a new maximal twin gap is passed, while F grows at every rung" (L225-226).
---

## The owner's words

None attributed to the owner. "Vocabulary as the project fixes it" (L20) is stated without attribution.

## Open leads

- f1. Coverage-maximality FACT: "a mechanism for the known position fact 5e ... and it extends the same statement to gear 7 and gear 11" (L320-324). Kept; no next step named.
- f2. The factor-two-per-rung filling deficit (L318-319): reported, nothing later in the document picks it up.
- f3. `L*` past the known-F range (q = 401..1801) "moves in long plateaus" (L224-226): reported only.
- f4. "the frames are only known to m31" (L364).
- f6. P5b pre-registered the (5, 7)-only test "at every rung up to q = 5000" (L60-61); the setup says the window test "runs at every prime rung q = 11 .. 1999" (L107). The difference is not commented on.
- f7. P6's first alternative, "one middle gear carries more than half the breaks" (L62-63): the scorecard and section 5 report instead a "gear within one column" test and call it degenerate (L78, L238-239); no per-middle-gear share of breaks is given.
