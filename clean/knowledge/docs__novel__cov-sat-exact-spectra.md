# docs/novel/cov-sat-exact-spectra.md

## Objects

1. The phase reduction: "Slot k is blocked by gear q iff k = +-u_q (mod q), u_q = 6^{-1} mod q. Anchoring a window at position 0 and writing a_q = (u_q - k) mod q, gear q blocks exactly {a_q, a_q + s_q} (mod q) with s_q = -2u_q and a_q in Z_q free" (L17-20).
2. Gap-occurrence question: "A gap of exactly v occurs at machine M iff there exist phases (a_q) with positions 1..v-1 covered and 0, v uncovered; a j-gap window of span S with interior openings W likewise" (L20-22).
3. The CNF encoding: "one boolean per (gear, endpoint-valid phase), exactly-one per gear, one coverage clause per interior position; spared-position selectors plus an exactly-(j-1) cardinality constraint for F_j; distance clauses for the qualifying spectrum Q_j; a forced spared position for adjacent pairs" (L22-26).
4. Hole list: the gap values that do not occur below `F(M)`, "the ENDPOINT-SPARED spectrum (which gap values occur, i.e. the hole lists)" (L100-102).
5. Window spectra `F_j` "(max sum of j consecutive gaps)" and qualifying spectra `Q_j` (L103-104).
6. Fuel caps `N_4(37->41)`, `N_4(41->43)`, `k_max` (L34-35); named, not defined in this document.
7. Double-padded run: "word (43, 43) at step 41->43 ... (three openings k, k+43, k+86 sharing one residue mod 43)" (L37-39); "single-gap double padding": gap `86 = 2q'` (L40-41).
8. Exact count by projected model enumeration: "block each found phase vector, re-solve" (L61-62).
9. Loose mode: "chosen Y blocked, rest free - the ladder's own object" (L72).
10. RECORD MULTIPLICITY LADDER: the number of times the maximal gap `F(M)` occurs per period (L83-84).

## Laws, each with its status

1. "by CRT every choice of phases is realised by an actual position" (L9-10); "a phase vector (a_q) corresponds by CRT to exactly ONE slot k per period and vice versa, so #{ k in [0,P) : X exposed, Y blocked at k } = # models of the CNF projected to phase vars" (L55-59).
3. "N_4(37->41) = 0 and N_4(41->43) = 0 - k_max = 3 at both steps; validated at 31->37 where SAT finds exactly the two known words" (L35-36).
4. "THE FIRST DOUBLE-PADDED RUN: word (43, 43) at step 41->43 realized at witness k = 116,431,845,582"; "also gap 86 = 2q' occurs at machine 41 (single-gap double padding), previously never observed at any censused step" (L37-42).
5. "F_2(37) = 90 exact (period 1.24e12; witness has a gap of 2 adjacent to the maximal gap 88); F_3(37) bounded to [97, 163]" (L43-45).
8. Validation, "all EXACT vs full-period scans": "(8,15)@19: 31; (10,21)@23: 138; (10,21,10)@29: 4 with all four r17 addresses reproduced; (21,10,21)@29: 0; gap counts hist_23[29] = 6, holes 24@19, 24@23: 0; supply(29,31) = 2090 ...; loose mode ... 4/4 vs direct scan at machine 13" (L68-73).
9. Op-count: "(10,21,10)@29 exact count = 4 at 9,204 solver propagations vs inclusion-exclusion 2^38 terms x ~9 gears = 2.5e12 ops" (L75-77).
10. "machine 41 has EXACTLY 4 double-padded (43,43) adjacent pairs per period" with four witnesses (L80-82).
11. "RECORD MULTIPLICITY LADDER: the maximal gap F(M) occurs exactly 4, 2, 4, 2, 4 times per period at machines 23, 29, 31, 37, 41" (L83-84).
12. Validation against scans: "all 8 full-period-scanned machines (11..37) - F and the COMPLETE hole lists reproduced exactly (machine 37: 13 holes ...); machine 23 F_2..F_6 = 39, 50, 58, 65, 77 and machine 29 F_2..F_6 = 55, 65, 70, 85, 90 all exact, with witness addresses matching the round-17 census maximisers" (L116-122).
13. "Exact counting cost scales with the COUNT, not with 2^|Y|." (L92).

## Regularities whose mechanism is open

1. The record multiplicity alternates "4, 2, 4, 2, 4 times per period at machines 23, 29, 31, 37, 41" (L83-84); mechanism: open.
2. "m37 witness 1,145,973,108,145 sits two slots after the F_2(37) witness" (L85-86); the `F_2(37)` witness "has a gap of 2 adjacent to the maximal gap 88" (L43-44). Reported, mechanism: open.
3. "machine 41 has EXACTLY 4 double-padded (43,43) adjacent pairs per period" (L80-81). Count only.
4. `F(41)`'s hole list is exactly `{84, 87, 89}` (L30); machine 37 has 13 holes (L117). mechanism: open for which values are holes.
6. "F(41) independently equals the merge-law record measured by the full-period machine-37 padding census - two disjoint methods agreeing" (L31-33).

## Construction arguments

1. "each gear blocks two residue classes at a fixed separation with one free phase, and that by CRT every choice of phases is realised by an actual position" (L8-10), so every occurrence question is a finite CNF over phases. Completed as a method.
2. "a phase vector (a_q) corresponds by CRT to exactly ONE slot k per period and vice versa" (L55-56), so model counts are occurrence counts. Completed.
---

## Open leads

4. "the first double-padded run question at 41->43 becomes attackable structurally" (L135-136).
5. "Honest limit: abundant patterns (counts >~ 1e5) stay out of enumeration reach; there the ladder's truncated-IE bounds remain the instrument." (L90-91).
6. "Polignac per-difference analogues (the same encoding with the difference's gcd classes)" (L146-148).
7. "Not yet checked (agent without web access). Terms for the manager: ..."; "SAT for covering systems (Cummings et al.?)" (L152-156).
