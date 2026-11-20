# Review 2026-11-14: the owner's instructions, ideas and predictions, with follow-through

Working list, compiled from section d of the lane files (by_letter/d_owner_words.md), in lane
order. Each entry: the owner's words as the lane file quotes them, the source, and what the
source says happened. Status words are the documents' own. FT = followed through. This file is a
compilation, not a conclusion; it is not final until 51 of 51 lanes are read.

Coverage of this list so far: lanes 01 to 07 (section d only).

## A. The proof shape and the premises (lane 01)

- A1. "a known object we can point at and say 'this is always in the window, because the machine
  works this way, and nothing the machine does can prevent it'" (human.md L15-17; README L253;
  theory-tree skill L11). Document status: "The proof we want"; no such object is named.
- A2. Premise 1: "The lower bound is 2, and the task is to reach it." (handover L37)
- A3. Premise 2: "There is a reason the open slots always admit a twin pair inside the current
  window ... it lies in how the cycles interact to expose the 1 and 5 slots of the 6-cycle."
  (handover L42) Status given: mechanism partly written (turn law, tooth budget, arcs, merge
  transform); "the outstanding step is exactly the localisation claim".
- A4. Premise 3: "The gears return to their starting point, and no gear can outpace the base
  cycle ... The only way the machine could stop presenting the twin configuration would be for a
  new gear to run faster than the lower cycle - and that is impossible by construction, since a
  larger circumference means a slower walk across the slots." (handover L49) Status given: "both
  halves are now theorems ... This argument predicted a result before the result was found."
- A5. Premise 4: "The machine is fully constructed up to infinity, and infinite rotation resets
  it to its state at 0." (handover L58) Status given: slot 0 always exposed, periodic and
  symmetric about 0 are theorems; "The gap is localisation, not existence: the recurrence period
  is the primorial ... while the gears only certify on (y, y^2]". Recorded "Live as a frame".
- A6. Premise 5: "Gears block once per rotation; every other position is open." "The machine is
  not to be evaluated for blockers but for exposure." (handover L68) "a correction that had to be
  made repeatedly against drift"; "the object of study is the openings."
- A7. Premise 6: "Efficiency is not the goal; a closed form is ... a formula that yields the
  position." (handover L74) Status given: achieved for the next twin (2.9), verified to 10^16;
  not achieved for the bound on that formula's output.
- A8. Premise 7: "this is the mechanism that generates twin primes; for it to stop, condition X
  would have to hold; X cannot hold because of Y." (handover L79) Status given: condition X is in
  the kernel (`covering_of_not_infinite`); "What is missing is its impossibility." Line 2.16
  "Live, and probably the framing most worth carrying forward".
- A9. Premise 8: "Rare mechanisms still count ... a low hit rate is not a defect." (handover L86)
- A10. Premise 9: "State-of-the-art difficulty is not evidence of impossibility." (handover L91)
  "correct twice in this programme, where a route was abandoned on a difficulty judgement and
  later found to work".
- A11. Working rule: "Focus on the mechanics ... Build and test ... Use statistics only to verify
  a construction that is already built and tested - never to rule out an approach that has not
  been tried." "A hit that lands at a frequency approaching zero at infinity still lands."
  (handover L145) "decisive twice": the low-energy beats, the normalisation.
- A12. Founding question: "Rather than turning the gears, use only their periods and relative
  slips ... and ask deterministically, with set algebra or a tree, when the 1 and 5 slots are
  simultaneously free." (handover L415) Produced cycle slip / machine slip, the turn law.
- A13. Alignment reframe: "aligning every gear so its block falls at the end of its cycle ... and
  then asking what opens 1 and 5 rather than what shuts them." (handover L424) Produced killer /
  shield / miss, tooth budget, arcs, one-kill lemma.
- A14. Phase instinct: "the answer is in the phase relationships"; beats as overtones, FFT
  (handover L450, L461). Result: exact factorised spectrum; "truncation forbidden"; recorded
  "Closed as a localisation shortcut", "Live" via 7.2. README L705: "the walk's Fourier transform
  is the pole-phase law and carries no information of its own beyond the opening set's".
- A15. The tools list (theory-tree skill L247): set theory; bitwise operations on the numbers and
  on the sieve and gap structures (blocked patterns as bit strings, strikes as masks, AND/OR/XOR,
  shifts as re-phasings, popcounts); linear algebra (incidence and transfer matrices, ranks,
  kernels, eigenstructure of the gears' actions); complex numbers and characters; the walk (least
  excluded value); order theory, topology of the torus, formal languages for gap words,
  generating functions. FT: "not recorded in this document (which tools were tried is not
  stated)".
- A16. Engine / valves / manifold / exhaust (2026-09-06): "the motor is the engine, its pistons
  driving the prime gaps on an infinite camshaft; its combustion byproducts are the squares and
  compounds of its own primes (the q-smooth numbers); the clutch is the valve train that vents
  byproducts off the engine through the wheels' manifold into the exhaust. In the quiet zone
  every wheels-open number is byproduct times one wheel prime, each family (s, s') of smooth
  cofactors is a valve, the motor striking the cofactor vents every family but (1, 1), and the
  manifold's outlet is p_1^2". (README L416) FT: family decomposition and quiet-zone rule
  measured/kernel; valves closed by rule until the ledger gate (gate recorded OPEN 2026-09-07,
  lane 03 objects_ledger L681).
- A17. Ladder retired (2026-09-07): "building upward leaves unseen rungs that could kill the
  conjecture, whereas the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent
  through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q):
  the same object at every scale, a self-similar map rather than an ascent." (README L439) FT:
  "ladder retired as a framing; no further development in this document."
- A18. The stack by squares (2026-09-07): machine k, square part, band; "a slot open under all of
  them is a twin". FT: definitions stated; MachineStack.lean; "nothing further in this document".
- A19. The exhaust cap ("the owner's cap", objects_ledger X5): in (Q, Q^2] every third-gear strike
  is a home strike or a duplicate; an open pair of bottom + middle there is a twin prime, for
  every q. KERNEL (`exhaust_home_or_echo`, `open_iff_twin`).

## B. The fields instructions (lanes 01, 02)

- B1. 2026-09-11: "put the different interactions into separate fields, the gears' home strikes
  in one field, the squares in another, the composites with exactly 2, 3, 4, ... factors each in
  their own field ... analyse each field's own structure as the machine grows, how the fields
  relate, the section relative to each field, and how each sits on the 6-cycle, looking for a
  location rule in a field's own coordinates." (fields.md L4) Document verdict: "ROOT, with the
  fields closed as a coordinate for a location rule" (L692). Scorecard of the owner's five
  predictions: (a) own structure: "held as E3: the structure is the primes' at scale 1/p";
  (b) dilation: "held exactly"; (c) section pinpoints locations: "held for the deep fields and
  the square field, not for F_2"; (d) growing mirror symmetry: "held"; (e) rules in each field to
  locate twin gaps: "refuted as sufficient".
- B2. "break each striking part out into a field, prove each field's behaviour systematically,
  then deal with their relationships bit by bit." (fields_construction L3) Outcome stated: "the
  programme, carried out, lands the whole difficulty in one object: the joint distribution of
  the field indices of a column's two members".
- B3. 2026-09-12: "a field type for each gear and its composites, starting with its own square";
  "a field containing just the composites of the gear and the lower gears"; "each gear's
  composites of itself and only higher gears". All built; outcome lines: "a gear field in
  isolation ... holds no information beyond that wheel"; "what gear g adds to the struck set ...
  is exactly its part-G field".
- B4. 2026-09-12: "start with the machine {5}, look below 25 across all the fields, then bigger
  machines, and see which fields locate the twins." Outcome: "below the next square the twin
  locator is CLOSED"; then "it is the sieve: what step 8 needs is the same rule on the section
  [p_k^2, p_{k+1}^2) ... which the CRT does not place".
- B5. 2026-09-12: "not the imprint (CRT, sieve) but the mechanism: pull the machine apart one
  step at a time, see how each field advances, how the fields' elements shift relative to each
  other, as numbers, as offsets from an origin." FT: part K, steps 5->7 to 19->23. Stopping
  line: "Every arrow is exact and numerical. What is not closed is the last: which squared
  vectors leave a blind offset within (g'^2 - g^2)/6 columns".
- B6. 2026-09-12: "find which squared vectors leave a blind offset inside a stretch as long as
  g's own square gap." FT: part L. Outcome: "a vector fails iff it is the phase of a column just
  before a struck run of the wheel of length at least L"; "nothing structural excludes the
  square of a prime from the failing set".
- B7. "M1 and M2 are the mechanism the owner asked for in the numbers: offsets from the origin
  that point to where the openings concentrate." Outcome: "What they do not give is a guarantee
  at every step".
- B8. 2026-09-12: "each structure says where twins are not, hence where they are; use all of
  them." FT: part R exclusion map at g = 101: "the band parabolas remove 78%, and what they
  leave is a twin 997 times in 1000".
- B9. 2026-09-12: "each result has specific locations." FT: part T: "the twins are the offsets
  that lie on none of the progressions above, every progression being given by g alone" (233
  ranges, 0 disagreements).
- B10. Sample run: "pick one or two items closed as 'a count, not a location', 'just CRT' or 'no
  pattern' and see whether the construction gives a lead." Outcome: one item re-opened as a
  located object, one closed again; "try that next" (layer grids): "OPEN stays on the node, with
  the lead narrowed".
- B11. 2026-09-20: "the machine always produces twin slots; no future state can prevent them,
  because every field of residues has a fixed shape and phase that can never enter a permanent
  covering state, and no set of gears creates a cycle that always blocks. Write the proof as if
  these facts hold ... then solidify each lemma one at a time." (field_proof_draft L3) End
  state: "the only lemma outside the kernel is E4". Later directions the same day: "The
  numerator from the shapes" (thin-band bound; "Not given: any bound on the record that does not
  charge the new gears' overlap at its worst case"); "squares are the only new kills" (Lemma E5;
  left: N(q^2, q'^2] >= 1 or "T never descends to 0"); "use the whole period" ((U'): "a
  statement about how the machine's long gaps space themselves over its period").
- B12. "the products field lands h p at one column between h^2 and p^2 (the owner's law)" (used
  as Lemma C3).
- B13. Walk: "do not prove that the teeth cannot cover the landing zones; prove that nothing
  stops the walk from landing. Identify which fields each step of the walk passes through, and
  for each field prove why it steers toward the landing zone." (walk_fields L3) Outcome: "the
  only fields that act on the landing zone are the multiples rows, one per gear"; "The walk
  lands for machine q iff L(q) is below the zone length (q^2 - q)/12". Then "the paint just
  above q", "the sub-machine's wheel at phase -q", "the record as a field": "It gives a location
  ... and a mechanism (the sub-machine lays the paint), and it does not give a reason the record
  stays below y^2/12."
- B14. Window fields request: "look at what fields kill in the window over many cycles ... which
  fields never kill, which are periodic, which become periodic, which never ... check the
  window's twins at the window's mirror; and find which fields mirror." Outcome: "the window
  across cycles is the machine's fixed openings being eaten only by higher:g fields of the next
  gears, one field per opening eaten, and no other field ever acts on an opening; the first
  eater is always q' with the largest count. The mirror separates the fields cleanly into the
  machine's (exact mirror) and the rest (none)."
- B15. Order ceiling question (2026-09-12): which composites can kill in the window. Outcome:
  j_max formula; "the difficulty sits entirely in the two lowest orders".
- B16. Skill rules: "A field is never a count, never an overlay, never a least-factor summary;
  those hide which gear struck at what interval, which is the thing being looked for."

## C. Other instructions (lanes 02 to 07)

- C1. Objects ledger: "'nothing here bounds it' is a brick, not a verdict. This is the single
  named unrun item on the engine" (O-M3, the engine's monotone functional; candidates "named and
  never run" at the ledger's writing; monotone_functional.md is in lane 13).
- C2. Objects ledger: "By the owner's criterion this is not hidden complexity we failed to
  understand; it is the target itself, named exactly, in the manifold's own coordinate" (O-W4).
- C3. Objects ledger L584: "the owner's saturation prediction O2 refuted as stated" (regime law
  F_range = max(F_smooth, F_quiet), 9 of 9 machines).
- C4. Rule register (2026-09-20): "re-read all work to date and surface the relationships
  between the striking patterns of gears acting alone and in sets, the slip between gear
  patterns, phase laws, and any rule for what the phase space of overlapping openings allows at
  any scale - pattern and shape rules, not counts." FT: four reading lanes; manager's one-line
  reading put to the owner; no reply recorded. The register lists "Experiments asked for as
  pattern discovery but carried out as counts" in 13 documents (structured_families 5-6, 8;
  fields 4 and 6; fields_construction R and S; square_vector 3-5; half_column 2.3-2.4;
  separability 2.6 and 2.10; glue_covering 2.2, 2.4, 2.7; compatibility_chain 2.4-2.5, 5.1-5.2;
  chain_from_teeth 2.1-2.2; pinned_arithmetic 2.4 and 4.1; stacked_squares 4-5; gear5_lock R1
  and R4; submachine_fibres R3 and R5). "Nothing in the file records these being redone."
- C5. Top machine: "the owner's construction rule": study the top machine on its own, on the raw
  line, primes above q. FT: 21 laws L1-L21, kernel TopMachine*.lean. "the clutch that engages
  them with the motor comes later".
- C6. Anchor window ("the human's" line): "the anchor's pattern repeats by CRT and one repeat
  covers the window ... The open part is what the gears ABOVE the anchor do to the anchor's
  openings inside the window." Outcome: "The gap between the second and third parts is that the
  higher gears act not on the anchor's pattern but on each other's survivors"; "Branch 7b stops
  here".
- C7. Anchors walk: "the walk needs steps that offset from a known location and land in a known
  place with known properties; try three anchor families (squares, blind classes, caustics)".
  All three verified with 0 failures (machines 31 to 1009). Owner's corrected assessment
  (2026-09-13): "the walk is a working locator algorithm. Its steps are proved (axis rule, kill
  rule, certification rule). Started at (5, 7) with the square, blind-class and caustic anchors,
  it lands on a window twin on every machine tried, and in its reduced form (the landing is the
  column two after the square of a gear between sqrt q and q) on every machine to 20000. What is
  missing is a termination proof: that a landing place exists in (sqrt q, q] for every q."
  FT: "the document ends here; no termination proof".
- C8. Base case (2026-09-07): "definitely worth pursuing the base case; the smallest machine that
  builds a twin pair is 2, 3." FT: O1 confirmed as far as computed. O2 (start-of-band excess as
  a mechanism): "not tested by that lane"; P5 "not run". O3: "the recursion gives the record no
  bound."
- C9. Branching identity: "The owner flagged the identity as interesting." FT: "now a theorem in
  general" (Theorems 1-5); "it leaves the size question exactly where it found it."
- C10. Standing rule: "The budget inequality is the target, never a law."

## D. Lanes 07 to 11 (section d)

- D1. Ends or middles (question of 2026-09-04): "what is the longest open stretch made from - is
  it alignment of the ends, or the middle parts of the meta sieves?" Answer recorded: "It is the
  ends. The longest open stretch is ... a row of ordinary lower gaps whose junctions the top
  three gears strike." "FACT (exact, kept, not a route) ... localises the remaining freedom in
  the two flanks, which is node 2g. It does not bound F_W, because a two-piece fusion of two
  long pieces is long." Also exact at 160 rungs: "a fusion of four ordinary lower pieces by one
  gear never occurs inside a window".
- D2. Exhaust deliverable ("in the owner's words"): make the exhaust an investigated object.
  Done. Predictions O1 confirmed (15 law checks x 4 wheels, 0 exceptions), O2 refuted and
  replaced by the regime law X20, O3 confirmed (0 exceptions in 57,344 incidences), O4 "the
  exhaust's own record is the conjecture in disguise" confirmed.
- D3. failure_anatomy (asker not named in the document): "a twin at 'infinity plus or minus
  one'" (result: "The alignment therefore exists at every finite level and nowhere in the limit;
  the quantifiers do not commute", AlignmentLimit.lean); "treating infinity as a number"
  (result: "the same statement, not an easier one"; "The problem is the window, not the
  alignment"); "A top number and its mirror side", "Adopting infinity, as zero was adopted"
  (result: "adopting a top element costs either the far side, or primality, or nothing but the
  transfer that leaves the question unchanged"); "what could stop the machine producing twins
  as q grows?" (rounds 81 to 101; final line: "no machine rule forces a kill, none forbids one,
  and the machine's survival is a fact about where the primes sit in their own residue spaces
  and the run-length exponent"). Framing correction recorded there: "The comparison is between
  two configurations of the same object, not between structure and arithmetic: the machine's
  structure is the arithmetic of the actual residues viewed a different way."
- D4. The flank (owner's reading, the_wall W5): "bricks and mortar are proved objects (merge law,
  chain law, kill-spacing, the bare-word cap); the one unfitted brick is the flank, and a flank
  is a walk - from a junction column x, walk in the old machine M = {5..q} to the next old
  opening, backward (length L^-) and forward (length L^+)." FT: flank_walk, every junction of
  m11..m23 and window junctions q = 59..997. Stopping line: "the flank brick cannot be fitted by
  finding structure in the junction; the pair statement is the whole of it"; names "the
  lowest-order unproven interaction, (H)".
- D5. The fold seed (fold_mechanic L7): "that very first fold at 2, 3 creates the left / right
  blocking / open pattern that grows with each new gear, which also add their own left / right
  blocking patterns (but can never cancel the 2/3 one, they just cover some of its runs with
  theirs)". Scorecard: preserved: held (F2, H2); mirror pair: held (F2, F3); "the owner's
  picture is exact and proved in this form"; the brief's sharpened axiom "the gears come from
  both classes of the fold, at every scale": "necessary and not sufficient", refuted as
  sufficient by P_+ u (P_- \ W) at [49, 2809).
- D6. WindowHyp ("the owner's window statement on [q, (q+1)^2)"): kernel definition, implied by
  LadderHyp and RegionHyp in the kernel; stands as a hypothesis.
- D7. lengthen_never_precede, "Owner's predictions on the scorecard (from V9 and the brief)":
  (O1) "new gears lengthen runs already present rather than create earlier ones": "REFUTED on
  the period (8 of 11 steps, merges of order 2-4 beyond W(q)); a theorem on the prefix (E7),
  with the square-column run the one that grows". (O2) "below q'^2/6 the new gear adds exactly
  its two home columns": "REFUTED: q' - u_{q'} is the column of 5q'; the set is E6's N_1 u N_2
  (twin column, square column)". (O3) "what remains is d_0 <= W again": "REFUTED ... the residue
  is the straddling condition, a twin gap across q'^2".
- D8. Location rules: "we need location rules ... the composites are located offset to their
  prime / square factors." FT: nine candidate columns from p and p' on 165 sections: "No
  candidate is a location rule: every one fails at a section with p <= 13"; "the composites are
  located exactly (D3); the gap is not located by any rule built from the lower primes'
  positions that was tested".
- D9. The locator (2026-09-13), locator.md, a run of owner instructions each followed the same
  day:
  - "we just need one location": the offset column after every square; at offsets 2, 10, 17
    every machine 11 to 20000 has a located twin.
  - "look in the fields": field kind `locator:i`; row period and mirrors, teeth per gear, exact
    blind count by h mod 8, "No gear is blind on a whole class i = c mod 35".
  - "what do we know about the start pair": table of twins proved by the rules alone.
  - "a walk proven needs stepwise rules that pick the next anchor, no search, no pre-checking of
    landings, certification afterwards": eleven rule variants; "THE RULE THAT WORKS" 2253 of
    2258; termination reduced to statements (i) and (ii) "on the prime line near sqrt q", not
    proved there.
  - "anchor decisions tied to squares and roots, plus a start rule, should navigate straight to
    an open twin" (owner's guess): "2258 of 2258, offset at most 27 columns, mean 8.3. The start
    pair does not enter the location"; zone lemma; termination left as one line.
  - Owner's correction: "an axis must be an actual mirror of a gear combination, a multiple of M
    = the product of the chosen gears (2, 3 mirror at 6; 2, 3, 5 at 30; 2, 3, 11 at 66); no
    offsets; the mirror is a property of the combined gears, not a word for flipping." FT:
    true_mirror_walk.py: 665 of 665 landings for {2,3} and {2,3,5}, 0 landings not twins.
    "Termination = the existence of k ... That is the twin sieve on the multiples of M, the S
    gears removed from it by the mirror."
  - "Multi-step walks on real mirror axes": composition law; "Multi-step walks reach exactly the
    landings one flip reaches"; 665 of 665.
  - "Carrying many gears, and the termination statement on the m-line": "carrying more gears
    buys nothing but a landing higher in the window and fewer multiples to choose from"; "This
    is step 8 in run form on the m-line".
- D10. Loop algorithms charter (2026-09-15): "the mirror action is the only provable way to bring
  residues along the number line; construct an algorithm that picks up all the required residues
  along a walk to guarantee an open flip in the window; define algorithms around these
  principles until one finds a twin in the window without secret knowledge about the opening."
  FT (lines 1-892, 43 entries): "The loop's target is met as a measurement: entry 14's walk
  carries residues by mirrors only, consults no primality and no lookahead at the window, reads
  only its own phases ..., and lands on a twin at every machine tested"; "What is not met: a
  proof"; a reach theorem; later "it is a locator that reads the landing, not a walk that
  carries the residues"; at L884-891 a construction with one unproved requirement. "the owner's
  slip, the difference of two mirror sizes (times periods)": rule D4, "The best blind rule so
  far" (twin at 119 of 426 landings).
- D10b. Loop algorithms, entries 16 to 38 (owner, 2026-09-15/16): "The owner's chain: origin
  twin, base flip, machine grown by a member" ("Three twins, then the chain breaks" at (251,
  253), 253 = 11 * 23; "'One potential kill' holds only when exactly one gear lies above the
  base"); "The twins' version of the single-prime closed form" ("already in the kernel", exact
  11 to 5000, "a FACT and not a route"); "Settle the next gear, then grow" ("the base 210
  exceeds the window (11, 121], the gcd wall"); "iterate walks of this kind" (72 variants, best
  8 twins, "exhausted at the gcd wall"); "not all combinations tried" (480 one-flip and 28800
  two-flip rules, best 297 of 299, "coincidences over the first four primorial ranges");
  evolutionary search, seeded, islands ("Nothing machine-varying rises above the base-open
  share"); the owner's clarification that residue checks choosing a gear are allowed as long as
  no step tests which landings are twins ("The residue-selection rules ... appear in no
  winner"); fitness by distance to nearest twin ("A table with two keys, not a mechanism");
  single flips on whole field sets (1600 rules, 105 machines: "whole-set mirrors either
  overshoot or are the base"); "read each failure on its own; the failures were the
  affordability wall, and shrinking the mirror removed them" (missing keeping moves fall to
  none on every machine 29 to 2000 at K = 40); "The softer target (q, q#]" ("Quick measurement
  ... Not pursued further").
- D11. Items attributed to "the brief" or "the caller" (author not stated) and tested, lanes 05
  to 11: deletion-profile shape (refuted at the top gear, zero-drop threshold held in the form
  sqrt(6*top+1)/q'); the arc de-twinning rule ("De-twinning LOWERS the record at every rung",
  self-referential reading "REFUTED and inverted"); availability gate ("TRUE as a reduction and
  EMPTY as a bound"); the fusion reading "one gear adds at most q' columns" ("REFUTED as a
  mechanism: the gear adds the letters ... the flanks are the engine's"); gear-count G1-G6;
  island witness ("false for every q divisible by 5 ... plus the single hypothesis gcd(q, 5) =
  1"); naive-1 distortion reading ("It is of course false").

## E. Lanes 12 to 17 (section d)

- E1. The alignment at zero (loop_algorithms L1957): "home is open because at 0 every gear sits
  at residue 0, and the two neighbours are the one place no gear can reach - a gear striking
  them would divide 1. Carried to the limit: the primorial of all gears would put every gear at
  0 at once, so its neighbours would be open to everything, hence a twin." FT: AlignmentLimit
  .lean; "Two of the three steps are true"; "the quantifiers do not commute"; "the intuition is
  sound and it is the reason the construction works at all; what it cannot do is close the
  gap". Follow-ups (infinity as a number; a top number and its mirror side; adopting infinity
  as zero was adopted): `aligned_neighbour_factor`, `gears_above_every_bound`,
  `zero_not_invertible`; "In no case does the twin statement become easier".
- E2. "what blocks proving that the machine generates primes infinitely": "nothing does";
  `window_has_prime`.
- E3. "instead of proving the machine works, look for what could stop it"; "say what properties
  a failure would need, then test whether those properties can exist in any state of the
  machine" (`top_gear_cofactor`); "whether any field, by the fields explorer's ids, can gain a
  member that enters a blocking state" (verdict per field, entry 91); "the fields are the
  many-body property split into distinct parts, so the next part is pairs" (entries 92 pairs,
  93 triples, 94 quadruples); "use logic rather than counting: what many-body interactions
  exist that can kill" (entry 95, five interactions, ManyBody.lean; ends at "can a small
  integer have an adversarial residue vector?"); "what the window's residue vector would need
  to contain" (`teeth_separation`, exact shift search to q = 37: "no such vector exists for any
  gear set up to 37"); "did the field analysis forget the perfect powers" ("Counted, yes;
  named, only the squares"; `power_member_side`); "name the properties a future gear would need
  to kill a twin slot" (`new_gear_only_square`, the stretch form).
- E4. "The owner's argument that no gear set kills forever" (loop_algorithms L2732): five steps,
  each marked TRUE. "the argument proves the infinite statement"; "What it does not reach is
  the window."
- E5. "not counts, structure - what set of rules could kill the machine's ability to continue,
  and are those rules achievable." FT: entry 102, six rules, KillPositions.lean; "Do these
  rules forbid a dead stretch? No"; "If the owner's claim that a permanent kill is impossible
  given the mechanics is to be a theorem, that seventh rule is the theorem, and it is not among
  the six."
- E6. "The owner's argument as the spine of the proof" (L3212): "1. the machine always generates
  twin gaps; 2. sometimes a gap is blocked; 3. no mechanic of the machine blocks the gaps
  permanently; 4. therefore the machine generates twins without end." FT: OwnerArgument.lean;
  lines 1, 2 proved, 4 proved from 3; line 3 named Survival; entry 111 "it IS the conjecture";
  entries 112-113 "TRUE of the mechanics and FALSE as a conclusion on M_G"; "The owner's thesis
  that the mechanism is everything therefore has an exact statement: the survival lemma is
  provable, if at all, only from the rigid configuration".
- E7. Adjacent stretches: "how the gears up to subsequent primes would kill adjacent stretches,
  given that their kill zones are predictable and interleave with the lower gears' slip and
  congruence." FT: entry 104 (`rough_member_form`), entry 106 ("closed on a conjectural
  distribution law"), entries 115-116 ("has no visible structure at the stretch"), entry 125
  ("the owner's adjacent-stretch interaction is exactly the shared gears, and it carries no
  twin information"). "the owner's 'each kills once' made exact for a plug run" (L3566).
- E8. Manifold census: "four engines with the identical gap, more than a coincidence?" "Yes, a
  mechanism": the bottom-stratum argument, identical at 14 of 19 values of Q, Law W103.
- E9. Opening alignment (2026-09-07): "the manifold has periods of alignment, runs of gaps and
  openings, evidenced by the longest gap being the period of its first gear (all teeth aligned)
  and the longest opening being the arc of its first gear; if the longest opening aligns over
  the engine's twin slots, which occur at a definite frequency that phase-aligns one or more
  slots, that is the proof". FT: R4.c.v. "refuted as a forcing"; "over a full period the
  alignment is exactly uniform and phase-blind (V21)"; the prediction "long openings always
  contain a twin slot, and there is a threshold L*" "REFUTED with counts" (e.g. 1,387 of 3,634
  ceiling-length openings hold a slot at q = 5, 10^4).
- E10. Origin hunch (origin_mechanic): "The patterns are nested fragments of the lower pattern,
  incorporating folds of all the gears below." (H1 PROVED, 0 mismatches over 198,798 members;
  then "The nesting is exact and is not a constraint. D3 relabels the union of the dilates by
  least striker; the union is unchanged.") "None of which are ever able to cover 2, 3 because
  no higher primes are a multiple of 6, 2, or 3." (H2 PROVED; "No further use is made of it".)
  "they just cover some of its runs with theirs; what covering would strike a whole section"
  (H3: "whether the real teeth forbid it is step 8"). Scorecard: "exact: held; protection: held
  for 8e at 17, 29, 37..53; no instance for 8".
- E11. Pad cap, the owner's prediction (O-M1): "a uniform cap on L_pad of the shape of the bare
  cap - a residue obstruction on the padded alternation". FT: E1 gives the uniform cap <= 8 by
  gears 5 and 7 on words over {a, b, q'}; "Every padded word on record to m47 is in this
  class"; other half: "No residue argument caps the skip half"; "the record's growth rate in
  gear units ... (ROOT)".
- E12. Period scale (reframing of 2026-09-06): "the machine {5..q} opens exactly prod(g-2) twin
  slots per period P and ... a twin is exactly one of those openings that also survives the
  primes above q. The window is dropped; the whole period is the arena." Two machines on the
  same track (bottom, top). "the top machine has a doubly occupied placement for every q":
  equivalence proved; measured 3, 9, 26, 78, 268; recorded "the conjecture itself, in its
  weakest useful form"; "the reframing is confirmed and it does not open a route, and the
  clutch is the part worth keeping".
- E13. Phase zero (2026-09-07): "the proof space is the valves' domain (Q, Q^2] with the
  manifold's and the valves' laws on the raw line; no descent to the engine's coordinate."
  (O1) phase zero as the distinguishing property: "HELD in the form saturation"; (O2) "The
  split is elsewhere: semigroup versus saturated ... what phase zero adds is that the struck
  set of g is g Z, an ideal"; (O3) "HELD for X = saturation (divisor closure), and X alone does
  not force a pure pair: the twin-gear sieve is saturated with 0 pure pairs and 880,214 extra
  gears; X + the cut is the manifold's definition: ROOT".
- E14. The boxing (2026-09-13): "the window statement alone suffices. If for every prime q the
  window (q, q^2] holds a twin, then twins are infinite ... No layers, cycles or lookahead are
  needed." Adopted as the frame (proof_skeleton_2026-09-11 Part V).
- E15. Range line: the rule of 2026-09-26, "only statements holding for every machine size
  count"; the tier framing of c.xxv withdrawn by the owner 2026-09-23; "the owner flags window
  reductions as [locating]"; one item left "whether it counts is the owner's decision" (the
  existence clause at every non-top U- prime, proved only by a counting argument; no decision
  recorded; "Also missing: a residue-level (non-counting) argument for any gear").
- E16. "'nothing here bounds it' is a brick, not a verdict" (C1) was followed through in
  monotone_functional.md: the three named functionals run; "collapses onto the three
  statements, as pre-registered"; one survivor Phi = B_{L+1}, "not a route on its own"; gate
  item 2 "passes with margin 16", gate item 1 "stays open".

(Section d of lanes 17 to 51 not yet compiled here.)
