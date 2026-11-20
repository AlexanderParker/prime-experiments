# research/proof/anchor_cycles.md

## Objects

- D05.a.1 **Column** (L9): "Column k = the pair (6k-1, 6k+1). Gear g >= 5 strikes k iff k = +-u_g (mod g), 6u_g = g -+ 1."
- D05.a.2 **Anchor 30, cycle** (L10-11): "Anchor 30 = {2,3,5}: cycle j = the numbers 30j+11, 13, 17, 19, 29, 31 = the three twin slots at columns 5j+2, 5j+3, 5j+5; anchor-open columns are k mod 5 in {0,2,3}." Frames (L154-155): "the columns 5j+1, 5j+4 are the anchor's own kills (k = +-1 mod 5, gear 5's teeth)."
- D05.a.3 **Machine, opening, record** (L11-13): "Machine M = {5..q}. Opening = a column no gear strikes. F(M) = the record in the max-gap convention (distance between consecutive openings; blocked count F_bc = F - 1)."
- D05.a.5 **H_1(M), wall** (L38-40): "H_1(M) = the longest run of consecutive cycles with at most one open slot (\"wall-free run\"; a cycle with two or more open slots is a wall that no single gear >= 11 can kill, since such a gear kills at most one number per cycle)."
- D05.a.6 **Period in cycles** (L155-157): "The period of {5..q} is P = 5 x prod_{7<=g<=q} g columns = prod g cycles: 7, 77, 1001, 17017, 323323, 7436429, 215656441, 6685349671 cycles at {5,7} .. {5..31}."
- D05.a.7 **Kill residues R_g, S_{g,t}** (L164-171): "Gear g kills the number 30j + e iff ... j = -e x 30^{-1} (mod g). Hence, with E = {11, 13, 17, 19, 29, 31}, R_g = { -e x 30^{-1} mod g : e in E } (six residues; five for g = 7), per slot S_{g,t} = -30^{-1} x {e_t, e_t + 2} with e_t = 11, 17, 29".
- D05.a.8 **Gear-7 double** (L108-109, L176-178): "gear 7 is the one gear that double-kills, at j = 2 mod 7 (77 = 7x11 and 91 = 7x13 in cycle 2)".
- D05.a.9 **Glue kill** (L293, L324-325): "the dead-cycle record of M + q' is a run of M-dead cycles glued by one-open cycles whose single open slot sits on a tooth of q'".
- D05.a.10 **Open-multiplier list** of a gear for its class mod 30 (L291-292): "gear 29's open-multiplier list for its class (-1: m = 1, 11, 13, 17, 19, 29; the wrap 29 -> 31 is the delta = 2 step ...)"; literal = multiplier step 2 or 4, padded = step 6 (L117-118, L361-363).
- D05.a.11 **Record-gap phase** (L338-339): the start column `x mod 5` of a record gap; "x = 0, 2, 3 (mod 5) AND x + F = 0, 2, 3 (mod 5)".

## Laws, each with its status

- D05.b.1 **Cycle sandwich** (L185-187): "For every machine M containing gear 5, F_c(M) = floor( (F(M) - 2) / 5 )." Status: "theorem, elementary" (L185), written proof L189-206; "Checked exactly (sandwich_check.txt sections 1-2): every record gap of every machine {5,7} .. {5..31} holds exactly the phase count above, every record gap's mirror is a record gap, and F_c equals the formula at all eight machines" (L206-208). No kernel name.
- D05.b.2 **Increment corollary** (L209-212): "F_c(M+q') - F_c(M) <= (F(M+q') - F(M) + 3)/5 + 1 in general and = floor((F'-2)/5) - floor((F-2)/5) exactly; ... any c < 1/5 with F_c' <= F_c + c q' at a rung is the statement F' - F <= 5c q' + 6 at that rung, i.e. the budget with slack." Proved (from the sandwich).
- D05.b.3 **Record-gap phase law N1** (L338-342): "F = 1 (mod 5) forces slot 11|13 (x = 2), F = 4 forces slot 17|19 (x = 3), F = 2 allows {0, 3} and F = 3 allows {0, 2} as mirror pairs, F = 0 allows all three." Status: proved "(same argument)" (L385); "Observed exactly (Table 1)" (L342).
- D05.b.4 **Whole cycles inside a record gap by start phase** (L193-195, L239): "floor((F-1)/5), floor((F-4)/5), floor((F-3)/5) for x = 0, 2, 3 (mod 5)". Proved; exact at eight machines (L237-239).
- D05.b.5 **Class-free closed form of the kill residues** (L164-175, K2 L365-368): "the class fixes only WHICH multiplier m lands on WHICH offset e; the residue set is class-free." Status: derived; "0 mismatches at the 300 primes 7..2000" (L173-174).
- D05.b.6 **One kill per cycle for gears >= 11** (L181-183): "For g >= 11 the six residues are distinct (two offsets e, e' share a residue iff g | e - e', and |e - e'| <= 20), so a gear >= 11 kills at most one number per cycle; gear 7 kills two in cycles j = 2 mod 7 and one in j = 1, 3, 4, 5 mod 7." Proved (L385-386); checked "sandwich_check section 7" (L119-120).
"the column chain law (kernel, AnchorChain.chain_law) says consecutive kills in a chain have column difference 0 or +-2u' (mod q')"; "the admissible cycle spacings j_2 - j_1 (mod q') are (E - E) x 30^{-1}: ... 21 residues of q' for q' >= 23 and every residue for q' = 11, 13, 17, 19."
- D05.b.8 **No dead run wraps** (L161-162): "Column 0 (the pair (-1, 1)) is slot 29|31 of cycle P_c - 1 and is open at every machine, so no dead run wraps around the period."
- D05.b.9 **Table 1, exact full periods** (L227-235), measured exactly at {5,7} .. {5..31}: F = 5, 7, 11, 18, 25, 34, 43, 58; F_c = 0, 1, 1, 3, 4, 6, 8, 11; H_1 = 1, 4, 6, 8, 17, 35, 48, 61; dead density "exact to the cycle at every machine" against CRT inclusion-exclusion (L224-225).
- D05.b.12 **Glue-kill distances at the record** (L123-128): "all 79 consecutive-kill column distances in {+2u', -2u'} and none padded"; "(iii) CONFIRMED (79/79 identities); multiplier differences are 2 (for +2u') and 4 (for -2u') only, and the two alternate (T3)." Measured at rungs +11 .. +29, 0 exceptions.
- D05.b.13 **Three-gear structure** (L355-356): "A dead cycle needs kills from three distinct gears unless j = 2 mod 7, where two suffice; at the {5..29} record 3, 4, 5 gears per cycle." Follows from D05.b.6; counts at record L299, L311.
- D05.b.15 **Coarse-graining loss** (L144-146): "(i) F_c = c pins F to 5c+2 .. 5c+6 (five values, not ten); (ii) 21 residues of q' for q' >= 23, and ALL residues for q' = 11, 13, 17, 19".

## Regularities whose mechanism is open

- D05.c.2 (L296-298, L327) No padded glue kill at any record: "a kill at the next open multiplier but one (delta = 6, padded, 29 columns) would need an old gap of 29 columns inside the run, and F({5..23}) = 34 permits it in principle but no such configuration is realised at the record"; "never a skipped entry (padded)". 79/79 literal (L124-125). mechanism: open for the absence.
- D05.c.3 (L76-77, L13-14) "the column increment is <= q' on every rung of the record" -- the budget inequality, stated as "a target, never a law". 13 rungs, 0 exceptions (Table 2), mechanism: open.
- D05.c.4 (L287-288) At the {5..29} record: "each live cycle has exactly ONE open slot, both times the slot 29|31." Observed; mechanism: open for the slot.
- D05.c.5 (L291-293, L305-307, L315, L325-327) Glue kills are "CONSECUTIVE entries of gear 29's open-multiplier list"; "again consecutive entries of the gear's list"; "consecutive in the class -11 list". Filed as K1 = chain law / T3 in multiplier coordinates (L360-363); the "never a skipped entry" half is D05.c.2.
- D05.c.6 (L269) "the ratio grows (H_1/F_c = 4, 6, 2.7, 4.3, 5.8, 6.0, 5.5)". Measured; mechanism: open.

## Construction arguments

- D05.g.1 Wall (L39-40): "a cycle with two or more open slots is a wall that no single gear >= 11 can kill, since such a gear kills at most one number per cycle".
- D05.g.2 One kill per cycle, three gears (L107-110): "q' kills exactly one slot in every cycle it touches (theorem for q' >= 11: two multiples of q' in one 30-number cycle would be <= 20 apart) ... from 11 on every dead cycle has at least three distinct killing gears."
- D05.g.3 Sandwich (L189-191): "A run of c dead cycles j_0 .. j_0+c-1 blocks the columns 5j_0+2 .. 5j_0+5c; the columns 5j_0+1 and 5j_0+5c+1 are 1 mod 5, blocked by gear 5; so the openings on either side are at most 5j_0 and at least 5j_0+5c+2". Completed (L205-206).
- D05.g.4 Mirror (L201-205): "the opening set is symmetric because the teeth are +-u_g, and 5 | P ... every record gap starting at phase 3 (f = 2) or 2 (f = 3) has a mirror record gap starting at phase 0". Completed inside the sandwich proof.
- D05.g.5 What forces the glue (L294-298): "What forces it: the kills must lie on the two teeth alternately at column distance 2u' = 10 (chain law, kernel) and every cycle between them must already be dead under {5..23} ...; a kill at the next open multiplier but one (delta = 6, padded, 29 columns) would need an old gap of 29 columns inside the run, and F({5..23}) = 34 permits it in principle but no such configuration is realised at the record."
- D05.g.6 Phase law (L338-342): start column forced by `F mod 5` because both ends are openings in `{0,2,3} mod 5`.
- D05.g.7 Class-free residues (L174-175, L367-368): "the class fixes only WHICH multiplier m lands on WHICH offset e; the residue set is class-free" ... "which is why no class effect on the increment exists (Table 2)." Completed as stated.
Restated differently at L404-405: "the glue kills ARE consecutive hits (delta = 2 or 4) but a record run holds several of them plus the M-dead cycles between." Stops there (D3).
- D05.g.9 No wrap (L161-162): "Column 0 ... is open at every machine, so no dead run wraps around the period." Completed as stated.
- D05.g.10 What repeats (L324-330): "the dead-cycle record of M + q' is a run of M-dead cycles glued by one-open cycles whose single open slot sits on a tooth of q'; the glue kills are consecutive entries of q''s open-multiplier list ..., never a skipped entry (padded)". Stated from the records at {5..11} .. {5..29};

## The owner's words

No statement in this document is attributed to the owner. Quoted phrases whose source the document does not name:

## Open leads

- D05.f.2 (L296-298) Padded glue kill "permits it in principle but no such configuration is realised at the record". Not picked up.
- D05.f.3 (L100-102) "With 13 rungs the class means are not distinguishable"; "CONFIRMED as far as 13 rungs can test it".
- D05.f.4 (L7) "Nothing here is committed."
- D05.f.5 (L393-394) "N1 and N2 kept as exact position/identity facts" -- no further use stated.
