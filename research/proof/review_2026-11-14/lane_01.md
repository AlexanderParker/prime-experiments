# Lane 01 reader report (review 2026-11-14)

READ STATUS: finished. Every line of the lane 01 list (research/proof/review_2026-11-14/lists/lane_01.txt) is covered by this file. Nothing in the list is left unread.

Files and line ranges covered, in list order:

1. docs/proof-search/human.md, lines 1-193 (whole file)
2. docs/ideas-from-the-session.md, lines 1-168 (whole file)
3. docs/handover.md, lines 1-1004 (whole file)
4. .claude/skills/fields-explorer/SKILL.md, lines 1-96 (whole file)
5. .claude/skills/theory-tree/SKILL.md, lines 1-282 (whole file)
6. README.md, lines 1-709 (whole file)
7. research/proof/fields.md, lines 1-767 (whole file)
8. research/proof/fields_closed_forms.md, lines 1-105 (whole file)

Who read what. Sections 1 to 6 were written by an earlier reader of this lane, who was cut off by an outage after section 6; each of those section headings states whole-file coverage and the sections are left as that reader wrote them. Sections 7 and 8 were written by the resuming reader, who first read sections 1 to 6 of this file in full, then read documents 7 and 8 completely, every line, in the listed order, and did not re-read documents 1 to 6. No file outside the list was opened, apart from the list itself and this output file. Not read, by instruction: research/proof/fresh_eyes_2026-11-14.md, node R5.f.xxxv.c.xl and the 2026-11-14 log line of research/proof/theory_tree.md, and anything under research/stack/r9/.

Item counts (lettered items as listed in each section; under e, sections 4 and 5 list rules about closings, not closings of a line):

| document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1 human.md | 27 | 37 | 11 | 3 | 15 | 13 | 9 |
| 2 ideas-from-the-session.md | 18 | 21 | 9 | 0 | 15 | 8 | 8 |
| 3 handover.md | 44 | 48 | 15 | 17 | 36 | 22 | 24 |
| 4 fields-explorer SKILL.md | 15 | 3 | 1 | 4 | 3 | 2 | 3 |
| 5 theory-tree SKILL.md | 20 | 0 | 0 | 6 | 10 | 1 | 5 |
| 6 README.md | 52 | 52 | 14 | 13 | 15 | 17 | 23 |
| 7 fields.md | 31 | 36 | 7 | 10 | 19 | 11 | 18 |
| 8 fields_closed_forms.md | 12 | 15 | 1 | 0 | 5 | 5 | 7 |
| total | 219 | 212 | 58 | 53 | 118 | 79 | 97 |

Item numbering: every item is tagged letter.number inside its document section (a.1, b.1, ...).
Line numbers are 1-indexed lines of the source file named in the section heading.
Classification codes under e (CLOSINGS): (i) refuting instance in the repo's own data, quoted;
(ii) proved impossible inside the repo, cited; (iii) closed by a label (an outside name or "this is
the conjecture") with no refuting instance; (iv) closed as "a count"; (v) dropped without a reason.
Where the document's stated reason fits none of the five, the stated reason is quoted and the
class is written as "stated reason only".

---

## 1. docs/proof-search/human.md (lines 1-193, whole file)

### a. OBJECTS

- a.1 The machine (L11-12): "one gear per prime, each gear stamping the number line on a fixed schedule; a twin prime pair is a slot every gear misses."
- a.2 The window (L14-15): "the range where an unstamped slot is certified to be a twin (below the square of the next prime)."
- a.3 ENGINE (L22-23): "the primes up to q. It is the part we understand in depth: its pattern repeats every q# columns, and inside the window the gaps are the engine's alone."
- a.4 MANIFOLD (L24-27): "the primes between q and q#, studied as a machine of its own on the raw line with its own laws." Two regions: "the smooth zone [1, Q], where a pair is open only if both members are made of the engine's primes, and the quiet zone (Q, Q^2], where every open number is a smooth cofactor times at most one manifold prime."
- a.5 VALVES (L28-30): "the engine acting inside the manifold's open set. In the quiet zone every open number is s x P, air (a smooth cofactor s) times fuel (a manifold prime P); each family (s, s') of cofactors is one valve, and a charge s x P burns when the engine strikes its air."
- a.6 Pure charge (L31): "family (1, 1), has no air and never burns: it is the twin primes."
- a.7 EXHAUST (L32-34): "every tier above the manifold. On the window above any cut it does nothing new: every strike of an exhaust gear there is a home strike (the gear striking its own prime) or an echo of a lower gear's strike."
- a.8 Older names (L36-37): "motor for the engine, wheels or top machine for the manifold, clutch for the valves, and tower or third machine for the exhaust. The Lean namespace stays TopMachine."
- a.9 d_0 and W (L46-48): "the gap up to the first twin above q"; the one statement "d_0 <= W, the first twin above q lies below q'^2."
- a.10 The ladder / records F(M) and the budget inequality (L51-53): "The records F(M) = 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at q = 7..59"; "the budget inequality F(M+q') <= F(M) + q'".
- a.11 Gap-spectrum recursion (L53-55): "The way one machine's gap spectrum becomes the next machine's is a closed-form recursion".
- a.12 Domino (L59-61): "On the raw line a manifold gear's teeth sit at 0 and -2, so a strike never comes alone: its partner is exactly 2 away".
- a.13 Loaded record rule (L63-65): "F_top = max{L : the cheapest phasing of the gears <= L + 1 costs at most as many dominoes as there are gears above L + 1}".
- a.14 Gap census law (L66-67): "the exact count of consecutive open pairs at each distance as an inclusion-exclusion product".
- a.15 Cover polynomial (L68-70): "which gives every universal census coefficient, the moment vanishing, the eight published record multiplicities (8 of 8) and the gap-3 = gap-5 identity in a line each".
- a.16 Next-opening closed form (L70-71): "the next open pair after x is x + mex{(-x) mod g, (-x - 2) mod g}".
- a.17 Families (s, s') (L77): "the zone decomposes into families (s, s') whose counts do not depend on q".
- a.18 The stack (L88-90): "tier 1 the engine, tier 2 the manifold, tier k + 1 the primes in (cut_{k-1}, cut_k] with cut_k tier k's period."
- a.19 The cap (L91-93): "on (C, C^2] every strike by a gear above C is a home strike or an echo, so a pair left open by the primes up to C is a twin prime, on every window".
- a.20 CutMono (L93-94): "the cuts increase, unconditional for every prime q >= 5".
- a.21 Back pressure (L101-102): "Back pressure, the manifold's strikes, is a separate object from these non-echo exhaust strikes."
- a.22 The wall's three faces (L105-115): "(A) Counting", "(D) Transfer", "(O) Order".
- a.23 Island witness (L109-110): "an open offset 12 mod 35 past q^2".
- a.24 Adversarial ladder (L117-118): "the exact adversarial ladder A(K) = 2, 5, 7, 16, 22, 28 at K = 1..6".
- a.25 The hybrid, the first valve step (L121-126): "a scratch lane with clean context defines interface objects from the three definitions alone; a review lane sorts the 36 refiled interaction facts, the wall, theorem (E), the conjugacy and the family decomposition into interface objects, flagging every fact measured in the engine's coordinate; then reconcile."
- a.26 The gate (L120-121, L149): "the objects ledger is the gate"; "The gate (objects_ledger.md)".
- a.27 Knocking / gluability anomaly (L163-164): "the real teeth gluing about 2.4 times more than the counterfactual family at matched cells."

### b. EXACT LAWS

- b.1 The conjecture as a machine statement (L12-15). Status: "The Lean kernel has checked that the conjecture is exactly this: for every machine, an unstamped slot lands inside its window".
- b.2 Theorem (E) (L41-43). Status: "proved". "a column above q is blocked by the engine iff it is blocked by the gears up to the square root of its own number, so the effective engine at every column is exact."
- b.3 Blocked-run start law (L43-44). Status: "measured with no exception: no blocked run of length L begins before 3.25 L (1.25 L proved from the certified ladder)".
- b.4 Longest blocked run (L44-46). Status: measured with no exception (same sentence): "from q = 1427 the longest blocked run of the whole prefix is the run from column 1, the gap up to the first twin above q, about q/6 long against a window of q^2/6."
- b.5 d_0 <= W (L48-49). Status: measured. "Measured to level 33,317, d_0 sits inside the window by a factor of 10 to 58."
- b.6 Records F(M) at q = 7..59 (L51-52). Status: "are exact".
- b.7 Budget inequality rungs (L52-53). Status: "eleven rungs of the budget inequality F(M+q') <= F(M) + q' are certified, the 31 -> 37 rung in the kernel (385 case modules)."
- b.8 Gap-spectrum recursion (L53-57). Status: "(proved), and run as an instrument it reproduces F(37) = 88 and F(41) = 91 from machine 23's period alone, every check exact; m41 has 8.5 trillion gaps and its record is one of 3,052 fourfold fusions among them. Budget slack along the extended ladder: 14, 20, 16, 7, 38."
- b.9 Domino partner (L60-61). Status: "(kernel, no hypothesis)".
- b.10 No gap of exactly 4 (L61). Status: listed under the heading "ITS LAWS ARE PROVED AND IN THE KERNEL" (L59): "no gap of exactly 4 between open pairs, ever".
- b.11 Parity law (L62-63). Status: "(kernel, as an equality)". "when every gear exceeds 2m + 1 the record is 2m - (m mod 2), decided by the gear COUNT and not the gears' sizes".
- b.12 Loaded record rule (L63-66). Status: "proved both ways, 0 mismatches on 6,659 gear sets, in the kernel with coprimality as the only hypothesis".
- b.13 Gap census law (L66-68). Status: "in the kernel with gears positive and coprime only".
- b.14 Cover polynomial consequences (L68-70). Status: stated under the proved-and-kernel heading; "the eight published record multiplicities (8 of 8)". The moment vanishing is listed at L152 as still to go "into the kernel".
- b.15 Next-opening closed form (L70-72). Status: "exact whenever F_top < q' (kernel for gears above 2m)".
- b.16 Quiet-zone rule (L75-76). Status: measured, "holds on all of [1, Q^2] with 0 exceptions in 45 machines".
- b.17 Family counts independent of q (L76-78). Status: measured: "1,510 families at q = 5, Q = 10^4; family (1, 1) = pi_2(10^8) - pi_2(10^4) = 440,107 exactly".
- b.18 Quiet-zone record at Q = 10^5 (L78-80). Status: measured (overnight census on [1, 10^10]): "the same quiet-zone record at the same place for the engines q = 5, 7, 11, 13: 924 after 187,907, and 187,907 and 188,831 are consecutive lower twins."
- b.19 Family (1, 1) identical across engines (L82-83). Status: measured: "27,411,455 at Q = 10^5; 203,707,420 at Q = 3 x 10^5".
- b.20 The one pure-air pair (L83-85). Status: measured: "850,500 = 2^2 3^5 5^3 7 is open for the engine {2..7} and splits the twin gap 1,452 into 151 + 1,301."
- b.21 Tier spans (L90-91). Status: "In the kernel: every gear of tier k + 2 spans tier k and strikes at most two positions per stride while the lower pattern repeats in full".
- b.22 The cap (L91-93). Status: in the kernel (same sentence as b.21).
- b.23 CutMono (L93-95). Status: in the kernel; "unconditional for every prime q >= 5 (cut_{k+1} > 4 cut_k by a halving induction on Bertrand; false at q = 2, 3, 4, and the kernel says exactly why)."
- b.24 Tier 3 obeys the manifold's laws (L95-96). Status: "Measured once (exhaust_1.md): ... on 18,095,756 residues with 0 exceptions".
- b.25 Exhaust incidences home or echo (L96-98). Status: measured: "on the windows (30, 900] and (210, 44,100] all 57,344 exhaust incidences are home or echo, and every open pair receives exactly 2.000 exhaust strikes, both home".
- b.26 First non-home non-echo exhaust strike (L98-99). Status: measured: "comes at exactly p_1^2 (961 = 31^2 at 30^2 + 61; 44,521 = 211^2 at 210^2 + 421)".
- b.27 Exhaust share by decade (L99-101). Status: measured: "its share 0.0%, then 36.9, 62.8, 75.0, 82.0, 86.6% by decade at q = 5".
- b.28 Face (A) (L106-109). Status: stated: "a dimension-two sieve, which cannot reach the window (limit 4.27, window at s = 2)".
- b.29 Face (D) (L109-113). Status: measured: island witness "0 exceptions to 200,000"; "failure rate 0.9984 +- 0.0033 for real, locally-square and random"; "10^54 covers against a class density of 10^-30".
- b.30 Face (O) (L113-115). Status: measured: "block size 1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12".
- b.31 Adversarial side (L116-118). Status: "The first proofs on the adversarial side stand: no ten or fewer primes with fixed-separation pairs can block the next prime's window (docs/proofs/20), and the exact adversarial ladder A(K) = 2, 5, 7, 16, 22, 28 at K = 1..6 by reasoning, exact to K = 12."
- b.32 Family (1, 1) and the split (L127-129). Status: stated as "already visible": "the split cannot touch family (1, 1)"; "the count of that family is the twin-prime count, unchanged by q."
- b.33 Kernel counts (L133). Status: "counted 2026-09-07 by declaration keywords": "310 declarations in 7 files"; "307 files and about 24,900 declarations"; "the CaseCert37 root 422 files and about 71,000 generated declarations, excluded from the default build. Zero sorries throughout, standard axioms."
- b.34 Record over window (L135-136). Status: measured: "F/W = 0.25, flat to q = 53".
- b.35 Walk from q^2 (L136-137). Status: measured: "lands on a twin within 2 to 79 columns at every prime to 100,003".
- b.36 Manifold-and-exhaust library (L139-143). Status: kernel: "310 declarations across seven files (TopMachine, TopMachineWheel, TopMachineCrt, TopMachineWalk, MachineStack, TopMachineRecord, TopMachineCensus), zero sorries, no native_decide, standard axioms; build green at 2,248 jobs."
- b.37 Written proofs and registers (L146-148). Status: "Written proofs: 23 (docs/proofs/01-23)"; "Laws registered with permanent numbers: W1-W85 and X1-X8, with W86-W93 landing".

### c. UNEXPLAINED REGULARITIES

- c.1 (L43-44) "no blocked run of length L begins before 3.25 L" measured with no exception; only "1.25 L proved from the certified ladder". No mechanism given for 3.25.
- c.2 (L44-46) "from q = 1427 the longest blocked run of the whole prefix is the run from column 1". Measured with no exception; no mechanism given.
- c.3 (L48-49) "d_0 sits inside the window by a factor of 10 to 58", measured to level 33,317.
- c.4 (L135-136) "the record is a quarter of the window at every computed engine (F/W = 0.25, flat to q = 53)".
- c.5 (L136-137) "the walk from q^2 lands on a twin within 2 to 79 columns at every prime to 100,003".
- c.6 (L109-110) the island witness "an open offset 12 mod 35 past q^2, 0 exceptions to 200,000"; L138 "the island witness has growing room".
- c.7 (L163-164) "Knocking: the one unexplained symptom is the gluability anomaly, the real teeth gluing about 2.4 times more than the counterfactual family at matched cells. No timing cause on record."
- c.8 (L113-115) block size "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12": the sequence is given, no mechanism for it.
- c.9 (L95-96) tier 3 obeying the manifold's laws "on 18,095,756 residues with 0 exceptions", "Measured once".
- c.10 (L97-99) "every open pair receives exactly 2.000 exhaust strikes, both home" and the first other strike "at exactly p_1^2"; stated as measurements next to the kernel cap (L91-93), no separate mechanism sentence.
- c.11 (L57) "Budget slack along the extended ladder: 14, 20, 16, 7, 38": listed, no mechanism.

### d. OWNER'S WORDS

- d.1 (L19-20) "the owner's line engine -> valves -> manifold -> exhaust". Followed through: "since 6 September they have one name each" (L19); the whole document is written in those four words; older names retired at L36-37.
- d.2 (L120-121) "The owner's rule: no valve work until the engine, the manifold and the exhaust are fully understood, and the objects ledger is the gate." Followed through: heading "THE VALVES ARE NOT YET OPENED, BY RULE" (L120); gate status at L149-156 is "ENGINE not yet", "MANIFOLD yes on paper", "EXHAUST: ... no open structural item". What happened: valves not opened as of this snapshot.
- d.3 (L15-17) The proof shape, not attributed to the owner inside this document: "a known object we can point at and say "this is always in the window, because the machine works this way, and nothing the machine does can prevent it"". Status in this document: stated as "The proof we want"; no such object is named.

### e. CLOSINGS

- e.1 (L72-73) "The wall's face D, transfer, was never about the manifold: its laws hold for every gear set." Class: stated reason only (reassignment of a face; reason given is that the manifold laws hold for every gear set).
- e.2 (L106-109) Face (A) Counting: "a proof that uses only how many positions each prime blocks is a dimension-two sieve, which cannot reach the window (limit 4.27, window at s = 2); the covering-systems method applies to the machine but collapses on an interval for the same reason." Class: (iii) label ("dimension-two sieve", with the outside limit 4.27), and (iv) in that the line closed is the counting line.
- e.3 (L109-113) Face (D) Transfer: "turning rare into never needs equidistribution beyond any theorem: 10^54 covers against a class density of 10^-30." Class: (iii) label ("equidistribution beyond any theorem"); the supporting figure in the repo's data is "failure rate 0.9984 +- 0.0033 for real, locally-square and random".
- e.4 (L113-115) Face (O) Order: "the interaction between gears needed to cut coverage below the window grows with the number of gears (block size 1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12), so no fixed-order law reaches all machines." Class: (i) repo data quoted (the block-size sequence).
- e.5 (L115-116) "Position facts (corridors, locks, pinning) never see length." Class: (v) no reason given in this document.
- e.6 (L157-158) "the real teeth are typical in every symmetry, spacing and squareness measure". Class: (i) by the figure at L111-112; listed under "Refuted and worth knowing".
- e.7 (L158) "coherence of spacings is a liability". Class: (v) no instance or reason in this document.
- e.8 (L158-159) "twin gears are the cheapest small gears, so de-twinning LOWERS the record". Class: stated reason only (no instance quoted here).
- e.9 (L159) "the flank brick is the pair statement itself". Class: (iii) "this is the conjecture" form.
- e.10 (L159-160) "no bounded-order interaction law exists". Class: (i) via L113-115 block sizes.
- e.11 (L160) "the sum rule cannot force depletion". Class: (v) no reason in this document.
- e.12 (L160-161) "the one-block covering inequality is trivial". Class: (v) no reason in this document.
- e.13 (L161) "the pinned letter's lower half fails at 37 -> 41". Class: (i) refuting instance named (37 -> 41).
- e.14 (L161-162) "the manifold never saturates (its smooth-zone record is linear in the largest gear)". Class: stated reason only.
- e.15 (L120) Valves: "NOT YET OPENED, BY RULE". Not a closing of one of the five kinds: parked by the owner's rule (see d.2).

### f. LOOSE ENDS

- f.1 (L44) 3.25 L measured, 1.25 L proved: the gap between the two is not picked up in this document.
- f.2 (L121-126) The hybrid first valve step (scratch lane, review lane, reconcile) is "fixed" and not started.
- f.3 (L127-129) "Any valve law must explain why (1, 1) is never empty in (Q, Q^2]".
- f.4 (L149-151) Gate, ENGINE "not yet, three structural items (L(M) bounded; the chain statement at depths 3 and 4 on the band [15, 36]; a monotone functional of the merge closure, one lane running on it now)."
- f.5 (L151-153) MANIFOLD: "what remains is non-structural (the moment vanishing into the kernel, W-numbers for document 7, prior art for W86-W93)."
- f.6 (L153-156) EXHAUST: "what remains is prior art for X10 and X13, the crossover height of the regime law (needs an upper bound on a prime gap, a known theorem), and the range form of the redundancy lemma into the kernel."
- f.7 (L163-164) Gluability anomaly: "No timing cause on record."
- f.8 (L165-166) "Open: the one statement, in any of its three faces. Nothing measured says which face gives way first."
- f.9 (L170-172) "The valves' first law has to be about why the pure charge never runs out over (Q, Q^2]".
- f.10 (L173-174) "The engine's last structural item that has never been run: a monotone or contracting functional of the merge closure, whose extremes are the records. A lane is on it." No result in this document.
- f.11 (L175-176) "The crossover height of the exhaust's regime law is the one place on the whole ledger where the missing instrument is a known theorem, not the conjecture."
- f.12 (L143-145) "The engine's own kernel corpus ... is separate and larger; no single total is on record for it." (L133 gives counts by declaration keyword.)
- f.13 (L147-148) "W86-W93 landing".

### g. CONSTRUCTION ARGUMENTS

- g.1 (L41-48) Because the effective engine at every column is exact (Theorem E) and no blocked run of length L begins before 3.25 L, "the window can only be emptied from the bottom, and the whole conjecture inside the window is one statement: d_0 <= W". Stopped at L48-49: d_0 <= W is "Measured to level 33,317", not proved.
- g.2 (L59-63) "a manifold gear's teeth sit at 0 and -2, so a strike never comes alone: its partner is exactly 2 away ... From that: no gap of exactly 4 between open pairs, ever; the parity law ... decided by the gear COUNT and not the gears' sizes". Stopped at L72-73: "The wall's face D, transfer, was never about the manifold: its laws hold for every gear set."
- g.3 (L31, L81-82, L127-129) "The pure charge, family (1, 1), has no air and never burns"; "the engine cannot touch it"; "the split cannot touch family (1, 1)". Stopped at L127-129: "Any valve law must explain why (1, 1) is never empty in (Q, Q^2], and the count of that family is the twin-prime count, unchanged by q."
- g.4 (L32-34, L91-93) The exhaust "does nothing new" on the window above any cut: "every strike by a gear above C is a home strike or an echo, so a pair left open by the primes up to C is a twin prime, on every window". Stopped at L102-103: "The exhaust's own record is the root: its bottom stratum is family (1, 1), the twin primes above its top gear."
- g.5 (L106-108) "a proof that uses only how many positions each prime blocks ... cannot reach the window". Stopped there (face A).
- g.6 (L113-115) "The interaction between gears needed to cut coverage below the window grows with the number of gears ..., so no fixed-order law reaches all machines." Stopped there (face O).
- g.7 (L83-86) "850,500 ... is open for the engine {2..7} and splits the twin gap 1,452 into 151 + 1,301. That is the valves picture in one number: air shortens the manifold's gap, and the engine burns it." Stopped at L120: valves not opened.
- g.8 (L158-159) "twin gears are the cheapest small gears, so de-twinning LOWERS the record". One line; nothing further.
- g.9 (L22-23) "inside the window the gaps are the engine's alone." One line; nothing further.

---

## 2. docs/ideas-from-the-session.md (lines 1-168, whole file)

### a. OBJECTS

- a.1 Hazard (L7): "h(L) = G(L)/N(L) is the hazard of the gap distribution."
- a.2 The remaining gap (L6-7): "prove min_L h(L) = h(1)".
- a.3 The gear at infinity (L9-11): "the machine as gears turning together forever, and the gear at infinity - is recorded separately in docs/gear-at-infinity.md."
- a.4 Antidictionary / minimal forbidden gap words (L19-24): "gear 5 forbids ten minimal gap words"; "The antidictionary is not finite".
- a.5 Forbidden configuration, minimal size and span (L20-21): "The exact minimal size for gear q is (q+1)/2 positions, and the minimal span grows like 1.9 q."
- a.6 Step form (L39-40): "G(L) = N(L) - N(L+1), so min_L h(L) = h(1) is exactly rho(L) <= rho(1) with rho(L) = N(L+1)/N(L)."
- a.7 Points and dominoes (L47-48): "in k-space the exposed set is exactly a disjoint union of isolated points and dominoes - nothing longer."
- a.8 The prod (q - 2k) family (L52-54): "it counts k-consecutive exposed positions".
- a.9 The spectrum (L62): "Ehat(k) = prod_q ehat_q(k t_q mod q)".
- a.10 Pair correlation (L65-66): "C(g) = sum_m E(m) E(m+g) equals P sum_k |Ehat(k)|^2 omega^{kg}".
- a.11 N(L) (L67): "N(L) = sum_{g>L} (g-L) n_g and each n_g is an alternating sum of correlations".
- a.12 Blocks and tight starts (L81-83): "h rises within each block {1,2}, {3,4,5}, {6,7,8}, ..., so the minima of h/d sit at the block starts"; "the tight starts are 1, 6, 3, 9, 21, 24 with 15, 39, 54 behind them".
- a.13 kappa (L94-95): "kappa(L) = (h(L)/d - 1)/d, for which kappa(1) = 1/(1-d) exactly".
- a.14 The two frames (L109-111): "The adjacent frame - gear 3 included, each gear blocking {o, o+1} - and the real k-space frame - gears q >= 5 only, teeth at +- 6^{-1}, gear 3 inert".
- a.15 The transform (L116-117): "Adding gear q is q copies of the old pattern, each thinned at a different phase of q, laid end to end - and each exposed point is deleted in exactly 2 of the q laps."
- a.16 Deletion-spacing lemma (L120-121): "consecutive deletions are at least q - 1 apart".
- a.17 The skeleton (L123): "F_adjacent(y) ~ C sum_{3<=q<=y} q with C measured in [0.81, 1.10]".
- a.18 The per-j recipe and c_j(L) (L87, L132-133): "c_j(L) sums over 2^L subsets".

### b. EXACT LAWS

- b.1 (L10-11) The gear-at-infinity frame: "It is not a proof, but four of its six steps are theorems".
- b.2 (L18-19) "gear 13 has a forbidden configuration of span 24." Status: correction to an earlier figure, stated as fact.
- b.3 (L19-20) "gear 5 forbids ten minimal gap words, not just 11 (11, 13, 16, 24, 31, 42, 61, 121, 151, 222); gear 7 forbids seventeen, not just 121." Status: stated as correction.
- b.4 (L33-35) Minimal size law: "gear q can force a block only in a configuration of at least (q+1)/2 positions, and that bound is attained. Equivalently, in exposure form: any (q-1)/2 positions can be simultaneously exposed to gear q." Status: "all verified and all new" (L31).
- b.5 (L36-38) "large gears force nothing new - within a box of length 16 and letters to 6, gears 29 through 47 contribute zero minimal forbidden words beyond what gears to 23 already forbid". Status: verified (L31), within the stated box.
- b.6 (L39-41) Step form: "Verified at every L up to F_h, not just the block starts, for all gear sets to y = 19."
- b.7 (L45) "The gear-5 law forbids three consecutive exposed slots." Status: "Known".
- b.8 (L47-50) Counts: "dominoes number n_1 = prod (q-4), total runs are prod (q-2) - prod (q-4), so singletons number prod (q-2) - 2 prod (q-4). Checked at {3,5,7}: 9 singletons and 3 dominoes, 15 points in 12 runs, matching A = 15 and n_1 = 3." Status: heading "(immediate corollary, exact)" (L43).
- b.9 (L62-63) "The spectrum factorises exactly ... and every beat matters - the L1 norm grows like 2.06^n (section 36b)." Status: "Known".
- b.10 (L81-85) Tight starts "the same small absolute values for every gear set, not a fixed fraction of F_h, stable from y = 13 through y = 23. The four tightest are 1, 6, 3, 9, exactly the four already proved." Status: measured ranking; four cases "already proved".
- b.11 (L88-91) Pruned recipe: "2548 contributing terms at L = 39 instead of 5.5 * 10^11 ... all of them check out from closed forms alone for y = 23 through 199."
- b.12 (L94-97) "kappa(1) = 1/(1-d) exactly"; "Measured to y = 100003 at 80-digit precision, kappa(1) -> 1 while every other kappa(L) settles above it, the smallest being kappa(6) -> 1.67, and kappa grows with L to 7.58 at L = 63."
- b.13 (L109-112) Frames: "the same problem scaled by 3, verified as F_adjacent = 3 F_k for seven gear sets."
- b.14 (L112-114) "h(1) = d/(1-d) is a grid artefact and the real minimum sits at L = 2"; the conjecture "only wants h(L) >= d, that is kappa >= 0, with measured room 0.68."
- b.15 (L117-120) "each exposed point is deleted in exactly 2 of the q laps"; the partial-sum condition "gives F(M + q) exactly from the old gap word, verified in 15 cases."
- b.16 (L120-121) Deletion-spacing lemma: "proved and tight."
- b.17 (L123-128) Skeleton: "C measured in [0.81, 1.10]"; "sum q <= (y^2+2y-3)/4 with no prime counting"; "measured ratios there are all at most 1.29, though skipping a gear reaches 1.59."
- b.18 (L133) "the number of conditions grows like F_k ~ 0.055 y^2."
- b.19 (L160-163) Per-gear usefulness: "the offsets that block position L are jointly below average at covering [0, L) only when L mod q >= q/4 ... Exact, checked over 4525 pairs (q, L) with zero exceptions."
- b.20 (L164-165) Per-gear conditional marginals: "measured directly, they rise under the conditioning rather than fall, by up to 63%".
- b.21 (L167-168) Weak negative association "fails narrowly at small L, once at y = 17 and twice each at y = 11, 13."

### c. UNEXPLAINED REGULARITIES

- c.1 (L82-84) Tight starts "1, 6, 3, 9, 21, 24 with 15, 39, 54 behind them - the same small absolute values for every gear set ... stable from y = 13 through y = 23." No mechanism given for why these values.
- c.2 (L21) "the minimal span grows like 1.9 q". No mechanism given.
- c.3 (L96-97, L101-102) "kappa(6) -> 1.67"; "it has not [drifted] through nine thousand gears." No mechanism given.
- c.4 (L123, L127-128) "C measured in [0.81, 1.10]"; increment ratios "all at most 1.29, though skipping a gear reaches 1.59." No mechanism given.
- c.5 (L36-38) gears 29 through 47 contribute zero new minimal forbidden words in the box. Stated as verified; no mechanism.
- c.6 (L39-41) rho(L) <= rho(1) "Verified at every L up to F_h ... for all gear sets to y = 19": this is the remaining gap itself, unproved.
- c.7 (L63) "the L1 norm grows like 2.06^n". No mechanism given here.
- c.8 (L167-168) weak negative association "fails narrowly ... Nearly true is not true." Three failures in total listed; no mechanism for the near-truth.
- c.9 (L114) "kappa >= 0, with measured room 0.68."

### d. OWNER'S WORDS

none (no instruction, idea or prediction is attributed to the human in this document).

### e. CLOSINGS

- e.1 (L13, L23-29) Idea 1, the gap sequence as a constrained word: "TESTED, REFUTED, but it paid out". Reasons: "The antidictionary is not finite - minimal forbidden words keep appearing at every length, still rising at the boundary of a box of length 16"; "Measured side by side the two frequency distributions are nowhere near each other and move in opposite directions with y"; "those weights are the n_j - circular in the same way section 22b was." Class: (i) repo data, plus a stated circularity.
- e.2 (L52-54) The prod (q - 2k) family: "collapses at k = 3 - it counts k-consecutive exposed positions, and there are none beyond k = 2. So that family carries exactly two pieces of information, A and n_1, and no more." Class: (ii) by the gear-5 law (L45).
- e.3 (L87) "Section 25b rejected the per-j recipe because c_j(L) sums over 2^L subsets." Reopened in the same paragraph (L88-91). Class of the original closing: (iv) a count of terms; then reopened.
- e.4 (L112-113) "h(1) = d/(1-d) is a grid artefact and the real minimum sits at L = 2". Class: stated reason only (frame scaling by 3, L109-111).
- e.5 (L151) "monotonicity of the margin in the gear set - false, the ratios peak then fall (24a)". Class: (i).
- e.6 (L152) "the universal bound h >= 1/(F_h - L) - circular, presupposes F_h (22b)". Class: stated reason only (circular).
- e.7 (L153) "log-concavity of N - false, fails at L = 3 (27a)". Class: (i).
- e.8 (L154) "tail-fraction bounds from N(L) <= N(1) - (L-1)G(L) - too crude from L = 6 (27b)". Class: (i).
- e.9 (L155) "the per-j recipe beyond small j - does not scale (25b)". Class: stated reason only (scaling); see e.3.
- e.10 (L156-157) "any argument resting only on "gaps are multiples of 3 and at least 3" - the multiset {3,3,15} satisfies both and violates the claim (27c)". Class: (i), instance quoted.
- e.11 (L158-159) "a finite automaton over the gap word, whether via a finite antidictionary or via transfer-matrix letter statistics - both fail, section 5 of forbidden-configurations.md". Class: (i) by e.1.
- e.12 (L160-163) "a per-gear usefulness argument for the step form ... Exact, checked over 4525 pairs (q, L) with zero exceptions. Any proof has to treat the gears jointly". Class: (i).
- e.13 (L164-166) "per-gear conditional marginals - measured directly, they rise under the conditioning rather than fall, by up to 63%, so gear exhaustion is not the mechanism". Class: (i).
- e.14 (L167-168) "weak negative association, h(L) >= prod (1 - marginal_q) - fails narrowly at small L, once at y = 17 and twice each at y = 11, 13. Nearly true is not true." Class: (i), instances named.
- e.15 (L130-145) Idea 4b "The old framing of idea 4": superseded by idea 4 as built (L104-107). Class: stated reason only (replaced).

### f. LOOSE ENDS

- f.1 (L6-7) "The remaining gap throughout is section 26c ...: prove min_L h(L) = h(1)". Not closed in this document.
- f.2 (L56-58) Idea 2 "Use": "The gap distribution is the distribution of spacings between these objects, which is a one-dimensional arrangement problem with two object types." Nothing follows.
- f.3 (L60-77) Idea 3, the frequency route: "Falsifies quickly. Write n_3 and n_4 as spectral sums and check they reproduce the verified closed forms." No result recorded in this document.
- f.4 (L99-100) "the target is a uniform lower bound, not an exact minimisation: kappa(L) >= 1.1 for L >= 3 closes the whole thing for every y >= 13". Not proved here.
- f.5 (L125-126) "the requirement F_k <= (y^2-y)/6 then follows from any proved C <= 1.8 for y >= 29". The constant is measured, not proved.
- f.6 (L127-128) "skipping a gear reaches 1.59": noted, not followed.
- f.7 (L163) "Any proof has to treat the gears jointly." No joint treatment follows in this document.
- f.8 (L143-145) "If the merge rule depends on more than the gap distribution - for instance on the joint distribution of consecutive gaps - the recursion does not close, though the word structure of idea 1 might then supply the missing state."

### g. CONSTRUCTION ARGUMENTS

- g.1 (L116-120) "Adding gear q is q copies of the old pattern, each thinned at a different phase of q, laid end to end - and each exposed point is deleted in exactly 2 of the q laps. Deleting k consecutive points merges k+1 gaps, and the deleted points must lie in {phi, phi+1} mod q, so the partial sums of the interior gaps stay in {0, 1} or {0, -1} mod q. That condition gives F(M + q) exactly from the old gap word". Stopped at L125-126: "follows from any proved C <= 1.8 for y >= 29" (C is measured only).
- g.2 (L45-48) "The gear-5 law forbids three consecutive exposed slots. ... So in k-space the exposed set is exactly a disjoint union of isolated points and dominoes - nothing longer." Stopped at L56-58: "a one-dimensional arrangement problem with two object types."
- g.3 (L33-35) "gear q can force a block only in a configuration of at least (q+1)/2 positions". Stopped at L23-29 (the automaton idea it came from is refuted).
- g.4 (L24-29) "its letter statistics count which words can occur, a quantity independent of y, whereas the n_j count how often they do occur and scale with P ... Getting n_j out would need the automaton weighted by the CRT measure, and those weights are the n_j - circular". Stopped there.
- g.5 (L88-94) "the head gears annihilate almost every term, and pruning on the first fully covered gear visits only survivors ... So each tight case is an explicit finite inequality between products over the gear set". Stopped at L93-94: "h(L)/d tends to 1 for every L, L = 1 included, so no margin can be read off it" and at L99-100 (uniform lower bound wanted).
- g.6 (L135-140) "Adding gear q deletes the exposed positions in two residue classes mod q and merges the gaps on either side of each deletion. By CRT the deleted positions are equidistributed across the existing pattern, so the new gap distribution is an explicit transform of the old one". Stopped at L143-145: "If the merge rule depends on more than the gap distribution ... the recursion does not close".
- g.7 (L160-163) "the offsets that block position L are jointly below average at covering [0, L) only when L mod q >= q/4, so for gears with L mod q < q/4 the conditioning pushes the wrong way." Stopped at L163: "Any proof has to treat the gears jointly."
- g.8 (L124) "the odd primes sit inside the odd numbers so sum q <= (y^2+2y-3)/4 with no prime counting". Stopped at L125-126 (needs proved C).

---

## 3. docs/handover.md (lines 1-1004, whole file)

### a. OBJECTS

- a.1 Gear (L8-9): "a wheel of circumference q that turns alongside all the others and blocks exactly one position per rotation, leaving every other position of that rotation open." Also L202-204.
- a.2 Twin prime in the model (L10-11): "a twin prime is a slot that every gear leaves open."
- a.3 Notation (L129-131): "q ranges over odd primes, y is the gear bound, P(y) = prod_{3<=q<=y} q, d = prod (1 - 2/q) is the density of open slots, A = prod (q-2) their count per period. F denotes a maximum gap, subscripted by frame".
- a.4 The 6-cycle (L209-210): "Gears 2 and 3 together make a 6-cycle. In it, only the residues 1 and 5 mod 6 can host a prime above 3, so the machine presents candidate slots in adjacent pairs (6k-1, 6k+1)."
- a.5 Pair index (L217): "slot k denotes the pair (6k-1, 6k+1)."
- a.6 Teeth (L222-225): "in pair-index space a gear presents two teeth, at +u_q and -u_q with u_q = 6^{-1} mod q"; "Tooth separation is 2u_q = 2 * 6^{-1} = 3^{-1} mod q, concretely (q+1)/3 or (q-1)/3."
- a.7 Roles (L227-231): "killer k = +- u_q mod q ... shield q | k ... miss everything else".
- a.8 Tooth budget (L233): "one shield, two killers, q-3 misses, universal in every gear."
- a.9 Arcs (L233-235): "Between the two teeth the gear leaves two arcs of open slots, of lengths q - 2u_q - 1 (about 2q/3) and 2u_q - 1 (about q/3), and the short arc is centred exactly on the shield."
- a.10 Cycle slip and machine slip (L239-242): "Cycle slip is |P - Q| between two periods - how far two cycles drift per revolution ... Machine slip is P mod q, the phase a composite machine of period P presents to a new gear q. The second is what composes."
- a.11 Sub-machine (L244-245): "any subset S of gears, with period P = prod_{q in S} q and an exposed set that is a union of complete residue classes mod P."
- a.12 Turn law (L246-251): "adding gear q to a machine of period P, an open class k_0 spawns q daughter classes k_0 + jP, of which exactly two are struck - at t = (+- u_q - k_0) * P^{-1} mod q - and q - 2 survive."
- a.13 Self-blocking / lower tooth (L254-255): "the lower tooth of gear q is the index of the pair containing q, and twin gears share their lower tooth".
- a.14 Window and window identity (L261-264): "Slot k is certified by the gears up to y precisely when 6k + 1 <= y^2"; "the window identity survivors(y,K) = T(6K+1) - T(y)".
- a.15 n-space (L273-275): "Positions are integers; gear q blocks its multiples, one per rotation."
- a.16 Pair-index (k) space, "the real frame" (L276-278): "gear q >= 5 blocks two residues +- 6^{-1} mod q, separation 3^{-1} mod q; gear 3 is inert ... F_k(y) is its maximum gap."
- a.17 The adjacent (halved) frame (L279-281): "Every odd prime, gear 3 included, blocks the adjacent pair {o, o+1} mod q."
- a.18 The separation family (L288-289): "gear q blocks two residues at arbitrary separation s_q. Frame 3 is s_q = 1, frame 2 is s_q = 3^{-1}."
- a.19 Cofactor reindexing (L292-294): "Index by the cofactor P/q rather than by q. Blocks then correspond to gears, the phase slope of a block is the gear's own step".
- a.20 The frequency domain (L295-296): "The indicator of the exposed set has an exactly factorised spectrum Ehat(k) = prod_q ehat_q(k t_q mod q)".
- a.21 Offset-vector or covering view (L300-302): "choose an offset per gear and ask which runs can be covered".
- a.22 Validator (L308-310): "decides whether a given slot is a twin: the gcd form ..., the order form (gear q threatens iff ord_q(6m) <= 2), and the unit-group form".
- a.23 Constructor (L313-314): "produces the next twin without walking: each gear's distance to its next tooth is min((u_q - m) mod q, (-u_q - m) mod q), and the minimum over gears is the distance to the next bite."
- a.24 Reduction A (L349-351): "The twin prime conjecture follows from F_k(y) <= (y^2 - y)/6 for all sufficiently large y."
- a.25 The single pattern (L355): "F(2,y) = 1 + max gap of { n : n and n+1 are both coprime to P(y) }."
- a.26 N(L), G(L), h(L) (L376-380): "N(L) = #{m : m, ..., m+L-1 all blocked} = sum_g max(0, g-L) and G(L) = #{gaps > L}"; "h(L) = G(L)/N(L)".
- a.27 kappa (L387-389): "kappa(L) = (h(L)/d - 1)/d, kappa(1) = 1/(1-d) exactly."
- a.28 Gear-recursion constant C (L395): "F(2,y) <= C * sum_{3<=q<=y} q for a constant C."
- a.29 Status labels (L408-411): "live ... closed (appeared to fail or to have no reach on the evidence gathered - not shown impossible), absorbed ..., or standing".
- a.30 The opening alignment (L424-426): "aligning every gear so its block falls at the end of its cycle - gear 2 open at 1 blocked at 2, gear 3 open at 1-2 blocked at 3, gear 5 open at 1-4 blocked at 5 - so all slips start at offset 0".
- a.31 Exposure-window relationship tables A, B, C (L437-440).
- a.32 Generating polynomial (L445-447, L591-592): "prod (q - 2 + 2x), whose x^j coefficient counts slots threatened by exactly j gears".
- a.33 J(m0) (L477, L680-681): "J(m0) = sum_{J>=1} prod_{i=1..J} (1 - E(m0+i)) with E(m) = prod_q (1 - [q prime][q | 36m^2 - 1])".
- a.34 Merge transform (L513-514, L600-604): "adding gear q is q copies of the old pattern, each thinned at a different phase, and every exposed point is deleted in exactly 2 of the q laps".
- a.35 Chain condition (L514-515, L606-609): "A new gap merges k+1 consecutive old gaps when the k exposed points between them are deleted in one lap".
- a.36 F2 (L615-616): "F2 is the largest sum of two adjacent old gaps".
- a.37 The gear at infinity (L518-523): "The machine is fully constructed up to infinity ... infinite rotation resets the machine to its state at 0. At 0 every gear divides 0, so every gear shields - the complete-shield position".
- a.38 The contradiction shape and condition X (L532-534, L729-731).
- a.39 Repulsion form (L536-537, L664-666): "v(delta) = P(0 and delta both exposed), so kappa(L) >= 1 says exactly: conditioning on an exposed position at 0 reduces the expected count of exposed positions in (0, L] by at least d".
- a.40 w(S), W_q(S), c_j(L) (L642-645): "w(S) = |{s-1, s : s in S}| over the integers"; "N(L) = sum_j c_j(L) prod_{q>L}(q-j) with c_j(L) independent of y".
- a.41 psi (L651-655): "psi(delta) = v(delta)/d^2 the normalised pair weight"; "C = prod_{q>=5} (1 - 4/(q-2)^2) = 0.396880415".
- a.42 Lean objects (L705-741): blocking relation and cursor form; `Survivor y m` "says no prime q <= y divides m or m + 2"; the centred form "c is blocked by q exactly when q | c^2 - 1"; lockstep `survivor_step`.
- a.43 Capacity barrier (L802-803): "Gear q covers about 2L/q positions of a run of length L, so a capacity contradiction needs sum 2/q < 1".
- a.44 Clustering measure (L826-827): "the maximum gap against the mean gap, F(z) d_z".

### b. EXACT LAWS

- b.1 (L19-21) Closed-form next-twin method: "verified to k = 10^16". Also L476 "(192 s down to 0.081 s)" and L677-679.
- b.2 (L23-24, L717-721) Reduction equivalence. Status: Lean kernel. `twins_infinite_iff_survivor_in_window` "is an iff".
- b.3 (L53-56, L566-569) The +-1 walk. Status: "theorems"; item 2: "Verified for every sub-machine of up to four gears drawn from 5..59: P mod 6 is always 1 or 5."
- b.4 (L570) Item 3: "Slot 0 is always exposed - the complete-shield position - since 6^{-1} is never 0."
- b.5 (L571-572) Item 4, periodicity and symmetry: "the threat set is symmetric under m -> -m, so the pattern is symmetric about 0."
- b.6 (L563-565) Item 1, teeth: "tooth(q) = (q+1)/6 for q = 5 mod 6 and (q-1)/6 for q = 1 mod 6".
- b.7 (L573-574) Item 5, self-blocking law: "Zero failures to q = 2000."
- b.8 (L575-576) Item 6, window identity: "exact; verified y = 11 to 1009."
- b.9 (L577-578) Item 7, tooth budget: "Universal."
- b.10 (L579-585) Item 8, minimal size law: "Exhaustive to q = 19; the construction checked for all 45 odd primes below 200." "Minimal span with positions restricted to multiples of 3 grows like 1.9q, by exact bitmask dynamic programme."
- b.11 (L586-588) Item 9: "gears 29 through 47 contribute zero minimal forbidden configurations beyond those from gears <= 23" within "a search box of word length 16 and letters to 6".
- b.12 (L589-590) Item 10, gcd characterisation: "m is a twin slot iff gcd(36m^2 - 1, primorial(floor(sqrt(6m+1)))) = 1."
- b.13 (L591-592) Item 11: "p(1) = P, p(0) = prod(q-2) = A, p(1-k) = prod(q-2k), p(0) - p(-1) = run count."
- b.14 (L593-596) Item 12, factorised spectrum: "Agrees with a direct FFT to 1.1e-16. The L1 norm grows about 2.06 per gear".
- b.15 (L600-605) Item 13, merge transform "(exact)": "Verified against direct construction on full gap histograms, not merely maxima."
- b.16 (L606-610) Item 14, chain condition "(exact)": "Verified exact in 15 cases (gear sets to 19, added gears to 31)."
- b.17 (L611-614) Item 15, deletion-spacing lemma "(proved, tight)": "Attained at q = 13 and q = 19."
- b.18 (L615-618) Item 16, saturation theorem "(proved)": "If q - 1 > F(M) then F(M+q) = F2(M)"; "Checked over 48 pairs, zero violations"; "gears to 7 plus any of 11..53 all give F = 21".
- b.19 (L622-629) Item 17, every configuration is one translate: "Verified: the all-offsets-1 configuration ... attains F(2,y) exactly at y = 7, 11, 13, 17, 19, 23, 29 - ratio 1.000 in all seven cases, the last by segmented sieve over all 3.2 * 10^9 positions."
- b.20 (L285-286, L342) "F(2,y) = 3 F_k(y) and F2_adjacent = 3 F2_k, verified for seven and six gear sets respectively."
- b.21 (L639) Item 18: "G(L) = N(L) - N(L+1)"; L379 "(proved, item 18)".
- b.22 (L640-641) Item 19: "rho(1) = N(2)/N(1) = (1-2d)/(1-d) and h(1) = d/(1-d), proved".
- b.23 (L642-646) Item 20, factorisation law: "|W_q(S)| = w(S) for every q > span(S) + 1"; "verified by reassembly at y = 13, 19, 23, 31. Validity needs y >= L+1."
- b.24 (L647-650) Item 21: "2, 4, 10, 19, 61, 181, 289, 721, 2548 contributing terms at L = 1, 3, 6, 9, 15, 21, 24, 30, 39 against 2^39 = 5.5e11. Every visited subset contributes."
- b.25 (L651-663) Item 22, second-order expansion of kappa: "psi(3) = 3C exactly. Checked against measured kappa at y = 100003 for thirteen L, agreeing to 0.03 at L=3 rising to 0.42 at L=63. mean psi -> 3 exactly (2.6926, 2.9320, 2.9858, 2.9980, 2.99976 at L = 63 .. 300000)"; "Minimum of the leading-order kappa over all block starts to L = 5 * 10^6 is 1.6343 at L = 6, never below 1."
- b.26 (L664-667) Item 23, repulsion form: "v(1) = v(2) = 0 outright".
- b.27 (L669-671) "Proved special cases. h(1), h(3), h(6), h(9) in the adjacent frame. Also F_h = 0 mod 3 for all thirteen known values, and exposed runs have length at most 2 in k-space".
- b.28 (L673-675) New computed values: "F(2,37) = 264, F(2,41) = 273, F(2,43) = 309; F(2,29) = 129 and F(2,31) = 174 in halved coordinates; and F2(2,y) = 21, 33, 48, 75, 93, 117, 165, 204, 270 for y = 7, 11, 13, 17, 19, 23, 29, 31, 37."
- b.29 (L680-681) J(m0): "verified at m0 = 1, 5, 20, 50, 100, 200, 400, 1000."
- b.30 (L687-697) `proofs/BlockedSlots.lean`: "31 theorems, no sorry"; "lake build completes successfully, 966 jobs"; "the key results depend only on the three standard Lean axioms".
- b.31 (L705-741) Lean statements, by name: `blocked_iff_cursor`; `prime_of_not_blocked`, `not_blocked_of_prime`; `exists_gapOK`, `nextGap_spec`, `no_prime_between`; `twin_of_not_blockedTwin`, `not_blockedTwin_of_twin`, `twinGap_spec`, `no_twin_between`, `sqrt_add_two_lt`; `survivor_iff_twin`; `twins_infinite_iff_survivor_in_window`; `survivor_in_window_of_gap_bound`; `twin_of_centreSurvivor`, `centreSurvivor_iff_twin`; `covering_of_not_infinite`; `centreSurvivor_factorial`, `exists_centreSurvivor`; `six_dvd_succ_of_survivor`; `card_blocked_by_le` ("gives L/q + 2 as the number of slots one divisor blocks in a run of L"); `survivor_step`.
- b.32 (L361-367) Measured slack table F_k(y)/((y^2-y)/6) for y = 7..43: "F_k 5 7 11 18 25 34 43 58 88 91 103"; "The requirement holds with a factor of roughly 2.5 and the ratio is flat, not climbing."
- b.33 (L391-393) "Measured k-frame minimum of kappa settles near 0.68 (values 0.3889, 0.6167, 0.6749, 0.6824, 0.6840, 0.6805 at y = 7..23)".
- b.34 (L395-402) "sum_{3<=q<=y} q <= (y^2+2y-3)/4 with no prime counting"; "C <= 1.8 suffices for all y >= 29"; "Measured C peaks at 1.354 at y = 37 and is not monotone."
- b.35 (L439-440) Table B: "pairwise coincidence is always exactly 4".
- b.36 (L479-482) Constructor cost: "the floor for producing it is pi(R)"; "the lazy-cursor form of rust2 is 15 times faster ..., and a per-candidate form is a further 2.9 times faster and within 1.5 of the floor; all three agree on 28,000 consecutive odd n."
- b.37 (L498-499) "h(1) = d/(1-d) is free because gear 3 annihilates the third-order term, four proved cases h(1), h(3), h(6), h(9)".
- b.38 (L773-788) Computational anchor: "at y = 23 the hazard table derived from the pattern matches the Rust enumeration of all 111,546,435 offset vectors to four decimals; at y = 29 the hole-covering search returns F2 = 165 against 3 * 55 = 165"; "kappa and the psi expansion to y = 100003 (9592 gears) at 80-digit precision"; "F(2,y) by exhaustive covering search to y = 47".
- b.39 (L802-811) Capacity table sum 2/q; "Capacity arguments work only up to y = 11, and never again. By y = 47 the gears carry 132% more covering capacity than a run needs."
- b.40 (L813-824) Two-scale table: "The best threshold is always z = 3, where the condition reduces to sum_{5<=q<=y} 1/q < 1/6 against an actual 0.51 already at y = 13."
- b.41 (L826-834) Clustering table F(z) d_z: "Equal to the mean gap at z = 3, eighteen times it at z = 47, and growing like y^2 / log^3 y".
- b.42 (L838-851) Increment table: "The gear-37 step reaches 2.432 q"; "Cumulative C is nevertheless 1.354, because the neighbours are 1.452 and 0.220."
- b.43 (L855-861) Chain length: "(k-1)(q-1) <= sum h_j <= (k-1) F(M)"; "Empirically k <= 3 always: for gears to 19 with q = 23, runs of one qualifying interior gap occur 11808 times, of two only 62 times, of three never."
- b.44 (L863-867) "sum_{delta <= L, 3 | delta} psi(delta) <= L - 1 for every L >= 3, verified over all 1.67 million block starts to L = 5 * 10^6, minimum margin 1.6343 at L = 6."
- b.45 (L914-915) "maximal gaps are strongly isolated - at y = 29 the only flanking pair is (2,2)."
- b.46 (L941-942) "they need mean psi <= 3 - 3/L and measure 3 - 104/L at L = 5e6."
- b.47 (L952-953) "the measured F ~ 0.68 y^2/log y".
- b.48 (L246-252) Turn law: "exactly two are struck ... and q - 2 survive. Iterating the turn law is exactly the prod (q-2) survivor count".

### c. UNEXPLAINED REGULARITIES

- c.1 (L363-368) The ratio F_k(y)/((y^2-y)/6) "is flat, not climbing" at 0.32 to 0.44 for y = 11..43. No mechanism; "only the proof is missing."
- c.2 (L391-393) k-frame minimum of kappa "settles near 0.68". No mechanism.
- c.3 (L401-402, L850-853) "Measured C peaks at 1.354 at y = 37 and is not monotone"; cumulative C is 1.354 "because the neighbours are 1.452 and 0.220. The two pieces trade off against each other rather than each staying small". The trade-off is observed, not derived (see f, 7.1).
- c.4 (L439-440) "pairwise coincidence is always exactly 4" (Table B). No mechanism in this document.
- c.5 (L452-454, L457-458) The phase structure "dies exactly at the square root, the same threshold as the window ... which is not a coincidence"; cofactor reindexing shows "the same square-root threshold appears from both directions". Stated as informative; no mechanism written.
- c.6 (L584-585) "Minimal span ... grows like 1.9q". Computed by exact DP; no mechanism.
- c.7 (L586-588) gears 29 through 47 add no minimal forbidden configuration inside the box.
- c.8 (L660-663) "mean psi -> 3 exactly" (five measured values) and the leading-order kappa minimum "1.6343 at L = 6, never below 1" to L = 5 * 10^6. No derivation given for either.
- c.9 (L860-861) "Empirically k <= 3 always": chains of one qualifying interior gap 11808 times, two 62 times, three never (gears to 19, q = 23).
- c.10 (L914-915) "maximal gaps are strongly isolated - at y = 29 the only flanking pair is (2,2)."
- c.11 (L819-822) "The best threshold is always z = 3" in the two-scale table (y = 13..47).
- c.12 (L942) mean psi measures "3 - 104/L at L = 5e6" against the needed "3 - 3/L".
- c.13 (L952-953) "F ~ 0.68 y^2/log y", and "that margin widens with y".
- c.14 (L617-618) "above the threshold the increment is independent of q (gears to 7 plus any of 11..53 all give F = 21)": this one has a mechanism (saturation theorem, L615-617); listed for completeness as explained.
- c.15 (L847) incr/q sequence 0.545, 0.923, 1.235, 1.105, 1.174, 0.931, 1.452, 2.432, 0.220, 0.837: the 37 step and the 41 step are the outliers; no mechanism beyond "trade off".

### d. OWNER'S WORDS

The premises are introduced at L32-33 as "set out by the person directing the work rather than derived from it."

- d.1 (L14-16) "The model was developed deliberately without reaching for established sieve machinery. That was a constraint on method, not a claim that the machinery is irrelevant". Followed: "the vocabulary here is home-grown".
- d.2 (L37-40) Premise 1: "The lower bound is 2, and the task is to reach it." Status given: "framing, and the framing under which every reduction in section 1 was derived."
- d.3 (L42-47) Premise 2: "There is a reason the open slots always admit a twin pair inside the current window." "Not a hope - a claim that a mechanism exists and is discoverable, and that it lies in how the cycles interact to expose the 1 and 5 slots of the 6-cycle." Status given: "the mechanism is partly written down - the turn law, the tooth budget, the arcs, the merge transform - and the outstanding step is exactly the localisation claim of section 1. Unproved, but the object it refers to is now explicit rather than vague."
- d.4 (L49-56) Premise 3: "The gears return to their starting point, and no gear can outpace the base cycle." "The only way the machine could stop presenting the twin configuration would be for a new gear to run faster than the lower cycle - and that is impossible by construction, since a larger circumference means a slower walk across the slots." Status given: "both halves are now theorems ... This argument predicted a result before the result was found."
- d.5 (L58-66) Premise 4: "The machine is fully constructed up to infinity, and infinite rotation resets it to its state at 0." "if the infinite object is off the table then the conjecture is meaningless". Status given: "slot 0 is always exposed and the pattern is periodic and symmetric about 0, both theorems (items 3 and 4). The gap is localisation, not existence: the recurrence period is the primorial, about e^y, while the gears only certify on (y, y^2]." Line 2.15 (L518-530) records it "Live as a frame".
- d.6 (L68-72) Premise 5: "Gears block once per rotation; every other position is open." "A correction that had to be made repeatedly against drift in this work, and the single most productive instruction in it. The machine is not to be evaluated for blockers but for exposure." Status given: "adopted as the definition in section 0, and the source of the tooth budget, the arc structure and the minimal size law." Also L422-428: "That was the wrong direction and was corrected repeatedly: the object of study is the openings."
- d.7 (L74-77) Premise 6: "Efficiency is not the goal; a closed form is." "Walking forward to test whether a location is a twin is not a deterministic answer, however fast the walk. What is wanted is a formula that yields the position." Status given: "achieved for the next twin (section 2.9), verified to k = 10^16. Not achieved for the bound on that formula's output, which is the open problem."
- d.8 (L79-84) Premise 7: "A contradiction argument is acceptable, and does not need statistics." "this is the mechanism that generates twin primes; for it to stop, condition X would have to hold; X cannot hold because of Y." Status given: "the mechanism half exists and is verified. No condition X with a provable impossibility has been found. The nearest approach is the repulsion form". Followed through at L532-538 (2.16, "Live, and probably the framing most worth carrying forward") and at L729-731 (Lean `covering_of_not_infinite`: "That is the condition X of section 2.16, written down precisely. What is missing is its impossibility.").
- d.9 (L86-89) Premise 8: "Rare mechanisms still count." "A rule that fires seldom is not thereby disqualified, and a low hit rate is not a defect." Status given: "a methodological premise, and the reason the low-energy beats were tested rather than discarded".
- d.10 (L91-94) Premise 9: "State-of-the-art difficulty is not evidence of impossibility." "do not appeal to the absence of a known proof, and do not conclude that a breakthrough is required before one has been looked for." Status given: "it was correct twice in this programme, where a route was abandoned on a difficulty judgement and later found to work".
- d.11 (L145-152) The working rule (block quote): "Focus on the mechanics. Work out how the machine actually works and how its components interact. Build and test, build and test. Use statistics only to verify a construction that is already built and tested - never to rule out an approach that has not been tried." "Be especially wary of statistics that show a quantity approaching zero. ... A hit that lands at a frequency approaching zero at infinity still lands." Followed: "It was decisive twice here" (L154): Case 1 the low-energy beats (L156-160), Case 2 the normalisation (L162-167).
- d.12 (L415-420) The founding question (2.1), attribution not stated in the text: "Rather than turning the gears, use only their periods and relative slips ... and ask deterministically, with set algebra or a tree, when the 1 and 5 slots are simultaneously free." What happened: produced cycle slip / machine slip, the turn law, CRT composition; "Standing."
- d.13 (L424-428) The alignment reframe: "aligning every gear so its block falls at the end of its cycle ... and then asking what opens 1 and 5 rather than what shuts them." What happened: "Produced the role trichotomy killer/shield/miss, the tooth budget ..., the arc structure ..., and the one-kill lemma. Standing".
- d.14 (L437-442) "Built as a deliberate exercise in doing the tabular work rather than reaching for a shortcut". What happened: tables A, B, C; "Closed as a route - pairwise data is not enough - but the tables are correct and reusable."
- d.15 (L450-454) "Pursued on the instinct that the answer is in the phase relationships." What happened: "an exact but weak floor"; the cross-scale structure "dies exactly at the square root"; "Closed".
- d.16 (L461-468) "Pursued on the observation that a phase relationship in the signal-processing sense arises when signals share a frequency, that an FFT moves time to frequency, and that beats should appear as overtones. This turned out to be exactly right structurally"; "That was tested directly at the insistence that low-energy beats not be discarded, and the insistence was correct." What happened: exact factorised spectrum; truncation forbidden; "Live" via 7.2, "Closed as a localisation shortcut".
- d.17 (L545-549) "statistical and probabilistic reasoning was excluded as a substitute for mechanism, on the grounds that twin primes are placed by exact modular residues and their interplay, and a density estimate cannot see an exact placement. It was later admitted as a validator". What happened (L549-552): "The lines that produced standing results (2.1, 2.2, 2.3, 2.5, 2.8, 2.9, 2.13, 2.14) are exactly the ones pursued mechanically first and measured afterwards".

### e. CLOSINGS

- e.1 (L294, L456-459) Cofactor reindexing: "Useful as a duality check; it did not yield a bound"; "Closed as a source of bounds". Class: (v) no reason beyond "did not yield a bound".
- e.2 (L297-298, L465-467, L471) Spectral truncation / frequency as a shortcut: "Truncation is not available: the L1 norm grows about 2.06 per gear, so a single low-energy beat still closes a slot"; "Closed as a localisation shortcut." Class: (i) repo measurement quoted.
- e.3 (L300-302, L919-920) Offset-vector view / covering-design freedom: "not a separate machine at all. By CRT it is frame 3 with a single translation parameter (item 17); the apparent design freedom is illusory." Class: (ii) item 17, L622-629.
- e.4 (L321-324) The gap as closed form: "What is not closed form is the gap itself ... Locating it is exactly the localisation problem of section 1". Class: (iii) "this is the open problem" form.
- e.5 (L383-384, L630-632) Adjacent-frame min_L h(L) = h(1): "an artefact of the finer grid (item 17a below) and is not required". Class: (ii) item 17a.
- e.6 (L440-441) 2.4 exposure tables: "Also produced a localisation rule that was then refuted. Closed as a route - pairwise data is not enough". Class: stated reason only; the refuting instance is not quoted here.
- e.7 (L450-454) 2.6 Phase: "Closed, and the reason it closes is informative: the phase relation and the certification window fail at the same place". Class: stated reason only.
- e.8 (L487-489) 2.10 Validators: "Closed as routes, since none localises." Class: stated reason only.
- e.9 (L492-494) 2.11 Overlap and exact-group bounds: "Absorbed into the generating polynomial and the later decomposition." Class: absorbed (stated reason only).
- e.10 (L505-509) 2.13 automaton route: "Closed as an automaton route, for two independent reasons (item 9 of section 6)." Class: (i), with the audit note L179-182 that the infinite-antidictionary half "is an extrapolation".
- e.11 (L633-635) 17b: the exhaustive offset searches "explore translations, not designs. "Extremal configurations are efficient" is automatic". Class: (ii) item 17.
- e.12 (L732-734) CRT-construction route: "survivors are easy to produce - y! is one - and uselessly large. This formalises why the CRT-construction route cannot reach inside the window." Class: (ii) cited Lean names `centreSurvivor_factorial`, `exists_centreSurvivor`.
- e.13 (L737-739) Counting: "Only the inequality is a theorem. "No counting argument can succeed" is a claim about proof strategies and is not formalised - section 5.1 is evidence for it, not a proof of it." Class: (iv), flagged by the document itself as not proved.
- e.14 (L802-811) 5.1 one-scale capacity: "Capacity arguments work only up to y = 11, and never again." Class: (iv) with the exact table quoted.
- e.15 (L813-824) 5.2 two-scale repair: "Short by 3 to 5, and since sum 1/q diverges the shortfall grows without bound." Class: (iv) with the table quoted.
- e.16 (L838-853) 5.4 per-step increment bounds: "The gear-37 step reaches 2.432 q, above the 1.8 the chain needs, so no per-step bound increment <= 1.8 q is true". Class: (i). Also section 6 item 16 (L918).
- e.17 (L855-860) 5.5 chain length: "not boundable from gap structure ... These are compatible for every k as soon as F(M) >= q-1 ... so the argument has that reach and no more." Class: (ii) argued in place.
- e.18 (L882-883) 6.1 mex law: "held to y = 37, failed at 41, stalled at 20 against the truth 87." Class: (i).
- e.19 (L884-885) 6.2 uniform adjacency: "55 of 56 failures for {5,7,11} were not uniformly adjacent." Class: (i).
- e.20 (L886-888) 6.3 gear-3 lemma: "counterexample {3,5,7,11,13,17} with separations (1,3,3,3,3,3): N(6) = 148485 > 147584.435, ratio 1.006102. Verified twice". Class: (i).
- e.21 (L889-890) 6.4 monotonicity of the margin: "R_1 peaks at 1.705697 near q = 83 then falls to 1.679767." Class: (i).
- e.22 (L891-892) 6.5 collapsing margin: "a normalisation artefact; the exact integer differences were growing (51555900, 350759640)." Class: (i).
- e.23 (L893) 6.6 log-concavity of N: "false, fails at L = 3." Class: (i).
- e.24 (L894) 6.7 tail-fraction bounds: "too crude from L = 6." Class: stated reason only (no figure).
- e.25 (L895-896) 6.8 universal bound: "circular; it presupposes F_h ... An apparent "complete proof for {3,5,7}" built on it was hollow." Class: stated reason only (circular).
- e.26 (L897-901) 6.9 finite automaton: "the antidictionary is infinite (minimal forbidden words still appearing at length 16 with the count rising) ... Measured side by side at y = 13: letter 1 at 0.127 in the pattern against 0.044 in the automaton". Class: (i).
- e.27 (L902-904) 6.10 per-gear conditional marginals: "they rise, by up to 63% above 2/q, failing at 36 of 53 values of L at y = 17." Class: (i).
- e.28 (L905-906) 6.11 weak negative association: "once at y = 17 (L = 2, short by 2.6%), twice each at y = 11 and 13." Class: (i).
- e.29 (L907-908) 6.12 per-gear usefulness: "Exact, 4525 pairs (q,L), zero exceptions." Class: (i).
- e.30 (L909-911) 6.13 the 3q / 6q^2 reading of tight block starts: "at y = 71 51 and 57 rank 19th and 21st of 21 ... at y = 31 L = 150 ranks 33rd of 58." Class: (i).
- e.31 (L912-915) 6.14 "F2 is attained at a maximal gap, and F2 - F is bounded - both false. At y = 29 (k-frame) F2 = 55 comes from the adjacent pair (30, 25) ... F2 - F reads 2, 4, 5, 7, 6, 5, 12". Class: (i).
- e.32 (L916-917) 6.15 "the multiset {3,3,15} satisfies both and violates the claim." Class: (i).
- e.33 (L183-186) The earlier closing "the per-j recipe does not scale": "asserted early on a term-count estimate and later refuted by building it". Class: (iv), reopened (item 21, L647-650).
- e.34 (L274-275) n-space "poor for counting, because the twin condition is a pair condition." Class: stated reason only.
- e.35 (L411-413) General statement on closings: "Two closures were later found to have been wrong, one of them costing a working route for most of the programme, so a "closed" label is a place to look rather than a place to stop."
- e.36 (L500-501) 2.12: "Four sub-routes inside it are closed; see section 6." (Cross-reference; the four are among e.21-e.25.)

### f. LOOSE ENDS

- f.1 (L45-47) "the outstanding step is exactly the localisation claim of section 1. Unproved".
- f.2 (L76-77) "Not achieved for the bound on that formula's output, which is the open problem."
- f.3 (L82-83, L535-537, L731) "No condition X with a provable impossibility has been found"; "the repulsion is measurable but not yet bounded"; "What is missing is its impossibility."
- f.4 (L176-186) Audit note: "Two closures in this document do not fully meet the standard above, and should be re-examined rather than trusted".
- f.5 (L190-191) "If any exclusion below reads as ruling out a mechanism because its effect looks small, treat it as unproven and test it."
- f.6 (L359) "Item 17 is a short CRT argument and should be among the first things checked, since a great deal rests on it."
- f.7 (L324-325) "any formula producing the gap in time polynomial in log n would bound it and settle that question."
- f.8 (L469-471) 2.8 "Live, in the specific sense of pathway 7.2".
- f.9 (L500) 2.12 "Live - this is Reduction A form (b)/(c)."
- f.10 (L515-516) 2.14 "Live - this is Reduction A form (d), and pathway 7.1."
- f.11 (L529-530) 2.15 "Live as a frame, and it states precisely what a proof still owes."
- f.12 (L743-756) Not formalised in Lean: "Everything in section 3 from item 8 onward"; suggested order: item 17, items 15 and 16, item 19, item 8.
- f.13 (L799-800) "the claim that it explains all the failures is an interpretation and may be too broad."
- f.14 (L852-853) "the constant must be argued as a property of the running total or the average increment."
- f.15 (L859-860) "Bounding k needs the arithmetic of which gaps fall within 1 of a multiple of q."
- f.16 (L867-870) "What is missing is (i) a rigorous error term for the second-order expansion, currently only measured, and (ii) control of the average of psi with the error in the right direction."
- f.17 (L926-933) 7.1 "Formalise the trade-off: when F2(M) - F(M) is large the chain excess is small and vice versa ... A bound on the sum of the two, uniform in q, gives C and hence Reduction A."
- f.18 (L935-942) 7.2 "A uniform lower bound on kappa, in the k-frame ... Two sub-problems"; "the question is whether the surviving multiples of 3 over-compensate".
- f.19 (L944-953) 7.3 "A clustering-aware bound ... only its large-L behaviour is missing"; "any technique for pair-Jacobsthal bounds applies directly".
- f.20 (L878-880) "a claim may fail as stated while a repaired version survives, and in at least one case below the stated reason for failure was itself later found to be wrong."
- f.21 (L914-915) "What is true and strengthens: maximal gaps are strongly isolated" (used only as an ingredient of 7.1).
- f.22 (L110-111) "several were abandoned while still viable, and at least two were abandoned for reasons later shown to be wrong."

### g. CONSTRUCTION ARGUMENTS

- g.1 (L49-56) "The only way the machine could stop presenting the twin configuration would be for a new gear to run faster than the lower cycle - and that is impossible by construction, since a larger circumference means a slower walk across the slots." Reached theorems (the +-1 walk, periodicity). Stopped at L65-66 / L526-529: "localisation, not existence".
- g.2 (L58-66, L518-529) "At 0 every gear divides 0, so every gear shields ... and twins sit immediately beside it. To deny infinitely many twins is therefore to claim the machine stops presenting a configuration it presents next to 0, against its own periodicity." Stopped at L526-529: "the recurrence period is the primorial, about e^y, while the gears only certify on (y, y^2]. So the frame gives that the configuration recurs forever, at the fastest rate the machine allows, but not that it recurs inside the window where it can be certified - and that last step is exactly Reduction A."
- g.3 (L79-84, L532-538) "this is the mechanism that generates twin primes; for it to stop, condition X would have to hold; X cannot hold because of Y." Stopped at L535-537: "no condition X has been found whose impossibility is provable"; and L731 "What is missing is its impossibility."
- g.4 (L211-213) "every gear and every combination of gears walks it at exactly +-1 per rotation ..., so the 1, 5 slots keep being presented at the maximum rate and later gears can only sample them." Argument for the walk at L566-568: "successive multiples of q step by q mod 6, every prime gear is 1 or 5 mod 6, and the units mod 6 are closed under multiplication so composites inherit it."
- g.5 (L254-257) "the machine's own components sit at identifiable teeth, which is why the certified window has a square-root shape - a gear can only decide slots below its square."
- g.6 (L261-266) "Slot k is certified by the gears up to y precisely when 6k + 1 <= y^2, since a surviving composite would need a prime factor above y." Leads to "a bound on how far apart consecutive openings can be, compared against the window (y, y^2], settles the conjecture."
- g.7 (L282-285) "gear 3 blocks one of any two adjacent positions, so it confines the exposed set to a single class mod 3 ... So the adjacent frame with gear 3 is the pair-index machine, scaled by 3."
- g.8 (L345-351) "Slot k = 0 is exposed for every gear set, and gaps are at most F_k(y), so an exposed slot exists in (y/6, y/6 + F_k(y)]. Therefore: REDUCTION A". Stopped at L367-368: "only the proof is missing."
- g.9 (L321-324) "offset t is open iff gcd(n + t, primorial(R)) = 1, so the gap is the least t coprime to the primorial - the joint condition across all gears, whose period is exponential in R." Stopped at L323-324: "Locating it is exactly the localisation problem".
- g.10 (L600-604) Merge transform: "Since gcd(P,q) = 1 the shift generates, so every phase of gear q occurs in exactly one lap, and every exposed point of M is deleted in exactly 2 of the q laps."
- g.11 (L606-609) Chain condition: "those points lie in {phi, phi+1} mod q, so the partial sums of the interior gaps must all lie in {0,1} mod q or all in {0,-1} mod q. Since every point is deleted somewhere, F(M+q) is determined by the old gap word and q alone." Stopped at L855-860 (g.16).
- g.12 (L611-614) Deletion spacing: "they differ by 0 or +-1 mod q, and gaps are at least 3, so delta = 0 mod q gives delta >= q, delta = 1 mod q gives delta >= q+1, and delta = -1 mod q gives delta >= q-1."
- g.13 (L615-617) Saturation: "because no interior gap can reach q-1, so only k=1 chains exist."
- g.14 (L622-626) CRT collapse: "The offset vector ... is, by CRT, exactly one residue c mod P ... The P offset vectors are precisely the P translations of one pattern."
- g.15 (L640-641, L657-658) Gear 3: "the third-order term is prod (1 - 3/q), which vanishes because gear 3 contributes 1 - 3/3 = 0"; "Only delta = 0 mod 3 contributes, because gear 3 divides one of delta-1, delta, delta+1 ... the gear-3 law emerging term by term rather than imposed." Stopped at L867-870 (error term and the average of psi missing).
- g.16 (L855-860) "The deleted points are consecutive exposed points, so the span holds exactly k of them and the interior gaps are genuine gaps of M: (k-1)(q-1) <= sum h_j <= (k-1) F(M). These are compatible for every k as soon as F(M) >= q-1 ... so the argument has that reach and no more." Stopped at L859-860: "Bounding k needs the arithmetic of which gaps fall within 1 of a multiple of q."
- g.17 (L740-741) Lockstep: "advancing the divisor bound to the next prime y' can only destroy the survivor whose own member is y', so the removal side of the accounting leaks nothing."
- g.18 (L802-811) "Gear q covers about 2L/q positions of a run of length L, so a capacity contradiction needs sum 2/q < 1". Stopped at L810: "work only up to y = 11, and never again."
- g.19 (L813-824) "Those <= z can cover a run of F(z)-1 outright, so in a window of length L they leave at least L/F(z) - 1 uncovered, and the gears in (z,y] cover at most 2(L/q + 1) each." Stopped at L822-824.
- g.20 (L834-836) "The exposed set is far from uniform, and every bound that treats it as uniform loses exactly this factor. Note (item 17) that the difficulty is not a combinatorial fitting or design question - there is no design freedom - so the clustering is the whole of it."
- g.21 (L928-932) "the isolation of maximal gaps ... says a large F forces small neighbours, which caps F2 - F; while a large F2 - F means two medium gaps are adjacent, which limits how much a chain can add on top." Stopped at L931-932: "A bound on the sum of the two, uniform in q" is wanted, not written.
- g.22 (L664-667, L940-942) "v(1) = v(2) = 0 outright, since gear 3 blocks one of any two positions less than 3 apart"; "gives a deficit of 2d^2, and the question is whether the surviving multiples of 3 over-compensate". Stopped at L942.
- g.23 (L579-582) Minimal size law construction: "take S at residues 0, 2, 4, ..., q-1, whose dominoes {q-1,0}, {1,2}, ... tile Z_q with one overlap; integer positions with those residues and all = 0 mod 3 exist by CRT."
- g.24 (L726-727) Centred form: "c is blocked by q exactly when q | c^2 - 1, so the twin pattern is one fixed nested family."

---

## 4. .claude/skills/fields-explorer/SKILL.md (lines 1-96, whole file)

### a. OBJECTS

- a.1 Field (L13-15): "A field is a grid. Columns are the natural numbers n0 .. n0+nn-1, every integer, never folded onto the slots 6k +- 1. Rows are gears (primes), one row for every gear that takes part in the field's strike; a cell is painted where that gear takes part at that number."
- a.2 The highlight codes (L15-19): "a strike at a number n = 5 mod 6 kills a left member (yellow), at n = 1 mod 6 a right member (red), at an even n or 3 | n it kills nothing (white); a strike at a prime is a hit on a twin member (green) or on a single prime (blue). A column no row strikes is open: dark green if n is a twin member, dark blue if a single prime, black if neither."
- a.3 `multiples` (L25): "row g at every multiple of g."
- a.4 `squares` (L26): "row g at g^2 (the square field; the cuts of the stack)."
- a.5 `products:j` (L27-28): "numbers with exactly j prime factors with multiplicity, on the row of each factor; j runs from 2 to one past the largest count that still kills in range."
- a.6 `higher:g` (L29-32): "composites whose smallest gear is g (rows g and the primes above it, up to and including the first prime with no kill in range ...). This is the gear field of g: g times the survivors of the gears below g."
- a.7 `higher1:g` (L33): "the same with g dividing exactly once."
- a.8 `lower:g` (L34): "composites whose largest gear is g (rows g and the gears below)."
- a.9 `lower1:g` (L35): "the same with g dividing exactly once."
- a.10 The "all" row and the Summary field (L36-37): "an "all" row per field (the column's strike code if any row strikes it, else its open code) and a Summary field made of every field's "all" row, reorderable."
- a.11 The machine (L39-41): "a prime size q, with markers at q, q^2 and q# (the primorial), the mirror point q#/2 + offset, and cycles of length q# (cycle c starts at baseN0 + (c-1) q#). The machine's gears are the primes up to q; its window is (q, q^2]; the gears above q are the next machines."
- a.12 The view (L45-50): "docs/fields_view.html is the view".
- a.13 The twin (L51-58): "research/tools/fields_twin.py is the machine-readable twin, same fields and codes", with probes `probe_period(name)` "(rows that repeat with q#)", `probe_mirror(name)` "(rows mirror-symmetric about q#/2)", `probe_signature(names)` "(per number, which fields strike it)", `probe_lone_killers(names)` "(twin-slot composites killed by exactly one field)".
- a.14 The method, from a picture to a rule (L64-78): five numbered steps.
- a.15 Words (L93-94): "Engine, gears, column, strike, open, section, cut, stack by squares, machine, window, cycle, mirror."

### b. EXACT LAWS

- b.1 (L65-66) "A twin is a column no row of any field strikes, so a twin's location is the complement of the strikes". Status: stated as part of the method (definition-level), no kernel or measurement cited.
- b.2 (L59-60) Gate cells: "25 is a right kill on row 5, 35 a left kill, 5 a twin hit, 49 a residue of gear 5's field, 101/103 open twin". Status: stated as the check cells.
- b.3 (L85-88) "between consecutive squares g^2 and g'^2 the only new field is higher:g, whose strikes there are g m for m a survivor of the gears below g in [g, g'^2/g], two to four numbers, located; every other column open to the gears below g is a twin." Status: "The reading that turned out useful first (research/proof/fields_sample_run.md)"; no proved/measured label and no range stated in this document.

### c. UNEXPLAINED REGULARITIES

- c.1 (L87) "two to four numbers": the number of `higher:g` strikes between consecutive squares is given as two to four with no mechanism or range stated here.

### d. OWNER'S WORDS

- d.1 (L8-9) "The owner's reference construction for pattern searching (2026-09-12: "close to what I have in my imagination")." Followed through: "Every pattern search on the machine is done on it, not on the 6k +- 1 fold."
- d.2 (L19-21) "A field is never a count, never an overlay, never a least-factor summary; those hide which gear struck at what interval, which is the thing being looked for." Stated as the construction's rule; follow-through not recorded in this document.
- d.3 (L49-50) "Do not add analysis to the view (no overlays, no counts, no left/right splits as fields); the owner looks at it raw." Follow-through not recorded in this document.
- d.4 (L94-96) "Never window/rung/ladder/descent in valve or stack work. CRT and the sieve are imprints of the mechanism, not the mechanism: describe rows and offsets, then name the theorem in a prior-art line." (L93 lists "window" among the words to use; L94 lists "window" among the words never to use "in valve or stack work".) Follow-through not recorded in this document.

### e. CLOSINGS

No line of enquiry is closed in this document. It carries rules about closings:

- e.1 (L71-73) "A rule that holds by the wheel's own rate is the wheel (compare against a full period of the gears involved); say so in one line and stop." A closing rule of kind (iii), closing by the name "the wheel".
- e.2 (L82-83) "Tree items closed as "a count, not a location", "just CRT" or "no pattern" were measured on the slot fold with overlays." Names earlier closings of kinds (iv) and (iii) and directs that they be re-read.
- e.3 (L88-89) "Keep the honesty rule: if the re-reading reproduces the wheel or a known count, say so and close it again in one line."

### f. LOOSE ENDS

- f.1 (L82-85) The re-examination of closed items: "Re-read each on the construction: which rows strike inside the item's range, from which origin, and whether the item's count is a sum of located strikes." Only "the reading that turned out useful first" is reported here; no list of which closed items were re-read.
- f.2 (L74-75) "Keep a rule only when it locates something the wheel does not: a strike or an opening at a fixed numerical offset from an origin, across sizes." No such kept rule is named in this document other than b.3.

### g. CONSTRUCTION ARGUMENTS

- g.1 (L85-88) "between consecutive squares g^2 and g'^2 the only new field is higher:g, whose strikes there are g m for m a survivor of the gears below g in [g, g'^2/g], two to four numbers, located; every other column open to the gears below g is a twin." Stopped at L88 (the sentence ends there; nothing follows on whether an open column must remain).
- g.2 (L65-66) "A twin is a column no row of any field strikes, so a twin's location is the complement of the strikes; "where twins are not" is what the fields show directly." Stopped there.
- g.3 (L19-21) Why a field is not a count: counts, overlays and least-factor summaries "hide which gear struck at what interval, which is the thing being looked for."

---

## 5. .claude/skills/theory-tree/SKILL.md (lines 1-282, whole file)

This is a method document. It constructs no mathematical object and states no mathematical law; the items below are the method's own objects and rules.

### a. OBJECTS

- a.1 Theory tree (L8-11): "construct a theory, test it, observe the results, interpret the patterns, see whether the patterns can be described, make a theory about the patterns, repeat. Each repeat is a branch."
- a.2 The answer's form (L11-13): "something you can point at and say "this is always so, because the system works this way, and nothing it does can prevent it.""
- a.3 Project profile (L17-35): the header of the project's tree file: root question, fixed vocabulary, evidence standards, compute limits, model per lane, "standing directions from the project owner", index of prior results, law register.
- a.4 Law register (L34-35): "one project-wide numbering of laws, so two documents never both issue "L30"".
- a.5 Pre-registration and scorecard (L56-58): "the theory, the testable predictions with numbers, what would refute each, and a scorecard."
- a.6 Regime (L72-75): "A law with a hypothesis is worth exactly the fraction of actual use in which the hypothesis holds ... ("free" versus "loaded", or the project's own words)."
- a.7 Parts inventory and lowest unproven interaction (L88-92).
- a.8 A part's own coordinate; conjugacy (L96-102): "the exact map between coordinates (a conjugacy), which then says which laws are common property and which are the part's own."
- a.9 Smallest simple version (L106-110): "Slide the part's defining parameter ... and record, law by law, where each one breaks and what mechanism breaks it."
- a.10 The cap (L114-118): "the exact region in which parts beyond the ones under study provably do nothing new (their actions are duplicates of lower parts' actions, or act only on themselves)."
- a.11 Parts ledger and gate (L123-125): "per part: definition, proved, measured without proof, open; a gate verdict".
- a.12 Interface (L127-130): "each interface between two parts is an object in its own right, opened as its own node, with a definition, a proof of its law and a closed form where one exists."
- a.13 Shadow (L132-134): "what object is the blocker the shadow of?"
- a.14 Execution-spec brief (L146-161).
- a.15 Budget mode (L163-180).
- a.16 The argument as a construction (L184-190): "each step labelled PROVED / MEASURED / THEORISED, the single gap in a box, and the counter-constructions that show what the gap cannot be built from."
- a.17 Tree and log (L204-205): "the tree (nested, carries the verdicts) and the log (chronological, append-only)."
- a.18 Verdicts (L210-217): "STRONG (tested, holds, mechanism visible), OPEN (untested or partly tested), WEAK (holds, no mechanism), DEAD (refuted or proved unable), FACT (exact, kept, not a route), ROOT (exact, but its remaining gap is the root question restated), PARTIAL (an interface that explains some behaviour)"; "CANDIDATE".
- a.19 The unstick protocol (L229-246): six steps per dead branch: object, attack vectors, reason for failure, shadow, two or more creative ideas, two or more ways to realise each.
- a.20 The toolbox of coordinate changes (L247-258).

### b. EXACT LAWS

none (no mathematical law is stated; two incidental facts are mentioned as examples: L99-100 "a fold that turned a two-tooth domino machine into something that looked like arcs and phases", and L177-178 "a "31% leftover" read from a strike table was wrong and was withdrawn the same day").

### c. UNEXPLAINED REGULARITIES

none.

### d. OWNER'S WORDS

- d.1 (L83-86) "work it the way the owner set out: How does the system build it? Which parts of the system contribute to its shape? Is each part measured individually, understood, and proven? If the parts are proven, the work is to prove how their interactions produce the shape." Follow-through: the "Parts, then interactions" and "Parts, interfaces, shadows" sections (L81-134) are built on it; outcomes are not recorded in this document.
- d.2 (L247-256) "the owner's list, to be extended as tools are tried": "set theory (the objects as sets and their algebra: unions, complements, products, fibres, quotients); bitwise operations, on the numbers themselves and on the sieve and gap structures (blocked patterns as bit strings, strikes as masks, AND/OR/XOR of gears' patterns, shifts as re-phasings, popcounts as coverage); linear algebra (incidence and transfer matrices, ranks, kernels, eigenstructure of the gears' actions); complex numbers and characters (roots of unity, Fourier and pole-phase views); the walk (the path from any point to the next event, its layered form, its closed form as a least-excluded value); and any other method with a different native object (order theory, topology of the torus, formal languages for gap words, generating functions)." Follow-through: not recorded in this document (which tools were tried is not stated).
- d.3 (L50-52) "Name the deliverable in the owner's words when the owner has named one (a closed form for X, a proof of Y)."
- d.4 (L57-58) "Record the owner's own predictions on the scorecard too, so a refutation in the owner's favour is visible."
- d.5 (L180) "The owner incubates on their own terms."
- d.6 (L11-13) The answer's form, not attributed inside this document: "this is always so, because the system works this way, and nothing it does can prevent it."

### e. CLOSINGS

No line of enquiry is closed in this document. It carries the rules under which lines are closed or kept open:

- e.1 (L41-42) "Never re-enter a dead end; never re-derive a result the index already has."
- e.2 (L43-45) "If the honest answer is "a restatement of a known result in the project's language", do not open it."
- e.3 (L65-66) "Stop early: the first sign that a sub-question is re-deriving a known result is the signal to stop it and say so in one line, not to finish it for completeness."
- e.4 (L77-79) "If neither can be answered, it is a fact (an identity, a position rule), not a route; say which. If the finding's remaining gap is the root question restated (a bound whose proof would be the conjecture), say so and mark it ROOT." This is the rule that produces closings of kind (iii).
- e.5 (L129-130) "An interface that explains only some behaviour is kept as PARTIAL, never filed dead for incompleteness".
- e.6 (L142-144) ""Not a route" is a bold claim: an exact structure is never filed as not a route because a bound is not yet in hand; write what is missing and open the child that looks for it."
- e.7 (L229) "A dead branch is a brick, not an ending: it measured one face of the wall."
- e.8 (L256-258) "A tool already refuted on one object is still untried on another, and a tool that fails on a part with its neighbour folded in may succeed on the part alone."
- e.9 (L176-178) A withdrawn reading given as an example: "strike counts are not leftovers; a "31% leftover" read from a strike table was wrong and was withdrawn the same day". Class: withdrawn on a second measurement (stated reason only).
- e.10 (L266-271) The branch document must carry "Dead ends with the refuting instance" and sort remaining open items into "closed here, measurement with no structural content, root question in disguise, genuinely open on the part alone".

### f. LOOSE ENDS

- f.1 (L247-248) The toolbox is "to be extended as tools are tried"; this document does not say which were tried.

### g. CONSTRUCTION ARGUMENTS

No machine argument is made in this document. It prescribes the form:

- g.1 (L76-77) "does the finding move toward the answer's required form? What would break it, and why can the system not do that?"
- g.2 (L67-71) "State every law with its exact hypothesis, in the part's intrinsic parameters ... A law stated that way holds automatically for every copy of the part elsewhere in the system; that is how self-similarity is obtained for free".
- g.3 (L97-100) "Describing a part relative to another part during construction poisons the analysis: the other part's structure gets folded into the coordinate and hides the part's own laws (a fold that turned a two-tooth domino machine into something that looked like arcs and phases)."
- g.4 (L114-118) "Look for the exact region in which parts beyond the ones under study provably do nothing new ... Prove the cap and formalise it ...: it fixes the search space, names the one missing instrument".
- g.5 (L216-217) "Candidates for the answer are marked CANDIDATE on the node, with what would have to break them and why the system cannot, or "not yet shown"."

---

## 6. README.md (lines 1-709, whole file)

### a. OBJECTS

- a.1 The machine as a picture (L23-29): "A long track runs off in both directions, marked in evenly spaced slots; above it sits a row of toothed gears, one gear for every prime ... the tooth of the gear for the prime g lands on every multiple of g ... A slot that no gear ever stamps is an opening".
- a.2 The infinite machine, zero, the mirror (L31-40): "There is exactly one place on the number line where every gear's tooth is known to land at once: zero ... From there the machine is a perfect mirror: whatever it does at k it does in reverse at -k".
- a.3 The plain view (L44-46): "All the gears from 2 up stamp the plain integer line."
- a.4 The anchored view (L48-51): "Lock the first gears as an anchor and stamp everything relative to them. Locking 2 and 3 turns the line into columns: column k stands for the pair (6k-1, 6k+1)".
- a.5 Anchor (L52-57, L312-316): "The primes 2, 3, 5 locked as one object, cycle 30: six open numbers per cycle (1, 11, 13, 17, 19, 29 mod 30) making three twin slots".
- a.6 Machine {5..y} (L57-63, L306-307): "the gears are the primes 5 up to y turning over them ... its one tooth lands on the two column positions k = +-6^-1 (mod g)"; "Its period is the product of its gears".
- a.7 Window (L69-70, L324-326): "its certified range: the columns whose numbers lie below the square of the next prime."
- a.8 Record F(M) (L74-75, L337-339): "the longest stretch of consecutive columns with no opening"; "The blocked-count convention is F - 1."
- a.9 Budget inequality (L76-78, L342-346): "At the step from machine M to M + q', the budget is F(M) + q'. The budget inequality F(M+q') <= F(M) + q' is the project's target".
- a.10 The translation (L124-127): "gear g strikes column k if and only if k = +-6^-1 (mod g), i.e. g divides 6k-1 or 6k+1; the machine {5..y} is the sieve by all primes up to y on the two linear forms 6k +- 1; its record is the two-class Jacobsthal function of that sieve."
- a.11 The four parts (L133-135): ENGINE, MANIFOLD, VALVES, EXHAUST.
- a.12 Column k (L290-292); Gear g (L293-296); Tooth and tooth spacing d_g (L297-299): "their distance apart is d_g = 3^-1 (mod g), the "tooth spacing", the same rational one third for every gear".
- a.13 Real teeth and counterfactual gear (L300-301): "u_g = round(g/6) and g - u_g. A counterfactual gear keeps g and moves the two residues elsewhere."
- a.14 Strike / blocked; Opening (L302-305).
- a.15 Cycle (L317-319): "One turn of the anchor: the numbers 30j + 11, 13, 17, 19, 29, 31, i.e. the three twin slots at columns 5j + 2, 5j + 3, 5j + 5."
- a.16 Slot / twin slot (L320-321): "Anchor-open slots are k mod 5 in {0, 2, 3}".
- a.17 Run of a gear (L322-323): "One turn of gear q over the anchor: 30q numbers, q cycles, six hits at fixed fractions m/30 of the run, one m-set per class q mod 30."
- a.18 Section (L327-329): "The new part of the window when the machine grows from p to q: the columns with p^2 < 6k+1 < q^2."
- a.19 Stretch (L330-332): "Any run of consecutive columns anywhere in the period. Never a window".
- a.20 Alignment (L333-335): "Where and when the openings of a new gear line up with the openings of the machine below it inside the window."
- a.21 Gap (L336); Spectrum F_J(M) (L340-341): "the largest sum of J consecutive gaps; F_1 = F, F_2 the one-hole record."
- a.22 Rung (L347-348); Copies / phases (L349-350); Merge (L351-352).
- a.23 Chain / hit / hop (L353-356): "A run of consecutive old openings all struck by the new gear is a chain (or kill chain); each struck opening is a hit; the walk to the next opening hops over it."
- a.24 Letters a, b; padded letter (L357-359): "a = 2 round(q'/6) and b = q' - a (a + b = q', 3a = q' -+ 1); a gap of value q' (or a multiple) is a padded letter."
- a.25 Legal word (L360-361): "Consecutive gaps that are all legal letters with the nonzero classes strictly alternating (T3)."
- a.26 L(M), A_kill, J_max (L362-363): "L is the longest realised legal word; A_kill = L + 1 is the deepest chain the new gear can make; J_max = L + 2".
- a.27 Q*_J and the attainment identity (L366-368): "Q*_J is the widest stretch of J consecutive gaps whose J-2 middles form a legal word."
- a.28 Record law / phase reduction (L369-371).
- a.29 Corridor (L372-374): "What gears 5 and 7 forbid forever: the 15 open residues mod 35 that every opening must occupy".
- a.30 Literal cap, bare-word cap, PSORD (L375-377).
- a.31 Mirror (L378-379): "The symmetry k -> -k of the opening set; column 0 and the antipode are always open".
- a.32 d_0 (L380-382): "The first opening after column 0: the first column whose two numbers have no prime factor in the machine."
- a.33 Counterfactual family (L384-386): "All machines with the same gears and the real gears' symmetric two-tooth shape but the teeth moved. What holds on every member is structural; what fails on some member needs the real teeth."
- a.34 Pair statement, chain statement (L388-390): "F_2(M) <= F(M) + q' (one hole) and Q*_J(M) <= F(M) + q' for J >= 3 (chains)."
- a.35 Walk (L391-393): "From any column, step forward through blocked columns to the next opening; the layered walk builds the bigger machine's walk from the smaller one's plus the new gear's hits".
- a.36 Repulsion (L395-397): "Big blocked stretches have short neighbours".
- a.37 One word per object (L398-411): engine "pistons on the infinite camshaft"; "valve timing is the placement residue law"; "combustion = a strike; byproducts = the engine's q-smooth compounds; fuel = a manifold prime P, air = a smooth cofactor s, charge = s x P"; "back pressure = the manifold's strikes"; "knocking = an unexplained symptom".
- a.38 Two machines, the conjugacy (L412-415): "teeth at 0 and -2, dominoes {x, x+2} ... The conjugacy n -> 6^-1 (n+1) maps the wheels onto the anchored column coordinate exactly."
- a.39 The manifold's outlet (L423): "the manifold's outlet is p_1^2, the first square of a wheel prime."
- a.40 Ladder, retired as a framing (L439-440): "Kept only as the name of the certified record table F(M) for M = {5..q}, q = 5..41".
- a.41 Machine k, square part, band: the stack by squares (L445-452): "Machine 1 is the engine (primes 7..q over the anchor); machine 2 is the primes from q' to q'^2 run over [1, q#]; machine k+1 is the primes from the next prime above machine k's largest gear to the square of that first gear".
- a.42 Stack, tier, cut (L453-456): "cut_0 = q, cut_1 = q#, cut_2 = the manifold's period".
- a.43 Exhaust (L457-461); Home strike, echo (L462-463); Span (L464-465).
- a.44 Smooth zone, quiet zone (L466-469): "The quiet zone is the window of the machine {2..Q} seen from the stack."
- a.45 Free manifold, loaded manifold, core, tail (L470-473).
- a.46 Lane, round, kernel audit (L474-476).
- a.47 The origin algorithm and its bucket (L506-512): "For each divisor the program keeps one counter, its bucket: the distance from p to the next multiple of q, which is -p mod q. The buckets are gear q's phase at p".
- a.48 G(g) (L565-567): "the set of gaps h <= g with h = -p (mod q) for some prime q with q^2 <= p + g."
- a.49 Antipode (L660): "(P +- 1)/2".
- a.50 Record genealogy (L650-653): "records recruit runner-ups".
- a.51 Renewal factor (L700-702): "A closed-form lower bound on the chance of no opening strictly between two exposed endpoints".
- a.52 Flank statements (L691-693).

### b. EXACT LAWS

- b.1 (L52) "it strikes columns k = 1 and k = 4 of every five, leaving three".
- b.2 (L53-57, L312-316) Anchor counts: "six open numbers per cycle of thirty, and every later gear q leaves q - 6 of those cycles untouched per run of 30q, from the very next gear 7 on ... with 2, 3, 5, 7 locked (cycle 210, 48 open numbers) a gear strikes every cycle and nothing is untouched until q > 48". Status: stated; pointer docs/proof-search/anchor-235.md.
- b.3 (L63-65) "column 0, the pair (-1, 1): no turning gear strikes it, so it is always an opening, the mirror's centre, with equal gaps on either side of it."
- b.4 (L70-73, L324-326) Window equivalence. Status: kernel, "proofs/BlockedSlots.lean, twins_infinite_iff_survivor_in_window".
- b.5 (L76-78, L343-344) Budget inequality. Status: "It is a target, measured true at every computed step, never a law"; "eleven certified rungs".
- b.6 (L112-113) "The turning is fixed and fully understood (how many openings there are, where each gear strikes, what merges when a gear is added: all of that is proved)."
- b.7 (L136-142) Engine status: "eleven rungs of the budget inequality certified (records 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at q = 7..59; 31 -> 37 in the kernel) ... by theorem (E) the effective engine at every column is exact, from q = 1427 the longest blocked run of the prefix is the initial run, and the window statement is exactly d_0 <= W ... (measured by 10-58x to level 33,317)."
- b.8 (L143-147) Manifold status: "the parity law, the loaded record rule, the gap census law, the next-opening closed form and the smooth and quiet zone laws all in the kernel; the cover polynomial closes its counting theory on paper; its record in the quiet zone is a twin-prime gap at scale (924 after 187,907 at Q = 10^5 for every engine q = 5..13)".
- b.9 (L148-150) Exhaust status: "the cap (open iff twin prime on every window) and CutMono (unconditional from q = 5) are in the kernel; measured once with 0 exceptions; its first strike that is neither home nor echo is exactly p_1^2."
- b.10 (L152-154) Wall faces: "counting (dimension-2 sieve limit 4.27 against s = 2), transfer (rare among phase vectors is not never for real q), and order (the interaction order needed grows like K - 3)."
- b.11 (L189-190) "Eleven steps of the ladder are certified exactly, the record is a quarter of the window at every computed machine, and the uniform statement is open."
- b.12 (L298-299) Tooth spacing "the same rational one third for every gear (kernel)."
- b.13 (L304-305) "Openings are 3 of 5 columns for gear 5 alone, and prod(g-2) per period overall."
- b.14 (L318-319) "A gear q >= 11 stamps at most one number per cycle, so a cycle with all three slots blocked needs three gears."
- b.15 (L328-329) "Inside a section the previous machine is exact and the new gear is silent (kernel: the layer law)."
- b.16 (L338) Record values "(exact)".
- b.17 (L349-350) "each old opening dies in exactly two copies (kernel)."
- b.18 (L351-352) "Every gap of the bigger machine is an old gap or a merge of consecutive old gaps whose interior openings the new gear strikes at one phase (kernel: the merge law)."
- b.19 (L354-356) "Two consecutive openings can both be hit only if their gap is 0 or +-d (mod q') (kernel: the chain law)."
- b.20 (L361) "A realised legal word of m letters is exactly a chain of m+1 hits."
- b.21 (L362-365) "J_max = L + 2 (kernel: the word reduction). L is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at machines 11 to 53 (exact). L <= 2F(M+q')/q' + 1 (proved); its bare part is at most 5 forever (kernel); its padded part is open."
- b.22 (L367-368) "The attainment identity max(F_2, max_J Q*_J) = F(M+q') computes the next record from the old machine (exact, structural)."
- b.23 (L369-371) Record law: "(kernel at 17, exact to 41)".
- b.24 (L372-374) Corridor: "the 15 open residues mod 35 that every opening must occupy (kernel). Corridor arithmetic fixes where configurations sit, never how big they are (escape distance 1)."
- b.25 (L375-377) "Chains built from the two bare letters alone have at most 6 members forever (kernel); the bare part of L is at most PSORD(q' mod 210) <= 5, with 28 of the 48 classes at 2 (kernel)."
- b.26 (L378-379) Mirror: "records come in mirror pairs; the symmetry group is exactly Z/2 (kernel)."
- b.27 (L382) "F_2 >= 2 d_0 always".
- b.28 (L386-387) "The budget inequality fails on up to 0.6% of members, the chain statement on up to 0.1%, and L reaches 5 where the real machine has 2."
- b.29 (L389-390) Pair statement and chain statement: "Both open uniformly; both hold at every computed step."
- b.30 (L391-394) Walk: "(kernel: the nested next-opening formula). From column 0 its length is d_0; from q^2 it lands on a twin within 2 to 79 columns at every prime to 100,003 (exact)."
- b.31 (L395-397) Repulsion: "(measured; the suppression law and the renewal ladder are the measured and the rigorous sides of it)."
- b.32 (L415) Conjugacy "maps the wheels onto the anchored column coordinate exactly."
- b.33 (L448-450) Stack by squares: "about log2(q / log q) machines reach q#. A machine's square part [1, g_k^2] holds only its home strikes and echoes; on its band [g_k^2, g_{k+1}^2) exactly machines 1..k act, and a slot open under all of them is a twin." Status: stated in the glossary entry, no label.
- b.34 (L458-461) Exhaust: "Inside the window (cut_k, cut_k^2] every exhaust strike is a home strike or an echo ... (kernel: docs/proofs/23; CutMono unconditional from q = 5, so this holds at every cut)."
- b.35 (L464-465) Span: "Every gear of tier k+2 spans tier k; no gear of tier k+1 spans tier k, except at its silent top."
- b.36 (L466-469) Zone rules: "the smooth zone [1, Q], where a pair is open iff both members are q-smooth; the quiet zone (Q, Q^2], where a number is open iff it is q-smooth times at most one prime above Q".
- b.37 (L470-473) "Free: every gear above 2m (the record is a tiling by free dominoes, the parity law and the mex closed form hold). Loaded: ... the core gears (those at most F+1) decide the record by their arcs, the tail gears enter by their count only (the loaded record rule)."
- b.38 (L485-486) Origin algorithm: "the corrected algorithm was checked against every prime below 200,000".
- b.39 (L519-527) Divisor bound: "enough whenever the next gap is below 2 sqrt(p) + 1, which is true of every prime gap ever computed but not proved (it is a statement of Andrica type)"; "Divisors strictly below sqrt(p) are not enough: that rule reports 9 after 7, 25 after 23, 49 after 47, 121 after 113 (85 wrong answers below 200,000)"; "for p below 200,000 no gap exceeds 86."
- b.40 (L565-595) Theorem, next_prime(p) from p, with a five-step written proof. Status: written proof ("corrected in place on 5 September 2026", L8-9).
- b.41 (L602-626) Theorem, generalised version for any n >= 2, with a five-step written proof.
- b.42 (L634-643) Formation: "(kernel, [2.1])", "(kernel, [2.3])", "the "legal word" grammar (kernel, [2.2]-[2.3])"; the record computable "three ways that agree ... Exact at every computed step to 59."
- b.43 (L645-648) Made at the top: "the top three or four gears each remove the two or three openings a random stretch would keep, and the top gear alone accounts for one to three columns, every one an old opening (exact, full periods to 23; [3.11]".
- b.44 (L650-653) Self-similarity: "the ancestor is a runner-up of the machine below (not its record) in 7 of 8 steps, and the chain goes one to five generations deep".
- b.45 (L656-658) "Inside the section the machine below is exact and the new gear is silent: its whole new workload is its square and its products with the primes up to the horizon, one to three columns (kernel, [2.9])."
- b.46 (L660-664) Mirroring: "column 0 and the antipode (P +- 1)/2 are always open (kernel, [1.4], [3.12])"; "Record stretches come in mirror pairs at k and P - k - span, and no self-mirror stretch is ever word-legal at depth three or more, so every span count is even ([3.12]). The mirror is also an exact symmetry of the LP certificates."
- b.47 (L666-671) Repulsion figures: "after the record: 2.0, 3.0, 3.7, 2.6, 3.0 columns at machines 11 to 23 against ordinary gaps 2.9 to 4.7 ... (measured ...). No mechanism is proved."
- b.48 (L673-678) Real teeth: "the budget inequality fails at up to 0.6% of members, the increment law at 13-22%, and the alignment depth reaches 5 where the real machine has 2 ([5]). The real machine is a low-record outlier among its own counterfactuals (11th to 26th percentile), and its teeth sit exactly on the residue class where the relaxed machine's survivors are densest ([5.4]-[5.5])."
- b.49 (L689-690) "The bare half is capped at 5 forever (kernel); the padded half grows 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3 across the corpus".
- b.50 (L696) "the negative adjacency correlation is structural on 95% of the family and unproved."
- b.51 (L706-709) "the walk's Fourier transform is the pole-phase law and carries no information of its own beyond the opening set's, and the L1 character mass is identical across all counterfactual teeth (docs/novel/walk-transform-pole-identity.md); the CRT form of the record is the realisability CSP with no period ([2.8])."
- b.52 (L199, L207, L209) Repository counts: "300 merged entries" of alignment rules; "729 files" in proofs/; scripts "(486)".

### c. UNEXPLAINED REGULARITIES

- c.1 (L189-190) "the record is a quarter of the window at every computed machine".
- c.2 (L139-141) "from q = 1427 the longest blocked run of the prefix is the initial run"; d_0 inside the window "by 10-58x to level 33,317".
- c.3 (L363-364, L689-690) "L is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at machines 11 to 53"; "the padded half grows 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3 across the corpus and nothing bounds it."
- c.4 (L389-390) The pair statement and the chain statement "hold at every computed step" and are "open uniformly".
- c.5 (L393-394, L655-656) "from q^2 it lands on a twin within 2 to 79 columns at every prime to 100,003".
- c.6 (L436-437) The gluability anomaly: "the real teeth glue about 2.4 times more than the counterfactual family in exactly that one measure, unexplained".
- c.7 (L645-648) Records made at the top: the top three or four gears "each remove the two or three openings a random stretch would keep". Exact to 23; no mechanism.
- c.8 (L650-653) "the ancestor is a runner-up of the machine below (not its record) in 7 of 8 steps".
- c.9 (L666-671) Repulsion: "the three-gap record always has a tiny middle between two big flanks ... No mechanism is proved."
- c.10 (L676-679) "The real machine is a low-record outlier among its own counterfactuals (11th to 26th percentile), and its teeth sit exactly on the residue class where the relaxed machine's survivors are densest ... Coherence of the tooth spacings ... does not explain the outlier".
- c.11 (L663) "no self-mirror stretch is ever word-legal at depth three or more": cited to [3.12], no mechanism in this document.
- c.12 (L696) "the negative adjacency correlation is structural on 95% of the family and unproved."
- c.13 (L520-521) The next gap "below 2 sqrt(p) + 1, which is true of every prime gap ever computed but not proved".
- c.14 (L154) "the interaction order needed grows like K - 3".

### d. OWNER'S WORDS

- d.1 (L225-231) Provenance: "The gear-machine framing is this project's own: the primes as gears with teeth striking a track; the anchor 2, 3, 5 as one object; window, section and stretch as distinct things; the split into an engine and a manifold with valves between them (first named motor, wheels and clutch), the manifold built on the raw line as a domino machine; the stack of tiers with cuts, and the exhaust proved to have no bearing on the window. The vocabulary and the decomposition were introduced by [the owner, named in the text] in this repository ... with AI assistants running the lanes." Followed through: each of these is a glossary entry (L284-476).
- d.2 (L398-399) "One word per object (canonical, 2026-09-06; the owner's line engine -> valves -> manifold -> exhaust)." Followed through: glossary L398-411, retired words listed.
- d.3 (L410, L426-428) "back pressure = the manifold's strikes (owner's correction 2026-09-06; the exhaust's non-echo strikes are a separate object, first at p_1^2)"; "the manager had written the exhaust's non-echo strikes, which remain a separate object, zero inside the window and first at p_1^2". Followed: the correction is the entry.
- d.4 (L416-423) "The valves' mechanism (owner, 2026-09-06, kept in the words of that day, motor and wheels for engine and manifold): the motor is the engine, its pistons driving the prime gaps on an infinite camshaft; its combustion byproducts are the squares and compounds of its own primes (the q-smooth numbers); the clutch is the valve train that vents byproducts off the engine through the wheels' manifold into the exhaust. In the quiet zone every wheels-open number is byproduct times one wheel prime, each family (s, s') of smooth cofactors is a valve, the motor striking the cofactor vents every family but (1, 1), and the manifold's outlet is p_1^2, the first square of a wheel prime." What happened: the family decomposition and the quiet-zone rule are on record as measured/kernel (L143-147, L466-469); "The valves are closed by rule until the parts ledger ... has no open structural item" (L151-152).
- d.5 (L424-430) "Engine terms with one object each (owner, 2026-09-06)": combustion, back pressure, valve timing.
- d.6 (L439-444) "Ladder (retired as a framing, 2026-09-07) ... the owner's point is that building upward leaves unseen rungs that could kill the conjecture, whereas the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an ascent." Followed: ladder retired as a framing; no further development in this document.
- d.7 (L445-452) "Machine k, square part, band (the stack by squares, owner 2026-09-07)." Followed: the definitions are stated with "a slot open under all of them is a twin"; nothing further in this document.
- d.8 (L253-254) "The proof has one shape. A known object one can point at and say: this is always here, because the machine works this way, and nothing the machine does can prevent it." Listed under "how we work" (the method "lives in two skills (.claude/skills/theory-tree, generic, and the owner's principal-investigator skill)", L245-246). Status in this document: "the uniform statement is open" (L190).
- d.9 (L248-252) "Build the machine, then observe it ... report the mechanism (which parts, which states, what forces the outcome) before naming any theorem it resembles. Use the machine to find new mathematics; never spend a round translating known results into its language."
- d.10 (L255-282) The remaining how-we-work lines: "Parts in their own coordinates, then interfaces"; "The theory tree ... (the owner's predictions on it too)"; "benchmarks count operations, never wall time"; "Dead ends are bricks: keep a map of the wall"; ""not a route" is a bold claim"; "nothing personal in a public repository".
- d.11 (L239-245) Next projects: "Twin primes is the first of several problems where something called random is constructed deterministically and has not been understood: the digits of pi, the gaps between primes, the middle column of elementary cellular automaton rule 30 are the next candidates." Status: "They are not on this project's theory tree; they start when this one concludes".
- d.12 (L482-484) Origin: "The project began as a manual workbook: spreadsheets and hand-written code, learning basic number theory from no mathematical background while going."
- d.13 (L705-709) "The signal-processing and non-iterative ideas of the origin (stacking sin(remainder/n), CRT without iteration) were pursued". What happened: "the walk's Fourier transform is the pole-phase law and carries no information of its own beyond the opening set's, and the L1 character mass is identical across all counterfactual teeth ...; the CRT form of the record is the realisability CSP with no period ([2.8])." (See e.9.)

### e. CLOSINGS

- e.1 (L55-57, L314-316) Pushing the anchor past 2, 3, 5: "with 2, 3, 5, 7 locked (cycle 210, 48 open numbers) a gear strikes every cycle and nothing is untouched until q > 48, and with 2, 3 alone the cycles are single slots with no structure to see"; "So the anchor is 2, 3, 5 and stops there". Class: stated reason only (the arithmetic is given).
- e.2 (L80-87) The standard sieve route and counting: "they cannot reach 2: the parity barrier stops that method at 6 even under the strongest conjectures"; "The route does not escape parity, it relocates it: the window statement sits below the dimension-2 sieve limit, so no counting or density argument reaches it". Class: (iii) label (parity barrier, dimension-2 sieve limit) and (iv).
- e.3 (L117-122) "density arguments always end in the same logarithmic estimates that say nothing about where a particular opening lands ... its dead ends were the density-shaped ones." Class: (iv).
- e.4 (L185-188) "any class-count-only bound sharp enough to close the window would itself be the conjecture, so a proof has to use the specific residues the primes strike, not just how many." Class: (iii) "would itself be the conjecture", and (iv).
- e.5 (L373-374) Corridor: "Corridor arithmetic fixes where configurations sit, never how big they are (escape distance 1)." Class: stated reason only (one figure, "escape distance 1").
- e.6 (L382-383) The budget inequality at column 0: "asks the next twin pair to sit within half the budget (a twin-Bertrand statement, open)". Class: (iii) label ("twin-Bertrand").
- e.7 (L386-387, L673-676) A proof from formation rules alone ("structural"): "The budget inequality fails on up to 0.6% of members, the chain statement on up to 0.1%"; "the formation rules above all hold ..., while the sizes do not". Class: (i) repo data.
- e.8 (L439-444) The ladder as a picture of the proof: "retired as a framing, 2026-09-07 ... Not a picture of the proof". Class: stated reason only (the owner's point, d.6).
- e.9 (L705-709) The signal-processing and CRT-without-iteration ideas: "carries no information of its own beyond the opening set's"; "the CRT form of the record is the realisability CSP with no period". Class: (iii) label ("is the pole-phase law", "is the realisability CSP"), with one exact fact cited ("the L1 character mass is identical across all counterfactual teeth").
- e.10 (L661-662) The mirror as a source of more: "the symmetry group is exactly Z/2, so the mirror is worth one factor of two and never more". Class: (ii) kernel.
- e.11 (L678-679) "Coherence of the tooth spacings (the real spacing is one third of every gear) does not explain the outlier (theory_tree.md branch 6)." Class: cited to the tree; no instance quoted here.
- e.12 (L684-688) The one size statement: "The per-step form contains a twin-Bertrand postulate at column 0 ..., the direct window form sits below the dimension-2 sieve limit, and every class-count-only method is provably insufficient; the real teeth must enter and no instrument on record turns them into a size bound". Class: (iii) and (iv).
- e.13 (L524-527) Origin algorithm rules: "Divisors strictly below sqrt(p) are not enough: that rule reports 9 after 7, 25 after 23, 49 after 47, 121 after 113 (85 wrong answers below 200,000). And the search cannot be capped at sqrt(p): the next prime after 13 is 17 (gap 4 > 3.6)". Class: (i).
- e.14 (L151-152) "The valves are closed by rule until the parts ledger ... has no open structural item." Parked by rule, not one of the five kinds.
- e.15 (L182-183) "the project does not follow the Maynard-Tao line and does not chase the number 246." Class: stated reason only (e.2).

### f. LOOSE ENDS

- f.1 (L113-115, L333-335) "The alignment is the open half: where, inside the window, the teeth of all the gears line up to leave a column open."
- f.2 (L141-142) "Three structural items stay open (L(M) bounded; the chain statement on the band; a monotone functional of the merge closure)."
- f.3 (L190) "the uniform statement is open."
- f.4 (L309-311) "There are more views than these (the walk, the residue vector, the gap word, the covering LP)".
- f.5 (L365) "its padded part is open."
- f.6 (L383) "a twin-Bertrand statement, open".
- f.7 (L389-390) Pair statement and chain statement: "Both open uniformly".
- f.8 (L428-430) "Valve timing: the phase relation between the engine's open residues and the manifold's families (the valves' placement residue law)": named, not stated.
- f.9 (L435-438) "Knocking is a symptom with no settled timing cause ... a knock is retired when its cause is a law."
- f.10 (L450-451) "Cycles (the anchor's 30-turns) are classified per machine as open, closed or mixed." Nothing follows in this document.
- f.11 (L683-688) "The one size statement. The record stays below the window's growth, F(y) < y^2/6, for every y. Every formation rule is proved; this is not."
- f.12 (L689-693) "The padded half of the alignment depth ... The smallest unproved statements are flank statements: the two gaps around an occurrence of the letter a sum to at most F + b, around the padded letter q' to at most F, around the pair (a, b) to at most F".
- f.13 (L694-696) "The mechanism of repulsion. Why the neighbours of a big stretch are small, as a residue statement about the gears' phases at an opening (the left tiling is the negated right tiling, gear by gear)".
- f.14 (L697-699) "Record genealogy as a theory ... Exact at 8 steps, untested as a theory."
- f.15 (L700-702) "The renewal factor ... named as the entire remaining gap between the rigorous exposure bound and sufficiency, never built ([6.5])."
- f.16 (L703-704) "The walk as the object ... measured short and never bounded."
- f.17 (L239-245) The next projects (pi digits, prime gaps, rule 30, and those behind them) "start when this one concludes".

### g. CONSTRUCTION ARGUMENTS

- g.1 (L33-40) "Run the whole infinite machine and every gear's phase eventually comes round together, so somewhere every residue aligns; the trouble is that "somewhere" is once per the product of all the primes, unimaginably far out, while the twins we need sit near the start." Stopped at L35-36 (that sentence).
- g.2 (L63-65) "column 0, the pair (-1, 1): no turning gear strikes it, so it is always an opening, the mirror's centre, with equal gaps on either side of it." Stopped there.
- g.3 (L70-71) "Inside the window an opening is not just a candidate but an actual twin prime pair, because any composite below that square is already caught by a gear in the machine".
- g.4 (L74-78, L343-346) "If the record stays below the window's growth, an opening is forced inside every window, and twins are infinite." Stopped at L77-78: "It is a target, measured true at every computed step, never a law."
- g.5 (L85-91) "a proof must use where the primes strike, not how many times ... a class-count method is blind precisely because it sees only the count of teeth, which is symmetric between the two and says nothing about position."
- g.6 (L100-104) "Each prime, once found, starts turning: from then on it strikes every g-th column forever, and nothing else about it ever changes. A gear is exactly that: one fixed tooth, one fixed period, no memory, no choice. What the machine does at any column is the sum of what its gears are doing there, and a new prime is simply a column that every gear happened to miss."
- g.7 (L108-115) "the gears turn at fixed rates, so every relative position of their teeth comes round once per period ... The turning is fixed and fully understood ... The alignment is the open half". Stopped at L113-115.
- g.8 (L53-57) The anchor: "every later gear q leaves q - 6 of those cycles untouched per run of 30q ... The anchor cannot be pushed further".
- g.9 (L318-319) "A gear q >= 11 stamps at most one number per cycle, so a cycle with all three slots blocked needs three gears."
- g.10 (L380-383) "F_2 >= 2 d_0 always, so the budget inequality at column 0 asks the next twin pair to sit within half the budget". Stopped at L383: "(a twin-Bertrand statement, open)."
- g.11 (L384-386) "What holds on every member is structural; what fails on some member needs the real teeth." Stopped at L687-688: "the real teeth must enter and no instrument on record turns them into a size bound".
- g.12 (L421-423, L433-435) "the motor striking the cofactor vents every family but (1, 1)"; "a charge burns when the engine strikes its air (any family with s > 1). Family (1, 1) is the pure charge, fuel with no air, the only one that never burns: the twin primes." Stopped there (valves closed by rule, L151).
- g.13 (L439-444) "building upward leaves unseen rungs that could kill the conjecture, whereas the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an ascent." Stopped at L444.
- g.14 (L448-450) "A machine's square part [1, g_k^2] holds only its home strikes and echoes; on its band [g_k^2, g_{k+1}^2) exactly machines 1..k act, and a slot open under all of them is a twin." Stopped at L450.
- g.15 (L458-461) "Inside the window (cut_k, cut_k^2] every exhaust strike is a home strike or an echo, so the exhaust has no bearing on engine, manifold or valves there".
- g.16 (L634-643) "Adding a gear q' to a machine is laying q' copies of the old pattern end to end, one per phase, and every old opening dies in exactly two of the copies. So every new blocked stretch is a merge of consecutive old stretches, and the record grows only by merging. Which old stretches can merge is decided by residues alone ... The record of the bigger machine is therefore computable from the smaller one". Stopped at L683-684: "Every formation rule is proved; this is not."
- g.17 (L656-658) "Inside the section the machine below is exact and the new gear is silent: its whole new workload is its square and its products with the primes up to the horizon, one to three columns".
- g.18 (L661-664) "the symmetry group is exactly Z/2, so the mirror is worth one factor of two and never more"; "no self-mirror stretch is ever word-legal at depth three or more, so every span count is even".
- g.19 (L694-696) "the left tiling is the negated right tiling, gear by gear". Stopped at L696: "structural on 95% of the family and unproved."
- g.20 (L697-699) "If the assembly of records from runner-ups has bounded branching, the growth per step is bounded by the pieces' growth." Stopped at L698-699: "untested as a theory."
- g.21 (L556-558) "a composite number has a prime factor at most its square root, so the small primes decide everything below the square of the next one."
- g.22 (L575-591) The origin proof: Step 3 "p + h has a prime factor q with q^2 <= p + h <= p + g, so q is a trial divisor"; Step 5 "Every even h < g lies in G(h), hence in G(g) because the divisor set for g contains the divisor set for h". Complete as a written proof (L593-595).
- g.23 (L703-704) "Any proof must locate the next opening after a point at every scale; the layered walk from column 0 and from q^2 is that object". Stopped at L704: "measured short and never bounded."

---

## 7. research/proof/fields.md (lines 1-767, whole file)

Quotes drop the source's backticks and bold markers; the wording is otherwise the document's. The document's own header (L3-13): "Theorist lane (Fable), 2026-09-11 (late)"; parent "research/proof/proof_skeleton.md Part IV.4 (the demand: a mechanic of the origin that is not a count) and research/proof/the_wall.md 5o"; "Every number this document relies on is written into it. Nothing is committed; the tree and the proof document are not edited." Section 0 is headed "Pre-registered (written before any script of this branch ran; the scorecard is filled in section 9)" (L20); the scorecard is in section 10 (L712-726).

### a. OBJECTS

- a.1 The line, a gear, the fold, the survivors S (L24-26): "The line: the counting numbers. A gear of size g strikes g, 2g, 3g, .... The fold is the two gears 2, 3; its survivors S are the numbers neither strikes: 1, 5, 7, 11, 13, 17, 19, 23, 25, ..., i.e. every 6j - 1 and 6j + 1."
- a.2 Column, members, class (L27-30): "Column k (k >= 1) is the pair (6k - 1, 6k + 1); 6k - 1 is its left member and 6k + 1 its right member ... The class of a survivor is +1 if it is = 1 (mod 6) (a right member) and -1 if = 5 (mod 6) (a left member); the class of a product is the product of the classes".
- a.3 Prime gear (L31-33): "A prime gear is a prime p >= 5; it is a survivor, of class eps_p, in column k_p (p = 6 k_p + eps_p). P_- are the primes of class -1 (5, 11, 17, 23, 29, 41, ...), P_+ those of class +1 (7, 13, 19, 31, 37, 43, ...)."
- a.4 Omega (L34-35): "Omega(n) is the number of prime factors of the survivor n counted with multiplicity (Omega(1) = 0); Omega_-(n) counts the factors in P_- with multiplicity, Omega_+(n) those in P_+."
- a.5 Field j (L36-39): "Field j (j >= 1), written F_j, is the set of survivors with Omega = j: F_1 is the primes >= 5 (each gear's own size, its home strike); F_2 the products of exactly two primes >= 5 (25, 35, 49, 55, 65, 77, 85, 91, 95, 115, 119, 121, ...); F_j the products of exactly j primes >= 5 ... The fields partition S \ {1}."
- a.6 The square field (L38-39): "The square field Q = {p^2 : p >= 5 prime} is the diagonal of F_2."
- a.7 Hit, H_j, blind, B_j (L40-42): "A field hits a column k (on the left / on the right) if its left / right member lies in the field. H_j is the set of columns hit by F_j; a column is blind to F_j if F_j does not hit it, B_j is the set of such columns."
- a.8 The overlay (L42-43): "The overlay of fields >= 2 is F_2 u F_3 u ... = the composite survivors; its column set is H_2 u H_3 u ...".
- a.9 The dilate (L44): "The dilate of a set A by g is g.A = {g a : a in A}."
- a.10 The engine at q, q', the sight (L45-47): "The engine at q is {5..q}, the prime gears from 5 to q; it strikes a survivor it divides; q' = nextprime(q); its sight is [1, q'^2): there a survivor is struck iff it is composite (skeleton 3), so on the sight the struck set is exactly the overlay of fields >= 2."
- a.11 Sections (L48-51): "The finer section at the prime p is the columns strictly between p^2 and p'^2 (p' = nextprime(p)), engine {5..p}; the sections of the construction are [p_k^2, p_{k+1}^2) (skeleton 4), engine {5..q}, q = prevprime(p_{k+1}), columns a + 1 .. b - 1 with 6a + 1 = p_k^2, 6b + 1 = p_{k+1}^2. Bases and links as in origin_mechanic.md 0.1."
- a.12 Twin column, both-F_j column, struck column (L52-55): "A twin column: both members in F_1. A both-F_j column: both members in F_j (j = 1 is the twin). Struck column: some member in a field >= 2. So: column k is a twin iff k is blind to every field >= 2, i.e. k in B_2 n B_3 n ... (definition; the target of task (3) is a rule for that intersection that is not a count)."
- a.13 Column signature (L56-58): "The column signature of a struck column is the multiset of Omega values of its composite members ((2), (3), (2, 2), (2, 3), ...). A column is hit by exactly one field if its signature has one distinct value."
- a.14 The mirror about 6gm, symmetric pair, through g (L59-62): "the map n -> 12gm - n. It sends S to S, swaps the classes, sends column gm + t to column gm - t with sides swapped, and sends multiples of g to multiples of g. A symmetric pair of F_j about 6gm is {n, 12gm - n} with both in F_j; it is through g if g | n."
- a.15 Radius, innermost radius (L98-101, L222-225): "the pairs {6m - i, 6m + i} (i = 1, 5, 7, 11, 13, ...) with both members in F_{j-1}; the innermost radius i = 1 is the column m with both members in F_{j-1}, a twin column for j = 2"; "the radii at which 6m +- i in S".
- a.16 Depth of a field in a section, J (L63-66): "F_j is empty below 5^j (the least product of j primes >= 5), so a section below p'^2 holds fields 2 .. J with J = floor(2 log_5 p') ... Cited, not re-measured."
- a.17 Cube-core, cube-core-open (L67-68): "The cube-core of the section at p': the gears below p'^{2/3}; a column is cube-core-open if no such gear strikes it."
- a.18 Height (L69-70): "the four record runs of origin_mechanic.md table E (m23 at column 12,694,429, 33 columns; m29 at 200,906,186, 42; m31 at 1,468,940,243, 57; m37 at 90,816,580,903, 87), every column struck."
- a.19 R_p (L75-76): "R_p the survivors with no prime factor below p."
- a.20 Periodic subset (L83-84, L203-204): "A subset A of S is periodic with period P (6 | P) if for n in S, n in A iff n + P in A."
- a.21 The dilation map (L356-360): "F_{j-1} -> F_j, m -> p m, one map per prime p, each injective; their images cover F_j (E2) ... In columns the map is origin_mechanic.md D2: (i, s) -> (p i + s k_p, eps_p s)".
- a.22 The hand-up (L361-364, L497-498): "the field F_j of a section is assembled from the fields F_{j-1} of the lower stretches (lo/p, hi/p), one per prime p <= q, and the whole recursion bottoms out at the primes of those stretches: the gears of the lower machines (the hand-up, skeleton 6)"; "the twins below feed the strikes above (the hand-up), never openings."
- a.23 Controls (L385): "20 random stretches of the run's length at columns uniform in [x/2, 2x]."
- a.24 Core-open, pins, exceptions, tail gear (L430-433, L248): "Cube-core = the gears below p'^{2/3}; "core-open" = columns of the section no cube-core gear strikes; "pins" = the F_2 strikes on core-open columns, each g x r with g >= p'^{2/3} the least factor and r prime; "exceptions" = strikes on core-open columns that are not of that form (E7 says none)"; "the tail gear g (g >= p'^{2/3})".
- a.25 Tail cofactor (L248-250): "the cofactor u = (6c + s)/g is prime, i.e. u is open under the engine {5..sqrt(p'^2/g)} on the stretch (p^2/g, p'^2/g)."
- a.26 The bifurcation of the fold under dilation (L493-495): "the column m (its two members at distance 2) dilated by g becomes two columns gm -+ k_g, mirror images about column gm, the members now at distance 2g and on the sides -eps_g, +eps_g (swapped when g = -1 (mod 6))."
- a.27 The nulls of the off-axis test (L538-540, L568-569): "the null "the partner is in F_2 at the section's F_2 density""; a "global null" and a "local-density null" column (L542); "The local-density null changes nothing (the density gradient along the section is not the cause)."
- a.28 Relabelling (L617-619): "let C be the composite survivors on the sight and {F_j} its partition by Omega. Any relabelling {F'_j} of C (any partition of the same set)".
- a.29 The column sign and O^- (L625-629): "the column sign of length_face.md is sigma(k) = (-1)^{Omega(L_k) + Omega(R_k)}, the parity of the sum of the two members' field indices, and a twin column is the column with field indices (1, 1)"; "a set (O^-, the open columns with odd index sum)".
- a.30 E8 as a fixed-point object (L643, L751-753): "E8 is a fixed-point statement: openings here are columns whose tail cofactors are strikes there"; "E8 as an object: the twin as the fixed point "open here, every tail cofactor struck there"."
- a.31 Phantom pin and the control (L754-756): "the control is the tooth family with only the tail gears' cofactors freed (origin_mechanic.md 10's control, now with the fields' labels on the cofactors: a phantom pin is a pin whose cofactor is not in F_1)."

### b. EXACT LAWS

- b.1 E1, the fields partition the struck set on the sight (L182-187): "the struck set on the sight is F_2 u F_3 u ... u F_J with J = floor(2 log_5 q') (5^J <= q'^2 < 5^{J+1}), a disjoint union. Every twin column of the sight is a column blind to all of F_2 .. F_J, and conversely." Status: "PROVED (definitions). Gate: the twins computed as B_2 n ... n B_J equal the twins computed by primality, 0 mismatches at 20 sections and 13 sights".
- b.2 E2 / T1, the nesting per field (L74-76, L189-192): "F_j = union over primes p >= 5 of p.F_{j-1} ... with p = the least prime factor the representation is unique, so F_j = disjoint union over p of p.(F_{j-1} n R_p)." Status: "PROVED. (Origin_mechanic.md D3, restricted to one depth.)"
- b.3 E3 / T2, every field is the primes dilated by 5 (L77-82, L194-201): "F_j n 5S = 5.F_{j-1} (j >= 2)"; "F_{j-1} = (F_j n 5S)/5 and, iterating, F_1 = (F_j n 5S n 5^2 S ... )/5^{j-1}: the primes are read off any field by dividing its multiples of 5^{j-1} by 5^{j-1}. Likewise F_1 = sqrt(Q)." Status: "PROVED. Gate: ... 0 mismatches at 20 sections and 13 sights (table 2.1, "T2")." Stated consequence (L199-201): "a closed form for the hit set of any field (its "location rule") is a closed form for the primes; no field has a location rule that the primes do not have."
- b.4 E4 / T3, no field is periodic; the overlay on the sight is (L83-89, L203-211): "no F_j is periodic, for any j. The overlay F_2 u ... u F_J on the sight is the struck set of {5..q}, which in the column is the union of the residues +-k_g (mod g) (skeleton 2), periodic with period prod g." Status: "PROVED." "So the fields are an aperiodic partition of a periodic set: the periodicity lives in the union and in nothing finer."
- b.5 E5 / T4, the class rule per field (L90-94, L213-217): "chi(n) = (-1)^{Omega_-(n)} (fold_mechanic.md F7), so a member of F_j is a right member iff its count of class -1 factors is even, a left member iff odd. For j = 2: right members are P_- P_- and P_+ P_+, left members P_- P_+. The square field is right-only". Status: "PROVED. Gate: 0 class-rule mismatches and 0 squares on the left at 20 sections and 13 sights".
- b.6 E6 / T5, the mirror law of a dilate (L95-104, L219-230): "g(6m - 1) = 6(gm - k_g) - eps_g and g(6m + 1) = 6(gm + k_g) + eps_g"; "the symmetric pairs of F_j through g about 6gm are the dilates of the pairs {6m - i, 6m + i} with both members in F_{j-1} ..., and the innermost radius i = 1 is the both-F_{j-1} column m: for j = 2 a twin column." Status: "PROVED. Gate: ... 0 mismatches over 171,243 axes in 18 sections (table 2.1, "T5")." In table 2.1 the T5 gate reads "(not run)" at base 7 link 2 (L288) and base 3 link 3 (L290).
- b.7 E7 / T6, the blind sets of the deep fields (L105-111, L232-241): "A member n of F_j below p'^2 satisfies lpf(n)^j <= n < p'^2, so lpf(n) < p'^{2/j} ... Hence F_j is blind to every column open under {5..p'^{2/j}}, a periodic set with two residues per gear"; "on the cube-core-open columns a column is a twin iff it is blind to F_2, and F_2 there consists of products of two primes from the band [p'^{2/3}, p'^{4/3})." Status: "PROVED (the two-prime lemma, kernel CoreLeftover.primeOrSemiprime_of_rough_lt_cube, in the fields' coordinate; S17 gives the sharp thresholds nextprime(t)^j; cited). Gate: 0 exceptions to the confinement at every j >= 3 in 20 sections, and 0 non-F_2 strikes on cube-core-open columns (section 5)."
- b.8 E7, the square field part (L111-113, L241-245, L422-428): "The square field is empty in every finer section (p^2, p'^2) (no prime strictly between p and p'), and in the construction section [p_k^2, p_{k+1}^2) it is {r^2 : r prime, p_k < r < p_{k+1}} ... i.e. the cuts of the construction are the square field (c_{k+1} = p_k^2) and the finer sections of 8e are its gaps." Status: "PROVED (definitions); gate in section 5". Measured (L422-425): "Empty in every finer section (12 of 12); in the construction sections it is the squares of the primes strictly between p_k and p_{k+1}: [25, 49] in [9, 121); [49, 121, 169, 289, 361, 529] in [25, 841); 25 squares ... in [121, 16129); 11 in [49, 2809); 136 in [841, 727609); 393 in [2809, 7946761); 33 in [169, 29929). Every one a right member (E5)." Scorecard L716: "the lower machine's squares in 7 of 7 construction sections".
- b.9 E8, the twin as "open here, struck there" (L247-256): "A column c of the section is struck through the tail gear g (g >= p'^{2/3}) on side s iff c = +-k_g (mod g) and the cofactor u = (6c + s)/g is prime ... So: c is a twin iff c is cube-core-open and every tail cofactor of c is composite (struck at its own scale by a lower engine)." Status: "PROVED (E2 + E7). Gate: twins computed as "cube-core-open and unpinned" equal the twins directly, 0 mismatches at 20 sections".
- b.10 Overall status line (L706-710): "PROVED (in writing): E1-E8. Kernel: none new (E7 is primeOrSemiprime_of_rough_lt_cube per depth; E6 is D2 read twice)."; "MEASURED: tables 2.1, 2.2, 4, 5, 6; the new readings (the alternating bias, the off-axis sign split, the uncapped growth) by two methods or on two or more sections each."; "ROOT: 8.1, 8.2."
- b.11 P1 gates (L126-132, L292-296, L714): "The column sieve gives the eight twin gears of machine 2 in [9, 121) at columns 2, 3, 5, 7, 10, 12, 17, 18"; "the 301-rough members of base 3 link 3 by Omega = 1, 2, 3, 4 are 14,218,065 / 10,991,941 / 192,920 / 0"; "the twin counts 276, 29, 6,224, 74, 48,249, 455". Status: "CONFIRMED (a), (b), (c) in full, after correcting the gate's reading of table A's depth".
- b.12 Table 2.1, the fields in 20 sections (L269-290). Status: measured; the five gates (T2, class, squares on the left, T5, twins-from-fields) read 0 in every row where run. Largest row, base 3 link 3 [16129, 260467321) (L290): 43,408,531 columns, twins 1,027,948, struck 42,380,583, both struck 30,218,414, J = 12, F_2 31,420,800 members on 25,902,245 columns, F_3 25,945,536, F_4 11,313,381, down to "F_12: 1".
- b.13 Table 2.2, the fields on 13 machine sights q = 7..53 (L300-314). Status: measured. First row q = 7: 19 columns, 9 twins, 10 struck, J = 2; last row q = 53: 579 columns, 92 twins, 487 struck, J = 5.
- b.14 Reading 1, period (L318-323): "the hit set of F_2 in [9, 121) is the full two-tooth progression of {5, 7} on the 18 columns (10 hit columns = the CRT count 18 - 8), because every cofactor there is below 25 and so prime; from the first section holding a composite cofactor (125 = 5 x 25 at q = 11) the progression of gear 5 is split between F_2 (5 x prime) and F_3 (5 x semiprime), and the split follows the primes among the cofactors, which have no period." Status: by E4 "a proof"; the table instance is measured.
- b.15 Reading 2, the alternating side excess (L324-335, L717): "in the three largest sections F_2 has more right members (15,710,837 against 15,709,963; 526,287 against 525,909; 51,270 against 51,106), F_3 more left ..., F_4 more right again ...: 9 of 9 signs as predicted (P4)"; "The bias is of relative size 3 x 10^{-5} to 3 x 10^{-3} here and is not a covering constraint." Status: measured on three sections, P4 "CONFIRMED 9 of 9 signs".
- b.16 The primes' own side counts (L330-332): "the primes themselves lean to class -1 (F_1 left / right: 7,109,338 / 7,108,727 at base 3 link 3; 268,131 / 267,912 at base 7 link 2; 29,275 / 29,187 at base 5 link 2; 932 / 914 at base 3 link 2)". Status: measured, four sections.
- b.17 Reading 3 and section 3, the share each field carries (L336-340, L366-369): "By members, F_2 carries 1.000, 0.61, 0.46 of the composite members along the chain from base 3 (links 1, 2, 3) and 0.56, 0.45 along base 7"; "By columns hit, F_2 carries 0.61 of the struck columns at base 3 link 3 (25,902,245 of 42,380,583), F_3 0.52, F_4 0.25, F_5 0.074, F_6 0.015, F_7 0.0025 (the shares overlap, since 30,218,414 columns are both-struck)." Status: measured.
- b.18 Reading 4, both-F_j columns (L341-344): "Twin semiprimes (both members in F_2) are 525 against 276 twin primes at base 3 link 2 and 5,518,555 against 1,027,948 at link 3 (5.4 times); both-F_3 3,853,998; both-F_4 607,520; both-F_5 28,043; both-F_6 519; both-F_7 3 ... No both-F_j column exists for j >= 8 in any section run." Status: measured.
- b.19 Reading 5, columns hit by exactly one field (L345-350): "The share falls with the section's top: 1.000, 0.786, 0.523 along base 3; 0.896, 0.650 along base 5; 0.847, 0.589 along base 7; and among them F_2 is the field in 0.73, 0.47 (base 3 links 2, 3)"; "The finer sections at p = 23..53 sit at 0.73 to 0.94 (P5's origin clause is refuted at one of eight, p = 43: 0.729), with F_2 the single field in 0.71 to 0.84 of them." Status: measured.
- b.20 Which field a strike belongs to (L373-378): "By E2, the strike of gear g on column c (side s) is in F_j iff its cofactor (6c + s)/g is in F_{j-1}. So the field labels on the teeth of g in the section are the field labels of the stretch (lo/g, hi/g) at scale 1/g, read through the affine map". Status: by E2 (proved).
- b.21 Section 4, origin against height (L387-407). Status: measured on four record runs, 20 controls each. One-field share 0.667, 0.381, 0.404, 0.425 at m23, m29, m31, m37; "2+3 is the mode at m29, m31, m37: 16 of 42, 20 of 57, 22 of 87"; "Along the chain from base 3 the mode moves from 2 (10 of 10; 849 of 2,391) to 2+3 (9,545,411 of 42,380,583 at link 3, against 4,841,895 for 2 and 5,518,555 for 2+2)"; P5 "origin clause held at 7 of 8 (refuted at p = 43, 0.729), height clause held at 3 of 4 (refuted at m23, 0.667 and F_2 share 0.364); the direction held at every pair (every origin section above every run)."
- b.22 Section 5, confinement measured (L413-420): "every member of F_j lies in a column struck by a gear below p'^{2/j}: 0 exceptions in 20 sections"; "at the finer section at p = 53 (p' = 59): F_3 to the teeth of {5, 7, 11, 13} (bound 15.16), F_4 to {5, 7} (7.68), F_5 to {5} (5.11: the one member is 3125 = 5^5). At base 7 link 2 (p' = 2819): F_3 to the 44 gears below 199.56, F_4 to the 14 below 53.09, F_5 to the 7 below 23.99, F_6 to {5, 7, 11, 13}, F_7, F_8 to {5, 7}, F_9 to {5}."
- b.23 Section 5, the cube-core against F_2 (L435-462). Status: measured. "E8 holds as a gate at 20 of 20 (twins = core-open and unpinned); the exceptions column is 0 throughout"; "P7's ratio clause [1.3, 3] is refuted at 2 of 8 finer sections (p = 29: 4.00; p = 41: 3.33)"; "The pins per tail gear fall with the gear as the cofactor range (p^2/g, p'^2/g) shrinks: at base 7 link 2 from 1,093 pins for g = 211 to 0 for g = 2797, 2801 and 1 for g = 2803; at base 3 link 2 from 39 for g = 29, 31 to 1 for g = 113." The table (L437-455) has 19 rows: twelve finer sections and seven construction sections; base 3 link 3 is not a row.
- b.24 The pins written out (L464-471): at the finer section p = 29 "(142, L, 23 x 37), (145, L, 11 x 79), (145, R, 13 x 67), (150, L, 29 x 31), (150, R, 17 x 53), (152, R, 11 x 83), (157, R, 23 x 41), (158, R, 13 x 73): 8 pins on 6 columns, two columns pinned twice (145 and 150), and the two unpinned core-open columns are the twins"; "At p = 17 (columns 49..59, cube-core {5, 7}, 3 core-open, twins 52, 58) the single pin is (53, R, 11 x 29)." Status: exact instances.
- b.25 What the blind sets say (L473-478): "B_j (j >= 3) contains the open set of {5..p'^{2/j}}, periodic and closed-form; B_2 contains no periodic set beyond the twins themselves (every residue class mod every gear holds F_2 members: the teeth of g hold g x prime). So the intersection B_2 n B_3 n ... n B_J is B_2 n (cube-core-open) in effect, i.e. "core-open and unpinned" (E8), and the closed-form part of the intersection is the cube-core's open set, a CRT set of density prod_{g < p'^{2/3}} (1 - 2/g) on the section". Status: stated under the heading "exactly"; no separate proof label.
- b.26 Every twin reappears as a mirror pair (L493-498): "every twin column of the line reappears, once per prime g, as a mirror pair of F_2 hits at distance 2k_g about 6gm, and every both-F_{j-1} column as a mirror pair of F_j." Status: "E6's first sentence" (proved).
- b.27 The identity P6(a) (L500-502): "The symmetric F_2 pairs through g about 6gm, counted on the section's members divisible by g, equal the prime pairs {6m - i, 6m + i} in the cofactor range, at every gear 5, 7, 11, 13 and every one of 15 sections (table below, "through = direct"): 0 mismatches." Status: measured identity, 15 sections.
- b.28 The growth P6(b) (L504-529): "The mean grows monotonically over the 13 sights (2.00 to 16.42) and along the chain (2.00, 46.83, 110,944), and the twin's share of the symmetry falls (0.500 to 0.015; 7 x 10^{-7} at link 3). With the radius capped at 601 the per-axis mean FALLS along the chain (2.00, 28.25, 6.52 at links 1, 2, 3, the last on 89,503 sampled axes)". Status: measured; base 3 link 3 on "40 sampled axes, all radii" (L510).
- b.29 The radial profile (L529-534): "The radial profile is flat: at link 3 (89,503 sampled axes) the pairs at radii 1, 5, 7, 11, 13, ... number 2,594; 3,534; 3,170; 2,865; 2,795; ...; 2,599 at 61, with the bumps at 5, 25, 35, 55 (3,534; 3,428; 4,103; 3,857) and 7, 49 (3,170; 3,135) being the radii i divisible by 5 or 7 ... The radius-1 term (the twin) is one term of a flat profile: nothing distinguishes it from radius 11 or 61 but its position." Status: measured.
- b.30 Off the multiples of g, P6(c) (L538-574). Status: measured twice. Finer sections: "all 44 cells with hits within 3 sd (z from -2.36 to +2.53)" (L544). Construction sections (L545-556): base 3 link 2, g = 5: 518,445 off-axis hits, 236,128 symmetric against a global null 232,396 (+10.42); "hits coprime to m: 214,610 / 216,685 (-6.01)"; "hits sharing a prime with m: 21,518 / 15,715 (+62.45)". "The second measurement found the mechanism, the same at 12 of 12 cells: the mirror n -> 12gm - n preserves divisibility by every prime of gm" (L560-561). The exact statement (L569-571): "the symmetric structure of F_j about 6gm is carried by the primes dividing 6gm and by nothing else; through each such prime l it is the additive pairing of F_{j-1} about 6gm/l; pairs coprime to the axis are below the null."
- b.31 Section 7, the table of location rules (L580-587). F_1: "none: the primes | the root". Square field: "{(r^2 - 1)/6 : r prime}, right members only; the cuts c_{k+1} = p_k^2 ... | PROVED (E5, E7), 20 of 20 sections". F_2: "{p k_r + eps_r k_p} over primes p <= r, side eps_p eps_r; equivalently the teeth of each gear g thinned by the primality of the cofactor; F_1 = (F_2 n 5S)/5 | PROVED (E2, E3); no closed form without the primes". F_j, j >= 3: "union_p p.F_{j-1}; confined to the columns struck by {5..p'^{2/j}} ... | PROVED (E2, E3, E7); 0 exceptions to the confinement at 20 sections". The overlay: "the struck set: union_g {+-k_g (mod g)}, periodic with period prod g | PROVED (skeleton 2; E1, E4)". Mirror axes: "every multiple of 6g for every prime g ... | PROVED (E6) + measured (section 6)".
- b.32 8.2 (i), relabelling invariance (L617-621): "Any relabelling {F'_j} of C (any partition of the same set) has the same complement, the same twins, the same overlay. So no property of the labels that is invariant under relabelling ... can decide the complement." Status: stated as "Set-theoretic, before any sieve"; L677-678 "a set-theoretic brick in front of the parity brick."
- b.33 8.2 (iii), the set O^- (L624-632): "LF3 / LF4 (length_face.md 3.1) exhibit, at each q = 11 .. 53, a set (O^-, the open columns with odd index sum) with the same sieve data as the open set to square-root size and no element below (q'^2 - 1)/6 ... Smallest instance: q = 11, O^- empty below column 28 against a target of 20 columns (length_face.md 3.1; cited, not rebuilt)." Status: cited from another document.
- b.34 The scorecard (L712-726): P1 CONFIRMED; P2 "CONFIRMED 0 at 20 sections and 13 sights; T5 0 of 171,243 axes in 18 sections"; P3 "CONFIRMED 0 exceptions, 20 of 20"; P4 "CONFIRMED 9 of 9 signs"; P5 "origin 7 of 8 ...; height 3 of 4 ...; direction held at every pair"; P6 "(a) CONFIRMED 0 mismatches; (b) CONFIRMED 2.00 < 46.83 < 110,944, share 7 x 10^{-7}; (c) CONFIRMED on the finer sections 12 of 12, and its reading refuted on the construction sections, mechanism found (the axis's primes)"; P7 "0 exceptions 20 of 20; pins' form 20 of 20; ratio 6 of 8"; P8 "CONFIRMED 0 mismatches, 20 sections, 13 sights"; owner (a) to (e) as in d.3 to d.7 below.
- b.35 Depth of the fields present (L63-66, L184): "J = floor(2 log_5 p')"; "leftover_depth.md S17 gives the sharper threshold nextprime(t)^j for t-rough members". Status: "Cited, not re-measured."
- b.36 Prior-art status of the document's own items (L684-686): "No web check was run in this lane (no web access); items 1-5 carry the status "prior-art check not yet run"".

### c. UNEXPLAINED REGULARITIES

- c.1 (L330-332) "the primes themselves lean to class -1" in all four sections listed (left over right: 7,109,338 / 7,108,727; 268,131 / 267,912; 29,275 / 29,187; 932 / 914). The document uses the lean to explain the alternating sign of b.15 ("the sign then alternates with the count of class -1 factors"); no mechanism is written for the lean itself; the paragraph ends "Prior art, one line: the alternating Chebyshev bias for products of k primes (X. Meng ...) ...; stopped." (L332-334).
- c.2 (L344) "No both-F_j column exists for j >= 8 in any section run." No mechanism given.
- c.3 (L337-339) "F_3 overtakes F_2 by columns hit nowhere in these sections but reaches 0.85 of F_2's column count at base 3 link 3 (22,091,538 against 25,902,245)." No mechanism given.
- c.4 (L402-405) "The record runs are ordinary among random stretches of their length on this census": each of the four runs' one-field shares lies inside its 20 controls' range (0.667 in 0.281-0.697; 0.381 in 0.366-0.625; 0.404 in 0.382-0.554; 0.425 in 0.353-0.494). No mechanism given.
- c.5 (L435-459) The ratio of core-open columns to twins: 2.00, 1.57, 1.50, 3.00, 2.62, 4.00, 2.09, 2.14, 3.33, 1.55, 2.38, 2.46 on the twelve finer sections and 2.25, 2.07, 1.97, 2.30, 1.85, 2.37, 2.03 on the seven construction sections. The pre-registered band [1.3, 3] "is refuted at 2 of 8 finer sections (p = 29: 4.00; p = 41: 3.33)". No mechanism is written for the ratio.
- c.6 (L529-536) "The radial profile is flat": radius 1 holds 2,594 pairs and radius 61 holds 2,599 at link 3. The bumps have a one-clause reason ("the radii i divisible by 5 or 7, where 6m +- i avoid the classes of 5 or 7 at once"); the flatness is closed with "Prior art, one line: the count of pairs about 6m is the Goldbach count of 12m ...; stopped."
- c.7 (L341-343) Twin semiprimes outnumber twin primes at the two sections quoted: "525 against 276 twin primes at base 3 link 2 and 5,518,555 against 1,027,948 at link 3 (5.4 times)". No mechanism given; the columns are described as "the innermost-radius seeds of the mirror pairs of the field above (E6)".

### d. OWNER'S WORDS

- d.1 (L4-9) "The owner's idea (2026-09-11, verbatim in the brief): put the different interactions into separate fields, the gears' home strikes in one field, the squares in another, the composites with exactly 2, 3, 4, ... factors each in their own field, the overlay of all fields being the full set of hits; then analyse each field's own structure as the machine grows, how the fields relate, the section relative to each field, and how each sits on the 6-cycle, looking for a location rule in a field's own coordinates." (The document says the idea is verbatim in the brief; the sentence quoted is this document's restatement.) Followed through: sections 1-7 build the fields by Omega, their relations, the section against each field, and the 6-cycle and mirrors. What happened: verdict "ROOT, with the fields closed as a coordinate for a location rule" (L692).
- d.2 (L15-16) "The owner's word field is the new object and is defined in 0.1 before use." Followed: L36-39.
- d.3 (L166-168, L722) Owner's prediction (a), introduced as "Owner's predictions on the scorecard (from the idea, as this lane reads it)": "each field has its own structure with patterns emerging as the machine grows". Lane's expectation written beforehand: "the patterns of every field to be the primes' patterns dilated (T2)". Scorecard: "held as E3: the structure is the primes' at scale 1/p; no field has a period".
- d.4 (L169, L723) Owner's prediction (b): "the fields relate by dilation". Scorecard: "held exactly (E2)".
- d.5 (L169-171, L724) Owner's prediction (c): "the section relative to each field pinpoints locations". Scorecard: "held for the deep fields and the square field, not for F_2".
- d.6 (L121-122, L171-173, L696, L725) Owner's prediction (d): "growing mirror symmetry in the composite fields"; L121-122 "expects the mirror symmetry the owner anticipates to be real, growing, and exactly the Goldbach pairing of T5". Scorecard: "held: 2.00, 46.83, 110,944 pairs per axis; it is the Goldbach pairing through the axis's primes, the twin its innermost radius"; L696 "measured with the growth the owner expected".
- d.7 (L173, L726) Owner's prediction (e): "rules in each field to locate twin gaps". Lane's expectation written beforehand: "expected to be refuted (T7)". Scorecard: "refuted as sufficient: 8.2 (i)-(iii)".
- d.8 (L637-639, L655-657) The lane's statements about the owner's proposal: "The owner's proposal, to split the overlay into fields and study each, is the split the sieve cannot make; what the split shows is that each field is the primes dilated (E3), aperiodic (E4), and confined for j >= 3 to the small gears' teeth (E7), and that the overlay alone is periodic."; E3 "stated as the reason the owner's per-field location rules cannot exist."
- d.9 (L3-4) The parent demand, not attributed to the owner inside this document: "the demand: a mechanic of the origin that is not a count". What happened: sections 5 and 8 end at "a count" (L478-482, L609-612); E8 is handed back with "An attack that is not a count would have to show ..." (L753-754).
- d.10 (L15) A vocabulary rule, not attributed inside this document: "Not used: the four forbidden words."

### e. CLOSINGS

- e.1 (L80-82, L199-201, L582-584, L655-657, L734) A location rule for F_2 or any F_j that does not go through the primes. "a location rule (a closed form for the hit set) for any field F_j gives one for the primes, and none exists for any field unless it exists for F_1"; dead-end row: "dies at E3 | F_1 = (F_2 n 5S)/5: the primes below 25 are {25, 35, 55, 65, 85, 95, 115}/5 | a rule for F_j is a rule for F_1". Class: (ii) for the equivalence, cited to E3 (proved in writing, L194-201). The remaining step, that F_1 has no rule, is written as "none: the primes | the root" (L582) and "no closed form without the primes" (L584): form (iii).
- e.2 (L87, L208, L735) A period of a field. "dies at E4 | 5 + 5P = 5(1 + P) composite for every period P | descends from F_j to F_1 by E3". Class: (ii), E4 (L203-211).
- e.3 (L114-117, L589-594, L617-624, L736) The fields' labels as a lever on the overlay's gaps. "Can the overlay's gaps be located from the fields' rules? No, and exactly why: ... a partition of a set carries no information about the set's complement. The only way the labels can bear on the complement is through E3, which recovers F_1 from any field, i.e. the primes' positions: step 8 restated."; dead-end row: "every section | any relabelling of the composites leaves the twins fixed (8.2 (i)) | a partition does not see its complement". Class: (ii) argued in place (8.2 (i)), ending in form (iii): "step 8 restated", "the root" (L624).
- e.4 (L117-121, L624-639, L737) The labels' parity through a sieve. "Plainly: it is the parity problem again ... Selberg's example is the set of columns with an odd stratum sum."; dead-end row: "q = 11 | O^- empty below column 28 against 20 (length_face.md LF3 / LF4) | the sieve sees the overlay's divisibility counts, not the strata". Class: (iii) label ("the parity problem", "Selberg's example"), with one instance from the repo named and "cited, not rebuilt" (L632).
- e.5 (L478-482, L738) The blind sets intersected as a non-count rule. "No intersection of blind sets forces a twin without a count: the core-open set is a count (its density times the section's length ...), and the pins are F_2 = 5^{-1}-equivalent to the primes (E3). What the fields' coordinate adds is the exact form E8, which is the count's mechanism, not a replacement for it."; dead-end row: "core-open is a CRT count, pins are the primes' positions | the count's mechanism, not its replacement". Class: (iv).
- e.6 (L609-615) The proof attempt 8.1. "The next step compares the number of core-open columns with the number of pins that can land on them (table 5: 571 against 342 pins on 295 columns at base 3 link 2; 14,300 against 9,810 on 8,076 at base 5 link 2; 114,586 against 81,124 on 66,337 at base 7 link 2): a count, and every count is matched by a machine with no open column (proof_skeleton.md IV.2) ... Stop line: the core-open count is the sieve's main term; the pin count is the semiprime count in a short interval (Brun / Chen); the pins' positions are the primes' positions." Class: (iv) and (iii).
- e.7 (L405-407) The one-field share, origin against height: "the direction held at every pair (every origin section above every run). A count; it is recorded, not pursued." Class: (iv).
- e.8 (L332-335, L490) The alternating side bias: "Prior art, one line: the alternating Chebyshev bias for products of k primes (X. Meng, Algebra & Number Theory 12 (2018), under GRH-type hypotheses); the machine reproduces its sign at every j <= 4; stopped. The bias ... is not a covering constraint." Class: (iii) label, plus the stated reason "not a covering constraint".
- e.9 (L101-102, L228-230, L533-536, L739) The mirror symmetry as a lever on the twin. "Prior art, one line: the count of pairs about 6m is the Goldbach count of 12m (Hardy-Littlewood's conjecture gives its growth and the bumps at 5 | i, 7 | i are its singular series); stopped."; dead-end row: "the radial profile | at link 3 radius 1 holds 2,594 pairs among a flat profile of 2,599 to 4,103 per radius | the twin is one radius of the Goldbach pairing". Class: (i) repo data quoted, and (iii) label (Goldbach, Hardy-Littlewood).
- e.10 (L558-560, L740) The reading "no symmetry beyond the g-part": "refuted on the three construction sections (|z| up to 10.4)"; dead-end row: "base 3 link 2, g = 5 | z = +10.42; sharing a prime with m: +62.45, coprime: -6.01 | the mirror preserves every prime of 6gm; corrected the same day". Class: (i).
- e.11 (L643-647, L741) E8's induction: "those are lower stretches under lower engines, where by the induction the twins exist; but a twin there is an opening there, which is a strike here (the hand-up), and E8 needs strikes there for an opening here. So the induction hypothesis feeds the wrong side of E8, and this lane found no way to turn it."; dead-end row: "every section | the induction gives openings below, E8 needs strikes below | the hand-up turns lower openings into strikes here, not into openings". Class: stated reason only (argued in place; the text says "found no way", not proved impossible; the "instance" column reads "every section").
- e.12 (L254-256) The count form of E8: "Prior art, one line: the COUNT of this statement is Buchstab's identity iterated once (the count of t-rough pairs less the tail's semiprime pins); noted, not derived." Class: (iii) label on (iv) a count.
- e.13 (L571-574) The mirror about 6gm: "The mirror about 6gm is the mirror n -> -n of the machine {primes of gm} (W7's mirror at another centre; CRT), and what it preserves is that machine's strike pattern; a symmetry of the overlay, not of any field alone." Class: (iii) label (CRT; W7).
- e.14 (L692, L699-704) The verdict: "ROOT, with the fields closed as a coordinate for a location rule."; "the parity problem again, with the smallest instance O^- at q = 11. Where the difficulty moved: nowhere new; the fields' coordinate states the wall's sentence exactly ... and adds E8 as the fixed-point form of the origin, whose induction runs the wrong way." Class: (iii).
- e.15 (L745-751) The sorted list of open items: "Closed here. E1-E8; the census ...; the mirror census with its mechanism; the blind sets; the pins at p = 17, 29."; "Measurement with no structural content. The one-field shares as a function of the section's top; the exact size of the alternating bias; the radial profile's singular-series bumps; the pins per tail gear."; "Root question in disguise. 8.1's last line; any bound on the pins against the core-open columns."; "Genuinely open on the part alone, with the attack. None on the fields as a coordinate." Classes: the four measurement items are set aside with the phrase "no structural content" (stated reason only); the "root question in disguise" items are form (iii).
- e.16 (L349-350, L405-406, L458-459, L718, L720) Pre-registered clauses refuted by the lane's own data: P5 origin clause "refuted at p = 43: 0.729"; P5 height clause "refuted at m23: 0.667, F_2 0.364"; P7 ratio clause "refuted at p = 29: 4.00, p = 41: 3.33". Class: (i).
- e.17 (L294-296) A gate reading withdrawn: "the first run of the gate having read it as the minimum Omega and failed: {2: 37, 3: 6} against {2: 33, 3: 9, 4: 1}". Class: (i).
- e.18 (L114-122) T7, the verdict written before any script ran: "T7 (the expected verdict, stated in advance). The twin columns are the complement of the overlay of fields >= 2; a partition of the overlay does not change its complement, so no rule stated on the fields' labels alone can locate a column of the complement except through T2, i.e. through the primes themselves, which is step 8 restated ... The lane expects (5) to end there, with the smallest instance O^- at q = 11". Class: (iii) ("step 8 restated", "the parity twin"), placed in the pre-registration.
- e.19 (L680-684) The stop points collected: "Prior art, one line each, at the stop points: the symmetric prime pairs about 6m are Goldbach's representations of 12m (Hardy-Littlewood 1923 for the count and its singular series); the alternating side bias is Meng ...; the Omega-strata counts are Landau's (not used); the two-prime lemma and the thresholds are the kernel's and S17; the parity example is Selberg (1949) as cited in length_face.md." Class: (iii) for each named stop.

### f. LOOSE ENDS

- f.1 (L641-647, L751-756) "What is NOT excluded, stated as a construction: a use of E8 ("a twin is a core-open column whose every tail cofactor is composite, i.e. struck at its own scale") that is neither a count nor a free-phase cover."; "What this lane hands back is E8 as an object ... An attack that is not a count would have to show that the tail gears' cofactor stretches (p^2/g, p'^2/g) cannot all place a prime on the core-open columns' cofactors at once; the control is the tooth family with only the tail gears' cofactors freed". Nothing in this document picks it up.
- f.2 (L647-649) "The one instance where the tail pins alone decide a section, p = 29 (section 5; origin_mechanic.md 3), rests on which cofactors are prime." Nothing follows.
- f.3 (L684-686) "No web check was run in this lane (no web access); items 1-5 carry the status "prior-art check not yet run"; the lane expects 1, 2, 4 to be found elementary and unrecorded and 3's sign split to be a known consequence of the singular series."
- f.4 (L288, L290, L510, L527-530) Measurements not run or run on samples: the T5 gate reads "(not run)" at base 7 link 2 and base 3 link 3; F_3 pairs at base 3 link 3 "not run"; the link 3 growth is on "40 sampled axes" and the capped mean and radial profile on "89,503 sampled axes".
- f.5 (L706-707) "PROVED (in writing): E1-E8. Kernel: none new".
- f.6 (L12-13, L767) "Nothing is committed; the tree and the proof document are not edited."; "results/ is untracked; nothing is committed; theory_tree.md and proof_skeleton.md are not edited."
- f.7 (L479-481) "the extreme value of that count over positions being the object of core_leftover.md S13": pointed at, not taken up here.
- f.8 (L330-334) The primes' lean to class -1 is measured at four sections and used; the line ends "stopped".
- f.9 (L750) "Root question in disguise. 8.1's last line; any bound on the pins against the core-open columns."
- f.10 (L747-749) Set aside as "Measurement with no structural content": "The one-field shares as a function of the section's top; the exact size of the alternating bias; the radial profile's singular-series bumps; the pins per tail gear."
- f.11 Counts that are written differently in two places of the document, for whoever returns to it: the cube-core gate is "20 of 20" (L457, L720) and the table at L437-455 has 19 rows; the P6(a) identity cites a column "through = direct" in the "table below" (L502) and the table header at L506 has no column of that name; P6(c) on the finer sections is "44 of 44 cells" at L558 and "12 of 12" at L719.

### g. CONSTRUCTION ARGUMENTS

- g.1 (L77-82, L194-201) E3: "a survivor 5m has Omega(5m) = Omega(m) + 1, so 5m in F_j iff m in F_{j-1}; and every multiple of 5 in S is 5m with m in S ... the primes are read off any field by dividing its multiples of 5^{j-1} by 5^{j-1}." Stopped at L199-201: "no field has a location rule that the primes do not have."
- g.2 (L83-89, L203-211) E4: "If F_j (j >= 2) had period P, then F_j n 5S would have period 5P ..., so F_{j-1} = (F_j n 5S)/5 would have period P; descending, F_1 would. So no F_j is periodic, for any j." Stopped at L210-211: "the periodicity lives in the union and in nothing finer."
- g.3 (L105-109, L232-238) E7: "A member n of F_j below p'^2 satisfies lpf(n)^j <= n < p'^2, so lpf(n) < p'^{2/j}, and the column of n is struck by the gear lpf(n). Hence F_j is blind to every column open under {5..p'^{2/j}}". Stopped at L478-482: "No intersection of blind sets forces a twin without a count".
- g.4 (L111-113, L241-245, L425-428) The square field: "The square field is empty in every finer section (p^2, p'^2) (no prime strictly between p and p')"; "the cuts of the construction are the square field". Reached "the square field's location rule is exact and known ... it is blind to every left member and to every column but (r^2 - 1)/6" (L425-428); nothing further.
- g.5 (L247-253, L641-647) E8: "A strike in the section is an opening at scale 1/g under a lower engine, and an opening in the section is a column whose every tail cofactor is a strike at its scale." Stopped at L645-647: "a twin there is an opening there, which is a strike here (the hand-up), and E8 needs strikes there for an opening here. So the induction hypothesis feeds the wrong side of E8, and this lane found no way to turn it."
- g.6 (L114-117, L589-594, L617-624) The partition and its complement: "the fields partition the overlay, and a partition of a set carries no information about the set's complement"; "A property that is NOT invariant is one that sees F_1, and by E3 every field sees F_1 exactly ... So the labels do carry the whole information, and using it is using the primes' positions: the root." Stopped at L593-594: "step 8 restated."
- g.7 (L600-615) The attempt 8.1: "suppose every column struck. By E7 the columns open under the cube-core {g < p'^{2/3}} are struck only by F_2, each by a pin g x r with g >= p'^{2/3} a tail gear and r a prime in [g, p'^2/g) (E8). So the core-open columns ... are covered by the dilates g.(F_1 n (p^2/g, p'^2/g)) over the tail gears g ... The statement reached is: the primes in the stretches (p^2/g, p'^2/g), g a tail gear, dilated by g, cover the cube-core-open columns of the section." Stopped at L609-614: "The next step compares the number of core-open columns with the number of pins that can land on them ...: a count ... Non-count: the positions of the pins are the positions of the primes of the cofactor stretches, which the induction hypothesis (a twin in every lower section) does not locate."
- g.8 (L624-630) "What a sieve computes about the labels is their divisibility counts; the twist by the parity of the labels is invisible to it ... the sieve cannot see the field index mod 2, and the twin condition is a condition on the field indices." Stopped at L634: "Plainly: it is the parity problem again".
- g.9 (L493-498) "every twin column of the line reappears, once per prime g, as a mirror pair of F_2 hits at distance 2k_g about 6gm, and every both-F_{j-1} column as a mirror pair of F_j. The mirror pairs are struck columns: the twins below feed the strikes above (the hand-up), never openings." Stopped at L498.
- g.10 (L560-574) "the mirror n -> 12gm - n preserves divisibility by every prime of gm, so a member sharing a prime l with m has a partner sharing it, and the pair is l times a symmetric pair about 6gm/l ...; while a member coprime to m has a partner coprime to m and to g, which must avoid the primes of 6gm and so is a semiprime less often than the density says". Stopped at L572-574: "a symmetry of the overlay, not of any field alone."
- g.11 (L318-323) "every cofactor there is below 25 and so prime; from the first section holding a composite cofactor (125 = 5 x 25 at q = 11) the progression of gear 5 is split between F_2 (5 x prime) and F_3 (5 x semiprime), and the split follows the primes among the cofactors, which have no period." Stopped at L323.
- g.12 (L373-378) "the fields of a section are the fields of lower stretches, dilated. There is no other relation: the partition of g's teeth into fields is the partition of the cofactor stretch into fields, which is (by E3, iterated) the primes of that stretch." Stopped at L378.
- g.13 (L356-364) "the family of fields is one object under dilation: F_j is F_1 dilated by all products of j - 1 primes ... the field F_j of a section is assembled from the fields F_{j-1} of the lower stretches (lo/p, hi/p), one per prime p <= q, and the whole recursion bottoms out at the primes of those stretches: the gears of the lower machines (the hand-up, skeleton 6)." Stopped at L364.
- g.14 (L400-402) "at the origin every column with one composite member is a prime beside a composite, and the composite is g x prime for every g > n^{1/3} (E7); at height both members are composite in most columns (open columns are rare) and the fields mix at their line densities." Stopped at L407: "A count; it is recorded, not pursued."
- g.15 (L473-478) "B_2 contains no periodic set beyond the twins themselves (every residue class mod every gear holds F_2 members: the teeth of g hold g x prime). So the intersection B_2 n B_3 n ... n B_J is B_2 n (cube-core-open) in effect ... what the pins remove from it is decided by the primes in the cofactor stretches." Stopped at L478-482.
- g.16 (L527-529) "the growth is the growth of the reach (the number of radii, about m), not of the pairing's density per radius, which falls with the cofactors' size (the prime density)." Stopped at L534-536: "stopped."
- g.17 (L95-104, L219-225) E6: "the members of column m dilated by g sit in columns gm -+ k_g, mirror images about column gm, on the sides -eps_g and eps_g. The mirror n -> 12gm - n maps g(6m + i) to g(6m - i) for every i". Stopped at L228-230: "noted, not derived, and the stop line of section 6."
- g.18 (L329-332) "the right side of F_2 holds the same-class pairs including the squares, and the primes themselves lean to class -1 ...; the sign then alternates with the count of class -1 factors." Stopped at L332-334: "stopped."

---

## 8. research/proof/fields_closed_forms.md (lines 1-105, whole file)

The document is dated 2026-09-12 (L1). It gives, "For every field type built in research/proof/fields_construction.md, the closed form for where it hits (its members, in columns) and for where it is open (the columns it leaves)" (L3-4). In this document the word CLOSED is a status meaning a closed form is on record (a.1), not a line of enquiry being shut.

### a. OBJECTS

- a.1 The three statuses (L5-7): "CLOSED (an explicit formula or a finite computation with no search beyond a stated bound), CLOSED RELATIVE TO the primes (explicit once the primes below a bound are known), or NOT CLOSED (only the walk)."
- a.2 Column (L7-8): "Column k = (6k - 1, 6k + 1); a number n in S sits in column (n + 1)/6 if n = 5 mod 6 (left member) and (n - 1)/6 if n = 1 mod 6 (right member)."
- a.3 The square field (L12-13): "the right members p^2 for primes p >= 5, at columns k = (p^2 - 1)/6, one per prime, never a left member."
- a.4 The prime field (L22): "the primes >= 5 themselves, one per gear (the home strike)."
- a.5 The gear field of g (L27, L29-30): "(least factor g)"; "n = g m with m >= g a survivor of the gears below g, i.e. m coprime to 6 P where P = the product of the primes in [5, g)."
- a.6 The wheel {5..g-1} and its certified walk (L37-40): "the next survivor m above (6x + 1)/g in the wheel {5..g-1}, which is the wheel's certified walk: m + mex over h < g of the progression of (-m) mod h truncated at a bound B, exact when the mex is below B (the single-tooth form of next_gap_closed_form.md; for gear 5 the wheel is empty and the next hit is a lookup in the period 5)."
- a.7 The smooth field of g (L50-51): "the products prod_{5 <= h <= g} h^{a_h} with exponent sum at least 2, each in S automatically, at the column of that product".
- a.8 The layer of g (L53-54): "the same with a_g >= 1, equal to g times the g-smooth members of S that are at least 5."
- a.9 The factor-count field j and the range rule (L62-64): "Hits of field 2 in [x, y): the union over primes g <= sqrt(y) of g times the primes in [x/g, y/g) (the range rule ...); field j: g times field j-1 in [x/g, y/g), recursively down to the primes."
- a.10 The range rule read for opens (L67-68): "an interval is free of field j iff for every prime g <= sqrt(y) the interval divided by g is free of field j-1".
- a.11 The overlay (L88): "the composites of S = the union of the gear fields".
- a.12 The certified mex forms (L23-25, L91-92): "the next prime after p is the self-certifying mex form of research/proof/next_gap_closed_form.md section 2 (core progressions truncated at B, tail residues, exact when the mex is below B)"; "the two-tooth certified mex form (next_gap_closed_form.md section 5: the next twin after p is p + mex of the core progressions and the tail residues, exact when below the bound)".

### b. EXACT LAWS

- b.1 Square field, hits (L12-13): one right member p^2 per prime at column (p^2 - 1)/6, "never a left member". Status: "[kernel Fields.square_column_unique, square_right_only]".
- b.2 Square field, opens (L14-16): "between consecutive primes p < p' the columns (p^2 - 1)/6 + 1 .. (p'^2 - 1)/6 - 1 are all open to the square field, and the square field has no member strictly between p^2 and p'^2." Status: "[kernel Fields.squareField_empty_between]".
- b.3 Square field, next hit and next open (L17-18): "Next hit after column x: the column of q^2 for q = the least prime with q^2 > 6x + 1, i.e. the next prime above sqrt(6x + 1). Next open: x + 1 unless x + 1 is a square column." Status: section heading "CLOSED" (L10); no kernel name on this line.
- b.4 Prime field (L20-25): "NOT CLOSED in n; CLOSED as a certified walk"; "No formula in n on the record". Opens: "the composites of S, i.e. the overlay".
- b.5 Gear field, hits (L29-36): "the set is periodic with period g P columns, has exactly 2 . prod_{5 <= h < g} (h - 1) members per period, is mirror-symmetric (r hit iff -r hit), and its members are the columns of g m for the residues m mod 6P coprime to 6P, listed once per period." Status: "[kernel FieldsC: gearField_periodic, card_survivors_period, survivor_neg, gearField_gap_scaling]". Instances: "gear 5 hits the columns = 1, 4 mod 5; gear 7 the columns = 1, 8, 13, 15, 20, 22, 27, 34 mod 35; gear 11 has 48 residues mod 385."
- b.6 Gear field, next hit (L37-41): the wheel's certified walk, "exact when the mex is below B"; "Then n = g m and its column."
- b.7 Gear field, opens (L42-46): "the gaps of the gear field are g times the gaps of the wheel's survivors, so the longest open run of columns is g/6 times the wheel's largest survivor gap (3, 7, 18, 30, 62, 82, 130 columns for g = 5..23, measured)." Status: the scaling is among the kernel names of b.5 (gearField_gap_scaling); the seven values are "measured", g = 5..23. "CLOSED: everything about a gear field is a statement about the wheel {5..g-1}, whose period, count, symmetry and census are on record, scaled by g."
- b.8 Smooth field, hits and count (L50-53): "an explicit enumeration by exponent vectors, finite below any bound (at most (log x / log 5)^{pi(g)-2} members below x, the count a polynomial in log x: Ennola, KNOWN)." Status: section heading "CLOSED" (L48); the count carries the outside name.
- b.9 Smooth field, next hit and opens (L55-58): "Next hit after x: the least lattice point above x, a finite minimisation over exponent vectors with h^{a_h} <= 2x, no search on the line. Opens: everything else; the field's gaps grow without bound, so from any column the next open column is x + 1 or x + 2 except at the finitely many smooth members below any bound." Status: stated; no kernel name.
- b.10 Factor-count field, hits (L62-66): the range rule, "kernel Fields.field_dilate, field_succ_eq_union"; "Given the primes below y/5, every member of every field below y is listed with no search. In n alone there is no formula (the fields are not periodic: kernel FieldsB.field_not_periodic)." Status of the field: "CLOSED RELATIVE TO the primes, NOT CLOSED in n" (L60).
- b.11 Factor-count field, opens (L67-72): "the longest field-j-free ranges are alignments of scaled prime gaps (research/stack/r8/range_rule.py: the longest field-2-free range of [121, 16129), 15257..15289, is the intersection of the prime gaps (3049, 3061) x 5, (2179, 2203) x 7, (1381, 1399) x 11, (1171, 1181) x 13, trimmed by the larger gears)." Status: one computed instance, field 2 on [121, 16129).
- b.12 Confinement below P^2 (L73-75): "field j hits only the teeth of the gears g with g^j < P^2 [kernel FieldsB.field_confined], so inside a section the deep fields are located by a few small gears: at P = 59, field 3 by {5, 7, 11, 13}, field 4 by {5, 7}, field 5 by {5} alone."
- b.13 The gear fields together (L79-82): "The gear fields partition the composites of S by least factor [kernel FieldsC.gearField_minFac, gearField_disjoint], so the overlay is their disjoint union: the struck set on S is union over gears g of g . (survivors of the gears below g, at least g), each term CLOSED (section 3)."
- b.14 The smooth fields together (L82-84): "The smooth fields are nested (C_5 in C_7 in ...), each CLOSED (section 4); their union over all g is the whole overlay, since every composite is smooth for its largest factor, and the layer of g is the part of gear g's field with a g-smooth cofactor." Status: stated; no kernel name.
- b.15 The overlay and its opens (L86-94): "CLOSED only as the certified walk"; "No formula in n". Summary table (L98-105): square "CLOSED"; prime "walk only"; gear g "CLOSED (as the wheel scaled)"; smooth of g, layer of g "CLOSED"; factor-count j "relative to the primes"; overlay "walk only: step 8".

### c. UNEXPLAINED REGULARITIES

- c.1 (L43-44) The longest open run of each gear field: "3, 7, 18, 30, 62, 82, 130 columns for g = 5..23, measured". The scaling "g/6 times the wheel's largest survivor gap" is given; no formula is written for the wheel's largest survivor gap itself.

### d. OWNER'S WORDS

none (no instruction, idea or prediction is attributed to the human in this document; L3 refers to the field types "built in research/proof/fields_construction.md" without attribution).

### e. CLOSINGS

- e.1 (L20-25) The prime field: "NOT CLOSED in n; CLOSED as a certified walk"; "No formula in n on the record". Class: (v) no reason is written; it is a statement of what is on record.
- e.2 (L65-66) The factor-count field in n alone: "In n alone there is no formula (the fields are not periodic: kernel FieldsB.field_not_periodic)." Class: (ii) for the non-periodicity, cited to the kernel; the step from "not periodic" to "no formula" is the document's own sentence.
- e.3 (L88-90) Membership of the overlay at a column: "the union's membership at a column needs the least factor of the column's members, i.e. a divisibility test against every gear up to the square root: the sieve." Class: (iii) label ("the sieve").
- e.4 (L93-94) The overlay's opens: "No formula in n; a bound on the walk is the record of the machine on a stretch, the object of step 8. This is the one open locator that is not closed, and it is exactly the conjecture." Class: (iii) "it is exactly the conjecture".
- e.5 (L52-53) The count of the smooth field: "the count a polynomial in log x: Ennola, KNOWN". Class: (iii) label on (iv) a count.

### f. LOOSE ENDS

- f.1 (L93-94) "a bound on the walk is the record of the machine on a stretch, the object of step 8. This is the one open locator that is not closed".
- f.2 (L69-72) "the longest field-j-free ranges are alignments of scaled prime gaps": one instance is given (field 2 on [121, 16129)); nothing further on the alignments in this document.
- f.3 (L22-23) The prime field: "No formula in n on the record".
- f.4 (L44) "(3, 7, 18, 30, 62, 82, 130 columns for g = 5..23, measured)": measured to g = 23 only.
- f.5 (L24-25, L38-39, L92) Each mex form is "exact when the mex is below B" / "exact when below the bound"; the document does not say what holds when it is not below the bound.

### g. CONSTRUCTION ARGUMENTS

- g.1 (L14-16) "between consecutive primes p < p' the columns (p^2 - 1)/6 + 1 .. (p'^2 - 1)/6 - 1 are all open to the square field, and the square field has no member strictly between p^2 and p'^2." Complete (kernel name given).
- g.2 (L42-46) "the gaps of the gear field are g times the gaps of the wheel's survivors, so the longest open run of columns is g/6 times the wheel's largest survivor gap". Stopped at L45-46: "everything about a gear field is a statement about the wheel {5..g-1}".
- g.3 (L56-58) "the field's gaps grow without bound, so from any column the next open column is x + 1 or x + 2 except at the finitely many smooth members below any bound." Stopped there.
- g.4 (L67-72) "an interval is free of field j iff for every prime g <= sqrt(y) the interval divided by g is free of field j-1 (the range rule read for opens); the longest field-j-free ranges are alignments of scaled prime gaps". Stopped at L72 (the one instance).
- g.5 (L73-75) "field j hits only the teeth of the gears g with g^j < P^2 ..., so inside a section the deep fields are located by a few small gears". Stopped at L75.
- g.6 (L79-84, L88-90) "The gear fields partition the composites of S by least factor ..., so the overlay is their disjoint union ... each term CLOSED"; "every composite is smooth for its largest factor". Stopped at L88-90: "the union's membership at a column needs the least factor of the column's members, i.e. a divisibility test against every gear up to the square root: the sieve."
- g.7 (L90-94) "Opens: the twins, located by the two-tooth certified mex form ... No formula in n; a bound on the walk is the record of the machine on a stretch, the object of step 8." Stopped at L94: "it is exactly the conjecture."

LANE 01 COMPLETE
