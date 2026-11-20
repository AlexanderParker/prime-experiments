# docs/proof-search/human.md

## Objects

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
- a.23 Island witness (L109-110): "an open offset 12 mod 35 past q^2".
- a.24 Adversarial ladder (L117-118): "the exact adversarial ladder A(K) = 2, 5, 7, 16, 22, 28 at K = 1..6".
- a.26 The gate (L120-121, L149): "the objects ledger is the gate"; "The gate (objects_ledger.md)".
- a.27 Knocking / gluability anomaly (L163-164): "the real teeth gluing about 2.4 times more than the counterfactual family at matched cells."

## Laws, each with its status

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

## Regularities whose mechanism is open

- c.1 (L43-44) "no blocked run of length L begins before 3.25 L" measured with no exception; only "1.25 L proved from the certified ladder". mechanism: open for 3.25.
- c.2 (L44-46) "from q = 1427 the longest blocked run of the whole prefix is the run from column 1". Measured with no exception; mechanism: open.
- c.3 (L48-49) "d_0 sits inside the window by a factor of 10 to 58", measured to level 33,317.
- c.4 (L135-136) "the record is a quarter of the window at every computed engine (F/W = 0.25, flat to q = 53)".
- c.5 (L136-137) "the walk from q^2 lands on a twin within 2 to 79 columns at every prime to 100,003".
- c.6 (L109-110) the island witness "an open offset 12 mod 35 past q^2, 0 exceptions to 200,000"; L138 "the island witness has growing room".
- c.7 (L163-164) "Knocking: the one unexplained symptom is the gluability anomaly, the real teeth gluing about 2.4 times more than the counterfactual family at matched cells. No timing cause on record."
- c.8 (L113-115) block size "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at K = 3..12": the sequence is given, mechanism: open for it.
- c.9 (L95-96) tier 3 obeying the manifold's laws "on 18,095,756 residues with 0 exceptions", "Measured once".
- c.10 (L97-99) "every open pair receives exactly 2.000 exhaust strikes, both home" and the first other strike "at exactly p_1^2"; stated as measurements next to the kernel cap (L91-93), no separate mechanism sentence.
- c.11 (L57) "Budget slack along the extended ladder: 14, 20, 16, 7, 38": listed, mechanism: open.

## Construction arguments

- g.1 (L41-48) Because the effective engine at every column is exact (Theorem E) and no blocked run of length L begins before 3.25 L, "the window can only be emptied from the bottom, and the whole conjecture inside the window is one statement: d_0 <= W".
- g.2 (L59-63) "a manifold gear's teeth sit at 0 and -2, so a strike never comes alone: its partner is exactly 2 away ... From that: no gap of exactly 4 between open pairs, ever; the parity law ... decided by the gear COUNT and not the gears' sizes".
- g.3 (L31, L81-82, L127-129) "The pure charge, family (1, 1), has no air and never burns"; "the engine cannot touch it"; "the split cannot touch family (1, 1)".
- g.4 (L32-34, L91-93) The exhaust "does nothing new" on the window above any cut: "every strike by a gear above C is a home strike or an echo, so a pair left open by the primes up to C is a twin prime, on every window".
- g.5 (L106-108) "a proof that uses only how many positions each prime blocks ... cannot reach the window". Stopped there (face A).
- g.6 (L113-115) "The interaction between gears needed to cut coverage below the window grows with the number of gears ..., so no fixed-order law reaches all machines." Stopped there (face O).
- g.7 (L83-86) "850,500 ... is open for the engine {2..7} and splits the twin gap 1,452 into 151 + 1,301. That is the valves picture in one number: air shortens the manifold's gap, and the engine burns it."
- g.8 (L158-159) "twin gears are the cheapest small gears, so de-twinning LOWERS the record". One line; nothing further.
- g.9 (L22-23) "inside the window the gaps are the engine's alone." One line; nothing further.
---

## The owner's words

- d.1 (L19-20) "the owner's line engine -> valves -> manifold -> exhaust".
- d.2 (L120-121) "The owner's rule: no valve work until the engine, the manifold and the exhaust are fully understood, and the objects ledger is the gate."
- d.3 (L15-17) The proof shape, not attributed to the owner inside this document: "a known object we can point at and say "this is always in the window, because the machine works this way, and nothing the machine does can prevent it"".

## Open leads

- f.1 (L44) 3.25 L measured, 1.25 L proved: the gap between the two is not picked up in this document.
- f.2 (L121-126) The hybrid first valve step (scratch lane, review lane, reconcile) is "fixed" and not started.
- f.3 (L127-129) "Any valve law must explain why (1, 1) is never empty in (Q, Q^2]".
- f.4 (L149-151) Gate, ENGINE "not yet, three structural items (L(M) bounded; the chain statement at depths 3 and 4 on the band [15, 36]; a monotone functional of the merge closure, one lane running on it now)."
- f.7 (L163-164) Gluability anomaly: "No timing cause on record."
- f.8 (L165-166) "Open: the one statement, in any of its three faces. Nothing measured says which face gives way first."
- f.9 (L170-172) "The valves' first law has to be about why the pure charge never runs out over (Q, Q^2]".
- f.10 (L173-174) "The engine's last structural item that has never been run: a monotone or contracting functional of the merge closure, whose extremes are the records. A lane is on it." No result in this document.
- f.11 (L175-176) "The crossover height of the exhaust's regime law is the one place on the whole ledger where the missing instrument is a known theorem, not the conjecture."
- f.12 (L143-145) "The engine's own kernel corpus ... is separate and larger; no single total is on record for it." (L133 gives counts by declaration keyword.)
- f.13 (L147-148) "W86-W93 landing".
