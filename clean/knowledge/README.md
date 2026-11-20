# README.md

## Objects

- a.1 The machine as a picture (L23-29): "A long track runs off in both directions, marked in evenly spaced slots; above it sits a row of toothed gears, one gear for every prime ... the tooth of the gear for the prime g lands on every multiple of g ... A slot that no gear ever stamps is an opening".
- a.2 The infinite machine, zero, the mirror (L31-40): "There is exactly one place on the number line where every gear's tooth is known to land at once: zero ... From there the machine is a perfect mirror: whatever it does at k it does in reverse at -k".
- a.3 The plain view (L44-46): "All the gears from 2 up stamp the plain integer line."
- a.4 The anchored view (L48-51): "Lock the first gears as an anchor and stamp everything relative to them. Locking 2 and 3 turns the line into columns: column k stands for the pair (6k-1, 6k+1)".
- a.5 Anchor (L52-57, L312-316): "The primes 2, 3, 5 locked as one object, cycle 30: six open numbers per cycle (1, 11, 13, 17, 19, 29 mod 30) making three twin slots".
- a.6 Machine {5..y} (L57-63, L306-307): "the gears are the primes 5 up to y turning over them ... its one tooth lands on the two column positions k = +-6^-1 (mod g)"; "Its period is the product of its gears".
- a.7 Window (L69-70, L324-326): "its certified range: the columns whose numbers lie below the square of the next prime."
- a.8 Record F(M) (L74-75, L337-339): "the longest stretch of consecutive columns with no opening"; "The blocked-count convention is F - 1."
- a.9 Budget inequality (L76-78, L342-346): "At the step from machine M to M + q', the budget is F(M) + q'. The budget inequality F(M+q') <= F(M) + q' is the project's target".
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
- a.50 Record genealogy (L650-653): "records recruit runner-ups".
- a.51 Renewal factor (L700-702): "A closed-form lower bound on the chance of no opening strictly between two exposed endpoints".
- a.52 Flank statements (L691-693).

## Laws, each with its status

- b.1 (L52) "it strikes columns k = 1 and k = 4 of every five, leaving three".
- b.2 (L53-57, L312-316) Anchor counts: "six open numbers per cycle of thirty, and every later gear q leaves q - 6 of those cycles untouched per run of 30q, from the very next gear 7 on ... with 2, 3, 5, 7 locked (cycle 210, 48 open numbers) a gear strikes every cycle and nothing is untouched until q > 48". Status: stated; pointer docs/proof-search/anchor-235.md.
- b.3 (L63-65) "column 0, the pair (-1, 1): no turning gear strikes it, so it is always an opening, the mirror's centre, with equal gaps on either side of it."
- b.4 (L70-73, L324-326) Window equivalence. Status: kernel, "proofs/BlockedSlots.lean, twins_infinite_iff_survivor_in_window".
- b.5 (L76-78, L343-344) Budget inequality. Status: "It is a target, measured true at every computed step, never a law"; "eleven certified rungs".
- b.6 (L112-113) "The turning is fixed and fully understood (how many openings there are, where each gear strikes, what merges when a gear is added: all of that is proved)."
- b.7 (L136-142) Engine status: "eleven rungs of the budget inequality certified (records 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at q = 7..59; 31 -> 37 in the kernel) ... by theorem (E) the effective engine at every column is exact, from q = 1427 the longest blocked run of the prefix is the initial run, and the window statement is exactly d_0 <= W ... (measured by 10-58x to level 33,317)."
- b.9 (L148-150) Exhaust status: "the cap (open iff twin prime on every window) and CutMono (unconditional from q = 5) are in the kernel; measured once with 0 exceptions; its first strike that is neither home nor echo is exactly p_1^2."
- b.11 (L189-190) "Eleven steps of the ladder are certified exactly, the record is a quarter of the window at every computed machine, and the uniform statement is open."
- b.12 (L298-299) Tooth spacing "the same rational one third for every gear (kernel)."
- b.13 (L304-305) "Openings are 3 of 5 columns for gear 5 alone, and prod(g-2) per period overall."
- b.14 (L318-319) "A gear q >= 11 stamps at most one number per cycle, so a cycle with all three slots blocked needs three gears."
- b.15 (L328-329) "Inside a section the previous machine is exact and the new gear is silent (kernel: the layer law)."
- b.16 (L338) Record values "(exact)".
- b.18 (L351-352) "Every gap of the bigger machine is an old gap or a merge of consecutive old gaps whose interior openings the new gear strikes at one phase (kernel: the merge law)."
- b.19 (L354-356) "Two consecutive openings can both be hit only if their gap is 0 or +-d (mod q') (kernel: the chain law)."
- b.20 (L361) "A realised legal word of m letters is exactly a chain of m+1 hits."
- b.21 (L362-365) "J_max = L + 2 (kernel: the word reduction). L is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at machines 11 to 53 (exact). L <= 2F(M+q')/q' + 1 (proved); its bare part is at most 5 forever (kernel); its padded part is open."
- b.22 (L367-368) "The attainment identity max(F_2, max_J Q*_J) = F(M+q') computes the next record from the old machine (exact, structural)."
- b.23 (L369-371) Record law: "(kernel at 17, exact to 41)".
- b.24 (L372-374) Corridor: "the 15 open residues mod 35 that every opening must occupy (kernel). Corridor arithmetic fixes where configurations sit, never how big they are (escape distance 1)."
- b.25 (L375-377) "Chains built from the two bare letters alone have at most 6 members forever (kernel); the bare part of L is at most PSORD(q' mod 210) <= 5, with 28 of the 48 classes at 2 (kernel)."
- b.26 (L378-379) Mirror: "records come in mirror pairs; the symmetry group is exactly Z/2 (kernel)."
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
- b.39 (L519-527) Divisor bound: "enough whenever the next gap is below 2 sqrt(p) + 1, which is true of every prime gap ever computed but open (it is a statement of Andrica type)"; "Divisors strictly below sqrt(p) are not enough: that rule reports 9 after 7, 25 after 23, 49 after 47, 121 after 113 (85 wrong answers below 200,000)"; "for p below 200,000 no gap exceeds 86."
- b.40 (L565-595) Theorem, next_prime(p) from p, with a five-step written proof. Status: written proof ("corrected in place on 5 September 2026", L8-9).
- b.41 (L602-626) Theorem, generalised version for any n >= 2, with a five-step written proof.
- b.42 (L634-643) Formation: "(kernel, [2.1])", "(kernel, [2.3])", "the "legal word" grammar (kernel, [2.2]-[2.3])"; the record computable "three ways that agree ... Exact at every computed step to 59."
- b.43 (L645-648) Made at the top: "the top three or four gears each remove the two or three openings a random stretch would keep, and the top gear alone accounts for one to three columns, every one an old opening (exact, full periods to 23; [3.11]".
- b.44 (L650-653) Self-similarity: "the ancestor is a runner-up of the machine below (not its record) in 7 of 8 steps, and the chain goes one to five generations deep".
- b.45 (L656-658) "Inside the section the machine below is exact and the new gear is silent: its whole new workload is its square and its products with the primes up to the horizon, one to three columns (kernel, [2.9])."
- b.46 (L660-664) Mirroring: "column 0 and the antipode (P +- 1)/2 are always open (kernel, [1.4], [3.12])"; "Record stretches come in mirror pairs at k and P - k - span, and no self-mirror stretch is ever word-legal at depth three or more, so every span count is even ([3.12]). The mirror is also an exact symmetry of the LP certificates."
- b.47 (L666-671) Repulsion figures: "after the record: 2.0, 3.0, 3.7, 2.6, 3.0 columns at machines 11 to 23 against ordinary gaps 2.9 to 4.7 ... (measured ...). mechanism: open proved."
- b.49 (L689-690) "The bare half is capped at 5 forever (kernel); the padded half grows 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3 across the corpus".
- b.50 (L696) "the negative adjacency correlation is structural on 95% of the family and open."
- b.52 (L199, L207, L209) Repository counts: "300 merged entries" of alignment rules; "729 files" in proofs/; scripts "(486)".

## Regularities whose mechanism is open

- c.1 (L189-190) "the record is a quarter of the window at every computed machine".
- c.2 (L139-141) "from q = 1427 the longest blocked run of the prefix is the initial run"; d_0 inside the window "by 10-58x to level 33,317".
- c.3 (L363-364, L689-690) "L is 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at machines 11 to 53";
- c.4 (L389-390) The pair statement and the chain statement "hold at every computed step" and are "open uniformly".
- c.5 (L393-394, L655-656) "from q^2 it lands on a twin within 2 to 79 columns at every prime to 100,003".
- c.6 (L436-437) The gluability anomaly: "the real teeth glue about 2.4 times more than the counterfactual family in exactly that one measure, unexplained".
- c.7 (L645-648) Records made at the top: the top three or four gears "each remove the two or three openings a random stretch would keep". Exact to 23; mechanism: open.
- c.8 (L650-653) "the ancestor is a runner-up of the machine below (not its record) in 7 of 8 steps".
- c.9 (L666-671) Repulsion: "the three-gap record always has a tiny middle between two big flanks ... mechanism: open proved."
- c.10 (L676-679) "The real machine is a low-record outlier among its own counterfactuals (11th to 26th percentile), and its teeth sit exactly on the residue class where the relaxed machine's survivors are densest ...
- c.11 (L663) "no self-mirror stretch is ever word-legal at depth three or more": cited to [3.12], mechanism: open.
- c.12 (L696) "the negative adjacency correlation is structural on 95% of the family and open."
- c.13 (L520-521) The next gap "below 2 sqrt(p) + 1, which is true of every prime gap ever computed but open".
- c.14 (L154) "the interaction order needed grows like K - 3".

## Construction arguments

- g.1 (L33-40) "Run the whole infinite machine and every gear's phase eventually comes round together, so somewhere every residue aligns; the trouble is that "somewhere" is once per the product of all the primes, unimaginably far out, while the twins we need sit near the start."
- g.2 (L63-65) "column 0, the pair (-1, 1): no turning gear strikes it, so it is always an opening, the mirror's centre, with equal gaps on either side of it." Stopped there.
- g.3 (L70-71) "Inside the window an opening is not just a candidate but an actual twin prime pair, because any composite below that square is already caught by a gear in the machine".
- g.4 (L74-78, L343-346) "If the record stays below the window's growth, an opening is forced inside every window, and twins are infinite."
- g.5 (L85-91) "a proof must use where the primes strike, not how many times ... a class-count method is blind precisely because it sees only the count of teeth, which is symmetric between the two and says nothing about position."
- g.6 (L100-104) "Each prime, once found, starts turning: from then on it strikes every g-th column forever, and nothing else about it ever changes. A gear is exactly that: one fixed tooth, one fixed period, no memory, no choice. What the machine does at any column is the sum of what its gears are doing there, and a new prime is simply a column that every gear happened to miss."
- g.7 (L108-115) "the gears turn at fixed rates, so every relative position of their teeth comes round once per period ... The turning is fixed and fully understood ... The alignment is the open half".
- g.8 (L53-57) The anchor: "every later gear q leaves q - 6 of those cycles untouched per run of 30q ... The anchor cannot be pushed further".
- g.9 (L318-319) "A gear q >= 11 stamps at most one number per cycle, so a cycle with all three slots blocked needs three gears."
- g.10 (L380-383) "F_2 >= 2 d_0 always, so the budget inequality at column 0 asks the next twin pair to sit within half the budget".
- g.12 (L421-423, L433-435) "the motor striking the cofactor vents every family but (1, 1)"; "a charge burns when the engine strikes its air (any family with s > 1). Family (1, 1) is the pure charge, fuel with no air, the only one that never burns: the twin primes." Stopped there (valves closed by rule, L151).
- g.13 (L439-444) "building upward leaves unseen rungs that could kill the conjecture, whereas the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an ascent."
- g.14 (L448-450) "A machine's square part [1, g_k^2] holds only its home strikes and echoes; on its band [g_k^2, g_{k+1}^2) exactly machines 1..k act, and a slot open under all of them is a twin."
- g.15 (L458-461) "Inside the window (cut_k, cut_k^2] every exhaust strike is a home strike or an echo, so the exhaust has no bearing on engine, manifold or valves there".
So every new blocked stretch is a merge of consecutive old stretches, and the record grows only by merging. Which old stretches can merge is decided by residues alone ... The record of the bigger machine is therefore computable from the smaller one".
- g.17 (L656-658) "Inside the section the machine below is exact and the new gear is silent: its whole new workload is its square and its products with the primes up to the horizon, one to three columns".
- g.18 (L661-664) "the symmetry group is exactly Z/2, so the mirror is worth one factor of two and never more"; "no self-mirror stretch is ever word-legal at depth three or more, so every span count is even".
- g.19 (L694-696) "the left tiling is the negated right tiling, gear by gear".
- g.20 (L697-699) "If the assembly of records from runner-ups has bounded branching, the growth per step is bounded by the pieces' growth."
- g.21 (L556-558) "a composite number has a prime factor at most its square root, so the small primes decide everything below the square of the next one."
- g.22 (L575-591) The origin proof: Step 3 "p + h has a prime factor q with q^2 <= p + h <= p + g, so q is a trial divisor"; Step 5 "Every even h < g lies in G(h), hence in G(g) because the divisor set for g contains the divisor set for h". Complete as a written proof (L593-595).
- g.23 (L703-704) "Any proof must locate the next opening after a point at every scale; the layered walk from column 0 and from q^2 is that object".

## The owner's words

- d.1 (L225-231) Provenance: "The gear-machine framing is this project's own: the primes as gears with teeth striking a track; the anchor 2, 3, 5 as one object; window, section and stretch as distinct things; the split into an engine and a manifold with valves between them (first named motor, wheels and clutch), the manifold built on the raw line as a domino machine; the stack of tiers with cuts, and the exhaust proved to have no bearing on the window. The vocabulary and the decomposition were introduced by [the owner, named in the text] in this repository ... with AI assistants running the lanes."
- d.2 (L398-399) "One word per object (canonical, 2026-09-06; the owner's line engine -> valves -> manifold -> exhaust)."
- d.3 (L410, L426-428) "back pressure = the manifold's strikes (owner's correction 2026-09-06; the exhaust's non-echo strikes are a separate object, first at p_1^2)"; "the manager had written the exhaust's non-echo strikes, which remain a separate object, zero inside the window and first at p_1^2".
- d.4 (L416-423) "The valves' mechanism (owner, 2026-09-06, kept in the words of that day, motor and wheels for engine and manifold): the motor is the engine, its pistons driving the prime gaps on an infinite camshaft; its combustion byproducts are the squares and compounds of its own primes (the q-smooth numbers); the clutch is the valve train that vents byproducts off the engine through the wheels' manifold into the exhaust. In the quiet zone every wheels-open number is byproduct times one wheel prime, each family (s, s') of smooth cofactors is a valve, the motor striking the cofactor vents every family but (1, 1), and the manifold's outlet is p_1^2, the first square of a wheel prime."
- d.5 (L424-430) "Engine terms with one object each (owner, 2026-09-06)": combustion, back pressure, valve timing.
- d.6 (L439-444) "Ladder (retired as a framing, 2026-09-07) ... the owner's point is that building upward leaves unseen rungs that could kill the conjecture, whereas the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an ascent."
- d.7 (L445-452) "Machine k, square part, band (the stack by squares, owner 2026-09-07)."
- d.8 (L253-254) "The proof has one shape. A known object one can point at and say: this is always here, because the machine works this way, and nothing the machine does can prevent it." Listed under "how we work" (the method "lives in two skills (.claude/skills/theory-tree, generic, and the owner's principal-investigator skill)", L245-246).
- d.10 (L255-282) The remaining how-we-work lines: "Parts in their own coordinates, then interfaces"; "The theory tree ... (the owner's predictions on it too)"; "benchmarks count operations, never wall time"; "nothing personal in a public repository".

## Open leads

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
- f.12 (L689-693) "The padded half of the alignment depth ... The smallest open statements are flank statements: the two gaps around an occurrence of the letter a sum to at most F + b, around the padded letter q' to at most F, around the pair (a, b) to at most F".
- f.13 (L694-696) "The mechanism of repulsion. Why the neighbours of a big stretch are small, as a residue statement about the gears' phases at an opening (the left tiling is the negated right tiling, gear by gear)".
- f.14 (L697-699) "Record genealogy as a theory ... Exact at 8 steps, untested as a theory."
- f.15 (L700-702) "The renewal factor ... named as the entire remaining gap between the rigorous exposure bound and sufficiency, never built ([6.5])."
- f.16 (L703-704) "The walk as the object ... measured short and never bounded."
- f.17 (L239-245) The next projects (pi digits, prime gaps, rule 30, and those behind them) "start when this one concludes".
