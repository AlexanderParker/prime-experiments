# Lane 05 reader report (review 2026-11-14)

Reader: fresh context, lane 05. Reports what is written; no evaluation, no outside knowledge.
Item ids are `Dnn.x.k` = document number, letter, running number. Line numbers are source line numbers (`L`).

## Files and line ranges read

| # | file | range listed | read |
|---|---|---|---|
| 01 | docs/proofs/23-stack-and-exhaust.md | 1-369 | lines 1-369, whole file (first reader; section 01) |
| 02 | docs/proofs/README.md | 1-80 | lines 1-80, whole file (first reader; section 02) |
| 03 | proofs/README.md | 1-56 | lines 1-56, whole file (first reader; section 03) |
| 04 | rust3/README.md | 1-82 | lines 1-82, whole file (first reader; section 04) |
| 05 | research/proof/anchor_cycles.md | 1-414 | lines 1-414, whole file (first reader; section 05) |
| 06 | research/proof/anchor_runs_zero.md | 1-365 | lines 1-365, whole file (first reader; section 06) |
| 07 | research/proof/anchor_window.md | 1-434 | lines 1-434, whole file (first reader; section 07) |
| 08 | research/proof/anchors_walk.md | 1-76 | lines 1-76, whole file (first reader; section 08) |
| 09 | research/proof/arc_multiset.md | 1-687 | lines 1-687, whole file (first reader; section 09) |
| 10 | research/proof/availability_gate.md | 1-553 | lines 1-553, whole file (resuming reader; section 10) |

Coverage statement. The finished file covers every line of the lane 05 list: 10 documents, 3,116 lines, each as a whole file; the line count of each file on disk equals the listed range. This file was written by two readers. The first reader was cut off by an outage after section 09; its sections 01-09 each carry all seven lettered subsections and a heading stating the whole-file range, and they are left as written. The resuming reader read that partial file in full, then read research/proof/availability_gate.md lines 1-553 completely with the Read tool (in four consecutive chunks, 1-150, 150-289, 289-428, 428-553) and wrote section 10. Nothing in the list is left unread. Nothing outside the list was read.

---

## 01. docs/proofs/23-stack-and-exhaust.md (lines 1-369, whole file)

### a. OBJECTS

- D01.a.1 **Stack** (L51): "The **stack** is the whole sequence of machines." Plain-words form (L10-11): "The machines are stacked, and each one's gears run from the top of the machine below to the period of the machine below."
- D01.a.2 **Tier** (L51-53): "**Tier 1** is the motor, the primes up to `q`.  **Tier `k + 1`** is the primes in `(cut_{k-1}, cut_k]`, where `cut_k` is tier `k`'s **period** -- the product of its gears."
- D01.a.3 **Cut** (L53-56): "the **cuts** are `cut_0 = q`, `cut_1 = q#` (the primorial, tier 1's period), `cut_2` = the wheels' period, and in general cut_k = product of tier k's gears = the lower edge of tier k + 2". Distinguished from rung (L58-59): "\"Cut\" is not \"rung\": a rung is one step `q -> q'` of the ladder."
- D01.a.4 **Motor** (L5-7): "built from the small primes up to some cut; it repeats after a certain number of steps, and that number -- the product of its gears -- is its period."
- D01.a.5 **Wheels** (L7-8, L58): "built from the primes that start where the motor stopped and run up to the motor's period"; "Tier 2 -- the primes in `(q, q#]` -- is the **wheels** of file 22."
- D01.a.6 **Exhaust** (L61): "Every tier above the wheels, taken together." (L30-32: "smoke produced by the tiers below, rising away, and the question is whether it ever comes back down into the engine.")
- D01.a.7 **Home strike** (L63): "a gear striking its own number (`n = g`)". (L34-35: "the one place a large prime can appear".)
- D01.a.8 **Echo** (L63-64): "a strike on a number that a gear of a lower tier already strikes."
- D01.a.9 **Span** (L66-67): "A gear **spans** a machine when its stride -- the gear itself -- is at least that machine's period."
- D01.a.10 **Smooth zone, quiet zone, q-smooth** (L69-70): "For gears `(q, Q]` on a range: the **smooth zone** `[1, Q]`, and the **quiet zone** `(Q, Q^2]`.  `n` is **`q`-smooth** when every prime factor of `n` is at most `q`."
- D01.a.11 **Strike, open** in pair view and single-number view (L72-75): "Gear `g` strikes the pair `n` iff `g | n` or `g | n + 2` (`Strikes`); a pair struck by no gear of `G` is **open** (`IsOpen`).  In the single-number view `g` strikes `n` iff `g | n` (`StrikesN`), and `n` is open iff no gear strikes it (`OpenNum`)."
- D01.a.12 **primesLE C** (L84): "the set of primes at most `C`".
- D01.a.13 **CutMono q k** (L233-234): "`CutMono q k` -- the cuts are nondecreasing".
- D01.a.14 Lean definitions named (L193-195): "`gearsIoc`, `primesLE`, `cut`, `tier`, `stack`, `Spans`, `Smooth`, `CutMono`; the strike and open predicates are file 22's `Strikes`, `IsOpen`, `StrikesN`, `OpenNum`, reused unchanged."

### b. EXACT LAWS

Overall status (L189-191): "**Kernel-checked, zero sorries.**  `proofs/MachineStack.lean` (library `MachineStack`, namespace `TopMachine`), 48 declarations.  **No `native_decide`, no `Lean.ofReduceBool`, no `decide`**". Build/audit (L226-231): "green, 2244 jobs, no warnings, no errors"; axioms `[propext, Classical.choice, Quot.sound]` or smaller.

- D01.b.1 Cuts are the tier periods. Kernel `tier_prod`, no hypothesis (L199).
- D01.b.2 Gear of tier `k+2` above `cut q k`. Kernel `gear_gt_cut`, `gear_le_cut`, no hypothesis (L200).
- D01.b.3 S1(a) (L89): "for `P < g` and any `x`, the set `{ j < P : g | x + j }` has at most one element". Kernel `card_dvd_window_le_one`, hypothesis `P < g` (L201).
- D01.b.4 S1(b) (L91-92): at most two pair positions struck per window, "one per tooth". Kernel `card_strikes_window_le_two`, hypothesis `P < g` (L202).
- D01.b.5 S1(c) (L94-95): "a gear two tiers up strikes at most two pair positions of any window of the lower tier's period". Kernel `spans_two_below`, `stride_containment`, no hypothesis (L203).
- D01.b.6 S1(d) (L97-98): "`IsOpen` for a gear set is invariant under a shift by any common multiple of its gears, in particular by its period." Kernel `strikes_add_period`, `isOpen_add_period`, `tier_pattern_repeats`, hypothesis "gears divide the shift" (L204).
- D01.b.7 S2 (L100-101): "If every element of `G` is at least 2 and `|G| >= 2` then `g < prod G` for every `g in G`." Kernel `lt_prod_of_two_le` (L205).
- D01.b.8 S2 no self-span. Kernel `not_spans_self`, hypothesis "tier has `>= 2` gears" (L206).
- D01.b.9 S2 no span one tier down (L101-104): a gear of tier `k+2` "spans tier `k + 1` only if it **equals** that period -- impossible when tier `k + 1` has two or more gears." Kernel `gear_le_period_below`, `not_spans_below`, hypothesis "tier below has `>= 2` gears" (L207).
- D01.b.10 S3 home strike or echo (L106-108): "Let `C < n <= C^2` and let `p` be any divisor of `n` with `p > C`. Then `n = p` (a **home strike**) or `n` has a prime factor `r <= C` (an **echo**).  No primality of `p` is needed." Kernel `exhaust_home_or_echo` (L208).
- D01.b.11 S3 open iff prime (L108-110): for `2 <= C < n <= C^2`, "n open under all the primes <= C   iff   n is prime". Kernel `openNum_iff_prime` (L209).
- D01.b.12 S3 open iff twin (L112-114): "the pair n open under all the primes <= C   iff   n and n + 2 are twin primes". Kernel `open_iff_twin`, hypothesis `2 <= C < n`, `n + 2 <= C^2` (L210).
- D01.b.13 S3 stack prefix (L116-117): "the union of tiers `1 .. k + 1` is exactly `primesLE (cut q k)` (the cuts being nondecreasing up to `k`)". Kernel `stack_eq_primesLE`, hypothesis `CutMono q k` (L211).
- D01.b.14 S3 exhaust above the cut. Kernel `exhaust_gear_gt_cut`, hypothesis `CutMono q j`, `k <= j` (L212).
- D01.b.15 S3 exhaust silent on the quiet zone. Kernel `exhaust_silent`, hypothesis as D01.b.14 (L213).
- D01.b.16 S3 the stack's window statement. Kernel `stack_open_iff_twin`, hypothesis `CutMono q k`, `2 <= cut q k` (L214).
- D01.b.17 `q <= q#` (L121: "`q <= q#` for every `q` (Bertrand)"). Kernel `le_prod_primesLE`, `cut_zero_le_one`, `cutMono_one`, no hypothesis (L215).
- D01.b.18 Motor + wheels = primes `<= q#` (L121-122). Kernel `stack_one`, no hypothesis (L216).
- D01.b.19 Motor + wheels open iff twin on `(q#, (q#)^2]` (L122-123: "unconditionally for `q >= 2`"). Kernel `wheels_open_iff_twin`, hypothesis `2 <= q` (L217).
- D01.b.20 S4(a) zone law (L127-128): "For `0 < n <= Q`: `n` is open iff `n` is `q`-smooth." Kernel `smooth_zone_num`, `smooth_zone`, `wheels_smooth_zone` (L218).
- D01.b.21 S4(b) quiet zone (L130-131): "For `0 < n <= Q^2`: `n` is open iff `n = s P` with `s` `q`-smooth and `P` either 1 or a prime above `Q`". Kernel `quiet_zone` (L219).
- D01.b.22 Pair view = two number views. Kernel `isOpen_iff_openNum`, no hypothesis (L220).
- D01.b.23 Cut values (L235-237), stated as fact: "the cuts at `q = 3` are `3, 6, 5, 1, ...`, so tier 3 is the single gear `{5}` and tier 4 is empty.  At `q = 5` they are `5, 30, 215656441, ...` and climb". `CutMono` "is **false at the bottom for `q = 2, 3`**" (L235).
- D01.b.24 Measured checks (L241-246), "bounded brute force, sympy": cuts at `q = 2, 3, 5, 7, 11`; "`n <= n#` for `n < 400`, 0 failures"; "open-iff-twin law at `C = 30` over all `n` in `(30, 898]`, 0 failures"; "exhaust cap at `C = 30` over all `n` in `(30, 900]` and all their prime factors, 0 failures"; "zone law and the quiet-zone form at `q = 5`, `Q = 30` over `n <= 900`, 0 failures"; "stride containment for gears 31, 37, 101, 1009 over 250 windows of length 30, 0 failures."

### c. UNEXPLAINED REGULARITIES

- D01.c.1 Cut monotonicity above the bottom (L233-239): "**One hypothesis is not derived, and it is not a technicality.**  `CutMono q k` ... is a statement about the density of primes in `(cut q j, cut q (j+1)]`, not about the stack's arithmetic"; at `q = 5` the cuts "climb" (L236-237). No derivation is given; carried as a hypothesis (L238-239, L338-340).

### d. OWNER'S WORDS

No direct quotation of the owner in this document. Attributions only:

- D01.d.1 (L360-361) Source line attributes to the owner: "node R4.b.viii (the owner's stack of machines, the stride containment, the owner's cap and its consequence)". Followed through: the stack, stride containment and cap are formalised in `proofs/MachineStack.lean` (L189-191) and the cap is used to cap the search (L344-345). No verbatim owner text is given here.

### e. CLOSINGS

- D01.e.1 (L328-330) "**Nothing above the wheels can help.** ... A route that hoped to find leverage higher up the stack is closed." Class (ii): proved inside the repo, S3 / `exhaust_silent`, `exhaust_home_or_echo` (L208, L213). Scope written: "on the quiet zone `(cut_k, cut_k^2]`" (L324).
- D01.e.2 (L344-345) "the proof effort belongs to the motor, the in-use machine and their clutch, on the quiet zone; the exhaust is out of scope, provably." Class (ii), same citation.
- D01.e.3 (L355-356) "**Warns off the tower-as-progress reading.**  The stack repeats the same difficulty at every cut; climbing it is not progress, and this file is the reason why." Basis written at L331-336 ("The shape is fixed and it repeats"; Theorem (E) of `position_frontier.md`). Class (ii) as written (cites this file and Theorem (E)); no refuting instance.
- D01.e.4 (L311-316) "The cap is exactly the shape of the **parity obstruction** (Selberg 1949; Tao ... 2007), so \"the search is capped to the motor, one machine above it and their clutch\" is a restatement of *why* the classical route stalls -- true, and load-bearing for the wall map, but any claim that the cap **helps** must say what it does that a sieve weight does not." Class (iii): an outside name attached; no refuting instance.
- D01.e.5 (L352-354) "S1 says an exhaust gear touches at most two of the `prod (g - 2)` slots per lower period, so \"does the exhaust ever clear a whole period\" is a sparse-covering question, not a structural one." Headed "Gives the counting face of the wall a precise form." Class (iv): the question is filed as counting/covering.
- D01.e.6 (L279-287) A label closing that was reversed: "the register's verdict 1, \"the project's window target is already in print as Ziller-Morack's Conjecture 6\", was wrong and is corrected ... Conjecture 6 is therefore the *adversarial* window statement: it **implies** the project's, and is not the same statement." Original class (iii); corrected in this file, citing `research/harvest/r1/jacobsthal_check.md`.
- D01.e.7 (L41-45) "This is the sieve to the square root, which is old; ... The search is capped: the motor, the one machine in use above it, and their clutch, on the quiet zone.  Nothing higher in the stack helps, and nothing higher hurts." Class (ii) (S3) with label attached (iii) ("the sieve to the square root").

### f. LOOSE ENDS

- D01.f.1 (L46-47, L335-336) "the same missing instrument: a bound for the in-use machine"; "**The missing instrument is the same at every cut -- a bound for the in-use machine -- and would be found once and carried up.**" Nothing in the document picks it up.
- D01.f.2 (L297-298) "**Read Holt 2026 before writing any of this up.**" No follow-up in the document.
- D01.f.3 (L309-311) "(i) `q <= q#` is trivial (`q` divides `q#`); **Bertrand is what is actually needed, for tier non-emptiness**, and this file should say so where it says otherwise." The file still says otherwise at L121 ("(Bertrand)"), L170-175 (proof by strong induction with Bertrand), L215 ("`q <= q#` (Bertrand)"), L256-257, L338-339.
- D01.f.4 (L314-316) "any claim that the cap **helps** must say what it does that a sieve weight does not." No such statement follows.
- D01.f.5 (L233-239, L338-340) `CutMono` "is not derived"; "carried as a hypothesis and false at `q = 2, 3`". Not picked up.
- D01.f.6 (L320-321) "Nothing in this file bounds a twin-free run, produces an opening, or says anything about where openings are."

### g. CONSTRUCTION ARGUMENTS

- D01.g.1 Stride containment (L13-21): "Every gear up there is bigger than the whole period of the machine down here -- that is exactly what the rule says, because the lower edge of a machine's gear list is the period of the machine two below.  A gear bigger than a period has a stride longer than one full turn of that machine.  So inside one turn it can catch at most one number, which in pair coordinates is at most two positions". Proved (S1, L135-142). Stops at L352-354: "so \"does the exhaust ever clear a whole period\" is a sparse-covering question, not a structural one."
- D01.g.2 Non-containment (L23-28): "A machine's period is the product of its gears, and a product of two or more numbers each at least two is bigger than any one of them.  So no gear ever spans its own machine, and no gear of the next machine up spans the machine below it either ... Room appears exactly two floors up and not before." Proved (S2, L144-150). Exception written at L27-28: "which needs the machine below to be a single gear."
- D01.g.3 Exhaust cap (L32-38): a gear above `C` striking `n = p m` in `(C, C^2]` strikes "**its own number**" or `m` "brings a prime factor at or below the cut with it ... Nothing above the cut removes anything on that stretch that was not already removed." Proved (S3, L152-162). Stops at the stretch: "On one stretch it provably does not" (L32), and at L46-47: "Climb to the next cut and the picture is identical, with the same missing instrument: a bound for the in-use machine."
- D01.g.4 Stack-prefix form (L116-119, L164-168): the union of tiers telescopes to `primesLE (cut q k)` "when the cuts are nondecreasing". Stops at L233-235: "**One hypothesis is not derived, and it is not a technicality.**  `CutMono q k` ... is **false at the bottom for `q = 2, 3`**".
- D01.g.5 The shape repeats (L331-336): "At every cut the question is the same ... Theorem (E) of `position_frontier.md` already says the effective machine at a column is exact, so the stack introduces no new interactions; it turns the window statement into a ladder of the same question at the primorial cuts". Stops at L335-336: "The missing instrument is the same at every cut -- a bound for the in-use machine".

---

## 02. docs/proofs/README.md (lines 1-80, whole file)

### a. OBJECTS

- D02.a.1 **ENGINE** (L4): "motor / bottom machine / lower machine = the ENGINE (the primes up to q)".
- D02.a.2 **MANIFOLD** (L4-5): "wheels / top machine / upper machine = the MANIFOLD (the primes in (q, q#]; the Lean namespace stays `TopMachine`)".
- D02.a.3 **VALVES** (L6): "clutch / interaction layer = the VALVES (the engine acting inside the manifold's open set)".
- D02.a.4 **EXHAUST** (L7): "third machine / tower = the EXHAUST (every tier above the manifold)".
- D02.a.5 Vocabulary named, not defined here (L12): "column, gear, opening, window, record".
- D02.a.6 **Record F(M)** (L25): the route "makes the record `F(M)` the object"; window `(y, y^2]` of machine `{5..y}` (L25).
- D02.a.7 **Tooth, arcs, shield** (L26): "Gear `q` strikes `k` iff `k = +-6^{-1} (mod q)`; the two arcs and alternating spacings `2u`, `q-2u`; the shield; teeth never adjacent".
- D02.a.8 **Column 0, antipode, mirror** (L27): "Column 0 and the antipode `(P+-1)/2` are always open; the mirror `k -> -k`".
- D02.a.9 **Deletion phase, hit law, chain law, merge law, grammar T1-T5, legal words** (L29): "The `q'` copies realise every deletion phase once and each opening dies in exactly two; hit law; chain law (`y - x = 0, +-d`); merge law; the grammar T1-T5 (alphabet `{a, b}`, residue necessity, strict alternation, spacing `>= 2u`, fuel cap); legal words".
- D02.a.10 **F_2(M), F_{r+1}(M)** (L30-31), named in "`F(M+q) = F_2(M)`" and "`F_{r+1}(M) <= F(M + any r new gears)`"; not defined here.
- D02.a.11 **Q*_J(M; q')** (L32), named in the attainment identity; "a legal word is always struck in full somewhere (`>=`), and every new gap is a merged run with legal middles (`<=`)".
- D02.a.12 **Phase-r sequence; nested next-opening formula** (L33): "`F(M+g)` is the max over `g` phases of the largest gap of the phase-`r` sequence on one lower period"; "`next_G = next_M^{k+1}` past a run of `k` hits".
- D02.a.13 **L(M), J_max, A_kill** (L34): "`Q*_J > -inf iff L(M) >= J - 2`, so `J_max = L + 2`, `A_kill = L + 1`".
- D02.a.14 **L_bare, PSORD, the 28-class set S** (L36): "`L_bare(M) <= PSORD(q' mod 210) <= 5`; `PSORD in {1, 2, 3, 5}` with the 28-class set `S = {PSORD <= 2}`".
- D02.a.15 **Literal chain, capC** (L37): "A literal chain has at most `capC(q mod 210) <= 6` exposed members".
- D02.a.16 **E_35, tier A carriers, padding** (L38): "`E_35` (15 residues); endpoint and adjacency laws (294 forbidden pairs); tier A carriers; ... padding onset, count and the 12 forbidden equal-padding classes".
- D02.a.17 **Layer** (L39): "the layer `(y^2, y'^2)`"; "one gear's ledger line".
- D02.a.18 **Flank, Delta_J, s_min** (L40-41): "Peel bound `Q*_J <= Q*_{J-1} + min flank`"; "`F(M+q') <= F_2(M) + s_min(q')`".
- D02.a.19 **Held-phase case, dual certificate** (L42): "385 exhaustive held-phase cases, each an exact integer dual certificate of the covering relaxation".
- D02.a.20 **A(K)** (L44): adversarial cover length for `K` primes, "two classes each at separation `3^{-1} (mod g)`, any phase".
- D02.a.21 **Collision deficit c(g,h;L); block bound; block-size ladder** (L45).
- D02.a.22 **Top machine on the raw line** (L46): "a gear's teeth are `0` and `-2`, so its strikes are dominoes `{x, x+2}`"; "the conjugacy `n -> 6^{-1}(n+1)`"; "the parity law `F_top = 2m - (m mod 2)`".
- D02.a.23 **AxiomCheck.lean, DepAudit.lean** (L74-80): "`AxiomCheck.lean` imports every library of the corpus and runs `#print axioms` on the named theorems"; "`proofs/DepAudit.lean` gates the independence claims (a bound derived on one machine with the next machine's period nowhere in the derivation)."

### b. EXACT LAWS

One row per proof file; the status is the table's "Kernel" column.

- D02.b.1 File 01 (L25): "Twin primes are infinite iff for every bound some machine `{5..y}` has an opening in the window `(y, y^2]`; inside the window an opening is a twin pair; the gap form". Kernel yes: `BlockedSlots.twins_infinite_iff_survivor_in_window`, `survivor_iff_twin`, `survivor_in_window_of_gap_bound`; `Horizon.exists_prime_factor_lt`.
- D02.b.2 File 02 tooth rule (L26). Kernel yes: `TwoTeeth.kill_spacing`, `kill_period`, `teeth_letters`; `AnchorChain.neighbour_of_hit`; `Polignac.twin_product_slot`, `twin_split_class_iff`, `own_slot_pin_gap_two` "(the iff of the tooth rule itself is definitional)".
- D02.b.3 File 03 always-open columns (L27): "the symmetry group of the opening set is `Z/2`; every gap length `>= 2` occurs an even number of times, so the record never occurs exactly once". Kernel partly: `Mirror.mirror_gear`, `antipode_open`, `self_mirror_unique`, `even_card_involution`, `window_count_even`; "symmetry group written".
- D02.b.4 File 04 alignment law (L28): "The longest run of consecutive openings equals the long arc `q_0 - 2u_0 - 1` of the smallest gear; with gear 5 the openings are isolated points and dominoes, `prod(q-4)` dominoes". Kernel no: "(written CRT proof; verified on 103 gear sets)".
- D02.b.5 File 05 adding a gear (L29). Kernel yes: `AnchorChain.copy_phase`, `phase_bijective`, `chain_law`, `hop_zero`; `MergeLaw.interior_gap_mod`, `newgap_le_step`; `TwoTeeth.kills_gap_ge`, `fuel_span_cap`; `WordLegal.legal_iff_noRepeat`, `killable_iff`.
- D02.b.6 File 06 saturation (L30): "If `F(M) < 2u_q` (in particular if `3F(M) < q - 1`) then `F(M+q) = F_2(M)` exactly". Kernel no: "(written; ingredients kernel-checked)".
- D02.b.7 File 07 deletion ladder (L31): "`F_{r+1}(M) <= F(M + any r new gears)`, in particular `F_2(M) <= F(M+q')`". Kernel no: "(written CRT proof)".
- D02.b.8 File 08 attainment identity (L32): "`F(M+q') = max(F_2(M), max_{J>=3} Q*_J(M; q'))`". Kernel partly: `WordLegal.killable_iff`, `chain_iff_word`, `MergeLaw.newgap_le_step`, `AnchorChain.phase_bijective`; "the identity itself written".
- D02.b.9 File 09 record law and nested formula (L33): phase reduction; "kernel-checked at both ends at machine 17 (`F(17) = 18`)". Kernel yes: `AnchorRecord17.surv_shift`, `record_max`, `F17_eq_18`; `AnchorChain.hop_iter`, `hop_zero`, `hop_one`; "general phase reduction written".
- D02.b.10 File 10 word reduction (L34). Kernel yes: `WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, `same_tooth`, `same_tooth_window`, `literal_even_span`.
- D02.b.11 File 11 spectrum bound on L (L35): "`L(M) <= 2 floor((F(M+q') - 2)/q') + 1 <= 2F(M+q')/q' + 1`". Kernel no: "(written; from attainment and T3)".
- D02.b.12 File 12 bare-word cap (L36): "`L_bare(M) <= PSORD(q' mod 210) <= 5`; `PSORD in {1, 2, 3, 5}` ... never 4". Kernel yes: `BareAlt.no_bare_run_ge`, `bareAlt_inadmissible_iff`, `S_card`, `psord_le_five`, `psord_ne_four`, `inadmissible_iff_capC`.
- D02.b.13 File 13 literal and Polignac caps (L37): "at most `capC(q mod 210) <= 6` exposed members, table exact, no class of cap 5; over all even gaps the cap depends on `gcd(e, 105)` and is at most 12". Kernel yes: `LiteralCap.literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`; `PolignacCap.cap_gcd_*`, `capOf_le_twelve` "(the `gcd` reduction written)".
- D02.b.14 File 14 corridor (L38). Kernel partly: `Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`; `TierA.no_chain_of_carrier_empty`, `equal_padding_forbidden_classes`, `padding_shape_dichotomy`, `onset_gate`; "completeness, exclusion law, AP lemma written".
- D02.b.15 File 15 layer and shadow laws (L39). Kernel yes: `Layer.layer_novelty`, `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`, `slot_cap`; `Gear.R_eq_zero_of_below_sq`, `sq_le_of_minFac_eq`, `mem_partners`.
- D02.b.16 File 16 peel, triple, middle-sum (L40). Kernel no: "(written; a conditional step in the recorded consequence is flagged)".
- D02.b.17 File 17 increment law at literal steps (L41): "At the six literal steps 11->13 .. 29->31 ... `F(M+q') <= F_2(M) + s_min(q')`; not a general theorem, false at 31->37". Kernel yes: `Increment.increment_law_literal_steps`, `f2_11 .. f2_29`, `IncCert23.F_le`, `IncCert29.F_le`, `IncCert31.F_le`, `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`.
- D02.b.18 File 18 case split 31->37 (L42): "Every 95 consecutive columns contain an opening of machine 37, so `F(37) <= 95 = F(31) + 37`: 385 exhaustive held-phase cases". Kernel yes: `CaseCert37.F_le`, `D_31_37_case`, `no_run`, `nocase0 .. nocase384`, `nocov0 .. nocov384`; `CaseSplit.lowest7`, `le_mxr`, `le_mxr2`.
- D02.b.19 File 19 prover lemmas (L43). Kernel no: "(written proofs only)".
- D02.b.20 File 20 adversarial lemma small K (L44): "Theorem A: no `K <= 10` primes ... cover `(p_{K+1}^2-1)/6` consecutive columns.  Theorem B: `A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`." Kernel no: "(finite certificates; `research/anchor235/r53/`)".
- D02.b.21 File 21 collision laws (L45): "linear law `c(g,h;L+gh) = c(g,h;L)+4`; the shared-arc law ...; `c(5,7;L) > 0` for all `L >= 21`; ... the block bound `L <= sum_B joint_max(B;L)`, the all-pairs form refuted, matching proves `K = 4` and block-4 proves `K = 5, 6`; the block-size ladder `1,2,2,3,4,5,6,7,8,8`". Kernel no: "(written proofs; finite certificates in `research/anchor235/r55/`)".
- D02.b.22 File 22 top machine laws (L46). Kernel yes: `TopMachine.partner`, `strikes_iff_domino`, `open_of_open_add_four`, `no_gap_four`, `open_residues`, `card_open_residues`, `wheel_count`, `shield_open`, `two_open`, `neg_four_open`, `origin_clump`, `open_mirror`, `affine_teeth`, `run_lt`, `run_attained`, `chain2_lt`, `chain2_attained`, `chain_law`, `merge_law`, `parity_upper`, `conjugacy`, `exists_column`, `conjugacy_census`, "and since round 33 `exists_crt`, `parity_attained`, `parity_law` (the parity law as an equality), `affine_group`, `exists_symmetry`, `sign_count` (the symmetry group is exactly `(Z/2)^m`)".
- D02.b.23 File 23 stack and exhaust (L48). Kernel yes: `TopMachine.stride_containment`, `spans_two_below`, `card_strikes_window_le_two`, `tier_pattern_repeats`, `lt_prod_of_two_le`, `not_spans_self`, `not_spans_below`, `exhaust_home_or_echo`, `openNum_iff_prime`, `open_iff_twin`, `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent`, `stack_open_iff_twin`, `le_prod_primesLE`, `stack_one`, `wheels_open_iff_twin`, `smooth_zone`, `quiet_zone`.
- D02.b.24 Audit rule (L74-77): "Every line must list only `propext`, `Classical.choice` and `Quot.sound` (the standard axioms); a line containing `sorryAx` would mean an unproved declaration and must not appear."

### c. UNEXPLAINED REGULARITIES

- D02.c.1 (L59-60) "The budget inequality `F(M+q') <= F(M) + q'` is the target, certified rung by rung (files 17, 18 and the `Machine*` ladders), never a law." Holds at every certified rung; no mechanism given in this document.
- D02.c.2 (L36) "`PSORD in {1, 2, 3, 5}` ... never 4" (kernel `psord_ne_four`). The README states the fact and kernel name; no mechanism is written here.
- D02.c.3 (L37) "table exact, no class of cap 5" (kernel `no_cap_five`). Fact and kernel name only; no mechanism written here.
- D02.c.4 (L33) "depth cap measured" (file 09's bearing column).
- D02.c.5 (L40) "`Delta_J` bounds stay measured".
- D02.c.6 (L45) "the block-size ladder `1,2,2,3,4,5,6,7,8,8`" listed with no mechanism in this document.
- D02.c.7 (L44) "`A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`" (finite certificates); no mechanism in this document.

### d. OWNER'S WORDS

none

### e. CLOSINGS

- D02.e.1 (L41) Increment law as a general theorem: "not a general theorem, false at 31->37"; "general law measured and refuted on the family". Class (i): refuting instance named (the step 31->37); the instance's numbers are not quoted in this README.
- D02.e.2 (L45) "the all-pairs form refuted". Class (i) as stated; the refuting instance is not quoted in this README.
- D02.e.3 (L45) "the order obstruction rules out any bounded-order interaction law". Class (ii) as stated (file 21, written proofs / finite certificates in `research/anchor235/r55/`).
- D02.e.4 (L31) Deletion ladder as induction: "Lower bound on the next record; circular as an induction step". Reason given is "circular"; no refuting instance and no impossibility proof cited in this README (nearest class: (iii)).
- D02.e.5 (L32) Attainment identity: "Relocates the size statement to the old machine; no slack, no progress". No refuting instance cited here (nearest class: (iii)).
- D02.e.6 (L34) Word reduction: "Renames the open depth question as `L` bounded; does not answer it". No refuting instance cited here (nearest class: (iii)).
- D02.e.7 (L30) Saturation: "Closed, but in a regime disjoint from every rung". ("Closed" here = proved; the line's use on rungs is closed by the stated regime condition `F(M) < 2u_q`.) Nearest class (ii) by the theorem's own hypothesis.
- D02.e.8 (L48) "Caps the search: nothing above the wheels can help or hurt on the quiet zone". Class (ii): file 23, `exhaust_silent`.
- D02.e.9 (L27) Mirror symmetry: "Bookkeeping; a parity lever worth exactly a factor 2". Closed as a count-type statement (nearest class (iv)).
- D02.e.10 (L28, L38, L39) Bookkeeping closings: file 04 "Alignment somewhere in the period; nothing about spacing in the window"; file 14 "Constrains where, never how big; pruning only"; file 15 "Bookkeeping per layer; no bearing on the record". No refuting instance cited (nearest class (iii)).
- D02.e.11 (L42, L44, L45) "no induction step" on files 18, 20, 21. Stated without refuting instance (nearest class (v): no reason given in this README beyond the phrase).
- D02.e.12 (L26, L28, L38, L46) Label attachments in the Prior art column: "Standard CRT" (files 02, 04, 14), "the counts and the one-class alignment law are standard CRT" (file 22). Class (iii).

### f. LOOSE ENDS

- D02.f.1 (L60-62) "`L(M)` bounded, `L_pad` bounded, `D_g = A_kill` bounded, `Delta_J <= s_min` and `Delta_J = O(1)`, the pair statement and the chain statement are open".
- D02.f.2 (L35) File 11: "closure needs the open padded constant".
- D02.f.3 (L36) File 12: "`L_pad` untouched and unbounded on record".
- D02.f.4 (L44) File 20: "the open adversarial lemma `A(K) < (p_{K+1}^2-1)/6`, which is strictly stronger than the root; no induction step".
- D02.f.5 (L35, L36, L43, L45, L46) "Prior art not checked" on files 11, 12, 19, 21 ("prior art not checked") and 22 ("Prior art not checked for the machine as an object").
- D02.f.6 (L48) File 23 row: "the stack framing, the span threshold and the exhaust dichotomy not checked". (Document 01 of this lane, L276, reads "**Prior-art status: CHECKED 2026-09-06**"; the README row was not updated.)
- D02.f.7 (L40) File 16: "a conditional step in the recorded consequence is flagged".
- D02.f.8 (L28, L30, L31, L35, L40, L43, L44, L45) Files with no kernel proof: 04, 06, 07, 11, 16, 19, 20, 21 ("no").
- D02.f.9 (L62-63) "Of the nineteen files" -- the table lists 23 rows (L25-48); the count sentence was not updated.
- D02.f.10 (L48) "the same missing in-use bound at every cut".

### g. CONSTRUCTION ARGUMENTS

- D02.g.1 (L46) Top machine: "a gear's teeth are `0` and `-2`, so its strikes are dominoes `{x, x+2}`; hence arcs `(g-3, 1)` with the shield `n = -1`, the origin clump, no gap of 4, runs to `q'-3` and step-2 chains to `q'-2`, the record as an exact tiling by the letters `{2, g-2}`, and the parity law". Stops at (same row): "twins are the clutch, and nothing here bounds a twin-free run -- the top machine's own record is `2m - (m mod 2)`, about 2 per gear".
- D02.g.2 (L48) Stack: "tier `k+1` is the primes from tier `k`'s top to tier `k`'s period, so every gear of tier `k+2` spans tier `k` ... and no gear spans its own tier or the one below". Stops at: "the same missing in-use bound at every cut".
- D02.g.3 (L29) Adding a gear: "The `q'` copies realise every deletion phase once and each opening dies in exactly two". Stops at: "Exact machinery of one step; bounds nothing by itself".
- D02.g.4 (L27) Mirror: "every gap length `>= 2` occurs an even number of times, so the record never occurs exactly once". Stops at: "a parity lever worth exactly a factor 2".
- D02.g.5 (L28) Alignment: "The longest run of consecutive openings equals the long arc `q_0 - 2u_0 - 1` of the smallest gear". Stops at: "nothing about spacing in the window".
- D02.g.6 (L39) Layer: "a gear exposes nothing below its own square". Stops at: "no bearing on the record".
- D02.g.7 (L32) Attainment: "a legal word is always struck in full somewhere (`>=`), and every new gap is a merged run with legal middles (`<=`)". Stops at: "no slack, no progress".
- D02.g.8 (L26) Tooth rule: "teeth never adjacent; twin gears share the tooth `(p+1)/6` and both strike the column of `p(p+2)`". Stops at: "Bookkeeping: one gear, exactly".

---

## 03. proofs/README.md (lines 1-56, whole file)

### a. OBJECTS

- D03.a.1 **Blocked n y g** (L10): "the gap `g` is ruled out from `n` by divisors up to `y`: some prime `q ≤ y` has `q ∣ n + g`".
- D03.a.2 **Running-cursor form** (L11): "`q` blocks `(-n mod q) + k q`".
- D03.a.3 **nextGap n** (L14): "the operation: the least unblocked slot, divisor bound tracking the candidate".
- D03.a.4 **BlockedTwin n y g** (L17): "the twin version: two cursors per divisor, `q ∣ n+g` or `q ∣ n+g+2`".
- D03.a.5 **twinGap n** (L20): "the twin gap operation, defined where the search terminates".
- D03.a.6 **Survivor y m** (L22): "no prime `q ≤ y` divides `m` or `m + 2`".
- D03.a.7 **Certified window** (L23): "the certified window `(y, y*y]`".
- D03.a.8 **CentreSurvivor y c** (L33): "(no divisor up to `y` divides `c^2 - 1`)".

### b. EXACT LAWS

Status of all (L38-41): "`lake build` completes with no errors and no `sorry`. Every theorem listed above depends only on the three standard axioms `propext`, `Classical.choice`, `Quot.sound`". File: `BlockedSlots.lean` (L3).

- D03.b.1 `blocked_iff_cursor` (L11): the relation equals the running-cursor form.
- D03.b.2 `prime_of_not_blocked` (L12): "an unblocked slot is prime once the divisor bound reaches `sqrt(n+g)` - soundness".
- D03.b.3 `not_blocked_of_prime` (L13): "a prime above the divisor bound is never blocked - no false negatives".
- D03.b.4 `exists_gapOK` (L15): "the search terminates (only outside input: Euclid's theorem)".
- D03.b.5 `nextGap_spec` (L16): "`n + nextGap n` is prime and nothing between `n` and it is prime".
- D03.b.6 `twin_of_not_blockedTwin` (L18): "an unblocked twin slot gives two primes".
- D03.b.7 `not_blockedTwin_of_twin` (L19): "no false negatives for twins".
- D03.b.8 `twinGap_spec`, `no_twin_between` (L21): "it returns the next twin pair".
- D03.b.9 `survivor_iff_twin` (L23): "inside the certified window `(y, y*y]`, survivor and twin pair are the same thing".
- D03.b.10 `twins_infinite_of_survivor_in_window` (L24): "**the reduction**: a survivor in the certified window for arbitrarily large `y` gives infinitely many twin primes".
- D03.b.11 `survivor_in_window_of_gap_bound` (L25): "the gap form of that hypothesis".
- D03.b.12 `survivor_step` (L26): "lockstep: moving to the next divisor destroys at most the survivor equal to that divisor".
- D03.b.13 `centreSurvivor_iff_survivor`, `centreSurvivor_iff_twin` (L34).

### c. UNEXPLAINED REGULARITIES

none

### d. OWNER'S WORDS

none

### e. CLOSINGS

- D03.e.1 (L28-30) "`exists_gapOK` is proved, so `nextGap` is total, while the corresponding termination for `twinGap` is taken as a hypothesis - that hypothesis *is* the twin prime conjecture." Class (iii): "this is the conjecture".
- D03.e.2 (L53-56) "What is *not* proved, and cannot be without settling the conjecture: the hypothesis of `twins_infinite_of_survivor_in_window`, and the termination hypothesis `∃ g, TwinGapOK n g` that `twinGap` takes as an argument." Class (iii).

### f. LOOSE ENDS

- D03.f.1 (L53-56) The two hypotheses named in D03.e.2 are left unproved; "Everything around them is now verified."

### g. CONSTRUCTION ARGUMENTS

- D03.g.1 (L26) `survivor_step`: "lockstep: moving to the next divisor destroys at most the survivor equal to that divisor". Proved in kernel. Stops at L28-30: "Note the asymmetry that carries the whole problem: ... the corresponding termination for `twinGap` is taken as a hypothesis".

---

## 04. rust3/README.md (lines 1-82, whole file)

### a. OBJECTS

- D04.a.1 **Slot frame / slot** (L14-16): "Every prime `> 3` is `6k-1` or `6k+1`. Call `k` a **slot**; it carries the pair `(6k-1, 6k+1)`. A twin pair is a slot whose members are both prime."
- D04.a.2 **Corridor as a wheel** (L34-36): "gears 5 and 7 are never struck in the inner loop, their pattern is a 35-entry table, and twin search skips 20 of every 35 slots with no work at all."
- D04.a.3 **gapsuite commands** (L41-48): `next`, `prev`, `gaps`, `twins`, `maxgap`, `ladder` ("record gaps F of machines {5..y}"), `merge` ("F(M(y) + q) from the old machine alone"), `bench`.
- D04.a.4 **Adjacent frame vs slot frame** (L62): "(adjacent frame = 3x the slot frame)".

### b. EXACT LAWS

The document states the suite is "built only from laws this project proved" (L3-4); the table gives the code location, not a kernel name.

- D04.b.1 Tooth law (L22): "gear `q >= 5` blocks slot `k` iff `k = ±u (mod q)`, `6u = 1 (mod q)`" -- `slot::teeth`.
- D04.b.2 Closed-form tooth (L23): "`u' = round(q/6)` — no modular inversion needed" -- `slot::tooth_offset`.
- D04.b.3 Slot cap (L24): "no gear divides both members (it would divide 2)" -- two independent bitsets in `sieve`.
- D04.b.4 Reflection (L25): "the two teeth sum to `q`" -- asserted in `slot` tests.
- D04.b.5 Onset (L26): "gear `q` blocks nothing below `q^2`" -- `sieve::Segment::sieve`.
- D04.b.6 Horizon (L27): "gears `< y` decide the window `(y, y^2)` exactly" -- `sieve::gears_for`.
- D04.b.7 Corridor mod 35 (L28): "gears 5,7 leave exactly 15 twin-eligible residues, `15 = (5-2)(7-2)`" -- `corridor`, `sieve::twin_eligible`.
- D04.b.8 Self-blindness (L29): "twin `(6m-1, 6m+1)` blocks slot `6m^2`" -- `slot::product_slot`.
- D04.b.9 Merge law (L30): "`F(M+q')` computable from the **old** machine alone" -- `machine::f_next`.
- D04.b.10 Literal cap (L31): "a literal chain has at most 6 members, every gear, forever" -- `machine::LITERAL_CAP`.
- D04.b.11 Tooth separation (L32): "`3^-1 (mod q)` is the correct k-frame separation" -- `slot::tooth_separation`.
- D04.b.12 Verification (L53-67), "24 tests, all green": segments agree with trial division at the origin and at offset `10^6`; "`pi(10^8) = 5761455`"; "twin pairs below `10^6`: **8168** in the frame"; ladder "`F(2,y) = 6, 15, 21, 33, 54, 75`"; gap spectra "`[11,16,23,26,28,31]` at machine 13 and `[25,31,35,38,47,50]` at machine 19"; merge law "cross-checked against brute-force construction of the new machine at four steps"; "known maximal gap: 132 after 1357201."
- D04.b.13 Measured (L73-78): "sieve to `10^8` | 177 ms"; "`next_prime(10^12)` | 1000000000039"; "`F(M(13) + 17)` via merge law | 18, in 0.26 ms, without touching the new period"; "`F(M(19) + 23)` via merge law | 34, in 35 ms; the new machine's period is 37 million".

### c. UNEXPLAINED REGULARITIES

none

### d. OWNER'S WORDS

none

### e. CLOSINGS

none

### f. LOOSE ENDS

none

### g. CONSTRUCTION ARGUMENTS

- D04.g.1 (L24) "no gear divides both members (it would divide 2)". Complete as stated; no stopping line.
- D04.g.2 (L58-60) "The standard count is 8169 because it includes `(3, 5)` — which has no slot at all, since 3 is divisible by 3. The difference is a property of the frame, not a miss". Complete as stated.
- D04.g.3 (L80-82) "the new machine's period is the old one times `q'`, so constructing it directly costs a factor `q'` more than reading the answer off the old machine." Complete as stated; no stopping line.

---

## 05. research/proof/anchor_cycles.md (lines 1-414, whole file)

Header (L1-7): "Cycles as the unit: the dead-cycle record of the anchor-30 machine (branch 7a)"; "Prover 7a, 2026-09-05"; scripts in research/anchor235/r34/; "Nothing here is committed."

### a. OBJECTS

- D05.a.1 **Column** (L9): "Column k = the pair (6k-1, 6k+1). Gear g >= 5 strikes k iff k = +-u_g (mod g), 6u_g = g -+ 1."
- D05.a.2 **Anchor 30, cycle** (L10-11): "Anchor 30 = {2,3,5}: cycle j = the numbers 30j+11, 13, 17, 19, 29, 31 = the three twin slots at columns 5j+2, 5j+3, 5j+5; anchor-open columns are k mod 5 in {0,2,3}." Frames (L154-155): "the columns 5j+1, 5j+4 are the anchor's own kills (k = +-1 mod 5, gear 5's teeth)."
- D05.a.3 **Machine, opening, record** (L11-13): "Machine M = {5..q}. Opening = a column no gear strikes. F(M) = the record in the max-gap convention (distance between consecutive openings; blocked count F_bc = F - 1)."
- D05.a.4 **Dead cycle; F_c(M)** (L36-38, L159-160): "F_c(M) = the longest run of consecutive DEAD cycles (all three twin slots blocked), counted in cycles (a blocked count; the corresponding max-gap form between live cycles is F_c + 1)."
- D05.a.5 **H_1(M), wall** (L38-40): "H_1(M) = the longest run of consecutive cycles with at most one open slot (\"wall-free run\"; a cycle with two or more open slots is a wall that no single gear >= 11 can kill, since such a gear kills at most one number per cycle)."
- D05.a.6 **Period in cycles** (L155-157): "The period of {5..q} is P = 5 x prod_{7<=g<=q} g columns = prod g cycles: 7, 77, 1001, 17017, 323323, 7436429, 215656441, 6685349671 cycles at {5,7} .. {5..31}."
- D05.a.7 **Kill residues R_g, S_{g,t}** (L164-171): "Gear g kills the number 30j + e iff ... j = -e x 30^{-1} (mod g). Hence, with E = {11, 13, 17, 19, 29, 31}, R_g = { -e x 30^{-1} mod g : e in E } (six residues; five for g = 7), per slot S_{g,t} = -30^{-1} x {e_t, e_t + 2} with e_t = 11, 17, 29".
- D05.a.8 **Gear-7 double** (L108-109, L176-178): "gear 7 is the one gear that double-kills, at j = 2 mod 7 (77 = 7x11 and 91 = 7x13 in cycle 2)".
- D05.a.9 **Glue kill** (L293, L324-325): "the dead-cycle record of M + q' is a run of M-dead cycles glued by one-open cycles whose single open slot sits on a tooth of q'".
- D05.a.10 **Open-multiplier list** of a gear for its class mod 30 (L291-292): "gear 29's open-multiplier list for its class (-1: m = 1, 11, 13, 17, 19, 29; the wrap 29 -> 31 is the delta = 2 step ...)"; literal = multiplier step 2 or 4, padded = step 6 (L117-118, L361-363).
- D05.a.11 **Record-gap phase** (L338-339): the start column `x mod 5` of a record gap; "x = 0, 2, 3 (mod 5) AND x + F = 0, 2, 3 (mod 5)".

### b. EXACT LAWS

- D05.b.1 **Cycle sandwich** (L185-187): "For every machine M containing gear 5, F_c(M) = floor( (F(M) - 2) / 5 )." Status: "theorem, elementary" (L185), written proof L189-206; "Checked exactly (sandwich_check.txt sections 1-2): every record gap of every machine {5,7} .. {5..31} holds exactly the phase count above, every record gap's mirror is a record gap, and F_c equals the formula at all eight machines" (L206-208). No kernel name.
- D05.b.2 **Increment corollary** (L209-212): "F_c(M+q') - F_c(M) <= (F(M+q') - F(M) + 3)/5 + 1 in general and = floor((F'-2)/5) - floor((F-2)/5) exactly; ... any c < 1/5 with F_c' <= F_c + c q' at a rung is the statement F' - F <= 5c q' + 6 at that rung, i.e. the budget with slack." Proved (from the sandwich).
- D05.b.3 **Record-gap phase law N1** (L338-342): "F = 1 (mod 5) forces slot 11|13 (x = 2), F = 4 forces slot 17|19 (x = 3), F = 2 allows {0, 3} and F = 3 allows {0, 2} as mirror pairs, F = 0 allows all three." Status: proved "(same argument)" (L385); "Observed exactly (Table 1)" (L342).
- D05.b.4 **Whole cycles inside a record gap by start phase** (L193-195, L239): "floor((F-1)/5), floor((F-4)/5), floor((F-3)/5) for x = 0, 2, 3 (mod 5)". Proved; exact at eight machines (L237-239).
- D05.b.5 **Class-free closed form of the kill residues** (L164-175, K2 L365-368): "the class fixes only WHICH multiplier m lands on WHICH offset e; the residue set is class-free." Status: derived; "0 mismatches at the 300 primes 7..2000" (L173-174).
- D05.b.6 **One kill per cycle for gears >= 11** (L181-183): "For g >= 11 the six residues are distinct (two offsets e, e' share a residue iff g | e - e', and |e - e'| <= 20), so a gear >= 11 kills at most one number per cycle; gear 7 kills two in cycles j = 2 mod 7 and one in j = 1, 3, 4, 5 mod 7." Proved (L385-386); checked "sandwich_check section 7" (L119-120).
- D05.b.7 **Chain law in cycle units** (L214-220): "identity, not a law"; "the column chain law (kernel, AnchorChain.chain_law) says consecutive kills in a chain have column difference 0 or +-2u' (mod q')"; "the admissible cycle spacings j_2 - j_1 (mod q') are (E - E) x 30^{-1}: ... 21 residues of q' for q' >= 23 and every residue for q' = 11, 13, 17, 19."
- D05.b.8 **No dead run wraps** (L161-162): "Column 0 (the pair (-1, 1)) is slot 29|31 of cycle P_c - 1 and is open at every machine, so no dead run wraps around the period."
- D05.b.9 **Table 1, exact full periods** (L227-235), measured exactly at {5,7} .. {5..31}: F = 5, 7, 11, 18, 25, 34, 43, 58; F_c = 0, 1, 1, 3, 4, 6, 8, 11; H_1 = 1, 4, 6, 8, 17, 35, 48, 61; dead density "exact to the cycle at every machine" against CRT inclusion-exclusion (L224-225).
- D05.b.10 **Table 2, increment** (L247-265): "The q'/5 line holds at all 13 rungs; it is the budget inequality divided by five ... The q'/15 line fails at 8 of 13. The largest dF_c/q' is 0.162 at 31->37". Rungs 7->11 .. 29->31 "exact"; 31->37 .. 53->59 "ladder" ("exact consequences of the sandwich and the corpus F; they need no scan").
- D05.b.11 **Table 3, wall bound** (L267-270): H_1 vs F_c + q'/5: "1 vs 2.2 (certifies 7->11), 4 vs 3.6, 6 vs 4.4, 8 vs 6.8, 17 vs 8.6, 35 vs 11.8, 48 vs 14.2, 61 vs 18.4 - fails from 11->13 on and the ratio grows". Measured, 8 machines.
- D05.b.12 **Glue-kill distances at the record** (L123-128): "all 79 consecutive-kill column distances in {+2u', -2u'} and none padded"; "(iii) CONFIRMED (79/79 identities); multiplier differences are 2 (for +2u') and 4 (for -2u') only, and the two alternate (T3)." Measured at rungs +11 .. +29, 0 exceptions.
- D05.b.13 **Three-gear structure** (L355-356): "A dead cycle needs kills from three distinct gears unless j = 2 mod 7, where two suffice; at the {5..29} record 3, 4, 5 gears per cycle." Follows from D05.b.6; counts at record L299, L311.
- D05.b.14 **Three-gear counting bound** (L357-358): "c(3 - 6 sum_{7<=g<=q} 1/g) <= 6 pi_7(q), is the column counting bound rescaled and is vacuous from {5..29} (6 sum 1/g = 3.005 > 3)."
- D05.b.15 **Coarse-graining loss** (L144-146): "(i) F_c = c pins F to 5c+2 .. 5c+6 (five values, not ten); (ii) 21 residues of q' for q' >= 23, and ALL residues for q' = 11, 13, 17, 19".
- D05.b.16 **Scorecard** (L148-150): "9 predictions; 7 confirmed as written ..., 2 with a refuted clause".

### c. UNEXPLAINED REGULARITIES

- D05.c.1 (L343-345) "at {5..19} (F = 25, all phases allowed) all twenty record gaps start at 0 - slot 29|31 at both ends - which the phase law does not force." No mechanism given.
- D05.c.2 (L296-298, L327) No padded glue kill at any record: "a kill at the next open multiplier but one (delta = 6, padded, 29 columns) would need an old gap of 29 columns inside the run, and F({5..23}) = 34 permits it in principle but no such configuration is realised at the record"; "never a skipped entry (padded)". 79/79 literal (L124-125). No mechanism for the absence.
- D05.c.3 (L76-77, L13-14) "the column increment is <= q' on every rung of the record" -- the budget inequality, stated as "a target, never a law". 13 rungs, 0 exceptions (Table 2), no mechanism.
- D05.c.4 (L287-288) At the {5..29} record: "each live cycle has exactly ONE open slot, both times the slot 29|31." Observed; no mechanism for the slot.
- D05.c.5 (L291-293, L305-307, L315, L325-327) Glue kills are "CONSECUTIVE entries of gear 29's open-multiplier list"; "again consecutive entries of the gear's list"; "consecutive in the class -11 list". Filed as K1 = chain law / T3 in multiplier coordinates (L360-363); the "never a skipped entry" half is D05.c.2.
- D05.c.6 (L269) "the ratio grows (H_1/F_c = 4, 6, 2.7, 4.3, 5.8, 6.0, 5.5)". Measured; no mechanism given.

### d. OWNER'S WORDS

No statement in this document is attributed to the owner. Quoted phrases whose source the document does not name:

- D05.d.1 (L82-83) "The \"q' x delta/30 cycles between a gear's hits\" spacing (delta the gap between consecutive open multipliers m)". Tested as P4 / D3: "FAILS" at eight rungs (L80-87); D3 "DEAD" (L403-405).
- D05.d.2 (L116, L370-371) "\"on the lattice\" cannot fail"; "\"on the lattice without exception\" cannot fail and decides nothing." Tested as P7(iii): "CONFIRMED (79/79 identities)" (L127); filed K3 as an identity.
- D05.d.3 (L157-158) "(The brief's \"37182145 for {5..23}\" is the column period 5 x 7436429.)" A correction to the brief's number.
- D05.d.4 (L1) Title idea "Cycles as the unit" (branch 7a); source not named in the document. Followed through to "branch 7a DEAD as a route to the budget inequality" (L393).

### e. CLOSINGS

- D05.e.1 (L393) "branch 7a DEAD as a route to the budget inequality". Reason N2 (L348-352, L377-382): "the cycle frame is the column frame divided by five with nothing left over". Class (ii): the sandwich, Definitions item 3 (L185-208).
- D05.e.2 D1 (L399-400): "The dead-cycle record as an object with content of its own: DEAD by N2 (exact at {5,7} .. {5..31}; no refuting instance exists)." Class (ii), same citation.
- D05.e.3 D2 (L401-402): "F_c(M+q') <= F_c(M) + c q' with c < 1/5 as a law: DEAD - numerically c = 0.162, mechanically the column increment at 31->37 divided by five". Basis L92-93: "a sharpened budget inequality, which the column frame does not have either." No refuting instance (it holds on the record, L379-380); closed by reduction to the open target. Nearest class (iii).
- D05.e.4 D3 (L403-405): "The q'/15 lattice bound ...: DEAD - fails at 7->11, 13->17, 19->23, 23->29, 29->31, 31->37, 41->43, 47->53". Class (i); instances quoted L80-82: "7->11 (1 > 0.73), 13->17 (2 > 1.13), 19->23 (2 > 1.53), 23->29 (2 > 1.93), 29->31 (3 > 2.07), 31->37 (6 > 2.47), 41->43 (3 > 2.87), 47->53 (5 > 3.53)."
- D05.e.5 D4 (L406-408): "The wall bound H_1(M) ...: DEAD - H_1 = 4, 6, 8, 17, 35, 48, 61 at {5..11} .. {5..31} against F_c + q'/5 = 3.6 .. 18.4; the column form (kills >= 2u' >= 4 apart, T4) is on record and stronger." Class (i).
- D05.e.6 D5 (L409-410): "Three-gear counting: DEAD - the column counting bound rescaled, c <= 178 against 6 at {5..23}, vacuous from {5..29}." Class (iv).
- D05.e.7 D6 (L411-412): "Class dependence of the increment on q' mod 30: DEAD - residue set class-free, no signal in 13 rungs." Class (ii) for the residue set (L164-175); the "no signal" half is measured on 13 rungs ("CONFIRMED as far as 13 rungs can test it", L102).
- D05.e.8 D7 (L413-414): "The cycle-only chain law as a residue constraint: DEAD - vacuous for q' <= 19 (every residue admissible), 21 of q' residues beyond, against the column law's 3." Class (ii) (Definitions item 4).
- D05.e.9 K1 (L360-363): "KNOWN in cycle coordinates - stopped after the record check (79/79 pairs literal)." Class (iii): labelled as the chain law / T3 restated.
- D05.e.10 K3 (L370-371): "The lattice statement 30 dj + de = q' dm is an identity; \"on the lattice without exception\" cannot fail and decides nothing." Class (ii) (identity).
- D05.e.11 N1's use (L345-346): "Use to the route: POSITION only (which slot a record gap sits on), subject to the escape-distance-1 verdict on bounded-modulus arithmetic; no size content." Class (iii): closed by reference to a named verdict; no refuting instance.
- D05.e.12 N3's use (L357-358): "Use: none found - the counting bound it yields ... is the column counting bound rescaled and is vacuous". Class (iv).
- D05.e.13 Pre-registered clauses refuted by the repo's data, class (i): P1's conditional clause (L53-58: "at {5..23} all four gaps of 34 start at 3 mod 5 and each holds 6 dead cycles ... The slip was found when the {5..23} output showed a 6-run inside the gap of 34 at column 12694428"); P2 second half (L67-70: "the gap of 34 at phase 3 holds 6 whole cycles"); P7(i) "three distinct gears" (L120-123: "cycles j = 2 mod 7 die under two gears at every machine (9 of 30 record-run cycles at {5..17}, 2 of 54 at {5..23}, 0 of 8 at {5..29})").
- D05.e.14 P5 (L89-93): "This is numerically true and mechanically empty: it is the column increment 30 = 0.81 x 37 at that rung divided by 5." Same closing as D05.e.3.

### f. LOOSE ENDS

- D05.f.1 (L343-345) {5..19}: all twenty record gaps start at phase 0 "which the phase law does not force". Not picked up.
- D05.f.2 (L296-298) Padded glue kill "permits it in principle but no such configuration is realised at the record". Not picked up.
- D05.f.3 (L100-102) "With 13 rungs the class means are not distinguishable"; "CONFIRMED as far as 13 rungs can test it".
- D05.f.4 (L7) "Nothing here is committed."
- D05.f.5 (L393-394) "N1 and N2 kept as exact position/identity facts" -- no further use stated.

### g. CONSTRUCTION ARGUMENTS

- D05.g.1 Wall (L39-40): "a cycle with two or more open slots is a wall that no single gear >= 11 can kill, since such a gear kills at most one number per cycle". Stops at L131-133: "it exceeds F_c(M) + q'/5 at every machine from {5..11} on, by a growing margin, so it certifies no rung."
- D05.g.2 One kill per cycle, three gears (L107-110): "q' kills exactly one slot in every cycle it touches (theorem for q' >= 11: two multiples of q' in one 30-number cycle would be <= 20 apart) ... from 11 on every dead cycle has at least three distinct killing gears." Stops at L120-122: "REFUTED - the gear-7 double never goes away, so cycles j = 2 mod 7 die under two gears at every machine"; corrected form (L355-356) stops at L357: "Use: none found".
- D05.g.3 Sandwich (L189-191): "A run of c dead cycles j_0 .. j_0+c-1 blocks the columns 5j_0+2 .. 5j_0+5c; the columns 5j_0+1 and 5j_0+5c+1 are 1 mod 5, blocked by gear 5; so the openings on either side are at most 5j_0 and at least 5j_0+5c+2". Completed (L205-206). Stops for the route at L349-352: "Its use to the route is NEGATIVE and final for this branch: the dead-cycle record carries no information beyond F".
- D05.g.4 Mirror (L201-205): "the opening set is symmetric because the teeth are +-u_g, and 5 | P ... every record gap starting at phase 3 (f = 2) or 2 (f = 3) has a mirror record gap starting at phase 0". Completed inside the sandwich proof.
- D05.g.5 What forces the glue (L294-298): "What forces it: the kills must lie on the two teeth alternately at column distance 2u' = 10 (chain law, kernel) and every cycle between them must already be dead under {5..23} ...; a kill at the next open multiplier but one (delta = 6, padded, 29 columns) would need an old gap of 29 columns inside the run, and F({5..23}) = 34 permits it in principle but no such configuration is realised at the record." Stops at that last clause (L297-298).
- D05.g.6 Phase law (L338-342): start column forced by `F mod 5` because both ends are openings in `{0,2,3} mod 5`. Stops at L343-346: "which the phase law does not force. Use to the route: POSITION only".
- D05.g.7 Class-free residues (L174-175, L367-368): "the class fixes only WHICH multiplier m lands on WHICH offset e; the residue set is class-free" ... "which is why no class effect on the increment exists (Table 2)." Completed as stated.
- D05.g.8 The q'/15 spacing (L82-86): "does not bound the increment because the new gear's kills in a record chain are not consecutive hits of the gear: they are at column distances +-2u' or q' apart". Restated differently at L404-405: "the glue kills ARE consecutive hits (delta = 2 or 4) but a record run holds several of them plus the M-dead cycles between." Stops there (D3).
- D05.g.9 No wrap (L161-162): "Column 0 ... is open at every machine, so no dead run wraps around the period." Completed as stated.
- D05.g.10 What repeats (L324-330): "the dead-cycle record of M + q' is a run of M-dead cycles glued by one-open cycles whose single open slot sits on a tooth of q'; the glue kills are consecutive entries of q''s open-multiplier list ..., never a skipped entry (padded)". Stated from the records at {5..11} .. {5..29}; stops at K1 (L363): "stopped after the record check (79/79 pairs literal)."

---

## 06. research/proof/anchor_runs_zero.md (lines 1-365, whole file)

Header (L1-7): "Branch 7d: runs as the unit, and the zero mirror as a lever"; "Prover, round 34 (2026-09-05)"; scripts in research/anchor235/r34/; "Nothing is committed."

### a. OBJECTS

- D06.a.1 **Record stretch** (L11-13): "F(M) is the longest gap between consecutive openings (max-gap convention, wrap included), and the record STRETCH is the F-1 blocked columns between them."
- D06.a.2 **Window at level Q** (L13-14): "the numbers (Q, Q'^2], Q' the next prime, i.e. the columns (Q/6, W] with W = (Q'^2-1)/6."
- D06.a.3 **Run of a gear over the anchor** (L14-15): "A run of gear g over the anchor 2,3,5 is 30g numbers = 5g columns = g cycles, with six anchor-open hits per run".
- D06.a.4 **Clean end zone** (L15-18): "gear g's clean end zone is the set of columns within h_g of a multiple of 5g, where h_g is the column distance from the multiple to g's first anchor-open strike (h = 8, 2, 2, 3, 3, 27 for g = 7, 11, 13, 17, 19, 23; the wide zone at 23 is the class +-7 mod 30, whose first anchor-open hit is 7g)."
- D06.a.5 **d_0(M)** (L18-19): "d_0(M) is the first opening past column 0."
- D06.a.6 **Hit, exclusive kill** (L73-75): "hits = strikes on anchor-open columns (k mod 5 in {0, 2, 3}); exclusive kills = hits on columns struck by no other gear".
- D06.a.7 **Square gate** (L76-77): "(column W holds (Q'^2-2, Q'^2), open iff Q'^2-2 is prime)".
- D06.a.8 **Mirror partner** (L37, L81): "the mirror x -> P - x - F"; "the mirror partner P - x - L".
- D06.a.9 **F(M minus g)** (L83): the record of the machine with gear g removed, "by a separate full period".
- D06.a.10 **Kill map** (L84-85): "which relative columns each gear strikes, exclusive kills starred".
- D06.a.11 **Effective machine** at a column (L93-94, L277-279): "the effective-machine prediction sum over k of prod_{5 <= g <= sqrt(6k+1)} (1-2/g)"; "the openings of M in (0, k] are the openings of {5..sqrt(6k+1)}".
- D06.a.12 **Shield** (L93, L229-231): "the shield (Q-1)//6"; "every column k <= (q-1)/6 has 6k+1 <= q, so its numbers are gears or gear multiples".
- D06.a.13 **Zero stretch** (L55-58): the stretch `(0, W]` compared with "typical stretches of length W".
- D06.a.14 **Zero-exclusive / droppable gear** (L128-131): "a gear with no exclusive kill can be dropped without changing the window's openings, and the gears that cannot be dropped are those owning a column g x m beside a prime with m prime in (Q, Q'^2/g] or m = g".
- D06.a.15 **Record-stretch set and its phase classes** (L183-203): record stretches grouped by the phase of the start mod each gear; "same anchor phase, same top-gear phase, free middle".

### b. EXACT LAWS

- D06.b.1 **Clean-zone theorem** (L32-34): "inside gear g's clean end zone the openings of M and of M minus g coincide, so a record stretch of M inside g's zone is a blocked stretch of M minus g, impossible when F(M minus g) < F(M)". Status: stated as "Theorem" / "the one-line theorem" (L158); "the scan confirms zero containments in all 6 levels x 3 gap values x every gear" (L159-160).
- D06.b.2 **Every gear needed for the record** (L39-40, L157-158, table L145-151): "F(M minus g) < F(M) for EVERY gear g at EVERY level m7..m23". Measured, full periods {5..7} .. {5..23}, 0 exceptions.
- D06.b.3 **Record stretches mirror-closed** (L142-143): "all mirror-closed (partner P - x - F present in every case; no self-mirror stretch at any level, as the mirror theorem requires for F > d_0)". Measured at 6 levels; the symmetry group "is Z/2, proved on record (alignment-rules 3.12)" (L45-46).
- D06.b.4 **Record table** (L145-151): F = 5, 7, 11, 18, 25, 34 with 2, 4, 12, 20, 20, 4 stretches at {5..7} .. {5..23}; runner-ups (L153-155).
- D06.b.5 **d_0 = first twin above q** (L223-225): "d_0 is the column of the first twin prime pair above q at every level, and d_0 <= q' (hence d_0 in the window by a factor W/d_0 = 10 .. 58) for all 3,564 primes to 33,317, maximum d_0/q' = 0.2857 at q = 5". Measured, 0 exceptions.
- D06.b.6 **When d_0 is in the window** (L227-229): "d_0 lies in (q/6, W] iff there is a twin prime pair in (q, q'^2), and then d_0 is the column of the first one." Argued in text.
- D06.b.7 **Shield lower edge** (L229-231): "The lower edge d_0 > (q-1)/6 is forced by the shield". Argued in text.
- D06.b.8 **Mirror floor** (L233-235): "the two gaps at column 0 are (d_0, d_0), so F_2(M) >= 2 d_0, and by the deletion ladder F(M+q') >= F_2(M) >= 2 d_0 ... a FLOOR on the next record from the first twin above q". Slack measured (L238): "F_2 / 2 d_0 = 1.8, 2.7, 2.5, 3.1, 3.9, 3.9, 4.9, 6.4, 5.2, 5.8, 8.0 at m11..m53."
- D06.b.9 **First exclusive kill at the square** (L272-277): "g's first EXCLUSIVE kill is at its own square, column (g^2-1)/6, when g^2 - 2 is prime (45 of 166 gears at Q = 997; the only gear with an earlier exclusive kill is the top gear's self-pair (Q, Q+2) at the bottom edge, seen at Q = 59)." Argued + measured at Q = 59, 173, 499, 997.
- D06.b.10 **Effective-machine identity** (L277-280): "the openings of M in (0, k] are the openings of {5..sqrt(6k+1)} -- which is the statement \"6k -+ 1 are prime iff they have no factor up to their square root\"."
- D06.b.11 **Kernel identity** (L312-314): "by the kernel identity (alignment-rules 4.1, both boundary riders gated here at the 165 levels of q4 and the 4 of q1) that pattern IS the set of twin prime pairs in (Q, Q'^2) plus the square gate."
- D06.b.12 **Zero mirror count** (L304-306): "the stretch [-W, W] centred on zero has exactly 2 x open(0, W] + 1 openings".
- D06.b.13 **Zero-exclusive gears** (L118): "{53} at Q = 59, {167} at 173, {487, 499} at 499, none at 997." Measured at four Q.
- D06.b.14 **Form of a top gear's exclusive kills** (L118-120): "Every exclusive kill of a top gear g is g x (a prime in (Q, Q'^2/g]) beside a prime, or g^2 beside a prime (the square gate)".
- D06.b.15 **Exclusive shares** (L123-126): at Q = 997 "0.110 for g < 0.1 Q, 0.054 for g in (0.5, 0.75) Q, 0.010 for g > 0.9 Q"; "Exclusive kills as a share of all blocked window columns: 0.370, 0.285, 0.224, 0.195 at Q = 59, 173, 499, 997." Measured.
- D06.b.16 **Zero stretch vs period** (L242-259): ratio open/mean table; "The zero stretch has fewer openings than the period mean at 139 of 165 levels, and from Q = 401 on fewer than every one of 1,000 random stretches of its length." Measured, Q = 7..997.
- D06.b.17 **Ratio to the effective machine** (L261-262): "0.79 +- 0.01 at every level from Q = 100 to 997 (0.785 at 173, 0.795 at 499, 0.795 at 997) and 0.72-0.82 below." Measured.
- D06.b.18 **Record-set phase coincidences** (L183-196): m19 "all 20 record stretches have the SAME phase mod 35"; m17 "4 classes mod 35 (sizes 4, 4, 6, 6), and 10 non-mirror pairs agree at (5, 7, 11, 17)"; m23 "the two non-mirror pairs agree at (5, 7, 23)"; m13 "6 pairs agree at (5, 7, 11) and 4 at (5, 7, 13)". Measured on full periods.
- D06.b.19 **d_0 table** (L207-221): d_0 = 2, 3, 3, 5, 5, 5, 7, 7, 7, 10, 10, 10, 10, 12 at q = 7..59.
- D06.b.20 **Zone intersections** (L164-167): gear 7's zone "0 of 2, 0 of 4, 0 of 12, 8 of 20, 20 of 20, 4 of 4 record stretches intersect it at m7..m23"; top gear's zone "2 of 4 (m11), 6 of 12 (m13), 12 of 20 (m17), 4 of 20 (m19), 0 of 4 (m23)". Measured.

### c. UNEXPLAINED REGULARITIES

- D06.c.1 (L39-40) "F(M minus g) < F(M) for EVERY gear g at EVERY level m7..m23". 0 exceptions over the F table; no mechanism given for why every gear is needed.
- D06.c.2 (L183-187) m19: "all 20 record stretches have the SAME phase mod 35 ... one mod-35 corridor phase carries every record". Named "the corridor law ... in record-set form"; no derivation of why one phase.
- D06.c.3 (L196-203) "the record-set statement \"same anchor phase, same top-gear phase, free middle\" ... holds at every level from m17 on where it can be tested (m17, m23 ...)". Far above chance (L43-45: "m17: 42 pairs agree mod 35 against 5.4 expected; 10 pairs agree at (5, 7, 11, 17) against 0.03 expected"). Assigned to "the \"made at the top\" picture of theory_tree.md branch 5" (L199-200); no mechanism written here.
- D06.c.4 (L153-155) Spectrum holes: "gap F-1 is realised at m11 (4), m13 (12), m23 (2 ...) and NOT at m7, m17, m19 (spectrum holes at F-1); gap F-2 ... not at m13." No mechanism.
- D06.c.5 (L223-225) "d_0 <= q' ... for all 3,564 primes to 33,317". 0 exceptions; the upper edge is called "twin-Bertrand at scale q'^2, open" (L231).
- D06.c.6 (L261-262) "0.79 +- 0.01 at every level from Q = 100 to 997" against the effective machine. Attributed to "the Mertens bias" (L286-288); a name, with the constant `(2e^{-gamma})^{-2} = 0.793`.
- D06.c.7 (L27-29) Zero-exclusive gears "all above 0.89 Q, counts 1, 1, 2, none below Q/2". Held at the four Q tested; reason given is primality of specific numbers (L133-134).
- D06.c.8 (L148-150) Record positions at the period's ends: {5..17} "0.0014 .. 0.9984", {5..19} "0.0001 .. 0.9999 (2 of 20 in 0.3-0.7)". Observed; no mechanism.
- D06.c.9 (L172-173) "the top gear's kill count in the record (1, 2, 1, 3 at m13..m23, anchor-235.md section 8)". Used as an input; no mechanism for the counts.

### d. OWNER'S WORDS

Nothing is attributed to "the owner". Attributed to "the caller", and quoted hypotheses whose source is not named:

- D06.d.1 (L29, L327) "none below Q/2 (the caller's prediction held)"; "The caller's \"none below Q/2\" held with room (smallest zero-exclusive gear 0.898 Q)." Followed through: tested at Q = 59, 173, 499, 997; held.
- D06.d.2 (L349) "some proper subset of gears determines the window's openings". Tested (Q1); DEAD at Q = 997 (L349-351).
- D06.d.3 (L352) "the zero window is enriched in openings by the alignment of all zones at 0". Tested (Q4); DEAD (L352-354). L292 refers to it as "The pre-registered \"MORE openings past zero\""; the document's own P4 (L55) predicted "FEWER".
- D06.d.4 (L355) "the record stretch avoids the clean end zones". Tested (Q2); kept only as containment, DEAD "as a positional lever" (L355-358).
- D06.d.5 (L359) "the mirror pairs are the only coincidence among record stretches". Tested (Q2b); refuted (L359-361).
- D06.d.6 (L362-363) "a statement about (0, W] provable from first-tooth positions that forces an opening in (q/6, W]". Question 5; "it degenerates" (L341-343).
- D06.d.7 (L1) Title idea "runs as the unit, and the zero mirror as a lever" (branch 7d), questions 1-5 (L23, L32, L50, L55, L65); source not named. Outcome (L343): "Branch 7d yields no lever on existence".

### e. CLOSINGS

- D06.e.1 (L349-351) "DEAD: \"some proper subset of gears determines the window's openings\" as a stable reduction -- Q = 997, all 166 gears have an exclusive kill (results/q1_runs_window.txt); the droppable gears at the smaller Q are decided by one or two primality facts each." Class (i).
- D06.e.2 (L352-354) "DEAD: \"the zero window is enriched in openings by the alignment of all zones at 0\" -- Q = 997: 8,278 openings in (0, W] against a random-stretch range [8630, 9019] over 1,000 samples; 139 of 165 levels below the period mean." Class (i).
- D06.e.3 (L355-358) "DEAD: \"the record stretch avoids the clean end zones\" as a positional lever -- it is containment only, and containment is excluded by F(M minus g) < F(M), a statement with no position in it; intersection is common (m19: 20 of 20 record stretches intersect the zones of 7 and 11)." Class (i) for "avoids" (the m19 instance); the containment half is relabelled (L160-162) "the L4 sole-striker statement of research/proof/pair_statement.md in zone language" -- class (iii).
- D06.e.4 (L359-361) "DEAD: \"the mirror pairs are the only coincidence among record stretches\" -- m17: 10 pairs of record stretches agree at (5, 7, 11, 17) against 0.03 expected by chance; m19: all 20 share one phase mod 35. Not a symmetry (the group is Z/2, on record); a degeneracy of the middle gears." Class (i).
- D06.e.5 (L362-363) "DEAD: \"a statement about (0, W] provable from first-tooth positions that forces an opening in (q/6, W]\" -- it is twin-Bertrand at scale Q'^2 by the kernel identity, gated at 169 levels." Class (iii): "this is the conjecture"-type label ("twin-Bertrand"); no refuting instance. Same at L65-67 (P5: "the region past zero degenerates to \"the primes below Q'^2 are what they are\"") and L310-320.
- D06.e.6 (L136-138) "The exclusive-kill census gives no lever on existence: the columns it counts are blocked columns, and their number (0.2-0.4 of the blocked columns) says nothing about where the openings are." Class (iv).
- D06.e.7 (L198-201) Record-set degeneracy: "it is not new as a mechanism -- it is the \"made at the top\" picture of theory_tree.md branch 5 with the anchor's corridor underneath"; L343-345 "that belong to branch 5 of the tree". Class (iii): closed by an existing label and handed to another branch.
- D06.e.8 (L339-340) Zero-stretch deficit: "Mertens and Hardy-Littlewood in run language." Class (iii).
- D06.e.9 (L231) "The upper edge d_0 <= W is twin-Bertrand at scale q'^2, open." Class (iii).
- D06.e.10 (L236-238, L335) Mirror at zero: "What it does not force: any upper bound on d_0, on F, or on the position of the next opening after any column but 0. The floor is loose and getting looser"; "No upper bound comes from the mirror." Supported by the measured slack `F_2 / 2 d_0` up to 8.0 (L238). Nearest class (i) for "loose" (numbers quoted); the "does not force" half has no proof cited.
- D06.e.11 (L177-179) Distances of the m23 record stretches to multiples of 5g: "consistent with the base rates and with nothing else." Closed on that sentence; nearest class (iv)/(v) (base-rate comparison, no further reason).
- D06.e.12 (L160-162) Clean-zone rule: "This is the exact form of the pre-registered rule and it carries no positional content". Class (iii) (relabelled as L4 sole-striker).
- D06.e.13 (L343) "Branch 7d yields no lever on existence". Summary closing resting on D06.e.1-e.9.
- D06.e.14 (L364-365, L27-30, L59-63, L43-46) Pre-registration misses, class (i): "P1 \"exists at every Q\" (997 refutes); P4's interval (1.146 at Q = 17) and its percentile (0.000 from Q = 401, far lower than \"low-to-middle\")"; P2(c) "REFUTED as phrased".

### f. LOOSE ENDS

- D06.f.1 (L231) "The upper edge d_0 <= W is twin-Bertrand at scale q'^2, open."
- D06.f.2 (L343-345) "what it yields is the exact form of two period-scale facts (every gear needed; anchor and top-gear phases fixed in the record set) that belong to branch 5 of the tree." Not picked up in this document.
- D06.f.3 (L153-155) "spectrum holes at F-1" at m7, m17, m19 and F-2 not at m13. Not picked up.
- D06.f.4 (L201-203) Record-set statement tested only at m17 and m23 ("at every level from m17 on where it can be tested").
- D06.f.5 (L39-42) "the two cells where the theorem does not bite (F-2 at m11 with gear 11, F-2 at m17 with gear 13) also show zero containment." No explanation of those two cells.
- D06.f.6 (L7) "Nothing is committed."

### g. CONSTRUCTION ARGUMENTS

- D06.g.1 Clean zone (L32-34): "inside gear g's clean end zone the openings of M and of M minus g coincide, so a record stretch of M inside g's zone is a blocked stretch of M minus g, impossible when F(M minus g) < F(M)". Stops at L160-162: "it carries no positional content: it says the record stretch needs every gear's teeth, which is the L4 sole-striker statement".
- D06.g.2 Away from the zone at m23 (L169-175): "because the m23 record needs three kills by gear 23 at relative columns 4, 12, 27 or 7, 22, 30 (q2b), i.e. the stretch straddles the teeth +-4 mod 23 twice, which puts it far from the phase where 23's teeth fall on 5-struck columns ... the top gear's kill count in the record ... sets how many of its teeth the stretch must cover, and the zone is where those teeth are wasted. With one top-gear kill (m13, m19) the stretch can and does sit next to a zone." Stops there (L175); the kill counts themselves are taken from anchor-235.md section 8.
- D06.g.3 d_0 in the window (L227-231): "column d_0 has 6 d_0 -+ 1 both free of prime factors <= q; such a number below q'^2 is prime unless it is q'^2 itself ... The lower edge d_0 > (q-1)/6 is forced by the shield". Stops at L231: "The upper edge d_0 <= W is twin-Bertrand at scale q'^2, open."
- D06.g.4 Mirror at zero (L233-237): "the two gaps at column 0 are (d_0, d_0), so F_2(M) >= 2 d_0". Stops at L236-237: "What it does not force: any upper bound on d_0, on F, or on the position of the next opening after any column but 0."
- D06.g.5 Exclusive kills start at the square (L272-280): "while g x m < g^2 the cofactor m < g has all its prime factors below g, so the column is already struck by those factors -- g's first EXCLUSIVE kill is at its own square ... So at column k only the gears with g^2 <= 6k+1 have done anything a smaller gear had not already done". Stops at L279-280: "which is the statement \"6k -+ 1 are prime iff they have no factor up to their square root\"", then the Mertens bias (L286-288).
- D06.g.6 Droppability (L128-136): "a gear with no exclusive kill can be dropped without changing the window's openings ... whether a given top gear is droppable is decided by the primality of one or two specific numbers (g^2 - 2, g Q' +- 2), which is why droppability is transient." Stops at L134-136: "No proper subset of gears determines the window's openings at Q = 997, and no proper subset does so stably at any Q."
- D06.g.7 Zero vs zone (L293-296): "the zones (where g's teeth fall on 5-struck columns) are a property of the (5, g) phase, and the same zones recur every 5g columns throughout the period; what is special about zero is that ALL cofactors are small there, which is the square, not the zone." Stops there.
- D06.g.8 Why the zero mirror adds nothing (L304-308): "the mirror maps (0, W] to [-W, 0) and the two halves carry the same openings ...; the record stretch is never self-mirror ..., so the mirror pairs record stretches without constraining either; and the only column the mirror fixes is 0, whose neighbourhood is the shield (blocked to (q-1)/6) and then d_0." Stops there.
- D06.g.9 The degeneration (L310-316): "A statement about columns (0, W] that is provable from \"gear g's first tooth is at u_g\" together with the CRT is a statement about the residue pattern of {5..Q} on (0, W]; by the kernel identity ... that pattern IS the set of twin prime pairs in (Q, Q'^2) plus the square gate." Stops at L315-316: "one strong enough to force an opening in (q/6, W] is \"there is a twin prime pair in (Q, Q'^2)\", twin-Bertrand at scale Q'^2."
- D06.g.10 Middle-gear degeneracy (L196-203): "the anchor-plus-7 phase and (from m17 on) the top gear's phase are fixed up to mirror, and the middle gears have two or more completions ... at m19 the top gear 19 has 20 distinct phases because its single kill has 20 places to be". Stops at L198-200: "it is not new as a mechanism -- it is the \"made at the top\" picture of theory_tree.md branch 5".

---

## 07. research/proof/anchor_window.md (lines 1-434, whole file)

Header (L1-9): "The anchor pattern in the window, measured literally (branch 7b)"; "Prover, round 34 (2026-09-05)"; scripts in research/anchor235/r34/; "Nothing here is committed."

### a. OBJECTS

- D07.a.1 **Anchor A, P_A** (L7-9): "the anchor is a machine A = {5..a} whose period P_A = prod(5..a) is compared with the window length".
- D07.a.2 **Window columns, section columns, W, S** (L21-25): "window columns k_lo = floor((Q+1)/6) + 1 .. k_hi = (Q'^2 - 1)/6 - 1 (6k-1 > Q and 6k+1 < Q'^2 ...)"; "section columns k_s = (Q^2 - 1)/6 + 1 .. k_hi (6k-1 > Q^2)"; "W = k_hi - k_lo + 1 (window length), S = k_hi - k_s + 1 (section length)."
- D07.a.3 **A_min** (L31-32): "the smallest {5..a} with P_A >= W (so one repeat of A_min's pattern covers the window)". Values L155.
- D07.a.4 **N_A, raw_g, fresh_g, N_cur(g)** (L37-39): "N_A = anchor openings in the window; for each gear g in (a, Q] ascending, raw_g = anchor openings struck by g, fresh_g = currently surviving openings struck by g (the survivors are then removed), N_cur(g) = survivors before g".
- D07.a.5 **D_raw, D_fresh** (L39-40): "D_raw = raw_g - 2 N_A / g, D_fresh = fresh_g - 2 N_cur / g."
- D07.a.6 **N_live(g), D_live** (L41-42): "N_live(g) = survivors at columns k >= (g^2 - 1)/6 and D_live = fresh_g - 2 N_live / g".
- D07.a.7 **delta_M(g)** (L53-54): "delta_M(g) = n_P(u_g) + n_P(-u_g) - 2 N_P / g, the full-period deviation of gear g's teeth on M. It is a fixed number for (M, g), independent of Q."
- D07.a.8 **R(Q), R_sec** (L83): "R(Q) = twins / (N_A prod_{a<g<=Q} (1 - 2/g))".
- D07.a.9 **Statement E(Q), e_g, E_win, E_live, E_sec, room** (L108-109, L150-152): "Statement E(Q): fresh_g <= (2/g + e_g) N_cur(g) for every gear, with E = sum_g max(e_g, 0)"; "room = ln(N_A prod_{a<g<=Q}(1-2/g)), the amount sum_g e_g could reach before the product predicts fewer than one survivor."
- D07.a.10 **Multiplier column K** (L256-259): "Write m = 6K -+ 1 for its own column K = the \"multiplier column\". Then gear g's fresh strikes in the window are in bijection with the multiplier columns K in (g/6, x/(6g)) whose relevant member is open under {5..g-1} one-sidedly, with the partner g m -+ 2 open under {5..g-1} too."
- D07.a.11 **Dead zone, N_dead(g)** (L260-264): "Nothing below (g^2 - 1)/6 ... This is the DEAD ZONE, size N_dead(g)".
- D07.a.12 **Scale variable t** (L279-280): "t = ln g / ln Q': the multipliers sit at size x / g = g^{2/t - 1}."
- D07.a.13 **beta(t)** (L203, L285-286, L298): the ratio "fresh_g / (2 N_live / g)" as "a function of t alone"; size of the bias "(beta(t) - 1) 2 N_live / g".
- D07.a.14 **Thin zone** (L277-278): "THINNER near g^2 (the one-sided openings there are the thinnest: primes have run out and the two-gear products have not yet arrived)".
- D07.a.15 **Rank / counterfactual teeth** (L97-99, L185-186): "rank = percentile of |D_live(real teeth)| among the (g-1)/2 symmetric pairs +-v mod g on the same survivor set."
- D07.a.16 **Re-toothed anchor** (L335-336): "a RE-TOOTHED anchor (gear q's teeth at spacing d_q g^{-1} mod q) over an interval of length W / g in the multiplier coordinate t of k = r + g t."
- D07.a.17 **C, z** (L198, L302): "C = D_fresh / sqrt(2 N_cur / g)"; "z = (fresh - beta(t) 2 N_live / g) / sqrt(2 N_live / g)".

### b. EXACT LAWS

- D07.b.1 **Kernel fact** (L27-28): "a column open under {5..Q} in the window is a twin prime pair". Used as the correctness test: "at all 663 levels and all three anchors the survivors equal the twin count in the window and in the section, and N_A - sum fresh = survivors" (L126-127).
- D07.b.2 **Anchor independence** (L131-134): "the survivor set before gear g is the opening set of {5..g-1} in the window, whatever anchor was used, so fresh_g, N_cur, D_fresh and D_live are IDENTICAL across the three anchors for every g above the largest anchor gear (here g >= 29)." Stated as a structural fact.
- D07.b.3 **Dead zone identity** (L260-264): "zero fresh strikes below (g^2 - 1)/6, 400,000 gear-rows ... the identity D_fresh = -2 N_dead / g + D_live is exact." Argued + measured, 0 exceptions (also L128-129).
- D07.b.4 **Dead zone totals** (L265-266): "At Q = 1499, 227 of 233 gears have a non-empty dead zone; the dead zones remove in total sum_g 2 N_dead / g = 0.025 N_A (0.015 N_A at Q = 4999)". Measured.
- D07.b.5 **The t-law (band law)** (L285-290): "The ratio fresh_g / (2 N_live / g) is a function of t alone, the same at every level from 173 to 4999: 1.000 for t < 0.55; a dip to 0.957 at t = 0.62 ...; back to 1.000 at t = 0.68; then 1.12, 1.25, 1.40, 1.55, 1.72, 1.87 for t = 0.72, 0.77, 0.82, 0.87, 0.92, 0.97 (tables.py T2, 230,000 gear-rows pooled over Q >= 500 ...)". Measured; compared (L355-357) with computed Buchstab curves: "match the measured bands to 0.5% in every band".
- D07.b.6 **Sign map of D_live** (L294-297): "negative for t in (0.55, 0.67), positive above 0.7, zero below 0.55." Measured.
- D07.b.7 **White residual** (L302-304): "z ... has mean +0.02, std 1.004, max |z| 4.02 over 105,919 gear-rows at Q in [3000, 5000]". Measured.
- D07.b.8 **Anchor rigidity** (L337-341): "Computed exactly for {5..13} over every interval of every length (mechanism.py M5): 7.54 for the real teeth (at length 868; percentile 0.128 among the 180 symmetric re-toothings), 14.09 at worst over the family. Hence |D_raw(g)| < 30 for every gear g and every window, a theorem for the fixed anchor {5..13}; measured maximum 11.1." Status: "the one proved bound" (L334).
- D07.b.9 **First gear over any anchor** (L198-200, L327-328): "|C| <= 0.59, 0.48, 0.38, 0.24, 0.11 for a = 11, 13, 17, 19, 23 (D between -18.1 and +17.0 at a = 23, W ~ 4e6)". Measured; A_min max |D_raw| 26.3 (L171, L369-370).
- D07.b.10 **Anchor openings mod any gear** (L325-327): "deviate from fair by at most 9.68 (Q = 1499, all 233 gears, all residues) and 11.40 (Q = 4999, 663 gears), against fair shares of 13,274 and 145,588 at g = 17". Measured.
- D07.b.11 **Copies rotate** (L342-344): "copy j of the anchor lands on residue phase -jP mod g, so the g consecutive copies cover the g phases once each and the per-copy deviation cancels; that is the stride result of lower-sieve.md section 5". Stride result as cited (L51-53): "the openings in residue class r mod g number N_M / g with error below 3^m".
- D07.b.12 **Real teeth vs counterfactual** (L226-230, L313-316): "mean percentile 0.95 on the live share (0.998 for Q/4 < g <= Q/2, where the real pair is the most struck of all pairs in 99.9% of rows), 0.89 on the whole window, 0.54 on the section"; "the LEAST struck at the thin-zone gears (rank 0.005 at Q = 4951, g = 197)". Measured.
- D07.b.13 **No g mod 30 class structure** (L221-224, L320-321): "class means of D_fresh 16.9 .. 18.7 with SE 0.65, of D_live 37.5 .. 38.8 with SE 0.63; largest between-class difference 1.9 SE." Measured (every fifth level, n ~ 5,500 per class).
- D07.b.14 **R(Q)** (L209-214): "1.133, 1.072, 0.992, 0.965, 0.940, 0.943, 0.925, 0.912 - decreasing"; margin / N_A "1.0, 0.514, 0.305, 0.207, 0.165, 0.147, 0.121, 0.105". Measured at eight named levels.
- D07.b.15 **Statement E on the record** (L237-243, L407-410): "E_win = 0.09, 0.108, 0.123, 0.124, 0.137, 0.147 at Q = 173 .. 4999 (max 0.148 over all levels), room 6.2 .. 11.9: the statement holds with a factor >= 65. E_live = 0.32 .. 0.39, flat. E_sec reaches 1.12 (Q = 461) and 1.073 at Q = 269 against room_sec = 2.58"; "The signed sum is the exact quantity: sum_g D_fresh / N_cur = -ln R". Measured, 663 levels.
- D07.b.16 **Half-window correlations** (L216-220, L328-332): gears 17, 19, 23 "corr(D_left, D_right) = -0.64, sign agreement 0.31"; gears with P_{g-1} > W and g <= Q/2 "corr +0.32, agreement 0.77"; g > Q/2 "agreement 0.28 (the left half is dead for g > Q'/sqrt 2 ...)". Measured.
- D07.b.17 **Top gear g = Q** (L208, L347-351): "fresh = 1, 2, 0, 1, 0, 0 with N_live = 26, 28, 193, 225, 54, 200"; "\"at most three in-window hits\" (lower-sieve.md section 5) is the g = Q statement only."
- D07.b.18 **Extremes over 663 levels** (L161-171): window |D_fresh| -187.4 (Q = 4951, g = 197); live +189.7 (Q = 4987, g = 577); section +18.6 (Q = 4919, g = 59); |D_raw| +11.1 / -20.7 / -26.3.
- D07.b.19 **Opening density by position** (L270-278): "below column g^2 / 6 the openings of {5..g-1} are exactly the twin pairs (both members prime), between g^2 / 6 and g^3 / 6 they are twin pairs plus pairs with one member g'-times-prime for a gear g' >= g, and only far above g^3 / 6 does the density reach what the period would give."
- D07.b.20 **Survivor classes mod g** (L309-311): "the survivors mod g at the argmax gear have class std 8.2 against sqrt(mean) 12.4 at Q = 1499, g = 211, and 22 against 43 at Q = 4951, g = 197". Measured at two gears.
- D07.b.21 **Section** (L231-236): "max |D_fresh_sec| = 18.6 over all levels"; "R_sec range 0.457 .. 1.339 (Q < 100), 0.55 .. 1.02 for Q >= 500, band means 0.86, 0.80, 0.80, 0.80, 0.80". Measured.

### c. UNEXPLAINED REGULARITIES

- D07.c.1 (L302-304, L358-359) The white residual: "mean +0.02, std 1.004, max |z| 4.02 over 105,919 gear-rows". Named only: "what the sieve literature calls the remainder term." No mechanism.
- D07.c.2 (L309-311) "the lower machine's classes mod g are more even than random" (class std 8.2 against 12.4; 22 against 43). No mechanism given.
- D07.c.3 (L339-340, L367-369) The real teeth sit at "percentile 0.128 among the 180 symmetric re-toothings" -- "the same favourable direction as the tooth-counterfactual-percentile entry, on a new statistic". No mechanism given.
- D07.c.4 (L198-200) First gear over the growing anchor: |C| falls 0.59, 0.48, 0.38, 0.24, 0.11 as a = 11 .. 23; "the anchor is far MORE rigid than sqrt: bounded error". Proved only for {5..13} (L403-404: "theorem for {5..13}, measured for all anchors").
- D07.c.5 (L238-239) "E_live = 0.32 .. 0.39, flat." No mechanism stated for flatness.
- D07.c.6 (L237-238, L407-409) Statement E holds at every level to 5000: "sum e_g^+ <= 0.15 in the window"; 663 levels, 0 exceptions in the window; no proof ("Nothing measured here bounds the noise part from the teeth", L410).
- D07.c.7 (L285-290) The t-law: "a function of t alone, the same at every level from 173 to 4999". Given names (Buchstab, L353-357), "provable as an asymptotic by the standard route" (L380-382); no machine-side derivation beyond item 1's density description.
- D07.c.8 (L81) "the margin is the twin count, never zero on the record".
- D07.c.9 (L289-290) "per-level top-band ratio 1.52, 1.47, 1.46, 1.44, 1.44, 1.44 at Q = 173, 499, 997, 1499, 2999, 4999".

### d. OWNER'S WORDS

- D07.d.1 (L11-14) Attributed, in the document's paraphrase: "The line of enquiry (the human's): the anchor's pattern repeats by CRT and one repeat covers the window; the kernel fact says an opening of the whole machine {5..Q} inside the window is a twin prime pair. The open part is what the gears ABOVE the anchor do to the anchor's openings inside the window." Followed through: measured "literally, gear by gear" at 663 levels, three anchors (L14, L44). What happened (L402-410): "The human's three parts, in this language: the anchor repeats (theorem); its openings enter the window equidistributed mod every higher gear to a bounded error (theorem for {5..13}, measured for all anchors); an opening of the whole machine in the window is a twin pair (theorem). The gap between the second and third parts is that the higher gears act not on the anchor's pattern but on each other's survivors"; "Branch 7b stops here" (L395).
- D07.d.2 (L108) "(e) The decisive question (brief item 6). Statement E(Q)". From the brief (author of the brief not named). Followed through: E measured at all levels (D07.b.15); "DEAD as an invariant" on the section (L429-430).

### e. CLOSINGS

- D07.e.1 (L395-400) "Branch 7b stops here: from the second gear above the anchor onward, what each gear removes inside the window is Buchstab's one-prime identity read gear by gear (the main term) plus a white residual of size sqrt(2 N_live / g) (std 1.004 measured), and a bound on that residual summed over the window's gears to relative accuracy 1 / ln^2 Q is the open sieve problem, not a machine statement." Class (iii).
- D07.e.2 (L378-382) Per-gear removal law: "It is provable as an asymptotic by the standard route and that proof would carry an error term of exactly the size the route cannot absorb." Class (iii).
- D07.e.3 (L431-432) "DEAD as a handle: the tooth-distinction. It is the Buchstab excess, provable as an asymptotic and useless as a bound (a proof needs the white part, item 4)." Class (iii).
- D07.e.4 (L416-419) "DEAD: \"D_raw at the first gear over a fixed anchor grows linearly in W with slope delta_A(g) / P_A\". Gear 17 over {5..13}: D_raw = -2.3, -0.7, -2.8, +0.4, -4.4 at Q = 4969 .. 4999 against a predicted -1,400; fitted slope -0.0004e-3 per column." Class (i).
- D07.e.5 (L420-421) "DEAD: \"sign of D_fresh from delta_{g-1}(g) where the lower period fits\": agreement 0.655 of 1,400 rows (gears 17, 19, 23)." Class (i).
- D07.e.6 (L422-423) "DEAD: \"positive half-window agreement for the small gears\": corr -0.64, agreement 0.31 - the bounded total forces anti-correlation." Class (i).
- D07.e.7 (L424-426) "DEAD: \"the real teeth are undistinguished from counterfactual teeth in-window\": mean rank 0.95 on the live share, 0.998 for Q/4 < g <= Q/2 (Q = 1499, g = 211: 367 struck against pair mean 308, std 11, the largest of 105 pairs)." Class (i). Consequence drawn (L384-387): "so there is no per-gear removal bound to be had from the teeth being special."
- D07.e.8 (L427-428) "DEAD: \"an anchor-class structure in the struck columns\": proportional at every extreme gear (item 5); the mechanism is multiplicative, not positional." Class (i); instances at L322-324.
- D07.e.9 (L429-430) "DEAD as an invariant: the positive-part sum E on the section - 1.12 at Q = 461 (E > 1) from integrality at the top gears; the signed sum -ln R_sec is the quantity with content." Class (i).
- D07.e.10 (L433-434) "Not dead but not a route: the dead zone (item 1). It is the kernel fact one level down and removes 1.5-2.5% of N_A from the gears' reach in total; it does not touch the remainder." Class (iii) (relabelled as the kernel fact) with a count (iv).
- D07.e.11 (L370-372, L399-400) Anchor rigidity: "it bounds the FIRST gear over the anchor exactly, and nothing after it - from the second gear on the survivors are the lower machine's pattern, not the anchor's"; "exhausted at the first gear." Class (ii): the document's own structural fact (L131-134).
- D07.e.12 (L113-116, L358-359) "the honest name for E(Q) is the remainder term of Brun's sieve in the machine's coordinates"; "Item 2's white residual is what the sieve literature calls the remainder term." Class (iii).
- D07.e.13 (L410-412) "No docs/novel entry written: items 1 - 4 above are for the harvester to price; my own reading is that 1 is elementary, 2 is the kernel fact, and 3 - 4 are Buchstab on the real teeth." Class (iii).
- D07.e.14 (L191-244) Scorecard refutations of the prover's own predictions, class (i): (a) {5..13} argmax "NOT at g = 17, 19, 23" (L192-194); A_min "|C| <= 0.59 ..." (L198-200); top gears "max |D_fresh| 19.9, 24.5, 53.6" (L206); (b) R values (L210-212); (c) halves, sign agreement, counterfactual teeth (L216-230); (d) R_sec range below Q = 500 (L233-235); (e) "\"E > 1 anywhere\" is HIT on the section" (L240).
- D07.e.15 (L223-224, L320-321) Class of g mod 30: "NO class structure - CONFIRMED"; listed under "What does nothing". Measured (largest difference 1.9 SE); class (i)-type closing on data.

### f. LOOSE ENDS

- D07.f.1 (L363-364) "(no web access this round; harvester to check)"; L411: "items 1 - 4 above are for the harvester to price". Not picked up here.
- D07.f.2 (L410) "Nothing measured here bounds the noise part from the teeth."
- D07.f.3 (L403-404) Equidistribution of the anchor's openings: "theorem for {5..13}, measured for all anchors". No theorem for other anchors.
- D07.f.4 (L309-311) "the lower machine's classes mod g are more even than random". Not pursued.
- D07.f.5 (L339-340, L367-369) Real teeth "at the 12.8th percentile of the family - the same favourable direction as the tooth-counterfactual-percentile entry, on a new statistic". Not pursued.
- D07.f.6 (L96) "for the others the sign is 50/50 and I name no structure." (Pre-registration; the sign was later given by the t-law, L294.)
- D07.f.7 (L407-410) Statement E "at every level to 5000 (rooms 6 - 12 and 2.6 - 5)" stays a record fact.
- D07.f.8 (L7) "Nothing here is committed."

### g. CONSTRUCTION ARGUMENTS

- D07.g.1 Fresh strikes and the dead zone (L252-264): "The tooth condition k = +-u_g (mod g) is, member by member, \"g divides 6k -+ 1\". So a strike is a column holding a multiple g m of the gear ... and the strike is FRESH iff no lower gear already struck that column ... Nothing below (g^2 - 1)/6. A multiplier m < g has a prime factor below g ... The survivors below that column are twin pairs by the kernel fact one level down, and g cannot strike a twin pair above g." Stops at L375-377: "it does not touch what the gear does inside its live zone."
- D07.g.2 Multipliers sit lower (L267-278): "The multiplier columns sit g times LOWER in the window than the struck columns ... Whether these agree is a question about how the lower machine's opening density varies with POSITION in the window, and it does vary". Stops at "Names, last" (L353-355): "Item 1's one-sided opening density at size g^u under gears below g is Buchstab's function".
- D07.g.3 Anchor independence (L131-134): "the survivor set before gear g is the opening set of {5..g-1} in the window, whatever anchor was used". Stops at L370-372: "from the second gear on the survivors are the lower machine's pattern, not the anchor's."
- D07.g.4 Re-toothed anchor (L334-345): "The anchor's openings in residue r mod g are the openings of a RE-TOOTHED anchor ... over an interval of length W / g ... So the in-window deviation is bounded by the interval discrepancy of the re-toothed anchor ... The deviation does not grow with the number of repeats of the anchor because copy j of the anchor lands on residue phase -jP mod g, so the g consecutive copies cover the g phases once each and the per-copy deviation cancels". Stops at L399-400: "The one object that is the machine's own - the anchor's in-window rigidity, proved with constant 30 for {5..13} - is exhausted at the first gear."
- D07.g.5 Real pair different in kind (L311-313): "its classes hold exactly the columns of multiples of g, and by item 1 those are empty below (g^2 - 1)/6 and over-filled by the factor beta(t) above." Stops at L384-387: "the real teeth remove more, not less, of what they can reach - so there is no per-gear removal bound to be had from the teeth being special."
- D07.g.6 Half-window anti-correlation (L216-218, L329-331): "the reason is the bounded total (a surplus in one half is paid back in the other)". Stated; stops there.
- D07.g.7 The gap (L404-410): "the higher gears act not on the anchor's pattern but on each other's survivors, and the amount they remove from those survivors is set by where the multiplier columns sit (item 1) plus noise". Stops at L410: "Nothing measured here bounds the noise part from the teeth."
- D07.g.8 Top gear (L347-349): "Its live share is the section; its multipliers are the primes in (Q, Q'^2 / Q), an interval of length ~ 2 (Q' - Q)". Stops at L349-351 (gears g > Q/2 still have fresh counts up to 74).
- D07.g.9 Setup exclusions (L22-23, L34-35): "the column whose upper member is Q'^2 is excluded since it is never a twin and no gear of {5..Q} strikes it"; "the anchor must lie inside the machine or its openings are not a superset of the twins". Complete as stated.
- D07.g.10 Why delta does not accumulate (L195-197): "the deviation delta_A(g) is the count in ONE copy at ONE phase, and consecutive copies rotate through all g phases, so it cancels over g copies instead of accumulating - that is the stride result itself, which I mis-applied." Complete as stated (refutes the pre-registered linear growth).

---

## 08. research/proof/anchors_walk.md (lines 1-76, whole file)

Header (L1): "Anchors for the mirror walk: squares, blind classes, caustics (2026-09-13)". Scripts and tables in research/stack/r8/ (L5-8).

### a. OBJECTS

- D08.a.1 **Flip about an axis** (L12-13): "A flip about an axis A/2 sends column n to A - n - 2 and carries exactly the gears dividing A (openness to those gears agrees at the two ends). Two flips compose to a translation."
- D08.a.2 **Anchor, K(a)** (L14): "An anchor is a column a with a set K(a) of gears to which it is known open by construction."
- D08.a.3 **Base anchors** (L15-16): "home (-1, 1), open to every gear; the gear pairs (g, g+2), open to every gear but their own two members."
- D08.a.4 **Certified / fully certified** (L17-18): "Gear h is certified at n by anchor a iff h is in K(a) and n = a or n = -a - 2 (mod h). A column is fully certified iff every gear is certified by some anchor."
- D08.a.5 **Backward walk** (L20-22): "Backward walk of a killed column: the killer is carried exactly onto the gear pair containing it, on the matching side"; "Backward walk of a twin with the base anchors only".
- D08.a.6 **Family A, squares** (L30): "the g - 1 columns either side of g^2 not struck by g, K = {g}".
- D08.a.7 **Family B, blind classes** (L31): "offsets 5, 10, 12, 17 mod 35 from every square g >= 11, K = {5, 7}".
- D08.a.8 **Family C, caustics** (L32): "the run from g^2 to gear h's first strike, K = {h}, merged over h".
- D08.a.9 **Walk length** (L28 column head): "walk length (anchors per twin)".
- D08.a.10 **Checker / locator** (L56-58): "The walk is a checker. To be a locator it would have to run the other way: choose, for every gear h, an anchor class (a_h or its mirror), and produce the column n with those residues."
- D08.a.11 **Reduced form of the walk; landing place** (L73-75): "in its reduced form (the landing is the column two after the square of a gear between sqrt q and q)"; "a landing place exists in (sqrt q, q]".

### b. EXACT LAWS

- D08.b.1 **Axis rule** (L12-13): a flip "carries exactly the gears dividing A". Status per L71-72: "Its steps are proved (axis rule, kill rule, certification rule)."
- D08.b.2 **Certification rule** (L17-19): "Certification never certifies a struck column (0 cases at every machine, every family)." Measured, 0 exceptions; listed as proved at L71-72.
- D08.b.3 **Kill rule** (L20-21): "the killer is carried exactly onto the gear pair containing it, on the matching side (0 violations at 13, 31, 101)." Measured, 0 exceptions; listed as proved at L71-72.
- D08.b.4 **Base anchors alone** (L21-24): "certifies gears up to about 2q / ln^2 q, never the large ones (0 twins fully certified at 31 .. 401): a gear h needs about h/2 anchors known open to it, the pairs number about q / ln^2 q." Measured at 31 .. 401.
- D08.b.5 **Family A** (L30), machines 31, 101, 211, 401, 1009: 153,593 anchors at 1009; "0 failures"; gears fully covered "all, every machine"; twins fully certified "all (8278 of 8278), by A alone"; walk length "132 / 144 / 159 for 167 gears"; "7,719 of 153,593" anchors are twins.
- D08.b.6 **Family B** (L31): 72,701 anchors; "0 failures"; gears covered "5 and 7 only, complete from machine 31"; twins "all for gears 5 and 7 by B alone; 0 overall"; "8,299 of 72,701" anchors are twins.
- D08.b.7 **Family C** (L32): 73,759 anchors; "0 failures"; gears covered "every gear >= 23; 5 never (0 of 3), 7 (3 of 5), 11, 13, 17, 19 one short"; twins "0 by C alone (gear 5); all with the base anchors"; walk length "3 / 68 / 79"; "3,913 of 73,759".
- D08.b.8 **Gears per caustic anchor** (L34-35): "3.4, 7.2, 12.5, 20.5, 41.7 at q = 31, 101, 211, 401, 1009." Measured.
- D08.b.9 **Gear 5 has no caustic anchor** (L35-36): "because g^2 is 1 or 4 mod 5 for every g other than 5, so 5 strikes the column right after any square (first strike at column offset 1)." Argued.
- D08.b.10 **Square anchors complete** (L44-49): "the g - 1 columns either side of g^2 run through every residue class mod g, so for any column n there is an anchor in n's class or its mirror class." Argued; verified 0 failures (L30).
- D08.b.11 **Walk length bound** (L64-66): "a window twin is certified by at most one anchor per gear, and by about 0.4 anchors per gear with caustic anchors at q = 1009."
- D08.b.12 **Caustic law side check** (L37-40): "read in the law's own form the recorded first strikes agree, e.g. (g, h) = (11, 5): r = 1, e = 4, 121 + 4 = 125 = 5^3, column offset 1 as found."
- D08.b.13 **Walk as locator, on the record** (L72-74): "Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form ... on every machine to 20000." Measured, 0 exceptions stated.

### c. UNEXPLAINED REGULARITIES

- D08.c.1 (L72-76) The walk "lands on a window twin on every machine tried, and in its reduced form (the landing is the column two after the square of a gear between sqrt q and q) on every machine to 20000." 0 exceptions; "What is missing is a termination proof".
- D08.c.2 (L32) Caustic coverage of the small gears: "5 never (0 of 3), 7 (3 of 5), 11, 13, 17, 19 one short". Only gear 5 is given a reason (L35-36); none for 7 .. 19.
- D08.c.3 (L32) Caustic walk length "3 / 68 / 79" against "132 / 144 / 159" for squares; "they halve the walk length" (L53). Measured; no mechanism beyond "columns known open to dozens of gears at once" (L52).

### d. OWNER'S WORDS

- D08.d.1 (L3-5) Recorded as: "Owner's direction: the walk needs steps that offset from a known location and land in a known place with known properties; try three anchor families from the field work, one-off lanes with explicit specs, manager does the inference." Followed through: three families (squares, blind classes, caustics) built and verified on machines 31, 101, 211, 401, 1009 (L26-32); inference written (L42-66). What happened: all three families verified with 0 failures; inference 3 concluded "The walk is a checker" (L56), which the owner then corrected (D08.d.2).
- D08.d.2 (L68-76) "## Corrected assessment (owner, 2026-09-13)": "The verdict \"the walk is a checker, not a locator\" above was wrong in emphasis. The accurate statement: the walk is a working locator algorithm. Its steps are proved (axis rule, kill rule, certification rule). Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form (the landing is the column two after the square of a gear between sqrt q and q) on every machine to 20000. What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open." Followed through: the document ends here; no termination proof in this document.

### e. CLOSINGS

- D08.e.1 (L55-61) Inference 3: "The walk is a checker ... That column is fixed mod q# by the choices, and it lies in the window only for the choices whose combined residue is below q^2. Which combinations are small is the open count in another coordinate: the same wall, now stated as \"which anchor choices compose to a column below q^2\"." Class (iv): closed as "the open count". Reversed by the owner at L68-76 ("was wrong in emphasis").
- D08.e.2 (L47-49) Square-anchor certification: "Certification by square anchors is the residue rule with a witness attached: n is open to g iff n is not 0 or -2 mod g". Class (iii): relabelled as the residue rule.

### f. LOOSE ENDS

- D08.f.1 (L75-76) "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open."
- D08.f.2 (L32) Caustic gears 7 and 11 .. 19 "one short": no follow-up.
- D08.f.3 (L57-61) The locator direction ("choose, for every gear h, an anchor class ... and produce the column n with those residues") is described, not run, in the Inference section; the owner's correction (L72-74) says the walk "lands on a window twin on every machine tried".
- D08.f.4 (L53-54) "Cross-gear knowledge is real and comes from the square origin; it is blind on gear 5 and thin on 7 to 19." No follow-up.

### g. CONSTRUCTION ARGUMENTS

- D08.g.1 Square anchors (L44-47): "the g - 1 columns either side of g^2 run through every residue class mod g, so for any column n there is an anchor in n's class or its mirror class." Stops at L47-49: "Certification by square anchors is the residue rule with a witness attached".
- D08.g.2 Gear 5 and caustics (L35-36): "Gear 5 has no caustic anchor because g^2 is 1 or 4 mod 5 for every g other than 5, so 5 strikes the column right after any square". Complete as stated.
- D08.g.3 Base anchors cannot certify large gears (L21-24): "a gear h needs about h/2 anchors known open to it, the pairs number about q / ln^2 q." Stops there.
- D08.g.4 Locator direction (L57-61): "That column is fixed mod q# by the choices, and it lies in the window only for the choices whose combined residue is below q^2." Stops at L60-61: "Which combinations are small is the open count in another coordinate: the same wall".
- D08.g.5 Owner's statement of the walk (L70-76): "Its steps are proved (axis rule, kill rule, certification rule)." Stops at L75: "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q."
- D08.g.6 Flip (L12-13): a flip about A/2 "carries exactly the gears dividing A (openness to those gears agrees at the two ends)". Complete as stated.

---

## 09. research/proof/arc_multiset.md (lines 1-687, whole file)

Header (L1-13): "Branch 5d.ii.i.a - THE ARC MULTISET"; parent node R2.b (`research/proof/gear_count.md`); scripts in `research/anchor235/r50/` (prefix `arc_`); "result outputs, untracked".

### a. OBJECTS

- D09.a.1 **Short arc, long arc** (L22-23): "Separation `d_g = 2 u_g = 3^{-1} (mod g)`; **short arc** `a_g = min(d_g, g - d_g)`, so `3 a_g = g -+ 1`; **long arc** `g - a_g`."
- D09.a.2 **Run, span** (L23-25): "A **run of length `L`** is `L` consecutive struck columns; its **span** is `S = L + 1` (the two bounding columns of a maximal run are open)."
- D09.a.3 **F(A)** (L25-26): "`F(A)` = the smallest `L` no phase assignment of the gear set `A` can cover = the record span of `A` over its own full period".
- D09.a.4 **A(K)** (L26-27): "`A(K)` = `max{F(A) : |A| = K}` over all sets of `K` primes `>= 5`."
- D09.a.5 **Arc content `(a, 2a + e)`; covering coordinates `(a, e)`** (L32-35, L335-337): "writing `g = 3a + e` with `e = +-1`, a gear's complete arc content is the pair `(a, 2a + e)`. Twin gears share `a` and differ in `e`"; "the covering coordinates of a gear are `(a, e)`".
- D09.a.6 **Big at L / small at L** (L37-38): "A gear is **big at `L`** if `g - a_g >= L` and **small at `L`** otherwise."
- D09.a.7 **Item list, types `domino(a)`, `single`** (L47-50): "every prime `p` with `p - a_p <= L-1` (concrete, multiplicity 1); for each even `a < L` the type `domino(a)` with multiplicity the number of primes among `3a-1, 3a+1` that are prime and big at `L` (0, 1 or 2); and one type `single` (`arc >= L`) with multiplicity `K`."
- D09.a.8 **De-twinned machine D(K)** (L54-57): "walk the gears upward and replace any gear whose arc is already used (the larger member of a twin pair) by the next prime with a new arc ... gives exactly `D(K)` = one gear per arc, the smallest prime realising each of the `K` smallest arcs: `5, 11, 17, 23, 29, 37, 41, 47, 53, 59, ...`".
- D09.a.9 **Twin tax** (L82, L244): the supposed loss of the real machine from duplicated arcs, measured by `F_real/A(K)` and `F_real/F_D`.
- D09.a.10 **Matching form, hole set H, maxpairs** (L221-223): "`G` covers `L` columns iff some phase assignment of `small` leaves a hole set `H` with `maxpairs(H, arcs(big)) >= |H| - |big|`, where `maxpairs` is the largest number of disjoint hole pairs whose distances form a sub-multiset of the big gears' arcs."
- D09.a.11 **dom(a)** (L191-192): "the item is a bare domino of arc `a`, realised by the prime `3a -+ 1` that is big at that level."
- D09.a.12 **Relaxations B1, B2, B3** (L342-346): "`B1`: any two columns of the run, or one (hole COUNT only). `B2`: any two columns at an even distance ... `B3`: any two columns at a distance `a` with `3a -+ 1` prime, unlimited multiplicity. `A`: the truth".
- D09.a.13 **Level-2 hole-distance dictionary** (L367-369): "at each `L`, the minimum number of holes and, when that minimum is 2, the distances those two holes can be at."
- D09.a.14 **Tiler; tiler function h_S(L)** (L66, L469, L602-604): "the small gears are periodic tilers, not dominoes"; "let `h_S(L)` be the least number of columns of a run of `L` consecutive columns that `S` leaves unstruck, minimised over phases."
- D09.a.15 **Window W** (L165): "`W = (p_{K+1}^2 - 1)/6` is the window the open lemma asks `A(K)` to stay below."
- D09.a.16 **Record word, letters** (L413-416): "the columns of the run that no gear of `M = {5..q}` strikes are the interior `M`-openings `q'` must strike, the word is the `M`-gaps around them, and the letters are the differences of those interior openings (... the letters of `g` are `a = 2u_g` and `b = g - 2u_g`)."
- D09.a.17 **Parity obstruction (this document's sense)** (L389-390): "Every short arc is even, so a hole pair at an ODD distance can never be taken by one big gear."
- D09.a.18 **Number of duplicated arcs** (L277-278): "the number of duplicated arcs (= the number of twin pairs the set contains)."

### b. EXACT LAWS

- D09.b.1 **Arc law** (L29-35, L463, L659): "`3 a_g = g -+ 1`, so `a_g` is even and the long arc is `2 a_g -+ 1`". Status: "PROVED (recorded; the even/long-arc form written here)".
- D09.b.2 **Umbrella bound** (L464): "every gear with long arc `< S + 2` strikes a span-`S` stretch". Status: "PROVED (recorded, `flank_walk.md`)".
- D09.b.3 **Type lemma** (L40-45, L465, L658): "If `g - a_g >= L` then `g > L - 1`, each residue class of `g` meets the run at most once ... So the family of subsets of `{0..L-1}` the gear can realise is exactly `{} u {{i, i+a} : i + a <= L-1} u {{i} : i < a or i >= L - a}` with `a = a_g` - a function of `a_g` alone." Status: "PROVED here, elementary".
- D09.b.4 **Type reduction** (L47-52, L466): "at each `L` the infinite prime pool has finitely many item types". Status: "PROVED here, from the type lemma".
- D09.b.5 **Matching identity** (L221-228, L467, L660): Status: "PROVED here (the \"one big gear always takes one hole\" step), VERIFIED 223/223"; "223 (gear set, level) instances, 0 disagreements" (L235).
- D09.b.6 **Caveat void** (L237-239, L661): "0 instances out of 223 where a big gear's long arc fits."
- D09.b.7 **A(K)** (L156-157, L468): "2, 5, 7, 16, 22, 28, 37, 45, 68, 88, 101, 115" at K = 1..12. Status: "MEASURED exact, `K <= 12`, over all primes; cross-checked". "`A(13) >= 137` by exhibited covers" (L166-167).
- D09.b.8 **Open lemma on the record** (L172-176, L470, L666): "`A(K) < (p_{K+1}^2 - 1)/6` holds at every `K <= 12` with a margin of a factor 2.7 to 3.8, and the ratio `A/W` is FLAT (0.264 to 0.367 over `K = 4..12`, no trend)." Status: "MEASURED true, `K <= 12`".
- D09.b.9 **A/F** (L160, L177-182): "1.45, 1.22, 1.12, 1.09, 1.05, then rises to 1.17 at `K = 9`, is exactly 1.00 at `K = 10`, then 1.11 and 1.12"; "`A(K) >= F({5..p_K})` ... equality at `K <= 3` and `K = 10`" (L667). Measured exact.
- D09.b.10 **K = 10** (L180-182): "the real machine `{5..37}` is an optimal 10-gear blocker: no ten primes anywhere block more than 87 consecutive columns, and `{5..37}` blocks exactly 87." Measured exact (MILP).
- D09.b.11 **Optimal sets and their arcs** (L194-207): every optimum from K = 2 up contains `5, 7`; table of optimal sets K = 4..10 with duplicated-arc counts 1, 1, 1/2, 3, 3, 2, 3/4.
- D09.b.12 **Twin tax table** (L246-267): `F_real/A(K)` = "0.69, 0.82, 0.89, 0.92, 0.96, 0.85, 1.00, 0.90"; "De-twinning LOWERS the record at every rung, by a factor rising from 1.10 to 1.70" (`F_D` exact for K = 4..9).
- D09.b.13 **Duplicated arcs help** (L300-303, L662): "The mean record is monotone increasing in the number of duplicated arcs at every `K`, with no exception (5 gear counts, 16 duplication classes, 5,383 gear sets). The maximum is attained at 1 to 3 duplicates at every `K` and never at 0". Measured exhaustive, K = 3..7, pools to 61.
- D09.b.14 **Short-arc multiset and F** (L317-327, L663): "At `K = 3` the short-arc multiset determines `F` exactly - 146 out of 146"; K = 4: 271/389 constant, max spread 3; K = 5: 146/256, max spread 5 ("`{7,11,17,29,47}` with `F = 9` and ... `{5,13,19,31,47}` with `F = 14`").
- D09.b.15 **Sign-complement extremes** (L328-333): "In all 16 largest-spread rows reported (8 at `K = 4`, 8 at `K = 5`) the minimising and maximising sets are obtained from one another by swapping each gear for the other member of its twin pair wherever that partner is prime". Measured, 16 of 16.
- D09.b.16 **Relaxation ladder** (L348-359): `A, B3, B2, B1` = 7/10/10/11, 16/16/16/16, 22/23/23/23, 28/28/28/30, 37/37/37/37, 45/50/50/50 at K = 3..8; "`B2 = B3` at every `K` and `B1 = B2` at four of six." Exact by MILP.
- D09.b.17 **Hole-distance dictionary** (L371-379): tables for small parts `{5,7}`, `{5,7,11}`, `{5,7,11,13}`, `{5,7,11,13,17}`; "exact by enumeration of all phase assignments".
- D09.b.18 **A(3) = 7 by the dictionary** (L392-396): "`{5,7}` leaves at best two holes, at distance 1, 2 or 5 only, and a big gear can join two holes only at an even distance that some prime realises - which leaves distance 2 alone, offered by 5 and 7 and by no other prime, and both are already spent. So no three primes block 7 columns." Status: "a complete proof of this shape".
- D09.b.19 **Sixth-gear prediction** (L397-409, L669): "`F({5..17, g}) = 28` iff `a_g = 18` (i.e. `g = 53`), else 25 or 26 | primes 23..89 | 16 gears | exact, 1 hit".
- D09.b.20 **Record letters** (L418-432, L664): "every record letter is `a_{q'}` or `b_{q'}` | rungs `5->7` .. `29->31` | 8 rungs, 11 letters | exact (the word grammar)"; "the record uses the SHORT arc at every rung that has a letter at all, and the long arc appears only where the word has three interior openings (m23)".
- D09.b.21 **Twin vs non-twin increments** (L440-455): "Twin rungs: `inc/q'` in [0.279, 0.484], mean 0.374. Non-twin: [0.073, 0.811], mean 0.364." 5 twin rungs, 9 non-twin, to m59.
- D09.b.22 **Budget on the record** (L665): "`F(q') - F(q) <= q'` (the budget) | rungs to m59 | 14 | exact, from the recorded ladder".
- D09.b.23 **A(7) cross-check** (L138-140, L668): "no 7 primes below 80 block 37 columns ... 77,520 subsets | exact, 0 covers".
- D09.b.24 **Tiler function status** (L469): "MEASURED for initial segments to `L = 22`; NO bound proved".
- D09.b.25 **Shared arc iff twins** (L473): "domino + arc law (two gears share a short arc iff they are twins, r48 R4)". Listed as an interaction "already proved and used".
- D09.b.26 **Gates** (L130-145): F ladder "2, 5, 7, 11, 18, 25, 34, 43, 58" reproduced; `A(1..6) = 2, 5, 7, 16, 22, 28` reproduced by DFS and MILP; `A(9)` witness `coverable(67, ...) = True`, `coverable(68, ...) = False`; `A(7)`, `A(8)` optima re-tested.

### c. UNEXPLAINED REGULARITIES

- D09.c.1 (L172-173, L528) "`A(K)/W(p_{K+1})` is flat at 0.26-0.37 over `K = 4..12`", "no trend". No mechanism given.
- D09.c.2 (L180-182, L685-687) `A(10) = F({5..37}) = 88`: "The only gear count at which the real machine is an optimal blocker. Is `K = 10` an accident of the prime list, or does equality recur?" Unexplained.
- D09.c.3 (L453-455) "the twin rungs are the REGULAR ones (range 0.205), and every extreme of the ladder - the 0.811 at `31 -> 37` and the 0.073 at `37 -> 41` - is a non-twin rung (range 0.738)." No mechanism.
- D09.c.4 (L430-432) "the record uses the SHORT arc at every rung that has a letter at all". The long arc at m23 is assigned to "the grammar's alternation"; no mechanism for the short-arc use.
- D09.c.5 (L328-333) "The two extremes are sign-complementary" in all 16 largest-spread rows. Described via `g = 3a + e`; which sign pattern maximises is left as a child (L683-684).
- D09.c.6 (L356) "`B2 = B3` at every `K`" (prime-realisability of an even distance worth 0 columns at K = 3..8). Stated; no mechanism.
- D09.c.7 (L665) "`F(q') - F(q) <= q'` (the budget)" at 14 rungs to m59, 0 exceptions.
- D09.c.8 (L205-206) "Every optimum from `K = 2` up contains the twin pair `5, 7`". Covered by the one-line mechanism "buying cheap" (L305-308); no proof.
- D09.c.9 (L434-436) "The m31 word `25 + 10 + 23` is the m29 word `10 + 10 + 23` with the leading 10 replaced by 25 - the same letter, the same right flank, a longer left flank." Observed; cited to `separability.md` (L574-575) as "the m31 record class as the resistant m29 run".
- D09.c.10 (L177-180) `A/F` "oscillates" (1.45 .. 1.05, 1.17, 1.00, 1.11, 1.12). No mechanism.

### d. OWNER'S WORDS

Nothing is attributed to the owner by name. Items attributed to "the brief" (author not named in the document):

- D09.d.1 (L54-55) "The brief's rule - walk the gears upward and replace any gear whose arc is already used (the larger member of a twin pair) by the next prime with a new arc". Followed through: `D(K)` built and its record computed exactly for K = 4..9 (L246-258). What happened: "De-twinning LOWERS the record at every rung" (L263).
- D09.d.2 (L80-81, L237-239) "the brief's caveat (a big gear using `g - a_g` instead)". Followed through: checked on 223 instances; "**void by definition**", 0 instances.
- D09.d.3 (L620-626) The self-referential reading: "\"Twin primes below `q` duplicate arcs and weaken the machine as a coverer, leaving more openings above `q`\" is false: duplicated arcs strengthen it ... it cannot be made into the inequality the brief asked for." Followed through (R4, R5); refuted with the sign reversed.
- D09.d.4 (L3-10) The parent's handle (node R2.b / r48 / the wall's section 5d): "the real machine `{5..q}` carries only `pi(q) - 2 - pi_2(q)` distinct arcs and (r48's reading) is a worse coverer than an adversary of the same gear count because of it." Followed through as P5/P9; "REFUTED and inverted" (L102, L106).

### e. CLOSINGS

- D09.e.1 (L587-594) "**The handle is dead.** ... Verdict on the route: **DEAD**, with the refuting instances recorded in section 6." Class (i); instances in D09.e.2-e.7.
- D09.e.2 (L632-635) "**\"The optimal set has distinct arcs\" / \"the smallest distinct arcs\".** DEAD at every `K`. Every optimum from `K = 2` contains `5, 7`; the `K = 7` optimum `{5,7,11,13,17,19,31}` has three duplicated arcs; the `K` smallest distinct arcs are `D(K)`, whose record is 1.1-1.7 times shorter than the real machine's." Class (i).
- D09.e.3 (L636-637) "**The twin tax as the cause of the real machine's deficit.** DEAD. `F_real/A(K)` rises with `K` and does not track `pi_2` at all, and de-twinning lowers the record at every rung (`F_real/F_D` = 1.10 to 1.70)." Class (i).
- D09.e.4 (L638-639) "**Arc duplication as a weakening.** DEAD, and inverted: mean `F` rises monotonically with the number of duplicated arcs at `K = 3..7`, without exception; at `K = 7` a set with no duplicated arc reaches 20 against the optimum 37." Class (i).
- D09.e.5 (L640-642) "**The arc multiset as the lever on `A(K)`.** DEAD. The count-only relaxation `B1` equals `A(K)` at `K = 4, 7` and exceeds it by at most 5 columns to `K = 8`; parity and prime-realisability of the arcs together are worth 0-2 columns." Class (i).
- D09.e.6 (L643-644) "**\"Twin rungs have a different increment law\".** DEAD: the twin `inc/q'` range [0.279, 0.484] lies strictly inside the non-twin range [0.073, 0.811], and the means are 0.374 against 0.364." Class (i).
- D09.e.7 (L645-647) "**\"`A/F` falls to 1, so the covering form and the root converge\".** DEAD as stated (r48's reading of three terms): the sequence oscillates - 1.45, 1.22, 1.12, 1.09, 1.05, 1.17, 1.00, 1.11, 1.12". Class (i).
- D09.e.8 (L648-650) "**The exhaustive DFS over item multisets as the tool for `K >= 7`.** DEAD on cost: `K = 6`, `L = 28` took 6.9 million nodes and 22 s; `K = 7`, `L = 37` had not finished in 40 minutes and exceeded 1 GB. Replaced by the MILP". A tool closing on cost (reason given; none of classes (i)-(iv)).
- D09.e.9 (L609-615, L491-493) The tiler lemma classified: "it is a capacity statement - face A's A2 - with a gear count attached ... So the honest classification is: the arc multiset route reduces to the counting bound once the domino part is priced, and the counting bound is loose by a factor of two." Class (iv).
- D09.e.10 (L623-626) Self-referential feedback: "it cannot be made into the inequality the brief asked for. What it would need is a mechanism by which twin pairs raise the record only boundedly - which is a restatement of the root, not a route to it." Class (iii) ("a restatement of the root"), after the data refutation of D09.e.4.
- D09.e.11 (L484-486, L489) "It gives NO upper bound of any kind at large `K`, and R7 shows it cannot, because the arcs are worth at most 11% of the answer"; "It gives no bound on `F(M)`." Class (i) (R7 table).
- D09.e.12 (L104) P7: "**KNOWN RESULT**, cited in one line". Class (iii): closed by reference to the recorded word grammar.
- D09.e.13 (L140-142, L165-166, L256-258) Runs stopped: K = 8 brute force "launched and stopped incomplete after 65 minutes; it is redundant ... and is not relied on anywhere here"; K = 13 search "was still finding covers when the lane closed and was stopped"; `F_D` at K = 10, 11 "did not settle inside the lane's memory budget and are left blank - the trend over the six exact rows is already monotone." Dropped with the stated reasons (time, lane closed, memory).
- D09.e.14 (L96-106) Scorecard refutations, class (i): P2 "REFUTED at every `K >= 2`"; P3 "REFUTED"; P5 "REFUTED and inverted"; P6 "REFUTED"; P8 "REFUTED"; P9 "REFUTED and inverted".
- D09.e.15 (L609-611) "Is that the spectrum-plus-depth bound (node 2e) in adversarial form? **No.** Spectrum-plus-depth ... dies on legality (29->31, 47->53)." A cited earlier closing of node 2e with instances named (29->31, 47->53); class (i) as cited.

### f. LOOSE ENDS

- D09.f.1 (L675-680) Child: "**The tiler function `h_S(L)`** ... Measured only for initial segments to `L = 22` ... First questions: is `h_{5..p_k}(L)` the minimum over all `k`-sets (the initial segment being the densest striker), and does `h` grow linearly in `L` once `L` passes the top gear?" Also L474-477: "nothing on the tree bounds `h_S(L)` below for a general prime set `S` ... That is the next child, and it is not an arc question."
- D09.f.2 (L681-684) Child: "**The sign coordinate `e`.** ... Which sign pattern maximises `F`, and does the real machine (which takes BOTH signs wherever a twin pair exists) sit at the maximum or the middle?"
- D09.f.3 (L685-687) Child: "**`A(K) = F({5..p_K})` at `K = 10`.** ... Is `K = 10` an accident of the prime list, or does equality recur? Cheap to test at `K = 13..16` with the MILP."
- D09.f.4 (L165-168) "`A(13) >= 137`" only; search stopped when the lane closed.
- D09.f.5 (L256-258) `F_D` at K = 10, 11 "left blank".
- D09.f.6 (L140-142) K = 8 brute-force cross-check incomplete.
- D09.f.7 (L595-600) "The open lemma is now `A(K) < (p_{K+1}^2 - 1)/6` ... it is the formulation face A does not forbid." Remains open.
- D09.f.8 (L453-455) Twin rungs "the REGULAR ones". Not picked up.
- D09.f.9 (L12-13) "result outputs, untracked".

### g. CONSTRUCTION ARGUMENTS

- D09.g.1 Type lemma (L40-45): "If `g - a_g >= L` then `g > L - 1`, each residue class of `g` meets the run at most once, and consecutive teeth of `g` are at distance `a_g` on one side and `g - a_g >= L` on the other. So the family of subsets ... the gear can realise is exactly ..." Proved. Stops for the route at L502-504: "But the record is not made by dominoes. Relaxing every domino to \"any two columns anywhere\" ... lengthens the best `K`-gear run by between 0 and 5 columns out of 45."
- D09.g.2 One big gear always takes one hole (L225-228): "a gear of arc `a` covers hole `i` by the legal singleton `{i}` when `i < a`, and otherwise (`i >= a`) by the pair `{i-a, i}`, whose left column is already covered. So only the PAIRS are constrained, and they are constrained by the arc multiset alone." Complete.
- D09.g.3 Caveat void (L237-239): "`big` means `g - a_g >= L > L - 1`, and `L - 1` is the largest distance inside the run." Complete.
- D09.g.4 Parity obstruction and A(3) (L389-396): "Every short arc is even, so a hole pair at an ODD distance can never be taken by one big gear ... the next gear cannot be a domino at all - it must be small enough to tile ... So no three primes block 7 columns." Complete at K = 3. Stops at L484-486: "It gives NO upper bound of any kind at large `K`, and R7 shows it cannot".
- D09.g.5 Dictionary forces the fourth gear (L383-388): "with `{5,7,11}` at a hole-minimal phasing the fourth gear must supply distance 6, and among all primes only 17 and 19 have an arc equal to 6 ... and why the gear's size is irrelevant." Complete at that level.
- D09.g.6 Dictionary predicts the sixth gear (L397-409): "5 and 7 are odd, so the sixth gear must span 18, and the only prime with arc 18 is 53". Confirmed by the sweep. Stops at L408-409: "it is the one place in the branch where the arc multiset does real work."
- D09.g.7 Duplication = buying cheap (L305-308): "a duplicated arc is a twin pair `3a-1, 3a+1`, and a twin pair is the smallest possible pair of gears carrying that arc, so a set that duplicates arcs is a set of small gears, and small gears are periodic tilers whose strikes are dense." Given as "Mechanism, in one line"; no proof.
- D09.g.8 De-twinning (L263-267): "makes the machine a strictly worse blocker, because the gears it removes (`7, 13, 19, 31, ...`) are the small tilers and the gears it puts in their place (`17, 23, 29, 37, ...`) are larger." Stops at L269-270: "The duplicated arcs are not what costs it; being confined to an initial segment of primes is."
- D09.g.9 Small part decides (L361-363): "the whole of `A(K)` is decided by the SMALL part - by how few columns `k` tiler gears can leave unstruck in a run of `L`. The arc multiset is not the lever." Stops at L474-476: "**The lowest-order interaction NOT proved on the way from the parts to the shape is the tiler function**: nothing on the tree bounds `h_S(L)` below for a general prime set `S`".
- D09.g.10 Tiler lemma (L602-607): "`A(K) <= max{ L : some k-subset S of the primes has h_S(L) <= 2(K-k), for some k <= K }`". Stops at L606: "What is needed is a lower bound on `h_S(L)`", and L613-615: "reduces to the counting bound once the domino part is priced, and the counting bound is loose by a factor of two."
- D09.g.11 Long arc in the record (L430-432): "the long arc appears only where the word has three interior openings (m23), where the grammar's alternation forces it." Stated; stops there.
- D09.g.12 Twin rung (L434-438): "So the twin rung does gain a gear without gaining an arc, and the record does reuse the letter-sized piece. But that does not make the increment special". Stops there (increment table).
- D09.g.13 Domino regime at K = 3 (L322-324): "at `K = 3` the record is at most 6 columns and every gear above 11 is big, so only `a_g` is visible." Complete; fails "From `K = 4`" (L325).
- D09.g.14 Twin gears' arcs (L32-35): "Twin gears share `a` and differ in `e`, hence their LONG arcs differ by 2. (r48 says twin gears are interchangeable; that is true only where the long arc is invisible.)" Complete.

---

## 10. research/proof/availability_gate.md (lines 1-553, whole file)

Header (L1-18): "Node 4.i.a.i - THE AVAILABILITY GATE: which old sizes can be the largest piece of a deep fusion"; parent "node **4.i.a, the frontier's collapse at the top** (`research/proof/frontier_collapse.md`, FACT, 2026-09-06)"; scripts in `research/anchor235/r58/`; result outputs "(untracked). Every number this document relies on is written into the document."

### a. OBJECTS

- D10.a.1 **Machines, rung** (L26-27): "Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; a **rung** is a pair `(M, q')` with `M = M_{n-1}` and `q' = ` the incoming gear".
- D10.a.2 **F_old, F_2, N_old** (L27-28): "`F_old = F(M)`, `F_2 = F_2(M)` the largest sum of two adjacent gaps of `M`, `N_old` the number of gaps per period of `M`."
- D10.a.3 **u, d, letters a_L, b_L** (L28-29): "`u = 6^{-1} mod q'`, `d = 2u`, letters `a_L = min(2u mod q', q' - 2u mod q')` and `b_L = q' - a_L` (file 05 T1)." Short letter / long letter (L129, L239).
- D10.a.4 **Legal set L_{q'}; legal size** (L31-36): "L_{q'} := { v >= a_L : v = 0, +d or -d (mod q') } = { v >= a_L : v mod q' in {0, a_L, b_L} }, the sizes an old gap may have if it is to be an INTERIOR piece of a fusion (file 05 T2). Call a size `v` **legal** if `v in L_{q'}`."
- D10.a.5 **hasL, hasR, has, has2, hasM** (L38-47): "over one full period of `M`, counting **occurrences** (gaps, not (gap, side) pairs) and taking neighbours cyclically"; "`hasL(a)` = number of occurrences of `a` whose LEFT neighbour is legal"; "`hasR(a)` = number whose RIGHT neighbour is legal"; "`has(a)` = number with at least one legal neighbour (this is `frontier_collapse.md`'s `has`)"; "`has2(a)` = number with BOTH neighbours legal"; "`hasM(a)` = number with at least one legal neighbour `v` **of size `v <= a`** (so that `a` is still the largest piece: this is the gate that `Rest(a)` actually consumes)."
- D10.a.6 **Gate, OPEN / CLOSED** (L49-50): "The **gate** at `a` is OPEN if `a` is itself legal (then a `J = 3` word may carry `a` in the middle) or `hasM(a) > 0`; CLOSED otherwise."
- D10.a.7 **a_gate, a_has, a_gate2** (L52-54): "a_gate(M, q') := max { a realised : gate open at a }, a_has(M, q') := max { a realised : has(a) > 0 }, a_gate2(M, q') := max { a realised : has2(a) > 0 }."
- D10.a.8 **a_hasM** (first used L146; table column L185; L245): not given a definition line in section 0.1; used as the top of the `hasM > 0` sizes ("closed above `a_hasM` by the dictionary", L500-501) and written as "a_hasM(M, q') = max { a : (a, a_L) is an adjacent pair of M }, 7 of 8 rungs" (L245).
- D10.a.9 **Level-2 dictionary Dict_2(M), D[a][v]** (L56-59): "`Dict_2(M) := { (a, v) : some gap of size a has its right neighbour of size v }`, with multiplicities `D[a][v]`; `F_2(M) = max { a + v : (a,v) in Dict_2 }`. The gate is the question \"for which `a` does `Dict_2` contain `(a, v)` with `v in L_{q'}` and `v <= a`?\"."
- D10.a.10 **Rest(a), budget line B(a), slack s(a)** (L61-63): "`Rest(a)`, the budget line `B(a) = F_old + q' - a` and the slack `s(a) = B(a) - Rest(a)` are as in `frontier_collapse.md` 0.1 and are taken from that branch's exact outputs". `Rest_2`, `Rest_3` named, not defined here (L297, L306: "`Rest(a) = Rest_3(a)` is a flank sum").
- D10.a.11 **a_low, residual band** (L73-74): "Write `a_low` for the largest `a` these two cover, i.e. the largest `a` with `min(2a [if a < a_L], J_max a) <= F_old + q'`. The **residual band** is `[a_low + 1, a_gate]`."
- D10.a.12 **Fusion, order J, largest piece, interior piece** (L83-85, L380-382): "an old gap of size `a` can be the largest piece of a `J >= 3` fusion only if the fusion has an interior piece"; "the new gear must strike two openings that both bound one and the same old gap -- an INTERIOR piece".
- D10.a.13 **MIDDLE branch, END branch of the gate** (L218): "gate open at a   iff   a is legal (a can be a MIDDLE)   or   hasM(a) > 0 (a can be an END)."
- D10.a.14 **Holes** (L225-226): "Realised sizes in `[a_L, a_hasM]` with `hasM = 0`". Parent's convention (L232-233): "Restricted to the not-legal sizes".
- D10.a.15 **Three regimes: top, middle, band** (L295-299): top "`a > a_gate`", orders "`J <= 2`"; middle "`a_hasM < a <= a_gate`, `a` legal", "`J <= 3` with `a` in the middle"; band "`a <= a_hasM`, gate open", "up to `J_max`".
- D10.a.16 **a\*** (L116-117): "The budget's minimiser `a*`".
- D10.a.17 **The family** (L120, L346-347): "20 counterfactual members plus the real machine at each of 13->17, 17->19, 19->23"; "(the alignment-rules section 5 family, the SAME 20 members as `fc_family.py`, same seed), full periods."
- D10.a.18 **Budget violators** (L122-123, L361-369): "the five recorded budget violators (frontier_collapse 2.7)", listed by gear set and phase vector, e.g. "`{5..17}` (1,3,4,4,4), `v_19 = 4`".
- D10.a.19 **a_0(M, q'); the dictionary-row theorem (target)** (L432-434): "For every machine `M` and incoming gear `q'` there is `a_0(M, q')` with `a_0 <= c F(M)`, `c < 1`, such that `M` has no adjacent pair `(a, a_L)` with `a > a_0`; equivalently the row `v = a_L` of `Dict_2(M)` is empty above `a_0`."
- D10.a.20 **Maximum order of the merge forest; order-5 gaps** (L185 column "max order (merge_forest)", L208-210, L288): "the rung's merge forest has maximum order 2"; "the number of order-5 gaps of m31".
- D10.a.21 **m(a)** (L161, L169-170): named in the setup table and used as the multiplicity of size `a` ("`m(15), has(15) = 1236, 62`"); no definition line.
- D10.a.22 **N(a)** (L134, L298): named in "the neighbour law `N(v) <= F_2` (2g.i)" and "`a + N(a) <= F_old + q'` -- the depth-3 chain term at a legal middle"; not defined here.
- D10.a.23 **The excess F_2 - F** (L422-423): "the excess `F_2 - F` of the old machine against the incoming gear's short letter".

### b. EXACT LAWS

Setup status (L157): "Everything exact: full periods, integer arithmetic, no sampling." Ranges (L161-165): old machines `{5}` .. `{5..23}` on full periods ("7,952,175 gaps at m23"); `{5..29}` "the whole m29 period, 214,708,725 gaps"; "all 8 rungs, all 137 realised `(rung, a)` cells"; family of 20 members plus the real machine at 13->17, 17->19, 19->23.

- D10.b.1 **Letter-floor cap** (L67-69): "If `a < a_L` then every interior piece of a fusion with largest piece `a` would have to be both `>= a_L` (file 05 T2) and `<= a` -- impossible -- so `J <= 2` and `Rest(a) <= a`, giving `a + Rest(a) <= 2a`." Status: proved (L65: "both proved").
- D10.b.2 **Deep-chain cap** (L70-71): "Every piece is `<= a`, so `a + Rest(a) <= J_max a` with `J_max = 1 + D_{q'}` (merge_forest 3.1, proved) and `J_max <= 6` forever (the bare-word cap)." Status: proved (L65).
- D10.b.3 **The pair cap on the gate** (L397-401): "**THE PAIR CAP ON THE GATE (proved).** `a_hasM(M, q') <= F_2(M) - a_L(q')`." Status (L544): "proved here + verified"; "Verified at 8 of 8 real rungs and 60 of 60 family members (68 of 68), deficits `0, 3, 7, 3, 7, 3, 4, 10`" (L403-404). No kernel name.
- D10.b.4 **The gate ladder** (L267-275): "For a fusion of order `J` whose largest piece is `a`: `J = 2` -- no condition; `J = 3` -- `a` is legal (`a` in the middle) OR `hasM(a) > 0` (`a` at an end); `J >= 4` -- `hasM(a) > 0`, always." Status (L542-543): "gate closed at `a` implies no `J >= 3` fusion with largest piece `a`" -- "proved (file 05 T2) + verified"; "`hasM(a) = 0` implies no `J >= 4` fusion with largest piece `a`" -- "proved here + verified". "137 (rung, `a`) cells, 8 rungs"; "**0 violations of \"gate closed implies no `J >= 3`\" and 0 violations of \"`hasM(a) = 0` implies no `J >= 4`\"**" (L277-279). No kernel name.
- D10.b.5 **hasL = hasR; has = 2 hasL - has2** (L179-182, L545-546): "`hasL(a) = hasR(a)` at **137 of 137 cells**"; "`has(a) = 2 hasL(a) - has2(a)` identically (137 of 137)". Status: "mirror symmetry + verified"; "identity".
- D10.b.6 **Gate closed below a_L** (L205-207, L547): "**The gate is closed at every `a < a_L`**, at every rung, by definition and not by measurement". Status: "proved (file 05 T2 + \"`a` is the largest piece\")", 8 of 8 rungs.
- D10.b.7 **The gate is one row of the dictionary** (L245, L253-256, L548): "a_hasM(M, q')  =  max { a : (a, a_L) is an adjacent pair of M },   7 of 8 rungs." Status: "measured"; exception "rung 11->13, where the largest neighbour of a 4-gap is 3, below `a_L = 4`". Row values (L249-251): `a_L` = 2, 4, 4, 6, 6, 8, 10, 10; max `a` adjacent to `a_L` = 2, 0, 3, 7, 12, 20, 25, 35; `a_hasM` = 2, 0, 0, 7, 12, 20, 25, 35.
- D10.b.8 **Which legal v at the top** (L237-241, L549): "At `a = a_hasM` the largest AND the smallest legal neighbour that occurs is the short letter `a_L` itself, at 6 of 6 rungs with `a_hasM > 0` (values `2, 6, 6, 8, 10, 10`)." Status: "measured". Lower down (L239-240): "at rung 29->31 the sizes `a = 22, 25, 27` have `b_L = 21` as a legal neighbour".
- D10.b.9 **a_gate = 0 iff max merge order 2** (L208-211, L550): "Rung 7->11 is the only rung with `a_gate = 0` and the only rung whose maximum order is 2 (merge_forest 2.2: `3, 2, 3, 3, 3, 4, 3, 5`). 8 of 8." Status: "measured (against merge_forest 2.2)".
- D10.b.10 **Gate table, 8 rungs** (L185-194), rungs `q'` = 7, 11, 13, 17, 19, 23, 29, 31: `F_old` = 2, 5, 7, 11, 18, 25, 34, 43; `F_2(M)` = 4, 7, 11, 16, 25, 31, 39, 55; `b_L` = 5, 7, 9, 11, 13, 15, 19, 21; `a_gate` = 2, 0, 4, 11, 13, 23, 29, 35; `a_gate/F_old` = 1.000, 0.000, 0.571, 1.000, 0.722, 0.920, 0.853, 0.814; `a_hasM/F_old` = 1.000, 0.000, 0.000, 0.636, 0.667, 0.800, 0.735, 0.814; `a_has` = 2, 0, 3, 7, 12, 20, 25, 35; `a_gate2` = 1, 0, 0, 0, 0, 7, 13, 23; `F_2 - a_L` = 2, 3, 7, 10, 19, 23, 29, 45. Exact, full periods.
- D10.b.11 **Holes** (L228-232): rungs 7, 11, 13 "none"; 17 "`{6}`"; 19 "`{6, 8, 11}`"; 23 "`{11, 16, 17}`"; 29 "`{17, 19}`"; 31 "`{31}`"; "so 5 of 8 rungs have interior holes." Measured exact.
- D10.b.12 **has2 as the J = 5-centre gate** (L282-289): "`has2(15) = 0` at rung 19->23 while the record's own word there is the `J = 4` run `4 8 15 7`"; "`has2(21) = 4` at rung 29->31, and the number of order-5 gaps of m31 is **4** (merge_forest 2.2). The four occurrences are the four palindromes `(7, 10, 21, 10, 7)`." Measured exact.
- D10.b.13 **a_gate2 <= a_gate** (L147): "`a_gate2 <= a_gate` 8 of 8, strict at 7 of 8". Measured.
- D10.b.14 **Top regime** (L301-303): "`max_a (a + Rest_2(a)) = F_2(M)` at 7 of 8 rungs (the parent's identity, `frontier_collapse.md` 3.3), so the top regime is discharged by the pair statement with slack `F_old + q' - F_2 = 5, 9, 9, 12, 12, 17, 24, 19` at the 8 rungs. Free through m31."
- D10.b.15 **Middle regime** (L305-308, L551): legal sizes in `(a_hasM, a_gate]` "`4` (rung 13), `11` (17), `13` (19), `23` (23), `29` (29), none at rung 31"; "measured `a + N(a) = 8, 18, 25, 31, 40` against budgets `20, 28, 37, 48, 63`: **5 of 5 under budget**, slack `12, 10, 12, 17, 23`." Status: "measured (2g.i's depth-3 term, cited)".
- D10.b.16 **Band table** (L316-325): budget = 9, 16, 20, 28, 37, 48, 63, 74; `J_max` = 3, 2, 3, 3, 3, 4, 3, 5; deep cap reaches 3, 8, 6, 9, 12, 12, 21, 14; residual band (measured `J_max`) empty at rungs 7 .. 19, "**`[13, 20]`**", "**`[22, 25]`**", "**`[15, 35]`**" at 23, 29, 31 with 5, 3, 21 realised sizes; under the bare-word cap 6: `[2, 2]`, empty, empty, `[6, 7]`, `[7, 12]`, `[9, 20]`, `[11, 25]`, `[13, 35]`; global budget slack = 4, 9, 9, 10, 12, 14, 20, 16; `a*` = 15, 23, 30 at the top three. Slack profile on the band (L329-332). Exact.
- D10.b.17 **Min slack on the band = global budget slack** (L334-335, L552): "at 3 of 3 top rungs -- the whole of the budget's tightness lives in the band, none of it in the two discharged regimes." Status: "identity (the minimiser is in the band)".
- D10.b.18 **Band size** (L337-338): "In realised sizes it is 5, 3, 21 at the three top rungs; as an integer interval 8, 4, 21; under the universal bare-word cap 12, 15, 23."
- D10.b.19 **Family table** (L349-353): real `a_gate/F_old` 1.000, 0.722, 0.920 against family min 0.538, 0.652, 0.767, median 1.000, 1.000, 0.933, max 1.000; members whose gate never closes "11 of 20", "10 of 20", "6 of 20"; members obeying `a_hasM <= F_2 - a_L` "20 of 20" at each of the three rungs. "**The real machine's gate is at or below the family median at 3 of 3 rungs**" (L355). Measured, full periods.
- D10.b.20 **Violators** (L361-374, L553): "**The five recorded budget violators all break inside the band**, 5 of 5"; every row "`a` legal? YES", `hasM(a)` = 4, 28, 1, 4, 34, gate "OPEN"; "**no counterfactual machine on file breaks the budget at an `a` the gate closes.**" Status: "measured".
- D10.b.21 **When the pair cap is vacuous** (L411-417): "The cap is useful only when `F_2 - a_L < F_old`, i.e. when F_2(M) - F(M)  <  a_L(q'). Measured `F_2 - F = 2, 2, 4, 5, 7, 6, 5, 12` at the 8 old machines against `a_L = 2, 4, 4, 6, 6, 8, 10, 10`: it **fails at rung 17->19 (7 > 6) and at rung 29->31 (12 > 10)**". At 29->31 (L425-426): "the proved cap gives `a <= 45 > 43 = F_old` and closes nothing; the measured `a_hasM = 35` is 10 below it." Tight at rung 5->7 "(2 = 2)" (L407-408).
- D10.b.22 **Sizes the gate removes at m31** (L455-456): "6 sizes at m31: `36, 37, 38, 39, 40, 43`, exactly the sizes at which the parent branch's TOP LAW lives".
- D10.b.23 **Instrument gates** (L167-173): "The m29 gap array returns 214,708,725 gaps summing to 1,078,282,205 with `F = 43`"; "Ten `has(a)` cells reproduce `frontier_collapse.md` 2.4-2.5 exactly"; "`F_2(M)` read off the dictionary returns `4, 7, 11, 16, 25, 31, 39, 55`, the recorded ladder".
- D10.b.24 **Scorecard** (L142-151): G1 "CONFIRMED on the three values, exactly (20, 25, 35); REFUTED on the range"; G2 "CONFIRMED under the parent's convention"; G3 "CONFIRMED with a correction"; G4 "HALF REFUTED"; G5 "CONFIRMED in every clause"; G6 "REFUTED on the family clause ...; CONFIRMED on the violators, 5 of 5"; G7 "CONFIRMED, 3 of 3"; G8 "CONFIRMED at 6 of 6 rungs with `a_hasM > 0`, and SHARPENED to an identity ... 7 of 8".

### c. UNEXPLAINED REGULARITIES

- D10.c.1 (L237-241, L389-390, L548-549) The short letter alone decides the top of the gate: "the only legal neighbour occurring at `a = a_hasM` is `a_L`", 6 of 6 rungs; "`a_hasM = max { a : (a, a_L) in Dict_2(M) }`", 7 of 8 rungs. Both carry the status "measured"; no mechanism is given for why the long letter or a multiple of `q'` never occurs at the top.
- D10.c.2 (L208-211, L550) "`a_gate = 0` iff the rung's maximum merge order is 2", 8 of 8 rungs, status "measured". The document says "The gate, computed from the OLD machine alone, reproduces the new machine's order ceiling without touching the new machine"; the ladder (L267-275) is the proved direction, the iff is recorded as measured.
- D10.c.3 (L198-201) "it closes at about four fifths of `F_old`, and the ratio `a_hasM/F_old` DRIFTS UP over the top rungs (0.636, 0.667, 0.800, 0.735, 0.814)." No mechanism given for the level or the drift.
- D10.c.4 (L303, L438-439) The pair statement `F_2(M) <= F(M) + q'`: slack "5, 9, 9, 12, 12, 17, 24, 19 at the 8 rungs. Free through m31"; "(node 1, OPEN, free through m31 with slack 5..24)". 8 of 8, no proof.
- D10.c.5 (L307-308, L551) "`a + N(a) <= F_old + q'` at every legal `a` in the middle regime", "5 of 5 cells", "measured"; no proof here.
- D10.c.6 (L316-325) The budget itself: global budget slack 4, 9, 9, 10, 12, 14, 20, 16 at the 8 rungs (all positive); the document treats the budget inequality as the thing to be reduced (L14-15, L436).
- D10.c.7 (L374, L553) "no counterfactual machine on file breaks the budget at an `a` the gate closes", 5 of 5 violators; "measured". Pre-registered as "close to forced -- it is a gate check, not a discovery" (L124).
- D10.c.8 (L417-423) "**The same inequality, at the same two rungs, blocks two different routes.**" -- `F_2 - F < a_L` fails at 17->19 and 29->31 both here and in `neighbour_profile.md` 4. No mechanism for why those two rungs.
- D10.c.9 (L228-232) The hole sets `{6}`, `{6, 8, 11}`, `{11, 16, 17}`, `{17, 19}`, `{31}`: listed; no rule given for which sizes are holes.
- D10.c.10 (L323-325, L334-335) The budget minimiser `a*` lies inside the band at 3 of 3 top rungs ("`a* = 15`", "`a* = 23`", "`a* = 30`"); "the whole of the budget's tightness lives in the band". Observed; no mechanism given.
- D10.c.11 (L355-357) "The real machine's gate is at or below the family median at 3 of 3 rungs -- a which-residues fact, but a weak one". No mechanism.
- D10.c.12 (L301) "`max_a (a + Rest_2(a)) = F_2(M)` at 7 of 8 rungs (the parent's identity ...)". The exception rung is not named in this document.

### d. OWNER'S WORDS

Nothing is attributed to the owner by name. Items attributed to "the brief" (author not named in the document), and the parent's sentence that spawned the node:

- D10.d.1 (L94-97) "*(The brief's guess \"about 25/58 = 0.43\" conflates the gate with the uncovered band `[15, 25]` of frontier_collapse 3.4; ... I predict the gate closes much higher, at 0.73-0.81 of `F_old`.)*" Followed through: measured at all 8 rungs. What happened (L196-198): "the ratios are `0.800, 0.735, 0.814`, not the brief's guessed 0.43 (which was the top of the *uncovered band*, a different object)"; listed as a dead end (L529-530).
- D10.d.2 (L177, L243, L291, L344, L395, L428, L538) Section headings carry "(item 1)" .. "(item 6)", the numbered items of a brief that is not reproduced in the document. Followed through: each item has its section (2.1 the gate at every rung; 2.3 the gate reduced to one row of the dictionary; 2.5 the three regimes and the residual band; 2.6 the family and the violators; 3.2-3.3 the closed form and the residual; 7 what holds without exception).
- D10.d.3 (L6-9, L11-15) The parent node's sentence, quoted: "the availability gate is monotone even though `Rest` is not. [...] once `has(a) = 0` the frontier is `Rest_2` and hence the pair statement. **The obligation therefore reduces to: for which `a` is `has(a) > 0`?** -- a statement about the old machine alone, of the same shape as `N(v) <= F_2` but about the RESIDUE of a neighbour rather than its size." And the document's statement of what spawned it: "If the gate can be shown closed above some `a_0(M)`, then above `a_0` the frontier is the **pair statement** (node 1) ... and the budget inequality reduces to the band below `a_0` plus the deep-chain caps that reach up from `a = 1`." Followed through: sections 2-3. What happened (L510-513): "the gate as pre-registered ... is TRUE as a reduction and EMPTY as a bound, because nothing on file bounds `a_0` away from `F_old` at the top rung."

### e. CLOSINGS

- D10.e.1 (L522-524) "**`a_gate <= F_2 - a_L`** (the cap as pre-registered, on the full gate). Refuted at rung 13->17: `a_gate = 11 > 10`, because 11 is itself a letter of 17 and the MIDDLE branch of the gate is not capped. The cap survives on `a_hasM`." Class (i).
- D10.e.2 (L525-526) "**The gate-open set is an initial segment.** Refuted at 5 of 8 rungs; holes `{11, 16, 17}` at rung 19->23, `{17, 19}` at 23->29, `{31}` at 29->31." Class (i).
- D10.e.3 (L527-528) "**`has2` is the 4-piece gate.** Refuted: `has2(15) = 0` at rung 19->23 while the record's word there is the `J = 4` run `4 8 15 7`. `has2` is the `J = 5`-centre gate." Class (i).
- D10.e.4 (L529-530) "**The gate closes low (the brief's `0.43 F_old`).** Refuted: `a_hasM/F_old = 0.800, 0.735, 0.814` at the three top rungs. 0.43 was the top of the parent's uncovered band, a different object." Class (i).
- D10.e.5 (L531-532) "**The gate tightens as the machine grows.** Refuted: `a_hasM/F_old` over rungs 17..31 is `0.636, 0.667, 0.800, 0.735, 0.814`; the band grows from 5 to 21 realised sizes." Class (i).
- D10.e.6 (L533-535) "**The gate's residual band is smaller than the parent's.** Refuted at m31: the gate leaves `[15, 35]`, the parent's measured bound left `[15, 25]`. The gate's band is bigger and its discharge is proof-shaped; that is the trade, and it is not a reduction in size." Class (i).
- D10.e.7 (L536) "**\"15 or more of 20 family members never close their gate.\"** Refuted: 11, 10, 6 of 20." Class (i).
- D10.e.8 (L411-426) "**Bad, and it is the branch's deciding negative.** The cap is useful only when `F_2 - a_L < F_old` ... it **fails at rung 17->19 (7 > 6) and at rung 29->31 (12 > 10)** ... So at the one rung where the band matters most (29->31) the proved cap gives `a <= 45 > 43 = F_old` and closes nothing". Class (i): the two rungs' numbers are quoted; this closes the proved cap as a bound at those rungs, not the dictionary-row target.
- D10.e.9 (L497-498, L509-513) Verdict: "**FACT, exact, with one proved ladder, one proved closed form and one new cross-branch identification; a partial route whose deciding number is negative.**"; "The band the gate leaves does not shrink ... `a_hasM/F_old = 0.800, 0.735, 0.814` with no downward trend. So the gate as pre-registered ... is TRUE as a reduction and EMPTY as a bound, because nothing on file bounds `a_0` away from `F_old` at the top rung." Basis as written: the measured ratios at three top rungs and D10.e.8. No refuting instance of the dictionary-row theorem is given; it is handed forward (L514-518). Also L454: "The gate therefore **shrinks the obligation but does not shrink the hard part**".
- D10.e.10 (L308-311) Middle regime: "This is not new content -- `a + N(a)` at legal `a` is the depth-3 chain term of `neighbour_profile.md` 2.3 -- and it is stopped here in one line and cited." Class (iii) in the sense of a label from inside the repo (the stop rule, L132-135: "is stopped in one line and cited"); no refuting instance.
- D10.e.11 (L135-138, L258-261) The level-2 dictionary as an object: "is the LP lane's ...; it is rebuilt here by exact full-period scan and cited, not re-derived"; "the object is cited, and what is new here is that the chain obligation's availability is a single ROW of it". Class (iii), same sense (stop rule).
- D10.e.12 (L181-183, L478-479) Left/right counting: "Counting sides separately therefore adds nothing"; "counting sides separately adds nothing". Class (ii): the document's own mirror argument (L179-181) with 137 of 137 cells.
- D10.e.13 (L371-374) Violators: "That is a check, not a discovery -- the parent branch already recorded that all five break at an interior-legal `a`". Class (iii), same sense (already on record in the parent).
- D10.e.14 (L144-149) Scorecard refutations of the pre-registered predictions, class (i): G1 range clause "REFUTED on the range -- rung 7->11 has `a_gate = 0`, the gate closed at every `a`"; G3 corrected ("rung 13->17 has `a_gate = 11 > 10 = F_2 - a_L`"); G4 "HALF REFUTED: `has2(15) = 0` at rung 19->23"; G6 "REFUTED on the family clause (11, 10, 6 of 20, never 15)".

### f. LOOSE ENDS

- D10.f.1 (L432-434, L449-450) The dictionary-row theorem: "the dictionary-row theorem itself with any `c < 1` bounded away from 1 -- unproved, and the only proved cap for it is vacuous at rung 29->31".
- D10.f.2 (L514-518) "**What the branch hands forward** ... *the row `v = a_L` of the level-2 dictionary of `M` is empty above `c F(M)`*. It is finite, it is about `M` alone, it is about ONE gap size rather than a whole profile, and the LP lane already certifies level-2 dictionary cells by duality at m19 and m23 -- which is where a child branch should start." Nothing in this document picks it up.
- D10.f.3 (L442, L451-452) "piece 3 above: the chain statement on `[15, 35]` at m31 (21 realised sizes, minimum slack 16, containing both record maximisers `a = 25` and `a = 30`)". Left as residual.
- D10.f.4 (L438-439) "the **PAIR statement** `F_2(M) <= F(M) + q'` (node 1, OPEN, free through m31 with slack 5..24)".
- D10.f.5 (L440-441) "`a` legal, `a > a_0`: `a + N(a) <= F(M) + q'`, the depth-3 chain term at a legal middle (node 2 at `J = 3`; ... under budget at 5 of 5 cells on file)". Measured only.
- D10.f.6 (L492-493) "Outside the project: not checked (no web access)."
- D10.f.7 (L548-553) Statements in section 7 whose status is "measured" and not proved: the one-row identity (7 of 8), the short letter at `a_hasM` (6 of 6), "`a_gate = 0` iff the rung's maximum merge order is 2" (8 of 8), the middle-regime inequality (5 of 5), the violators (5 of 5).
- D10.f.8 (L420-423) "That is a new connection between branch 2g.i and this one, and it says the obstruction is one object -- the excess `F_2 - F` of the old machine against the incoming gear's short letter -- and not two." No follow-up on that object in this document.
- D10.f.9 (L225-235) The holes: "The holes matter: `a = 16, 17` at rung 19->23 and `a = 17` at 23->29 sit *inside* the residual band and are discharged by the pair statement even though the band brackets them." No rule for which sizes are holes; not picked up.
- D10.f.10 (L355-357) "a which-residues fact, but a weak one ... the real machine is typical-to-slightly-narrow, not extreme." Not pursued.
- D10.f.11 (L301) Top-regime identity "at 7 of 8 rungs": the eighth rung is not named here.
- D10.f.12 (L17-18) "result outputs in `research/anchor235/r58/results/` (untracked)".

### g. CONSTRUCTION ARGUMENTS

- D10.g.1 The pre-registered mechanism (L83-87): "an old gap of size `a` can be the largest piece of a `J >= 3` fusion only if the fusion has an interior piece, and an interior piece adjacent to `a` is a neighbour of `a` of legal size. `a` and that neighbour `v` are two ADJACENT gaps of `M`, so `a + v <= F_2(M)` by the definition of `F_2`; and `v >= a_L` by T2. So the gate cannot be open above `F_2 - a_L`." Stops at L87: "Whether it closes EARLIER is a which-residues question about `Dict_2`."; corrected at L146: "the cap bounds `a_hasM`, not `a_gate` (the \"`a` is itself legal\" branch is not capped ...)"; and stops as a bound at L411-417: "The cap is useful only when `F_2 - a_L < F_old` ... it **fails at rung 17->19 (7 > 6) and at rung 29->31 (12 > 10)**".
- D10.g.2 Letter floor (L67-69, L205-207): "every interior piece of a fusion with largest piece `a` would have to be both `>= a_L` (file 05 T2) and `<= a` -- impossible -- so `J <= 2`"; "by definition and not by measurement: an interior piece must be `>= a_L` and `<= a`. So the gate is closed at BOTH ends of the spectrum". Complete as stated.
- D10.g.3 Deep-chain cap (L70-71): "Every piece is `<= a`, so `a + Rest(a) <= J_max a`". Stops where it reaches (L313): "The deep-chain cap reaches `a <= (F_old + q')/J_max`; the gate closes at `a_hasM`. What is left:" the band.
- D10.g.4 Gate ladder, the `J >= 4` line (L272-275): "in a `J >= 4` run the interior positions are `2 .. J-1`, at least two consecutive ones, so whichever position `a` occupies, one of its two run-neighbours is an interior piece and hence legal, and it is `<= a` because `a` is the largest. Hence above `a_hasM` only `J = 3` with `a` legal survives, and above `a_gate` only `J = 2`." Complete. For the route it stops at L454: "The gate therefore **shrinks the obligation but does not shrink the hard part**".
- D10.g.5 Mirror (L179-182): "the machine's opening set is mirror-symmetric (`k -> P - k`, teeth at `+-u`), so the dictionary is symmetric, `D[a][v] = D[v][a]`, and left and right carry the same count." Complete; ends at "Counting sides separately therefore adds nothing".
- D10.g.6 The gate in the machine's terms (L380-393): "To make a `J >= 3` gap out of a big old gap `a`, the new gear must strike two openings that both bound one and the same old gap -- an INTERIOR piece -- and by the chain law (file 05 (C), T2) an interior piece has size `0` or `+-d (mod q')` and hence at least `a_L ~ q'/3`. Either that interior piece is `a` itself, or it is a neighbour of `a`; and if it is a neighbour it must also be no larger than `a`, or `a` is no longer the largest piece and the frontier cell is a different one." Stops at L389-392: "by section 2.2 the legal size that decides it at the top is always the SHORT LETTER `a_L`" (a measured fact, 6 of 6) and "closed above `a_hasM` because the dictionary has no `(a, a_L)` entry there" -- the row whose emptiness above `a_0` is the unproved target (L432-434, L449-450).
- D10.g.7 Two branches (L215-223): "A `J >= 3` fusion whose largest piece is `a` needs an interior piece, and that interior piece is either `a` itself or a neighbour of `a` inside the run. So the gate is a disjunction". Stops at L221-223: "the MIDDLE branch is not capped at all -- at rungs 5->7 and 13->17 the old record is itself a letter and the gate is open at `a = F_old`. That is the same arithmetic accident the parent branch's TOP LAW turns on, seen from the other side."
- D10.g.8 What `has2` gates (L282-286): "`has2` is what a run needs when `a` sits strictly inside the interior with interior pieces on both sides, i.e. from `J = 5` with `a` at the centre"; at `J = 4` the word `4 8 15 7` has `a = 15` "legal and has the legal neighbour 8 on one side and the FLANK 7 on the other." Complete as stated.
- D10.g.9 Rung 11->13 (L253-254): "the largest neighbour of a 4-gap is 3, below `a_L = 4`, so no legal neighbour survives the `v <= a` test at all and `a_hasM = 0`." Complete as stated.
- D10.g.10 The reduction (L11-15, L436-442): "If the gate can be shown closed above some `a_0(M)`, then above `a_0` the frontier is the **pair statement**"; "With it (and the gate ladder, proved) the budget inequality reduces to exactly three pieces". Stops at L444-447: "What is *proved* today is `a_0 <= F_2 - a_L`, which is vacuous whenever `F_2 - F >= a_L` -- at 2 of 8 rungs including the top one. What is *measured* is `a_0 = a_hasM = 20, 25, 35` at the three top rungs, `a_hasM/F_old = 0.800, 0.735, 0.814` with no sign of falling."

---

LANE 05 COMPLETE
