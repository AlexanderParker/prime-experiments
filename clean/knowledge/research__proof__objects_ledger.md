# research/proof/objects_ledger.md

## Objects

- [7.a.1] ENGINE: "the primes up to `q`, worked as the anchored machine `{5..q}`: columns, gears, teeth, period, record" (L8-9).
- [7.a.2] MANIFOLD: "the primes in `(q, q#]` as a machine of its own on the raw line, written in its own pair coordinate and never in the engine's; its regions are the smooth zone `[1, Q]` and the quiet zone `(Q, Q^2]`" (L9-12).
- [7.a.3] EXHAUST and CUTS: "every tier above the manifold together: the stack, tier `k + 1` being the primes from the top of tier `k` to tier `k`'s period, and the boundaries between them the CUTS" (L12-14).
- [7.a.4] VALVES: "the engine acting inside the manifold's open set, one valve per family `(s, s')` of the quiet zone, and they are not worked here" (L14-15).
- [7.a.5] Status vocabulary: "`KERNEL` = a Lean theorem in `proofs/`, zero sorries, standard axioms ... `PROOF` = a written proof ... `EXACT` = full periods, exhaustive families, phase reduction, CRT / LP / ILP certificates, with the count. `MEASURED` = holds over a stated range with a stated count of exceptions, mechanism: open or no completeness. `TARGET` = wanted, never proved" (L20-25).
- [7.a.6] Engine column, gear, teeth, arcs: "Column `k` is the pair `(6k - 1, 6k + 1)`; the anchor 2, 3, 5 is one object of cycle 30 folded into the six-fold ruler ... A gear is a prime `5 <= g <= q`; it has two TEETH, striking column `k` iff `k = +-6^{-1} (mod g)`, so its struck residues are two classes at separation `d_g = 2u_g = 3^{-1} (mod g)` ... leaving two ARCS of lengths `2u_g - 1` and `g - 2u_g - 1`" (L56-61).
- [7.a.7] Period, opening, record, spectrum: "The machine's PERIOD is `P = prod g` columns with exactly `N = prod (g - 2)` openings per period (CRT); an OPENING is a column no gear strikes; the RECORD `F(M)` is the longest opening-free stretch; the SPECTRUM is the multiset of gap sizes; `F_2(M)` is the longest one-hole stretch" (L61-64).
- [7.a.8] Letters and padding: "Adding a gear `q'` makes `q'` copies of the period, each opening dying in exactly two of them, with LETTERS `{2u', q' - 2u'}` and padding `q'`" (L64-66).
- [7.a.9] ANCHOR: "The ANCHOR is 2, 3, 5 as one object, and by the anchor rescaling law ... `F(G + {2,3}) = 6 F_col(G) + 5`" (L68-69).
- [7.a.10] WINDOW, SECTION, STRETCH: "The WINDOW is the certified range `(y, y^2]`, never a sliding run; its new part is the SECTION `(p^2, q^2)`; a sliding run is a STRETCH" (L70-71).
- [7.a.11] LADDER: "the certified sequence of records `F = 2, 5, 7, 11, 18, 25, 34, 43, 58` and, past the scan wall, `F(37) = 88`, `F(41) = 91`" (L71-72).
- [7.a.12] Legal word length: "`L(M)` is the length of the longest legal word; `J_max = L + 2` and `A_kill = L + 1`" (L192-193); `L_bare`, `L_pad` (L194-195).
- [7.a.13] `A(K)`, the free-gear-set adversary (L117); the tiler function "`h_S(L)`, the least holes `k` primes leave in a run of `L`" (L239-240).
- [7.a.14] `d_0`: "the column of the first twin pair above `q`" (L166).
- [7.a.15] Manifold raw line and pair: "The manifold is written on the RAW LINE - the integers unfolded, no anchor, no six-fold, no columns ... The object is a PAIR `n = (n, n + 2)`, indexed by its lower member ... gear `g` strikes the pair `n` iff `g | n` or `g | n + 2`: two TEETH, at `0` and `-2`, of separation 2, leaving `g - 2` open residues in two ARCS of lengths `g - 3` and 1, the singleton being the SHIELD `n = -1`" (L269-274).
- [7.a.16] Wheel, slot, run, record, gap, letters, domino: "The WHEEL is `W = prod g`; a SLOT is an open residue class; a RUN is a maximal block of consecutive open pairs; the RECORD `F_top` is the longest block of consecutive `n` with no open pair; a GAP is the difference of consecutive open pairs; the LETTERS are `{2, g - 2}`; a DOMINO is two adjacent open pairs" (L274-277). "A WHEEL below, singular, is the period `W = prod g` of one gear set" (L263-264).
- [7.a.17] Mirror, origin clump, domino machine: "The MIRROR is `n -> -n - 2`, whose unique fixed point is the shield. The ORIGIN CLUMP is the `2(q' - 3) + 1` forced slots around 0 ... a strike never comes alone - its partner is exactly 2 away - so the manifold is a DOMINO MACHINE" (L277-280).
- [7.a.18] Free manifold: "every gear above `2m`. Then the walk is the mex of `2m` residues, the record is `F_top = 2m - (m mod 2)`" (L283-285).
- [7.a.19] Loaded manifold, core and tail: "The CORE is `{g in G : g <= F_top + 1}` and the TAIL is the rest ... In use the tail is EMPTY" (L288-290).
- [7.a.20] Smooth zone and quiet zone: "The SMOOTH ZONE is `[1, Q]`: a pair `n <= Q - 2` is open iff `n` and `n + 2` are both `q`-smooth, a finite Stormer list. The QUIET ZONE is `(Q, Q^2]`: `n` is open iff `n = s P` with `s` `q`-smooth and `P` either 1 or a single prime above `Q`" (L291-295).
- [7.a.21] No anchor: "The manifold has NO ANCHOR: folding needs a gear leaving at most two slots, i.e. `g <= 4`" (L295-296).
- [7.a.22] The stack and its cuts: "Tier 1 is the engine ...; its period is `cut q 1 = q#`. Tier 2 is the manifold ... In general tier `k + 1` is the primes in `(cut q (k-1), cut q k]`, so the CUTS are `cut q 0 = q`, `cut q 1 = q#`, and `cut q k` = tier `k`'s period = the lower edge of tier `k + 2`" (L517-521).
- [7.a.23] Home strike and echo: "a strike by an exhaust gear `p > C` on `n` leaves only two possibilities: `n = p`, a HOME STRIKE (the gear is the number, and the number is prime), or `n` has a prime factor `<= C`, an ECHO of a gear at or below the cut" (L525-527).
- [7.a.24] Span and stride containment: "a gear SPANS a machine when its stride is at least that machine's period ... STRIDE CONTAINMENT is the stack's shape: every gear of tier `k + 2` exceeds tier `k`'s period, so it spans tier `k`" (L528-531).
- [7.a.25] Ladder of windows: "The stack therefore turns the root into a LADDER OF WINDOWS at the primorial rungs `q, q#, (q#)#, ...`, each rung asking 'machines `1..k+1` leave an open pair in `(P_k, P_k^2]`'" (L533-535).
1. Tier wheels (l.577): "tier 3 obeys the manifold's wheel laws at its own split"; the four tier
   wheels are "`q = 5`: {31, 37, 41, 43}; `q = 7`: {211, 223, 227}; `q = 11`: {2311, 2333};
   control tier 2 {7, 11, 13}".
2. Run-start count and chain count (l.578): "the run-start count `prod(g - 2 - L)`" and "the chain
   count `prod(g - 1 - L)`".
3. Silent gears (l.580, l.614): "silent gears (`g > N/2`) touch exactly the pair positions `g` and
   `g - 2`"; "SILENT gears `g > 6K/q'` strike only their own home column".
4. Home strike / echo (l.581, l.764-768): "the exhaust's action on an open pair of the window is
   exactly two home strikes"; echo set = "on `(C, C^2]`, the numbers an exhaust gear strikes that a
   gear at or below the cut already strikes; the exhaust's whole action there apart from its home
   strikes"; home strike = "a top gear striking its own home column `h(g) = round(g/6)`, a strike
   that is not a kill (the member is the prime `g` itself)".
5. Depth (l.582): "depth at height `x` is `floor(log_{p_1} x)`".
6. The regime law's two records (l.584): "`F_range = max(F_smooth, F_quiet)`".
7. The exhaust's own record / the stack's own record (l.585, l.631-637): "the longest twin-free run
   left by tiers `1..k+1` on the quiet zone `(P_k, P_k^2]`"; "a tier's family `(1, 1)` is the twin
   primes above `Q`".
8. The cut sequence (l.587, l.591-599): "`cut q k <= cut q (k+1)` for all `k`"; "`cut q 1 = q#`";
   scale "`cut_2 = 215,656,441` at `q = 5` (80 digits at 7, 973 at 11, 12,930 at 13)".
9. The three gear zones on a range of `K` columns (l.610-614): "REPEATING gears `g <= sqrt(6K)`
   turn past their own square and have exclusive kills; NON-REPEATING gears
   `sqrt(6K) < g <= 6K/q'` kill only at members `gm` with `m < g` ...; SILENT gears `g > 6K/q'`
   strike only their own home column".
10. The word "record", three existing objects (l.634-636): "the engine's `F`, the manifold's
    longest closed run above the placement prefix, the valves' twin-free run".
11. The crossover height `Q*(C)` (l.654-656): "a tier's record becomes the smooth-zone record above
    a crossover `Q*(C)` set by the tier's `C`-smooth-pair list".
12. The gate (l.667-668): "The owner's criterion for "fully understood": no hidden complexity from
    some aspect we did not properly understand.
13. `L(M)`, `L_pad`, `L_bare`, the small alphabet and the skip letters (l.675-679, l.690-694):
    "L <= 8 over the small alphabet {a, b, q'}"; "the skip half (letters 2q', a + q', b + q', first
    at m53)"; "`L(M)` bounded, and with it `L_pad` (O-M1). The only unbounded ingredient of the
    engine's own grammar".
14. The monotone functional `Phi` (l.687-690): "Phi = B_{L+1}, the widest span of a level-(L+1)
    admissible fusing word"; the order law "k* = L(M) + 1".
15. The chain statement on the band (l.685-687, l.695-697): "the chain statement on the band
    [15, 36] at 29 -> 31"; "the band is already a certified object".
16. The conjugacy (l.756-759): "`n -> 6^{-1}(n + 1)` ... carries the manifold's open-pair set
    exactly onto the same gears' opening set in the engine's column coordinate".
17. The family decomposition `(s, s')` of the quiet zone (l.760-763): "every open pair of
    `(Q, Q^2]` carries a label of smooth cofactors with `gcd | 2`".
18. The corridor (l.769-771): "the 15 residues `E_35` with its endpoint, adjacency and padding
    laws - the engine's positional interface, which constrains where and never how big".
19. The effective-machine theorem (E) (l.772-774): "a column above `q` is blocked under `{5..q}`
    iff blocked under `{5..floor(sqrt(6k+1))}`, with the exception set exactly the twin gear pairs
    on their home columns".
20. The four cells (C4, l.783): "at `q = 23`: 895,791 / 7,056,384 / 4,150,311 / 25,079,659, with
    all the coupling in the both-open cell".
21. The twisted copies (C6, l.785): "the manifold's action on the engine's openings is a union of
    coherent twisted copies of the engine at separation `2/g`".
22. The survivor curve (C8, l.787): "1.0000 at `s >= 4.27`, minimum 0.8603 at `s = 2.09`,
    `0.79305(1 + c/ln Z)` at `s = 2`".
23. The square gate (C17, l.796): "the deepest hopping layer of the walk from `q^2` is the top gear
    iff `q^2 - 2` is prime".
24. The near-twins (C19, l.798): "a new gear bites at most three isolated spots of its section,
    with new twins between them".
25. The island witness (C20, l.799): "for every integer coprime to 30 above 2849 some island of
    `[1, d)` is open".
26. The reachability landscape (C21, l.800): "the `q`-free set of gears that can reach each offset:
    bar size in closed form, islands as CRT classes, the doubling law".
27. The cover number `K(d)` (C22, l.801): "exact at 23 arcs to `d = 1330`, growth `d/(ln d)^3`; a
    cover is `2^K` classes modulo a product above `q^2`, but there are `2.7^m` covers".
28. The junctions (C29, l.808): "the column of `q'` (iff `q'` is a twin member) and the column of
    `q'^2` (iff `q'^2 - 2` is prime)".
29. `d_0` (C30, l.809): "the column of the first twin pair above the top gear".
30. `F_W` (C33, l.812): "`F_W` is the largest twin gap in `(q, q'^2)`".
32. The adversarial covering number (C36, l.815; also l.703): "an engine-family statement".

## Laws, each with its status

Engine, section 2 PROVED. Structure (L80-95):
- [7.b.1] M1 the column and the fold: KERNEL (definitional), docs/proofs/02 (L82).
- [7.b.2] M2 the tooth rule ("gear `q` strikes `k` iff `k = +-6^{-1} (mod q)` ... teeth never adjacent; twin gears share the tooth `(p+1)/6`"): KERNEL `TwoTeeth.kill_spacing`, `kill_period`, `teeth_letters`; `AnchorChain.neighbour_of_hit`; `Polignac.twin_product_slot`, `twin_split_class_iff`, `own_slot_pin_gap_two`; "re-verified 493,101,490 checks" (L83).
- [7.b.3] M3 one rational at every gear (`3 d_g = 1 (mod g)`): "one line from `u_g = 6^{-1}`; the record marks it EXACT, 1,200 of 1,200 cells" (L84).
- [7.b.4] M5 arcs ("two gears share an arc iff they are a twin prime pair; `{5..q}` carries only `pi(q) - 2 - pi_2(q)` distinct arcs"): PROOF (L85).
- [7.b.5] M8 always-open columns and the mirror ("column 0 and the antipode `(P +- 1)/2` are always open ... the symmetry group of the opening set is exactly `Z/2`"): KERNEL `Mirror.mirror_gear`, `antipode_open`, `self_mirror_unique` (L86).
- [7.b.6] M10 the mirror lever: PROOF (L87). M11 the mirror on the legal family: "PROOF, gated m11..m23, 185 assertions" (L88).
- [7.b.7] M14 the alignment law ("the longest run of consecutive openings is the long arc `q_0 - 2u_0 - 1` of the smallest gear"): PROOF (written CRT) (L89).
- [7.b.8] M15 the all-teeth column ("the blocked run through a column struck by every gear is always exactly 1"): PROOF (one line) (L90).
- [7.b.9] M17 adding a gear (copies, hit law, CHAIN LAW, MERGE LAW, grammar T1-T5): KERNEL `AnchorChain.copy_phase`, `phase_bijective`, `chain_law`, `hop_zero`; `MergeLaw.interior_gap_mod`, `newgap_le_step`; `TwoTeeth.kills_gap_ge`, `fuel_span_cap`; `WordLegal.legal_iff_noRepeat`, `killable_iff` (L91).
- [7.b.10] M18 deletion spacing: PROOF (L92). M19 the letters: KERNEL (T1-T5), `proofs/TwoTeeth.lean`, `MergeLaw.lean` (L93).
- [7.b.11] M6 theorem (E): "PROOF (one line) + EXACT (7 of 7 count matches)"; "the exception set is exactly the twin gear pairs on their own home columns, all below `(q+1)/6`" (L94).
- [7.b.12] M7 the square gate, engine half ("a gear exposes nothing below its own square"): KERNEL `Gear.R_eq_zero_of_below_sq`, `Layer.slot_cap` (L95). Engine counting (L99-118):
- [7.b.13] M4 period and opening count: PROOF (CRT) (L101). M9 parity of counts: KERNEL `Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one` (L102).
- [7.b.14] M20 the word reduction: KERNEL `WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, `same_tooth`, `same_tooth_window`, `literal_even_span` (L103).
- [7.b.15] M21 the bare-word cap (`L_bare(M) <= PSORD(q' mod 210) <= 5`): KERNEL `BareAlt.no_bare_run_ge`, `bareAlt_inadmissible_iff`, `S_card`, `psord_le_five`, `psord_ne_four` (L104).
- [7.b.16] M22 literal and Polignac caps: KERNEL `LiteralCap.*`, `LiteralCapTable.*`, `PolignacCap.capOf_le_twelve` (L105).
- [7.b.17] M23 the only bound on `L`: PROOF (written) (L106). M25 phase saturation: EXACT (L107). M26 peel, triple, middle-sum: "PROOF (written; the recorded per-`J` flank envelope's conditional step is flagged in the file)" (L108). M28 the exposure cap: "THEOREM + EXACT m11..m53" (L109).
- [7.b.18] M31 the deletion ladder (`F_2(M) <= F(M+q')`): PROOF (written CRT) (L110). M32 saturation: PROOF (L111). M35 the fusion-rate identity: "PROOF (from docs/proofs/05), 137 cells" (L112).
- [7.b.19] M50 the branching identity: PROOF (L113). M51 what is teeth-free in the merge ("the mean merge order is exactly `q'/(q' - 2)`; the teeth live in the variance and nowhere lower"): PROOF + EXACT (8 real rungs, 42 family member-rungs) (L114).
- [7.b.20] M59 uncoupled sizes: "PROOF + EXACT, 5,505 of 5,505 cells" (L115). M60 the half-column map (FIBRE THEOREM, FIXED-POINT THEOREM "a column is a fixed point of halving iff it is a twin column"): PROOF (L116).
- [7.b.21] M72 `A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`: "PROOF (K <= 6 by reasoning) + certified infeasibility (K <= 10)" (L117). M73 collision laws (SHARED-ARC LAW): PROOF + certificates (L118). Engine metric (L122-133):
- [7.b.22] M29 the record law: KERNEL `AnchorRecord17.surv_shift`, `record_max`, `F17_eq_18`; `AnchorChain.hop_iter`, `hop_zero`, `hop_one` (L124). M30 the attainment identity `F(M+q') = max(F_2(M), max_{J>=3} Q*_J(M; q'))`: "partly KERNEL, the identity written" (L125).
- [7.b.23] M39 the spare-gear lemma: "PROOF, 0 counterexamples in 13,616 runs" (L126). M40 L4 ("every gear is a sole striker in any above-record stretch"): PROOF (L127).
- [7.b.24] M41 the gear-5 lock: "PROOF (five cases) + exhaustive to `L = 2000`, 62 records, 1.7 million window stretches" (L128).
- [7.b.25] M46 the junction theorem: PROOF (L129). M47 L6 made exact: "PROOF; 0 exceptions in 10.3 million pairs" (L130).
- [7.b.26] M36 the availability gate: "PROOF + EXACT, 137 cells, 68 of 68" (L131). M37 the short-letter row: PROOF (LP duality) (L132).
- [7.b.27] M54 the certified rungs ("the increment law at the six literal steps 11->13 .. 29->31; the case split 31->37 giving `F(37) <= 95`"): KERNEL `Increment.increment_law_literal_steps`, `IncCert23/29/31.F_le`, `CaseCert37.F_le` (L133). Engine location (L139-145) and transforms (L151-153):
- [7.b.28] M12 the mirror at column 0 (`F_2 >= 2 d_0`): THEOREM (L139). M13 the frontier mirror: "EXACT, 88 of 88" (L140). M53 the position-length frontier: PROOF (L141).
- [7.b.29] M45 records are made at the ends ("m29 `43 = 10+10+23`; m31 `58 = 23+10+25`; m23 `34 = 4+8+15+7`"): "EXACT, 8 rungs" (L142). M24 the corridor: "partly KERNEL" `Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`, `TierA.*` (L143).
- [7.b.30] M42 the slot rule: "EXACT at all eight full periods to m31" (L144). M43 the allocation law at records: "EXACT, 340 of 348 gear-cells over 62 records" (L145).
M68 the `L1` character bound: PROOF (L152). Engine rows of section 3 that the ledger marks EXACT:
Manifold, section 2 PROVED. Structure (L306-317):
- [7.b.33] d1 L1 teeth and count: KERNEL `strikesR_iff`, `card_open_residues` (L306). d1 L2 arcs and shield: KERNEL `open_residues`, `not_strikes_neg_one` (L307).
- [7.b.34] d1 L3 the partner law: "KERNEL, no hypothesis" `partner`, `strikes_iff_domino` (L308). d1 L4 the forbidden gap 4: "KERNEL, no hypothesis" `open_of_open_add_four`, `no_gap_four`; "0 in 12 wheels and 27 range machines to `10^7`" (L309).
- [7.b.35] d1 L6 shield, antipodes, clump: KERNEL `shield_open`, `two_open`, `neg_four_open`, `clump_open`, `origin_clump` (L310). d1 L7 the mirror: KERNEL `strikes_mirror`, `open_mirror`, `mirror_fixed_iff` (L311). d1 L8 the symmetry group: KERNEL `symm_not_dvd_mul`, `isolate`, `affine_gear`, `affine_group`, `affine_group_of_unit`, `exists_symmetry`, `sign_count` (L312).
- [7.b.36] d1 L12 the chain law: "KERNEL, no hypothesis" `chain_law` (L313). d1 L13 the merge law: KERNEL `merge_law` (L314). d3 L45 the holes: KERNEL `start_of_start_add_two/three`, `no_start_gap_two_three`, `no_start_gap`, `no_pair_gap_four` (L315).
- [7.b.37] d5 L59 the anchoring dichotomy: "PROOF + EXACT (23 wheels)" (L316). d2 L34 no manifold anchor: "PROOF (a count, not an accident) + EXACT" (L317). Manifold counting (L323-332):
- [7.b.38] d1 L5 the wheel count: KERNEL `wheel_count`, `card_filter_crt` (L323). d3 L44 the correlation product: KERNEL `corr_prod`, `card_both_residues_eval`, `pair_corr` (L324). d2 L22 the gap census law: "KERNEL (round 37, `TopMachine.gap_census` ...)" (L325).
- [7.b.39] d2 L24 W1 closed: PROOF (L326). d2 L27 the odd census length: PROOF (L327). d5 L51 the odd length, corrected: "PROOF (from the mirror) + EXACT, 15 wheels" (L328).
- [7.b.40] d2 L28 the joint census ("the origin is the machine's unique total collision, and the clump is its shadow"): PROOF (CRT) + EXACT (L329). d2 L29 the collision law: "PROOF (one line) + EXACT, 1,354 triples" (L330).
- [7.b.41] d5 L52 every counting law is a tooth-count law: PROOF + EXACT (L331). d6 L61 the exact count: "PROOF + EXACT, 13 machines, 0 mismatches" (L332). Manifold metric (L338-367):
- [7.b.42] d1 L10 the two ceilings (run `q' - 3`, chain `q' - 2`): KERNEL `no_long_run`, `run_lt`, `run_attained`, `no_long_chain2`, `chain2_lt`, `chain2_attained` (L338). d5 L53 the ceilings corrected: "PROOF (mechanism) + EXACT, 14 of 14" (L339).
- [7.b.43] d1 L16 the record is a cover: PROOF (L340). d1 L17 the parity law `F_top(G) = 2m - (m mod 2)`: "KERNEL, as an equality" `parity_core`, `parity_upper`, `parity_attained`, `parity_law` (L341). d5 L55 the sharp parity threshold: PROOF + EXACT (L342).
- [7.b.44] d3 L30 the mex form: KERNEL `mex_form`, `mexS_le` (L343). d3 L31 the location bound: KERNEL `mexS_le_parity` (L344). d5 L50 the sharp mex criterion: PROOF (one line) + EXACT (L345). d3 L32 the general mex form: PROOF (L346).
- [7.b.45] d3 L34/L35 the triple machine (`F_3(G) = 3m` exactly): KERNEL `triple_mex_form`, `mexT_le`, `triple_upper`, `triple_attained`, `triple_law` (L347).
- [7.b.47] d3 L38 the hop collapse: PROOF (L350). d5 L58 the hop collapse transfers: PROOF + EXACT (L351).
- [7.b.49] d4 L53 the core/tail rule: PROOF (L357). d4 L54 the additive form: "PROOF (mechanism ...) + EXACT, 64 of 89" (L358). d5 L56 the anchor rescaling law: "PROOF (mechanism) + EXACT, 30 of 30" (L359). d5 L57 the certified column mex: PROOF (self-certifying) + EXACT (L360).
- [7.b.50] d6 L57 the zone rule: PROOF (two lines), "45 machines ... 0 exceptions" (L361). d6 L58 the two edges: PROOF (L362). d6 L59 the stratification: PROOF (L363). d6 L60 the family decomposition: PROOF (L364). d6 L62 the walk in the zone: PROOF + EXACT (L365). d6 L63 alignments always occur: PROOF (L366). d6 L66 L4 survives onto the range: PROOF (inherited) + EXACT (L367). Manifold location and transforms (L373-386):
- [7.b.51] d1 L21 / d4 L46 the in-use record lies in the gear zone: PROOF (L373). d4 L55 no saturation: "PROOF (two exact causes) + EXACT" (L374). d6 L58 the zone's lower edge: PROOF + EXACT (L375).
- [7.b.52] d3 L40 the per-gear transform: PROOF + EXACT DFT (L381). d3 L41 full spectral support: PROOF (L382). d3 L42 the parity bias: PROOF (L383). d3 L36 the C-identities: PROOF (L384). d3 L37 the closed form of `C(j)`: PROOF (L385). d1 L11 the run spectrum: PROOF + EXACT (L386). Manifold rows of section 3 that the ledger now marks proved or exact:
- [7.b.53] #1 d2 L25 the degree law: "the degree law is PROOF on paper; not in the kernel" (L392). #2 d1 L18 universal record multiplicity: "now PROOF via L73/L74 and W95" (L393). #3 d2 L26: "now PROVED as `r(d) = D(d - 1)` (top_machine_7.md L74)" (L394). #4 d2 L31: "the loaded record rule L69 ... PROVED both ways and KERNEL (round 36, `TopMachine.loaded_record_rule`, coprimality alone)" (L395). #5 d2 L30: "EXACT over a finite family, with the mechanism stated ...; not a general theorem" (L396). Exhaust, section 2 PROVED (L544-568):
- [7.b.54] X1 self-similarity: "FACT (reasoning), MEASURED exhaust_1.md X9 (0 exceptions in 18,095,756 residues)" (L546). X2 the removal law is the self-similarity: FACT (L547).
KERNEL `exhaust_home_or_echo`, `open_iff_twin`, `wheels_open_iff_twin` "unconditional for `2 <= q`" (L550, L561-562).
- [7.b.57] X6 the stack: FACT; KERNEL `stack_eq_primesLE`, `stack_open_iff_twin` (L551, L562-563). X7 no new interactions up the ladder: FACT (L552). X8 the stronger reading is settled negatively: FACT (L553).
- [7.b.58] Kernel status block: "`proofs/MachineStack.lean`, 48 declarations ... zero sorries"; "Round 36 (`cut_succ_gt_four_mul`, `cutMono_of_five_le` ...): `CutMono` is a theorem for every prime `q >= 5` ... so `stack_eq_primesLE`, `exhaust_silent` and `stack_open_iff_twin` are unconditional for every prime base `q >= 5`; O-X1 closed" (L555-568).
1. X9 self-similarity (l.577): MEASURED, "four tier wheels ..., full periods, 18,095,756 residues,
   15 checks each, 0 exceptions"; reading "X1 upgraded from reasoning to measurement".
3. X11 zone laws on ranges (l.579): MEASURED, "21,669,556 cells, 0 exceptions"; "`p_1 =
   nextprime(Q)` is the first admissible non-smooth number every time".
4. X15 redundancy lemma in range form (l.580): "PROOF (one inequality, no primality)"; "7,357,725
   strikes, 5,019 silent gears, 0 exceptions"; "the range form is stronger than the kernel's window
   form".
5. X17 (l.581): MEASURED, "windows (30, 900] and (210, 44,100]: 57,344 incidences, all home or
   echo, 0 neither; 2.000 strikes per open pair (60 on 30, 1,242 on 621)".
6. X18 (l.582): MEASURED at two machines, "961 = 31^2 at `Q^2 + 61`; 44,521 = 211^2 at
   `Q^2 + 421`".
7. X19 (l.583): MEASURED, "0.000% on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6% by decade at
   `q = 5` (31.0, 54.0, 66.1 at `q = 7`)".
8. X20 regime law (l.584): MEASURED, "9 of 9 machines".
9. "twin counts identical across splits at equal `Q`" ("25 twins
   at `Q = 997`, 64 at `Q = 3137` for every split, smooth members 86 vs 528").
12. X14-X16 zones and redundancy lemma (l.606-609): "CLOSED 2026-09-06 on paper ... state and prove
    them in the stack's own coordinate in range form (any `g` with `g^2 > N`; no primality), 0
    exceptions in 7,357,725 strikes; the kernel holds the window form (`exhaust_home_or_echo`)".
13. X3-X6 and the zone laws (l.729): "KERNEL (round 35, `proofs/MachineStack.lean`, 48
    declarations)".
14. E1 (l.675-677): "E1 proves L <= 8 over the small alphabet {a, b, q'} uniformly (0 exceptions on
    14 rungs; every padded word ever measured is in that class)" - status as written: "RESOLVED",
    "ENGINE GATE: YES on paper".
15. `L_bare <= 5` (l.691): "proved"; "`L_pad` uncapped (0..3 measured)".
16. Chain statement on the band [15, 36] at 29 -> 31 (l.685-687): "PASSES by complete enumeration
    (max span 58 at J = 3, 55 at J = 4, against 74; margin 16)".
17. Monotone functional (l.687-690): MEASURED, "bounds the next record (9 of 9) and is
    budget-monotone (8 of 8); the order law k* = L(M) + 1 (0 exceptions)".
18. Manifold closures (l.709-716): "the vanishing moments (O-W1, L73/L74, PROVED, verified to
    `d = 26`)"; "`L31` as a formula (O-W2, the loaded record rule L69, PROVED both ways, KERNEL
    round 36)"; "the non-cancellation of the top moment (W86, PROVED, the cover polynomial)"; "the
    parity-refined capacity bound (W93, PROVED, exact below core density 0.376)"; "the census beyond
    `d = 20` in the universal regime (O-W3, transfer matrix to `d = 60`)"; "the gap census law in
    the kernel (L22 / W22, round 37)".
19. The conjugacy (l.756): "KERNEL `conjugacy`, `exists_column`, `conjugacy_census`".
20. C3 (l.782): "twins = both-open + home-only", "exact over 38,889,216 columns".
21. C7 (l.786): "`|X_g - 2N/g| < 2·3^m` at 2,338 cells, pairs and triples the same; true growth
    `2^m`" (measured).
22. C10 (l.789): "home columns are unstruck on the gear's own side", "0 violations in 15,549
    checks".
23. C14 (l.793): "`E = 2D + Q` exactly at all five `q`".
24. C16 the layer law (l.795): "a composite in `(y^2, y'^2)` has a prime factor below `y` or is
    `y c` with `c` prime" (no status word in this file).
25. C17 (l.796): square gate iff, "(153 open, 514 shut)".
26. C20 (l.799): "0 exceptions to 200,000".
27. C22 (l.801): "exact at 23 arcs to `d = 1330`".
28. C29 (l.808): "0 mismatches at 152 rungs".
29. C30 (l.809): "`d_0 <= q'`" "at every level to 33,317", "inside the window by 10-58x".
30. C1 the route (l.780): "twins infinite iff for every bound some `{5..y}` has an opening in
    `(y, y^2]`; inside the window an opening IS a twin pair" (no status word in this file).
31. Scale row (l.587): "`theta(cut_2) = 215,639,987.078`, so `cut_3` at `q = 5` has 93,651,247
    digits" (segmented sieve).

## Regularities whose mechanism is open

Engine, section 3 "MEASURED, NO PROOF" ("Each holds with 0 exceptions over the stated range unless the count says otherwise", L157):
- [7.c.1] #1 "`N(v) <= F_2(M)` for every realised gap size `v >= 6`": "full periods to m31, 6.4 billion gaps, 0 exceptions, tight once"; "believed structural; the GLUE LEMMA is proved as its mechanism, the law itself is not" (L161).
- [7.c.2] #2 the J-run outer law `g_1 + g_J <= F_2`: "3,278,972 runs, `J = 3..8`, m13..m23, 0 exceptions"; "believed structural" (L162).
- [7.c.3] #3 the pinned letter, upper half `a_L + r(a_L) <= F(M) + 3`: "9 of 9 rungs, slack 3, 1, 3, 0, 2, 1, 3, 14"; "REAL-TEETH, not structural" (L163).
- [7.c.4] #4 the frontier constant `R_min(L) >= 3.25 L`: "113 period cells ... and 8,375 window cells ..., 0 exceptions"; "the PROVED constant is 1.25; the measured one is 3.25, and it is real-teeth" (L164).
- [7.c.5] #5 "the initial run is the longest blocked run of `[1, W]`": "2,038 of 2,038 rungs, `q = 1427..19,997`" (L165).
- [7.c.6] #6 "`d_0` is the column of the first twin pair above `q`, `d_0 <= q'`, inside the window by 10-58x": "to level 33,317" (L166).
- [7.c.7] #7 record saturation: "68 record occurrences of eight machines, exhaustive"; "structural; stronger than the spare-gear lemma" (L167).
- [7.c.8] #8 the record set is pinned: "m7..m23 (blocking set), m7..m31 (record set sizes 2, 4, 12, 20, 20, 4, 2, 4)"; "structural; says WHERE the record is, not that an opening is forced into the window" (L168).
- [7.c.9] #9 record isolation ("no 41, 42 below 43 at m29; no 56, 57 below 58 at m31; at m37, 89 and 90 certified empty"): 3 machines; "mechanism: open" (L169).
- [7.c.10] #10 "every spectrum hole is a phase hole, never a span hole": "7 of 7"; "mechanism: open" (L170).
- [7.c.11] #14 adjacency repulsion / the suppression law: "`n1` below the rarity null at 34 of 35 top-band cells";
- [7.c.12] #15 three gear bands at a flank: "the middle band at `0.796 +- 0.004`, constant over `q = 59..997`"; 2.28 million cells; "mechanism: open" (L175).
- [7.c.13] #16 the flanks are coupled by the anchor's residue classes: "8.8 million openings, 0 exceptions"; "not by the negation lemma; mechanism: open" (L176).
- [7.c.14] #18 the legal-word length mechanism: "mechanism: open for the collapse of the legal-window COUNT at the top" (L178).
- [7.c.15] #19 twin gears help the record: "de-twinning LOWERS `F` at every rung (1.10, 1.29, 1.47, 1.70, 1.48, 1.66 at m13..m31) ... 5,383 sets, no exception"; "EXACT, mechanism: open" (L179).
- [7.c.16] #20 the real teeth are atypical in gluability: "62.5% against a pooled 9.4%, the 99.6th percentile of 223 comparable m19 members" (L180).
- [7.c.17] #21 where the real machine sits in its family: "`F` at the 17th-26th percentile of the exhaustive tooth-counterfactual distribution, strengthening with depth" (L181).
- [7.c.18] #22 the increment law is not generic: "violated by 13-22% of the family, growing with the machine; pinning the new gear's tooth drops it to 0-6.5%"; "real-teeth" (L182).
- [7.c.19] #23 corridor resonance: "big gaps recur at slot separations 35, 70, 105 with left endpoints pinned to `{10, 12, 18} mod 35`" (L183).
- [7.c.20] #24 "`F/W = 0.25` flat at every computed machine", `y = 7..53`;
- [7.c.21] M43 the allocation law at records: "EXACT, 340 of 348 gear-cells over 62 records" (L145); 8 exceptions, none explained in the row.
- [7.c.22] O-M1 data: `L_pad` "grows (0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53)" (L195). O-M5 data: "margin 2.7-3.8, flat" (L238). Manifold, section 3 "MEASURED, NO PROOF":
- [7.c.23] #6 d2 L32 the range record is a first hit on the wheel's census: "within one unit at 19 of 21 checkpoints, within two at the other two" (L397).
- [7.c.24] #7 d2 L33 the record blocks are pinned modulo the small gears: "8 blocks in four mirror pairs summing to `W - 33`, two residues mod 1001, one mod 11, one mod 17"; "measured on one wheel" (L398).
- [7.c.25] #8 d2 L35 the small wheel's cyclic gap word read from the shield is a palindrome: "6 of 6 wheels (23 wheels in document 5)"; "the mirror fixes the shield and reverses the cycle - a mechanism, not written as a proof" (L399).
- [7.c.26] #9 d2 L36 the metric anchor: "14 of 14 wheels, 0 exceptions"; "the separation from the record is the measured content" (L400).
- [7.c.27] #10 d2 L37/L38 removal law and removal independence: "independence 9 of 9 in the large-gear regime, failing exactly outside it"; "EXACT; each ingredient but the `F` step is a restatement" (L401).
- [7.c.28] #11 d3 L43 the XOR run equals `F_top` at both parities: "10 of 10 wheels"; "the EXISTENCE of an exactly-covered record block is measured" (L402).
- [7.c.29] #12 d4 L52 in use the tail is EMPTY: "26 of 27 in-use machines (the exception is the weakest certificate)" (L403).
- [7.c.30] #13 d4 L56 the two regimes and the crossover: "the zone wins in 26 of 36, and each `q` has one crossover `N` after which it wins for good" (L404).
- [7.c.31] #14 d6 L64 the record profile is a U: "bottom wins 28 of 48, losses narrow (200 against 193)"; "measured" (L405).
- [7.c.32] #15 d6 L66 the W1 near-equality on the range: "distance-3 and distance-5 counts agree to 0.02% exactly when 7 is not a gear"; "the wheel version is proved (L24); the range version is measured" (L406).
- [7.c.33] #17 d1 the budget analogue: "`F_top(M+g) - F_top(M)` never exceeds 7 over 69 exact ladder steps, against new gears up to 97"; "the record grows linearly in the gear COUNT, about 2 per gear, never with the size of a gear" (L408).
- [7.c.34] #18 d1 the range density: "flat to four or five figures over a range `10^4` times below its wheel; the IN-USE density exceeds the CRT product by 5-17% and falls monotonically" (L409).
2. X18 (l.582): "the first strike that is neither home nor echo is exactly `p_1^2`" at both
   machines measured; reading "the cap is the depth-1 statement".
3. X19 (l.583): the exhaust's share is "0.000% on `(Q, Q^2]`" then 36.9 ... 86.6% by decade;
   reading "exactly zero on one stretch, the majority partner one decade later".
4. X20 (l.584): the regime law holds at "9 of 9 machines"; the crossover "between `N = 10^6` and
   `10^7`" at `q = 5` and "not by `10^8`" at `q = 7`; "the `q = 5` list saturates at 423 pairs".
5. The order law (l.689): "k* = L(M) + 1 (0 exceptions)" - stated as measured, mechanism: open here.
6. `Phi` (l.687-689): "bounds the next record (9 of 9) and is budget-monotone (8 of 8)".
7. E1's class (l.676-677): "every padded word ever measured is in that class" (0 exceptions on 14
   rungs).
8. C5 (l.784): "the both-closed cell reaches the bottom record to `q = 19` and falls short at 23".
9. C7 (l.786): bound `2·3^m` at 2,338 cells with "true growth `2^m`".
10. C10 (l.789): "home columns are unstruck on the gear's own side - 0 violations in 15,549
    checks".
11. C11 (l.790): "from `q = 19` the longest both-open stretch of the whole period starts there
    [column 0]".
12. C12 (l.791): the twin-free record "24, 82, 153, 254, 501 columns, 1.85-3.66 times the sum of the
    two machines' own closed records".
13. C20 (l.799): the island witness threshold 2849, "0 exceptions to 200,000".
14. C22 (l.801): `K(d)` growth "`d/(ln d)^3`" and "`2.7^m` covers".
15. C23 (l.802): "`K_real` is the mode of the random-separation distribution at all six arcs".
17. C25 (l.804): "the take follows a curve in `ln g / ln Q'` alone, with white residual".
18. C26 (l.805): "`{5..13}`'s openings miss their fair share modulo any higher gear by fewer than 30
    in every window to `Q = 5000`".
19. C28 (l.807): "from `q = 1427` the longest blocked run of `[1, W]` is the initial run".
20. C30 (l.809): "`d_0 <= q'`" at every level to 33,317, "inside the window by 10-58x".
21. C32 (l.811): "the window's longest stretch needs a chosen fifth, ordered by position not size".
22. C4 (l.783): "all the coupling in the both-open cell (0.83-1.02 of independence)".

## Construction arguments

- [7.g.1] Adding a gear (L64-66): "Adding a gear `q'` makes `q'` copies of the period, each opening dying in exactly two of them". Completed (M17, KERNEL).
- [7.g.2] Square-root effectiveness (L73-74): "Inside the window the engine is EFFECTIVE only up to the square root: by theorem (E) a column with `6k - 1 > q` is blocked under `{5..q}` iff blocked under `{5..floor(sqrt(6k + 1))}`." Completed (M6, PROOF).
- [7.g.3] M7 (L95): "a gear exposes nothing below its own square". Completed (KERNEL).
- [7.g.4] M15 (L90): "the blocked run through a column struck by every gear is always exactly 1". Completed.
- [7.g.5] M35 (L112): "an old gap is fused in exactly 4, 3 or 2 of the `q'` copies and is an interior piece in 0, 1 or 2: junction availability never collapses, only piece size does". Completed (PROOF).
- [7.g.6] M46 (L129): "the junction condition is a congruence mod `q'` and the old machine is periodic mod `P` coprime to `q'`, so a junction is an ORDINARY opening and the maximum flank sum at junctions IS `F_2(M)`". Completed (PROOF).
- [7.g.7] M40 (L127): "every gear is a sole striker in any above-record stretch". Completed (PROOF).
- [7.g.9] O-M1 (L200-204): "`L` is the only unbounded ingredient of the engine's own grammar; every finite-depth statement about the engine ... is conditional on it."
- [7.g.10] O-M3 (L218-222): "The closure is proved: the depth-`m` dictionary of `M + q'` with multiplicity is determined by the depth-`K_m` dictionary of `M` ... a deterministic finite-depth recursion on exact objects whose extremes are the records."
- [7.g.11] Domino machine (L278-280): "a strike never comes alone - its partner is exactly 2 away - so the manifold is a DOMINO MACHINE, and everything metric follows from that." Completed (d1 L3, KERNEL).
- [7.g.12] Free manifold (L283-285): "the record is `F_top = 2m - (m mod 2)`, decided by the parity of the gear COUNT and not by the gears' sizes at all". Completed (d1 L17, KERNEL). Stops for the loaded case at L432-437 (O-W2).
- [7.g.13] No anchor (L295-298): "folding needs a gear leaving at most two slots, i.e. `g <= 4`; what the smallest gear fixes instead is the metric ... and what the gear count fixes is the record, and neither fixes the other." Completed (d2 L34, d5 L59).
- [7.g.14] Forbidden gap 4 (L309): "`n` and `n + 4` open implies `n + 2` open: a gap of exactly 4 is impossible". Completed (KERNEL).
- [7.g.15] Collision law (L330): "three gears share a position only if two do the same job"; "the record cover is a perfect tiling for even `m` and wastes exactly one unit for odd `m`". Completed for gears `> L + 1`.
- [7.g.16] Parity (L342, L347): "the long letter `g-2` is odd and is the only parity-crossing piece"; "`F_3(G) = 3m` EXACTLY, with no parity defect, because the solid triomino tiles and the gapped domino does not". Completed.
- [7.g.18] No saturation (L374): "`F_range` is LINEAR in the largest gear ..., because the gear zone is `[1, Q]` whatever `N` is; and above the zone added gears keep merging blocks". Completed (PROOF).
- [7.g.20] Zone record (L407): "the zone's bottom stratum is the family `(1,1)`, two primes two apart, so bounding the zone record above IS bounding the gaps between twin primes". Stops there.
- [7.g.22] Home strike or echo, the exhaust cap (L525-527, L550): "a strike by an exhaust gear `p > C` on `n` leaves only two possibilities ..."; "so an open pair of bottom + middle there is a twin prime, for every `q`, to infinity - nothing above `Q` touches the window `(Q, Q^2]`". Completed (KERNEL).
- [7.g.23] Stride containment (L528-533): "it has at most one multiple - hence at most two struck pair positions - inside any window of that period, while the machine's own pattern repeats in full there ... a gear never spans its own tier, and a gear of tier `k + 2` never spans tier `k + 1`."
- [7.g.24] X7 (L552): "theorem (E) already says the effective machine at a column is exact, so the stack's shape is fixed - known machines + one in-use machine ... + valves, on a zone of tranquillity - and the missing instrument is the same at every rung". Stops there.
- [7.g.25] X8 (L553): "'a bottom period with no third-gear strikes at all' exists by CRT only at heights where gears beyond the avoided set are active; exposure there is not twin-ness". Stops there ("settled negatively"). LANE 02 COMPLETE
1. Redundancy lemma (l.580, l.611-613): "for any `g` with `g^2 > N`, every multiple of `g` in
   `[1, N]` is `g` or has a prime factor below `g`"; "every such kill coincides with a smaller
   gear's (the redundancy lemma, one line: the smallest prime factor of `m` is a smaller gear
   striking the same column)". Where it stops: l.582, "the first strike that is neither home nor
   echo is exactly `p_1^2`"; "the cap is the depth-1 statement".
2. X17 (l.581): "the cap says the exhaust does no harm; this says what it does instead" (exactly
   two home strikes per open pair of the window).
3. X21 (l.585): "the bottom stratum holds primes and cut-smooth numbers only, so a tier's family
   `(1, 1)` is the twin primes above `Q`".
4. O-X1 as first written (l.594-598): "The first step is Bertrand (`cut q 0 <= cut q 1`, the
   primorial is at least its argument) ... From there on it is a statement about the density of
   primes in `(cut q k, cut q (k+1)]`, and the kernel work carries it as an explicit hypothesis
   exactly where it is used." (Later closed as proved, l.591-594.)
5. O-X1 consequence (l.602-604): "Without it, "the union of tiers `1..k+1` is exactly the primes up
   to `cut q k`" - the statement that makes the stack a stack - is conditional".
7. Engine grammar (l.693-694): "`L(M)` bounded ... The only unbounded ingredient of the engine's
   own grammar; every finite-depth statement about the engine is conditional on it."
8. Order law (l.689-690): "the budget is a bounded-order statement about D_{L+2} once L is capped".
9. Family decomposition (l.760-763): "the engine - whose gears are exactly the primes `<= q` -
   strikes every family but `(1, 1)`, which is the twin primes above `Q`".
10. Home strikes (l.766-768): "a strike that is not a kill (the member is the prime `g` itself);
    doubly occupied placements number the twin pairs in `(q, Z]`, and "twins = both-open +
    home-only" is exact".
11. Effective-machine theorem (E) (l.772-774): "a column above `q` is blocked under `{5..q}` iff
    blocked under `{5..floor(sqrt(6k+1))}`, with the exception set exactly the twin gear pairs on
    their home columns".
12. C2 (l.781): "a manifold gear's proper strike on an engine-open column has a member above `q^2`,
    so the manifold cannot kill anything in the window".
13. C9 (l.788): "home columns meet each non-tooth class of a bottom gear twice and each tooth class
    once, so placement is dimension 1 and double occupancy dimension 2".
14. C16 (l.795): "a composite in `(y^2, y'^2)` has a prime factor below `y` or is `y c` with `c`
    prime".
15. C18 (l.797): "the walk starts on a tooth of the top gear, which strikes it exactly once and is
    inert on it thereafter".
16. C19 (l.798): "a new gear bites at most three isolated spots of its section, with new twins
    between them".
17. C28 (l.807): "from `q = 1427` the longest blocked run of `[1, W]` is the initial run, and by (E)
    the manifold is irrelevant inside the window" - "reduces the window statement to `d_0 <= W`".
18. C29 (l.808): "the window has at most two junctions - the column of `q'` (iff `q'` is a twin
    member) and the column of `q'^2` (iff `q'^2 - 2` is prime)".
19. C31 (l.810): "the next level's walk starts at `6k^2 - 2k`; the level-free transfer rule names
    the admissible gears with neither `k` nor `g` in the condition".
20. C32 (l.811): "the period record needs every gear; the window's longest stretch needs a chosen
    fifth, ordered by position not size".
21. The corridor (l.769-771): "the engine's positional interface, which constrains where and never
    how big".
22. C6 (l.785): "the manifold's action on the engine's openings is a union of coherent twisted
    copies of the engine at separation `2/g`".
---

## The owner's words

- [7.d.1] L3-4: "The owner's rule of 2026-09-06: no valve work until the engine, the manifold and the exhaust are fully understood, and this ledger is the gate."
- [7.d.2] L8: "The three objects, in the canonical words (owner, 2026-09-06)", with the definitions of ENGINE, MANIFOLD, EXHAUST, VALVES (L8-15) and the retired words (L15-18).
This is the single named unrun item on the engine."
- [7.d.5] L550: "X5 THE EXHAUST CAP (the owner's cap)": "in `(Q, Q^2]` every third-gear strike is a home strike ... or a duplicate of a bottom or middle strike ...; so an open pair of bottom + middle there is a twin prime, for every `q`, to infinity".
2. l.667-668: "The owner's criterion for "fully understood": no hidden complexity from some aspect
   we did not properly understand."
3. l.682-683: "The valves (R4.c) may be opened per the owner's hybrid first step." (also l.745-746:
   "the valves open with the hybrid first step of theory_tree.md R4.c"). The hybrid first step is
   not quoted or described in this range; no

## Open leads

- [7.f.1] L43-45: "Running as this is written, not counted: the engine's monotone functional (O-M3, research/proof/monotone_functional.md); the register's W95-W102 rows and docs/novel entries." No outcome in L1-569.
- [7.f.2] L108: M26 "the recorded per-`J` flank envelope's conditional step is flagged in the file". L125: M30 "partly KERNEL, the identity written". L143: M24 "partly KERNEL".
- [7.f.4] O-M1 (L192-204): "`L(M)` bounded, and `L_pad(M)` bounded ... the padded half `L_pad` is untouched and grows"; attack named ("A uniform cap on `L_pad` of the shape of the bare cap ... or a direct bound on the padded alphabet from the corridor's padding laws"); "Blocks the valves? Yes, as understanding."
- [7.f.5] O-M2 (L206-216): "The chain statement `Q*_J(M) <= F(M) + q'` for `J >= 3`, on the band ... there is no local certificate for that band"; attack named ("Extend the CRT row search / LP-duality certificate scheme from the short-letter row to the whole band"); "It is the one object still open INSIDE the window".
- [7.f.6] O-M3 (L218-226): "Nothing on the tree bounds a dictionary's extremes by its predecessor's ... The candidates are named and never run (node 4.i.b.ii): legal-word density per opening by depth, all-pad density, the order variance."
- [7.f.7] O-M4 (L228-235): "The pinned letter as a law ... the certificates are the answer."
- [7.f.8] O-M5 (L237-243): "`A(K)` exact to `K = 12` ... no induction step exists"; "The residual is a lower bound on the tiler function `h_S(L)`".
- [7.f.9] O-M6 (L245-250): "Named in docs/proofs/README 'Open, and said so' and never closed ... Attack. None on the tree."
- [7.f.11] O-W1 (L417-422): "Not yet in the kernel (round 37: not attempted; needs a Boolean-cube Mobius inversion)."
- [7.f.12] O-W2 (L435-442): "the function itself is still tabulated per core, not derived ... Attack. Named in document 2: a parity-refined covering bound per small gear ... Never attempted."
- [7.f.13] O-W3 (L447-451): "the loaded regime (gears `<= d + 2`) still needs the period scan ... Attack. None on the record."
- [7.f.14] O-W4 (L455-457): "The in-use / above-zone record `A(q, N)`, as anything but a first-hit fit ... no upper bound."
- [7.f.15] O-W5 (L469-475): "Not attempted, and named as such in the Lean ledger: L70 (the capacity bound); L73/L74 (the moment vanishing ...); the general (in-use) mex `L32` with truncated progressions; the harmonic bound `L33`; the distribution `C(j)`, its closed form, the hop law and the nested form (`L36-L39`); everything spectral and bitwise (`L40-L43`) ...; the core/tail rule's complexity, the anchor rescaling and the certified column mex of documents 4, 5, 6; W86-W93 of document 8."
- [7.f.16] O-W6 (L482-488): "The small-`q'` regime of documents 1 and 2 is untested ... 'Left open, and noted as the only rows of the law table with no measurement.'"
- [7.f.17] O-W7 (L495-497): "the W86-W93 rows, W-numbers for document 7's L67-L75 and the docs/novel entries are the register lane's current work."
- [7.f.18] Manifold measured rows left measured: #7 "measured on one wheel" (L398); #8 "a mechanism, not written as a proof" (L399); #14 "measured" (L405); #15 "the range version is measured" (L406); #6 first-hit fit (L397); #13 crossover (L404).
- [7.f.19] L392: the degree law "is PROOF on paper; not in the kernel".
- [7.f.20] L564: "Kernel finding: primality of the exhaust gear is never used in the cap." Stated; nothing in L1-569 follows it.
- [7.f.21] X1, X2, X7, X8 keep the status FACT (reasoning) in the table (L546-553); the kernel block (L555-568) names theorems for X3-X6 only.
1. l.609: "the range form is not yet transcribed" (redundancy lemma into the kernel); repeated at
   l.739-740 "the range form of the redundancy lemma into the kernel (the window form is there)". Nothing later in this range picks it up.
2. l.651-652: "X10 and X13 are named the two items most likely new and the cheapest to check, prior
   art not yet run for them"; repeated l.737. (law_register.md, same lane, states rows X9-X24 were
   checked 2026-09-07 - see section 2.)
3. O-X6 (l.654-661, l.738-739): "the exact crossover is not in closed form"; "Attack. Cite a
   prime-gap upper bound and compute the list; no new mechanism needed." Not picked up in this
   range.
4. O-X3 (l.622-629): "The exhaust has no in-use theory, because the manifold has none"; "the
   missing instrument is the same at every rung, an in-use bound, found once and carried up".
5. l.679-680: remaining engine items "the skip words at m41..m47 by scan; formalising E1 and E2".
6. l.718-721: "Remaining and NOT structural: the moment vanishing L73/L74 into the kernel (written
   proof exists; needs a Boolean-cube Mobius inversion); L70 into the kernel;
7. l.615: the tree names "the redundancy lemma and the rigidity generalisation as "the first things
   to formalise when the line opens"" - the rigidity generalisation is not mentioned again in this
   range.
8. l.682-683 / l.745-746: "The valves (R4.c) may be opened per the owner's hybrid first step" - a
   next step; no outcome in this range.
9. l.752: interface objects "For the future valves, not to be worked now."
10. C36 (l.815): "the adversarial covering number, an engine-family statement, is what the transfer
    and over-asking faces do not need" - named as what is left; nothing follows in this range.
11. l.584: "the crossover height is O-X6" (X20) - see item 3.
12. l.698-700: gate item 3 "one lane is running on it now ..., its result not counted here" (the
    update at l.687-690 reports the functional found and measured; "formalising" not recorded).
