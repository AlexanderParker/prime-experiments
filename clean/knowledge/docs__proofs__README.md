# docs/proofs/README.md

## Objects

- D02.a.1 **ENGINE** (L4): "motor / bottom machine / lower machine = the ENGINE (the primes up to q)".
- D02.a.2 **MANIFOLD** (L4-5): "wheels / top machine / upper machine = the MANIFOLD (the primes in (q, q#]; the Lean namespace stays `TopMachine`)".
- D02.a.3 **VALVES** (L6): "clutch / interaction layer = the VALVES (the engine acting inside the manifold's open set)".
- D02.a.4 **EXHAUST** (L7): "third machine / tower = the EXHAUST (every tier above the manifold)".
- D02.a.5 Vocabulary named, not defined here (L12): "column, gear, opening, window, record".
- D02.a.6 **Record F(M)** (L25): the route "makes the record `F(M)` the object"; window `(y, y^2]` of machine `{5..y}` (L25).
- D02.a.7 **Tooth, arcs, shield** (L26): "Gear `q` strikes `k` iff `k = +-6^{-1} (mod q)`; the two arcs and alternating spacings `2u`, `q-2u`; the shield; teeth never adjacent".
- D02.a.8 **Column 0, antipode, mirror** (L27): "Column 0 and the antipode `(P+-1)/2` are always open; the mirror `k -> -k`".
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

## Laws, each with its status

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
- D02.b.20 File 20 adversarial lemma small K (L44): "Theorem A: no `K <= 10` primes ... cover `(p_{K+1}^2-1)/6` consecutive columns. Theorem B: `A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`." Kernel no: "(finite certificates; `research/anchor235/r53/`)".
- D02.b.22 File 22 top machine laws (L46). Kernel yes: `TopMachine.partner`, `strikes_iff_domino`, `open_of_open_add_four`, `no_gap_four`, `open_residues`, `card_open_residues`, `wheel_count`, `shield_open`, `two_open`, `neg_four_open`, `origin_clump`, `open_mirror`, `affine_teeth`, `run_lt`, `run_attained`, `chain2_lt`, `chain2_attained`, `chain_law`, `merge_law`, `parity_upper`, `conjugacy`, `exists_column`, `conjugacy_census`, "and since round 33 `exists_crt`, `parity_attained`, `parity_law` (the parity law as an equality), `affine_group`, `exists_symmetry`, `sign_count` (the symmetry group is exactly `(Z/2)^m`)".
- D02.b.23 File 23 stack and exhaust (L48). Kernel yes: `TopMachine.stride_containment`, `spans_two_below`, `card_strikes_window_le_two`, `tier_pattern_repeats`, `lt_prod_of_two_le`, `not_spans_self`, `not_spans_below`, `exhaust_home_or_echo`, `openNum_iff_prime`, `open_iff_twin`, `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent`, `stack_open_iff_twin`, `le_prod_primesLE`, `stack_one`, `wheels_open_iff_twin`, `smooth_zone`, `quiet_zone`.

## Regularities whose mechanism is open

- D02.c.1 (L59-60) "The budget inequality `F(M+q') <= F(M) + q'` is the target, certified rung by rung (files 17, 18 and the `Machine*` ladders), never a law." Holds at every certified rung; mechanism: open.
- D02.c.2 (L36) "`PSORD in {1, 2, 3, 5}` ... never 4" (kernel `psord_ne_four`). The README states the fact and kernel name; mechanism: open here.
- D02.c.3 (L37) "table exact, no class of cap 5" (kernel `no_cap_five`). Fact and kernel name only; mechanism: open here.
- D02.c.4 (L33) "depth cap measured" (file 09's bearing column).
- D02.c.5 (L40) "`Delta_J` bounds stay measured".
- D02.c.6 (L45) "the block-size ladder `1,2,2,3,4,5,6,7,8,8`" listed with mechanism: open.
- D02.c.7 (L44) "`A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`" (finite certificates); mechanism: open.

## Construction arguments

- D02.g.1 (L46) Top machine: "a gear's teeth are `0` and `-2`, so its strikes are dominoes `{x, x+2}`; hence arcs `(g-3, 1)` with the shield `n = -1`, the origin clump, no gap of 4, runs to `q'-3` and step-2 chains to `q'-2`, the record as an exact tiling by the letters `{2, g-2}`, and the parity law".
- D02.g.2 (L48) Stack: "tier `k+1` is the primes from tier `k`'s top to tier `k`'s period, so every gear of tier `k+2` spans tier `k` ... and no gear spans its own tier or the one below".
- D02.g.4 (L27) Mirror: "every gap length `>= 2` occurs an even number of times, so the record never occurs exactly once".
- D02.g.5 (L28) Alignment: "The longest run of consecutive openings equals the long arc `q_0 - 2u_0 - 1` of the smallest gear".
- D02.g.6 (L39) Layer: "a gear exposes nothing below its own square".
- D02.g.7 (L32) Attainment: "a legal word is always struck in full somewhere (`>=`), and every new gap is a merged run with legal middles (`<=`)".
- D02.g.8 (L26) Tooth rule: "teeth never adjacent; twin gears share the tooth `(p+1)/6` and both strike the column of `p(p+2)`".

## Open leads

- D02.f.1 (L60-62) "`L(M)` bounded, `L_pad` bounded, `D_g = A_kill` bounded, `Delta_J <= s_min` and `Delta_J = O(1)`, the pair statement and the chain statement are open".
- D02.f.2 (L35) File 11: "closure needs the open padded constant".
- D02.f.3 (L36) File 12: "`L_pad` untouched and unbounded on record".
- D02.f.4 (L44) File 20: "the open adversarial lemma `A(K) < (p_{K+1}^2-1)/6`, which is strictly stronger than the root; no induction step".
- D02.f.6 (L48) File 23 row: "the stack framing, the span threshold and the exhaust dichotomy not checked".
- D02.f.7 (L40) File 16: "a conditional step in the recorded consequence is flagged".
- D02.f.8 (L28, L30, L31, L35, L40, L43, L44, L45) Files with no kernel proof: 04, 06, 07, 11, 16, 19, 20, 21 ("no").
- D02.f.9 (L62-63) "Of the nineteen files" -- the table lists 23 rows (L25-48); the count sentence was not updated.
- D02.f.10 (L48) "the same missing in-use bound at every cut".
