# Lane 02 reader report (review 2026-11-14)

Files and line ranges in this lane's list (research/proof/review_2026-11-14/lists/lane_02.txt):

1. research/proof/fields_construction.md : lines 1-797 (whole file)
2. research/proof/fields_sample_run.md : lines 1-132 (whole file)
3. research/proof/field_proof_draft.md : lines 1-598 (whole file)
4. research/proof/field_to_range_2026-09-25.md : lines 1-696 (whole file)
5. research/proof/walk_fields.md : lines 1-213 (whole file)
6. research/proof/window_fields.md : lines 1-181 (whole file)
7. research/proof/objects_ledger.md : lines 1-569 only

READ STATUS: every line in the list was read, in the order listed, with the Read tool in consecutive chunks: file 1 lines 1-797; file 2 lines 1-132; file 3 lines 1-598; file 4 lines 1-696; file 5 lines 1-213; file 6 lines 1-181; file 7 lines 1-569 (reading stopped at line 569 as listed; lines 570-815 of objects_ledger.md were not opened). Nothing in the list was left unread. No file outside the list was opened, and no search was used in place of reading.

Item counts (tagged entries): a OBJECTS 133; b EXACT LAWS 300; c UNEXPLAINED REGULARITIES 87; d OWNER'S WORDS 30; e CLOSINGS 165; f LOOSE ENDS 74; g CONSTRUCTION ARGUMENTS 97. Several b entries group a block of named kernel theorems or a row range under one tag; the names are listed inside the entry.

Closing classes used under e, as in the brief: (i) refuting instance in the repo's own data, quoted; (ii) proved impossible inside the repo, cited; (iii) closed by a label (an outside name, or "this is the conjecture" / "this is step 8" with no refuting instance); (iv) closed as a count (a density, rate, mean or share); (v) dropped without a reason. Where the document's wording fits none of the five exactly, the entry says so and gives the reason as written.

Item tags: every item is tagged [document.letter.number]; "L" followed by a number is the source line in that document. Quotes are the document's words.

---

## 1. research/proof/fields_construction.md (lines 1-797 read)

### a. OBJECTS

- [1.a.1] S: "the numbers = +-1 mod 6, the fold's survivors" (L10).
- [1.a.2] Column k: "the slot (6k - 1, 6k + 1)" (L10-11).
- [1.a.3] Gear strike: "a gear g >= 5 strikes column k iff g divides 6k - 1 or 6k + 1" (L11).
- [1.a.4] Field 1: "the primes >= 5" (L11-12).
- [1.a.5] Field j: "the members of S with exactly j prime factors counted with multiplicity (all >= 5)" (L12-13).
- [1.a.6] Square field: "the squares of primes >= 5, a sub-field of field 2" (L13).
- [1.a.7] HITS: "A field HITS column k if one of the column's members lies in it" (L14).
- [1.a.8] Overlay: "the union of the fields j >= 2" (L14-15).
- [1.a.9] Section: "[c, c') with c' = nextprime(c)^2 (the construction) or [p^2, p'^2) for consecutive primes (the finer statement)" (L15-16).
- [1.a.10] Gear field of g: "the members of S whose least prime factor is g: n = g . m with m >= g a survivor of the gears below g (the gear's own strikes from its square on; multiples that a smaller gear already struck belong to that smaller gear's field)" (L170-172). On the line: "F_g = { g m : m in S, m >= g, no prime below g divides m }, the gear's dilate of the lower machine's survivors" (L208-209). Kernel form: "Survivor g m, gearField g = { g m : g <= m, Survivor g m }" (L223).
- [1.a.11] R_g: "the open set of the gears below g" (L200-201); "gear g's field is g . R_g exactly" (L204).
- [1.a.12] Smooth field C_g: "the composites of S whose prime factors all lie in {5, ..., g} (cumulative: the machine {5..g} composing only with itself)" (L244-245).
- [1.a.13] Layer L_g: "the members of C_g whose largest prime factor is g (new at g): L_g = g times the members of S that are g-smooth and at least 5, so C_g is the disjoint union of the layers L_5, L_7, ..., L_g" (L246-248).
- [1.a.14] Strict field ("strictly higher"): "every prime factor of m above g, so g divides n exactly once ... the gear field minus the multiples of g^2"; "the strict field is g times the survivors of the wheel {5..g}" (L284-286).
- [1.a.15] Three-way split of a gear's multiples on S: "itself + higher (gear field, part G)", "itself + lower only (smooth layer, part H)", "mixed, lower and higher (echoes)" (L291-294).
- [1.a.16] Echo: "below p^2 every strike of gear p is an echo of a smaller gear" (L39); "the echoes (a lower factor and a higher factor) are the multiples of g that a smaller gear already struck" (L310-311).
- [1.a.17] Machine {5..g} below its next square, and home columns: "Below the next prime's square g'^2 every composite member has least factor <= g" (L320-321); "the home columns of the machine's own twin gears (k = 1 for (5, 7), k = 2 for (11, 13), k = 3 for (17, 19): a gear strikes its own column only at itself, and it is prime)" (L345-346).
- [1.a.18] Step, new range, origin, offsets: "Step g -> g' (consecutive gears): the new range is (g^2, g'^2); the ORIGIN is the square g^2, column a = (g^2 - 1)/6; offsets are counted in columns from a" (L364-366).
- [1.a.19] Phase and squared residue vector: "phase_h = (g mod h)^2 mod h" (L401); "the phase vector ((g mod h)^2)_h" (L404); "the pointer to the openings is the vector of squared residues of the newest gear, and the openings are its blind offsets" (L407-408).
- [1.a.20] Failing vector / failing set: "L = (g'^2 - g^2)/6; a phase vector phi = (phi_h)_h places the origin; offset i is struck by h iff (phi_h + 6i) mod h in {0, 2}; the vector FAILS if offsets 1..L are all struck (no twin in the new range)" (L425-427); "the FAILING SET = the origins x such that the columns x+1 .. x+L are all struck, i.e. the origins sitting just before a struck run of the wheel at least L long" (L437-439).
- [1.a.21] Wheel record F: table column "wheel record F" (L441); "a struck run of the wheel of length at least L" (L449-450).
- [1.a.22] Square origins: "square origins (6x+1 a square mod every gear)" and "square origins with 6x+1 a NONZERO square mod every gear" (L441).
- [1.a.23] Blind classes / blind offsets: "From a square origin, gear h can strike offset i only if -6i or 2 - 6i is a square mod h. Offsets where neither is a square are blind to h for EVERY square origin" (L479-481).
- [1.a.24] Top gears' comb: "For a gear h = g - t (t even, small), g^2 = t^2 mod h ... the strikes above the square are at e = s (g - t) - t^2 for the s = 1, 2, ... with g + t + s in S" (L497-500).
- [1.a.25] Root r, d(r), B(r), L(r): "every root r (a number coprime to the wheel) has a single-tooth gap d(r) to the next root and a two-tooth first blind offset B(r) after r^2; the finer statement at the prime g is B(g) <= L(g) = d (2g + d)/6" (L509-511).
- [1.a.26] Blind set to a cut c: "Offsets blind to EVERY gear up to a cut c (never struck by any of them from any square origin)" (L530).
- [1.a.27] Depth of the first twin: "the largest gear it is blind to, as a prefix from 5" (L539).
- [1.a.28] Pair of gear fields across one column: "The pair (least factor of the left member, least factor of the right member), observed against the product of the marginals" (L577-578).
- [1.a.29] Bands, band parabola, apex, caustic: "the gears above sqrt(g) fall into BANDS by their quotient q (the primes in (g/(q+1), g/q])" (L605-606); "e(h) = s h - (g - q h)^2 ... a downward parabola with vertex at h = g/q" (L607-608); "The apexes g/3, g/6, g/9, ... are the harmonics of the newest gear's own first strike" (L609-610); "The pile-up is real (a caustic ...)" (L612).
- [1.a.30] Exclusion map: "The structures on record for the range (g^2, g'^2), applied in order, each an exact set of offsets: (1) the small wheel ... (2) the middle gears 17 .. sqrt(g) ... (3) the bands ... (4) the newest gear g itself" (L627-631).
- [1.a.31] Band products / hyperbolic strip: "the band kills of the new range are the PRODUCTS h x m of a prime h near g/q and a survivor m near q g" (L659-660); "The band products as lattice points of the hyperbolic strip" (L670).
- [1.a.32] Location formulas: gear h "i = c0_h + j h and i = c2_h + j h, j >= 0, with c0_h = (-g^2) . 6^{-1} mod h and c2_h = (2 - g^2) . 6^{-1} mod h"; band gear "i = column(g^2 + s x - r^2) - a + j x"; newest gear "the band formula with q = 1, r = 0"; twins "the offsets 1 .. L in no progression above" (L695-700).
- [1.a.33] Joint field-index table: "The joint field-index table T(i, j) of a column's members (i left, j right), each cell against the product of its marginals (independence)" (L776-777); "the twin count is the (1, 1) cell of that joint distribution" (L742).

### b. EXACT LAWS (status as stated)

- [1.b.1] A1 "field 1 = the primes >= 5": PROVED `Fields.field_one_iff_prime_ge_five` (L24).
- [1.b.2] A2 "field 1 never kills: column k is a twin iff both members are in field 1": PROVED `Fields.prime_field_never_kills` (L25).
- [1.b.3] A3 "the gears of machine k are exactly field 1 in section k (the hand-up)": PROVED `MachineStack.stack_eq_primesLE` (L26).
- [1.b.4] A4 "field 1 has members in both classes +-1 mod 6 in every section [x, 2x), x >= 7": PROVABLE "(Breusch 1932; Bertrand for the progressions mod 6; mathlib has Bertrand, not the mod-6 form)" (L27).
- [1.b.5] A5 square-root rule: PROVED `OneStepE.blocked_iff_sqrt`, `CoreLeftover.twin_of_rough` (L28).
- [1.b.6] B1 "squares are right members only": PROVED `Fields.square_right_only` (L34).
- [1.b.7] B2 "each prime p >= 5 hits exactly one column, k = (p^2 - 1)/6": PROVED `Fields.square_column_unique`, `square_column_eq_W` (L35).
- [1.b.8] B3 "the square field cannot cover a stretch": PROVED `Fields.squares_in_section_le`, `squares_cannot_cover` (L36).
- [1.b.9] B4 squares present in [p_k^2, p_{k+1}^2) "fewer than the section's columns": PROVED `Fields.squares_cannot_cover_W` (L37).
- [1.b.10] B5 "the square field is empty in every finer section and equals the cuts of the construction": PROVED `Fields.squareField_empty_between`, `squareField_empty_between'`, `squareField_cuts` (FieldsB) (L38).
- [1.b.11] B6 "a gear's first new strike is its square": PROVED `OneStepE.new_iff` (L39).
- [1.b.12] C1 "field 2 = the union over primes p >= 5 of p . field 1": PROVED `Fields.field_succ_eq_union` (j = 1) (L45).
- [1.b.13] C2 class rule for field 2: PROVED `Fields.class_rule_two`, `class_rule_field` (L46).
- [1.b.14] C3 mirror law "g (6m - 1) and g (6m + 1) are symmetric about 6 g m": PROVED `Fields.mirror_law`, `mirror_law_columns`, `mirror_dilate` (L47).
- [1.b.15] C4 range rule: PROVED `Fields.field_dilate` (membership); "the interval form is its restatement; validated 0 mismatches on [121, 16129)" (L48).
- [1.b.16] C5 two-prime lemma's second case: PROVED `CoreLeftover.primeOrSemiprime_of_rough_lt_cube` "for the t-rough members" (L49).
- [1.b.17] C6 "field 2 alone cannot cover a section": "PROVABLE by count (Landau ...); no elementary proof on record; not formalised" (L50).
- [1.b.18] C7 symmetric pairs of field 2 about 6 g m: "PROVED (fields.md E4, the mirror law read backwards); MEASURED 0 mismatches over 171,243 axes" (L51).
- [1.b.19] Field 3, 4, 5, 6 census facts on [121, 16129): MEASURED (tables L61-71, L80-90, L97-104, L110-111); e.g. field 3 "columns where field 3 is the only striking field | 417 of 2,667" (L70); field 4 "77 / 84 / 0 (no column has both members in field 4)" (L88); "Field 7 and above are empty below 5^7 = 78125 > 16129" (L111).
- [1.b.20] Second measurement, base-5 section [841, 727609): MEASURED table (L115-123); "exclusive kills in order 45,172 / 22,746 / 5,544 / 1,019 / 148 / 17 ... and 6,224 twins" (L130-132).
- [1.b.21] D1 "field j = the union over primes p >= 5 of p . field j-1; field j ∩ 5S = 5 . field j-1": PROVED `Fields.field_succ_eq_union`, `field_inter_five` (L138).
- [1.b.22] D2 class rule: PROVED `Fields.class_rule` (L139).
- [1.b.23] D3 "field j is empty below 5^j, and 5^j is its first member": PROVED `Fields.field_empty_below`, `five_pow_mem_field` (FieldsB) (L140).
- [1.b.24] D4 confinement: PROVED `Fields.field_least_factor_le`, `field_confined` (FieldsB); "MEASURED 0 exceptions in 20 sections" (L141).
- [1.b.25] D5 "the deepest field present below P^2 has index j with 5^j < P^2": PROVED `Fields.field_index_le` (FieldsB); "MEASURED exact (equality) at p = 11..53" (L142).
- [1.b.26] D6 "field j alone cannot cover a section": "PROVABLE by count (Landau ...); not formalised" (L143).
- [1.b.27] D-alone table (each factor-count field in isolation on [121, 16129)): MEASURED (L147-153).
- [1.b.28] Square field on the section: "26 members present ... all right members, 11 exclusive kills (the columns whose left member g^2 - 2 is prime; kernel OneStepE.new_iff)" (L176-178).
- [1.b.29] Per-gear-field facts "exact" on the section: (G1) class split "even to within one member"; (G2) "from gear 29 on every member has m prime"; (G3) "the gear field's free runs on S are g times the free runs of R_g"; (G4) "exclusive kills fall roughly as the field's size" (L196-203).
- [1.b.30] Kernel, proofs/FieldsC.lean round 44: `sq_mem_gearField` G0; `gearField_minFac`, `mem_gearField_of_minFac` G1 "the least-factor partition"; `gearField_disjoint` G2; `survivor_periodic`, `gearField_periodic` G3 = (G5); `survivor_neg` G4 = (G7); `card_survivors_period` = (G6); `gearField_gap_scaling` = (G8) (L222-227).
- [1.b.31] (G5) "F_g is periodic in columns with period the product of the gears 5 .. g": PROVED (L222, L228-229); measured over two full periods g = 5..23 (L209-210).
- [1.b.32] (G6) "hits per period = 2 . product over 5 <= h < g of (h - 1)": PROVED (L229-230).
- [1.b.33] (G7) "mirror symmetry about column 0: r is hit iff -r is hit": PROVED (L231-232).
- [1.b.34] (G8) gap spectrum "is the lower survivors' gap spectrum in numbers (2, 4, 6 and their sums) scaled by g / 6"; largest gap "3, 7, 18, 30, 62, 82, 130 columns for g = 5 .. 23": PROVED `gearField_gap_scaling` (L226-227, L232-235).
- [1.b.35] Smooth field: "the image of the exponent lattice {(a_5, a_7, ..., a_g) : sum >= 2} ... closed under multiplication and is the multiplicative semigroup of the machine {5..g} minus its generators" stated "exact" (L263-267); count of g-smooth numbers "a polynomial in log x of degree pi(g) - 2 for fixed g: Ennola / Dickman, register, KNOWN" (L268-269).
- [1.b.36] Strict field: "periodic in columns with period g times the product of the primes in [5, g], with 2 . prod_{5 <= h <= g} (h - 1) hits per period (checked: gear 7, period 245, 48 per period; gear 11, period 4,235, 480 per period; both periodic over two periods), mirror-symmetric, gaps g times the wheel's" (L285-289).
- [1.b.37] Three-way split: "exact and verified on [121, 16129) (the columns add up at every gear)" (L291-292).
- [1.b.38] Twin locator below g'^2: "the wheel's open columns plus the home columns = the twins, with no exception. So below the next square the twin locator is CLOSED"; "Checked at every machine 5..23" (L343-349).
- [1.b.39] "The square field kills exactly one column per gear of the machine (its square column, always a right member)" (L349-350); "field 3 enters at 125 = 5^3 (machine 11), field 4 at 625 = 5^4 (machine 23), each first at a power of 5 (D3)" (L351-352).
- [1.b.40] (K1) "Every kill in the new range is an element of an earlier range carried up by one gear: n = h . m with m in (g^2 / h, g'^2 / h)" stated as mechanism, no kernel name (L390-394).
- [1.b.41] (K2) "The newest gear enters its own new range at g . g' ... at offset (g g' - g^2)/6 = g (g' - g)/6"; "Gear 5 enters at offset 1 at every step from 11 on" (L394-397).
- [1.b.42] (K3) "gear h strikes offset i iff g^2 + 6i = 0 or 2 (mod h) [kernel SquareColumn.offset_strike]"; "phase_h = (g mod h)^2 mod h" (L397-401).
- [1.b.43] (K4) twins' offsets "are the offsets i at which no gear's progression lands on either side" (L404-408); "Every arrow is exact and numerical" (L417).
- [1.b.44] Failing criterion: "a vector fails iff it is the phase of a column just before a struck run of the wheel of length at least L"; exact by scanning the whole wheel period at g = 7, 11, 13, 17, 19 (L437-450).
- [1.b.45] "When L exceeds the wheel's record ... NO vector fails, squared or not: the record route" (L450-451); at g = 17 "370 of 85,085 phases, 14 of them square origins, and 3 of those with the origin value a nonzero square mod every gear" (L452-454).
- [1.b.46] Real vector "leaves a blind offset in 1..L ... always (27 of 27 steps)", g = 5..109, MEASURED (L429, L433).
- [1.b.47] Finer statement (a twin between consecutive prime squares): "measured (0 exceptions to 10^7)" (L464).
- [1.b.48] Step 8: "the failing set is empty at every certified q because F(q) < q^2/6 there (the record route, III.4), and step 8 for all q is exactly 'the failing set stays empty', i.e. F(q) < q^2/6 for every q (IV.1)" (L465-468).
- [1.b.49] M1 blind offsets: "for the gears 5 and 7 the blind offsets are i = 5, 10, 12, 17 (mod 35), for {5, 7, 11} a class of density 3.12%, for {5, 7, 11, 13} 0.96%" (L481-482); enrichment table MEASURED on 424 steps, primes g in [17, 3000], 53,867 twins: 2.4 x, 2.9 x, 3.6 x (L483-489).
- [1.b.50] M2 top comb: "Checked on 28 (g, gear) pairs at g = 101 .. 2003: the first strike above the square is at the least positive such e in every case" (L500-502); "Below the square the identity g^2 - t^2 = (g - t)(g + t) strikes the offsets -t^2/6" (L503-504).
- [1.b.51] M3: "Over full periods of roots on the wheels 7, 11, 13, 17 (47; 479; 5,759; 92,159 roots) B(r) <= L(r) at every root" (L512-513); "max B = 10, 15, 20 on the wheels 13, 17, 19" (L514).
- [1.b.52] N blind set by cut: MEASURED, primes g in [17, 1500], 233 steps: shares 11.48% / 1.02% / 0.01% / 0; enrichment 2.33 x / 3.76 x / 5.20 x (L528-537); first-twin depth counts (L539-541).
- [1.b.53] O battery (a)-(h): MEASURED, primes g in [17, 4000], 544 ranges, 88,541 twins (L551-563).
- [1.b.54] O (f) "strikes as least factor in the range ... exactly the products prod_{h' < h} (1 - 1/h') (0.8, 0.686, 0.623, ...)" MEASURED (L561).
- [1.b.55] P pair table on [121, 16279207): MEASURED (L574-590); "Symmetric; the diagonal empty by the fold (one gear never takes both members)" (L589); "A relation between the gear fields, exact and computable" (L596-597).
- [1.b.56] Q first strike: "g^2 = r^2 (mod h), and the first strike of h above the square is at e = s h - r^2 for the least s >= 1 with e > 0 and g^2 + e in S ... Verified against brute force at every gear above sqrt(g) of every prime g in [300, 2500]: 61,772 of 61,772" (L601-605).
- [1.b.57] Q band parabola: "e(h) = s h - (g - q h)^2 = -q^2 h^2 + (2 q g + s) h - g^2 ... vertex at h = g/q ... where e = s g / q" (L606-609); caustic pile-up by tenths MEASURED (L612-615); "band q = 2 has no s = 2 strikes (its class forces odd s)" (L615).
- [1.b.58] R exclusion map at g = 101: "Twins at 12, 17, 22, 38, 43, 50, 55: exactly the offsets no structure touches (the map is checked against primality at every offset)" (L633-640); budget table MEASURED over primes g in [200, 2000], 660,991 offsets: 70.3% / 11.2% / 14.5% / 0.03% / twins 4.0% (L642-650).
- [1.b.59] S band products (i)-(v): MEASURED, primes g in [200, 2500], 492,766 band kills (L670-678).
- [1.b.60] T formula-only map: "Offsets in no set: 12, 17, 22, 38, 43, 50, 55 = the twins by primality, exactly. The same formula-only map reproduces the twins of every range from g = 17 to 1499 (233 ranges) with 0 disagreements" (L710-711).
- [1.b.61] E1 fields partition the composites of S: PROVED `Fields.field_unique`, `mem_field_length` (L726).
- [1.b.62] E2 overlay = struck set: PROVED `Fields.overlay_iff_composite`, `blocked_iff_hits_overlay` (L727).
- [1.b.63] E3 "column k is a twin iff no field j >= 2 hits it": PROVED `Fields.twin_iff_not_hits_overlay` (L728).
- [1.b.64] E4 square field = diagonal of field 2: "PROVED by definition; `hits_squareField_iff`" (L729).
- [1.b.65] E5 below t^3 only fields 1 and 2 among the t-rough members: PROVED `CoreLeftover.primeOrSemiprime_of_rough_lt_cube` (L730).
- [1.b.66] E6 "no field is periodic ... while the overlay of any finite gear set is periodic": PROVED `Fields.field_not_periodic`, `field_not_closed_add`, `overlay_periodic` (FieldsB) (L731).
- [1.b.67] E7 "the class bias alternates with j": "MEASURED 9 of 9 signs (fields.md); known in print (Meng 2018)" (L732).
- [1.b.68] E8 "the column is hit iff (i, j) != (1, 1)": PROVED by E1-E3 (L733).
- [1.b.69] F1: PROVED (E3) (L739). F2 inclusion-exclusion: "PROVED as an identity (finite inclusion-exclusion)" (L740). F3: "PROVABLE by count" (L741). F4: "this is where step 8 lives" (L742). F5 "the (1, 1) cell is positive in every section": "= step 8. MEASURED to c_5 and to 10^7 on the finer sections. OPEN" (L743).
- [1.b.70] Joint table, twin cell against independence on five sections: ratios 0.86, 0.86, 0.99, 0.92, 0.93, MEASURED (L779-785); "the Hardy-Littlewood singular series with the fold's primes removed, prod over p >= 5 of (1 - 1/(p - 1)^2) = 0.8802, which is what the five sections scatter about" (L788-790).

### c. UNEXPLAINED REGULARITIES

- [1.c.1] Field 4 on [121, 16129): "77 / 84 / 0 (no column has both members in field 4)" (L88); "it never hits both members of a column on this section" (L92-93); field 5 "0 both" (L104). No mechanism given. (On the base-5 section the four-factor field has 335 "both members", L120.)
- [1.c.2] "every field's largest least factor is exactly the largest prime g with g^j below the section's top (D4 holds with equality in the sense that the bound is attained: 89 for three factors, 29 for four, 13 for five, 7 for six, 5 for seven)" (L125-127); D5 "MEASURED exact (equality) at p = 11..53" (L142). The bound is proved; the equality is measured with no mechanism given.
- [1.c.3] "the class split of every field is even to within 1%" (L127-128). No mechanism given for the factor-count fields.
- [1.c.4] "every field prefers opposite-class consecutive members (ratios 0.56-0.72 against 1.0 for no preference) and no field runs longer than 8 members in one class" (L159-161). No mechanism given.
- [1.c.5] "the three-factor field's commonest gap is 3 S-steps, not 1, a spacing the semiprime field does not have" (L161-162). No mechanism given.
- [1.c.6] The real squared vector leaves a blind offset "always (27 of 27 steps); its count sits inside the random spread at every step" (L433).
- [1.c.7] Finer statement: "the property is measured (0 exceptions to 10^7) and its only visible reason is the size of the failing set" (L464-465).
- [1.c.8] "the middle gears at phases g^2 mod h with no visible structure" (L522).
- [1.c.9] First-twin depth: "to 5 .. 19 in 2; never deeper" (L540-541); "no first twin is blind past 19" (L546).
- [1.c.10] O (d): "the first twin is below it in 542 of 544 ranges; 19% of all twins" with reading "the first twin arrives long before the newest gear acts" (L559). 2 exceptions, no mechanism given.
- [1.c.11] O (e): twin density x ln^2(x) "7.76, 7.85, 7.90, 7.98, 7.93, 7.91 ... no dependence on the gap that sets the range; the constant is 6 x 2 C_2 = 7.92, Hardy-Littlewood exactly" (L560). Named, no mechanism at this line (a mechanism sentence for the singular series is at L791-793).
- [1.c.12] E7: "the class bias alternates with j (field 2 right-heavy, field 3 left-heavy, field 4 right-heavy) | MEASURED 9 of 9 signs (fields.md); known in print (Meng 2018)" (L732). No mechanism given in this document.
- [1.c.13] S (i): band kills by tenth of the range "10.1, 10.0, 10.0, 9.9, 10.0, 10.1, 9.9, 10.0, 10.0, 9.9%: uniform across the strip" (L674); S (iii) "the cofactor y | prime 89.1% of the time; sits in the middle of its strip" (L676). No mechanism given.
- [1.c.14] M3: "B does not depend on d (mean B by d: 3.7 .. 5.4 across d = 2 .. 28 on the wheel 19, no trend)" (L515-516).

### d. OWNER'S WORDS

- [1.d.1] L3-4: "Owner's instruction: break each striking part out into a field, prove each field's behaviour systematically, then deal with their relationships bit by bit." Followed through: "This document is that programme as a statement list" (L4-5); parts A-D (fields), E (relations), F (union). Outcome stated at L745-746: "the programme, carried out, lands the whole difficulty in one object: the joint distribution of the field indices of a column's two members", and L796-797: "The fields programme has now located step 8 exactly, and it is the same place."
- [1.d.2] L169-170: "Owner's instruction: a field type for each gear and its composites, starting with its own square." Followed through: part G and G-alone (L167-239), kernel FieldsC (L222-227). Outcome: "a gear field in isolation is completely described ... and it holds no information beyond that wheel" (L235-238).
- [1.d.3] L243-244: "Owner's instruction (2026-09-12): a field containing just the composites of the gear and the lower gears." Followed through: "Two readings, both built" (L244), smooth field C_g and layer L_g, table L250-261. Outcome: "its gaps grow without bound, so it never covers a section on its own and never comes close" (L269-270).
- [1.d.4] L280-282: heading "The fourth kind: each gear's composites of itself and only higher gears" / "Owner's instruction (2026-09-12)." Followed through: "Two readings, both exact" (L282), the strict field and the three-way split table (L294-305). Outcome: "what gear g adds to the struck set when it is added to the wheel is exactly its part-G field ... and everything else it strikes was already struck" (L313-315).
- [1.d.5] L319-320: "Owner's instruction (2026-09-12): start with the machine {5}, look below 25 across all the fields, then bigger machines, and see which fields locate the twins." Followed through: machines {5} to {5..23} (L325-341). Outcome: "below the next square the twin locator is CLOSED" (L348); then "it is the sieve: what step 8 needs is the same rule on the section [p_k^2, p_{k+1}^2) ... which the CRT does not place" (L356-358).
- [1.d.6] L362-364: "Owner's instruction (2026-09-12): not the imprint (CRT, sieve) but the mechanism: pull the machine apart one step at a time, see how each field advances, how the fields' elements shift relative to each other, as numbers, as offsets from an origin." Followed through: part K, steps 5->7 to 19->23, K1-K4 (L368-408). Outcome: "Every arrow is exact and numerical. What is not closed is the last: which squared vectors leave a blind offset within (g'^2 - g^2)/6 columns" (L417-418).
- [1.d.7] L424-425: "Owner's instruction (2026-09-12): find which squared vectors leave a blind offset inside a stretch as long as g's own square gap." Followed through: part L (sampling g = 5..109, exact scans g = 7..19). Outcome: "a vector fails iff it is the phase of a column just before a struck run of the wheel of length at least L" (L449-450); "nothing structural excludes the square of a prime from the failing set" (L455-456); "the squaring is not what keeps the origin out of it" (L471-472).
- [1.d.8] L474 heading "M. Keep looking: what the square origin gives, exactly" (not attributed in the text), and L523-524: "M1 and M2 are the mechanism the owner asked for in the numbers: offsets from the origin that point to where the openings concentrate." Outcome: "What they do not give is a guarantee at every step" (L524-525).
- [1.d.9] L626-627: "Owner's instruction (2026-09-12): each structure says where twins are not, hence where they are; use all of them." Followed through: part R exclusion map at g = 101 and pooled budget (L633-650). Outcome: "the bands ... are the decisive structure: of the offsets that survive the small wheel and the middle gears (18.5% of the range), the band parabolas remove 78%, and what they leave is a twin 997 times in 1000" (L652-654).
- [1.d.10] L690: "Owner's instruction (2026-09-12): each result has specific locations." Followed through: part T, formulas per structure, map for g = 101, 233 ranges with 0 disagreements (L691-711). Outcome: "the location statement of the new range is complete and explicit: the twins are the offsets that lie on none of the progressions above, every progression being given by g alone" (L713-714).

### e. CLOSINGS

- [1.e.1] L164-165, factor-count fields in isolation: "None of these is a periodic structure (E6); the gear fields (G-alone) are where the periodic structure lives." Class (ii): cited E6, PROVED `Fields.field_not_periodic` (L731).
- [1.e.2] L235-238, gear field in isolation: "So a gear field in isolation is completely described ... and it holds no information beyond that wheel." Class (ii): cited kernel FieldsC theorems (L222-227).
- [1.e.3] L267-270, smooth field: "its members thin as a power of log x (... Ennola / Dickman, register, KNOWN); its gaps grow without bound, so it never covers a section on its own and never comes close (4 to 365 members of 5,336 here)." Class (iii) (outside name, "KNOWN") together with (iv) (the member count).
- [1.e.4] L355-358, twin locator below the next square: "This is the location rule for the twins in every machine's range below its next square, and it is the sieve: what step 8 needs is the same rule on the section [p_k^2, p_{k+1}^2), i.e. the CRT complement's members in a stretch far shorter than the wheel's period, which the CRT does not place." Class (iii).
- [1.e.5] L455-459 and L469-472, the squaring as the reason: "So nothing structural excludes the square of a prime from the failing set"; "the squaring is not what keeps the origin out of it." Class (i): "g = 17: 12 < 18 ... 370 of 85,085 phases, 14 of them square origins, and 3 of those with the origin value a nonzero square mod every gear, i.e. squares of numbers coprime to the wheel (e.g. 6x + 1 = 280219 with roots n = 158, 1467, 3252, 5163, ... mod 85,085, all coprime to 85,085)" (L452-455).
- [1.e.6] L461-465, finer statement: "its only visible reason is the size of the failing set, (1 - delta)^L in order, summable over the primes." Class (iv).
- [1.e.7] L465-469, step 8 in phase form: "step 8 for all q is exactly 'the failing set stays empty', i.e. F(q) < q^2/6 for every q (IV.1). The unwinding therefore ends where the length face ended". Class (iii) (restated as step 8, no refuting instance).
- [1.e.8] L492-495, blind-class pointer: "But the pointer is not a guarantee: in some steps no blind-class offset below L is a twin (the minimum count is 0 at every depth), and 268 of 424 first twins are not blind to 5 and 7." Class (i).
- [1.e.9] L505-507, top gears' comb: "they are sparse (about sqrt(g) of them across the first g/3 offsets) and carry no density; the density is the small and middle gears'." Class (iv).
- [1.e.10] L513-517, root gap versus square gap: "B does not depend on d (mean B by d: 3.7 .. 5.4 across d = 2 .. 28 on the wheel 19, no trend): the single-tooth gap after r carries no information about the two-tooth gap after r^2." Basis is a mean-by-class measurement in the repo's data; class (iv) (closed on averages), the data quoted as in (i).
- [1.e.11] L524-526: "What they do not give is a guarantee at every step, and the steps without a blind twin are decided by the middle gears' phases, which are the residues of one prime modulo the primes between 13 and g." Class (i) by the same data as [1.e.8]; the middle gears are then left with no reason (v).
- [1.e.12] L543-549, blind set as the cut grows: "the pointer does not sharpen into a rule as the cut grows, it fades, and the deeper gears' phases g^2 mod h decide." Class (i): "11% at 7, 1% at 13, 0.01% at 23, empty from 37" (L544-545); "4 of 231", "0" (L536-537).
- [1.e.13] L555, O (a): "26.6 (g = 1) against 25.6 (g = 5) | no class effect". Class (iv) (means).
- [1.e.14] L556, O (a): "class means spread 5.4 against a standard error of 5.1; densities 3.8 .. 4.6% | no dependence on the small gears' phases". Class (iv).
- [1.e.15] L557, O (b): "57% / 72% / 83% / 91% of member-kills | confounded: every small gear divides some g +- s; not a neighbourhood effect". Reason given in the document's words; class (iv).
- [1.e.16] L558, O (c): "0.031 real against 0.041 random | no mirror symmetry of the twins about the centre". Class (iv).
- [1.e.17] L560, O (e): "no dependence on the gap that sets the range; the constant is 6 x 2 C_2 = 7.92, Hardy-Littlewood exactly". Class (iii).
- [1.e.18] L562, O (g): "lag 1: -0.017, lag 2: -0.103 | consecutive ranges are independent". Class (iv).
- [1.e.19] L563, O (h): "gear 5's teeth at +-1: a column open to 5 has 2/3 of its neighbours struck by 5 (the forbidden-gap-4 rigidity W4); known". Class (iii) ("known", with a one-line mechanism).
- [1.e.20] L565-572, part O as a whole: "the new range after a square is ordinary in every respect ... beyond them the range behaves as a random start (the earlier ratio 1.0035 of R4.d.i.a, confirmed from a different side)." Class (iv).
- [1.e.21] L594-597, pair of gear fields: "the enrichment for small g, h and the depletion for large ones are the two-tooth correlation, the same correction that the singular series makes at the twin cell of F4. A relation between the gear fields, exact and computable, and the imprint of the fold on pairs." Class (iii).
- [1.e.22] L617-622, caustics: "The predicted consequence, a twin desert just below each apex, is NOT there: twin density in [g/(3q) - g/30, g/(3q)] against the whole range is 1.09 (q = 1), 1.02 (q = 2), 1.00 (q = 3) on 13,903 columns each. The caustic is sparse ... and marks nothing in the twins ... with no effect on where the twins are." Class (i).
- [1.e.23] L677, S (iv): "33.2% against 42.5% overall: lower, because the neighbours are taken by gear 5 (part O (h)); not a band effect". Class (iv).
- [1.e.24] L682-686, band products: "summed over all strikes the band kills show no position preference, so the bands carve the small comb's survivors uniformly. What is left for the twins is therefore the small comb's open offsets thinned uniformly at the rates of parts R and S; no further structure of the product set has been found that points to the survivors." Class (iv).
- [1.e.25] L732, E7 class bias: "known in print (Meng 2018)". Class (iii).
- [1.e.26] L749-752, joint object: "the pairs (P, P1 P2) and (P1 P2, P1 P2) among the core-open columns follow the independent prediction (core_leftover.md, dead_branches_reopened_4.md: binomial at K = 8..16, 0 structure)". Class (iv).
- [1.e.27] L752-753: "the sign of the sum Omega(L) + Omega(R) is the sieve-invisible parity (length_face.md LF3)". Class (iii).
- [1.e.28] L753-756, proof of F5 by the programme: "which the counts of the single fields cannot give (they bound the marginals, not the cell) and which the sieve cannot give (the parity twin has the same marginals and an empty cell below q'^2)". Class (iii) with (iv); the one instance named is "the parity twin".
- [1.e.29] L788-797, step 5 result: "So the interaction of the fields at the twin cell is the singular series ... that is the whole correction, and it is KNOWN (Hardy-Littlewood 1923; register) ... a proof that the cell is non-empty on every section is a proof of the Hardy-Littlewood count's positivity on a section, which no method in print gives. The fields programme has now located step 8 exactly, and it is the same place." Class (iii).

### f. LOOSE ENDS

- [1.f.1] A4 (L27): "PROVABLE (Breusch 1932; Bertrand for the progressions mod 6; mathlib has Bertrand, not the mod-6 form)". Not formalised; nothing later in the document picks it up.
- [1.f.2] C6 (L50) "no elementary proof on record; not formalised"; D6 (L143) "not formalised"; next step 3 (L763-765): "C6 / D6 as counts: state the exact inequality the programme needs ... and cite Landau; formalisation deferred (mathlib lacks the Landau estimates)". Nothing later states the inequality.
- [1.f.3] F3 (L741): "PROVABLE by count". Nothing later.
- [1.f.4] Next step 4 (L766-767): "F2 as a kernel identity over a finite section (inclusion-exclusion over the field-index pairs), giving F5 <=> the (1, 1) cell is positive, with every other cell a count." F2's status line (L740) names no kernel theorem; nothing later reports it in the kernel.
- [1.f.5] Next step 5 (L768-772): "measured on every section to 10^7 and compared with the product of the marginals (independence) cell by cell". Reported (L774-787) as "done locally" on five sections; the every-section-to-10^7 run is not reported.
- [1.f.6] F5 (L743): "= step 8. MEASURED to c_5 and to 10^7 on the finer sections. OPEN".
- [1.f.7] L203: G4 "gear 5 alone accounting for 17% of the section's columns (a relation between fields, belongs to part E)". Part E (L722-733) has no statement on it.
- [1.f.8] L275-278: "Relation to the other kinds, for part E: L_g is the part of gear g's field (part G) whose cofactor m is g-smooth ... so the overlay minus the union of the C_g is exactly the strikes whose cofactor carries a prime above g." Part E has no statement on it.
- [1.f.9] L522 and L525-526: "the middle gears at phases g^2 mod h with no visible structure"; "the steps without a blind twin are decided by the middle gears' phases, which are the residues of one prime modulo the primes between 13 and g." Also L548-549 "the deeper gears' phases g^2 mod h decide." No later part gives a structure for the middle gears (part R only budgets them as structure 2, L647).
- [1.f.10] L686: "no further structure of the product set has been found that points to the survivors."
- [1.f.11] L494-495: "The twins on non-blind offsets are where the particular phase g^2 mod h happens to miss." Nothing later takes up the non-blind twins as such.

### g. CONSTRUCTION ARGUMENTS

- [1.g.1] B3 (L36): "the square field cannot cover a stretch: the number of columns it hits in [a, a + l) is at most the number of primes whose squares land there". Completed (PROVED); no stop.
- [1.g.2] B6 (L39): "a gear's first new strike is its square: below p^2 every strike of gear p is an echo of a smaller gear; at p^2 it is new". Completed (PROVED).
- [1.g.3] G1/G2 (L196-200): "the class split is even to within one member because the member g . m has the class of g times the class of m and m runs over the survivors, which alternate"; "m >= g and m < 16129 / g < g^2 means m has no factor below g and is below g^2, so m is prime". Completed as stated.
- [1.g.4] Gear field alone (L229-238): "(m is a single number, so each lower gear removes one residue in h; two classes of the fold)"; "it is the single-tooth wheel of the gears below g ... carried to the line by multiplication by g". Stops at L238: "and it holds no information beyond that wheel."
- [1.g.5] Smooth field (L263-270): "the machine {5..g} composing only with itself"; "its gaps grow without bound, so it never covers a section on its own". Stops there (L270).
- [1.g.6] What a gear adds (L313-315): "what gear g adds to the struck set when it is added to the wheel is exactly its part-G field (its strict part plus its powers times higher survivors), and everything else it strikes was already struck." No continuation.
- [1.g.7] Below the next square (L320-323, L343-349): "Below the next prime's square g'^2 every composite member has least factor <= g, so every kill is by the gear field of a gear of the machine"; "a gear strikes its own column only at itself, and it is prime". Stops at L356-358: "what step 8 needs is the same rule on the section [p_k^2, p_{k+1}^2), i.e. the CRT complement's members in a stretch far shorter than the wheel's period, which the CRT does not place."
- [1.g.8] The unwinding (L390-417): "Every kill in the new range is an element of an earlier range carried up by one gear" (L390-391); "The origin is a square, so the phase of every lower gear's copy is the SQUARE of g's own residue" (L400-401); "the machine's next section is the lower wheel read at the squared position of the gear the lower wheel just produced: the hand-up in phase form" (L412-414). Stops at L417-420: "What is not closed is the last: which squared vectors leave a blind offset within (g'^2 - g^2)/6 columns; that is step 8 in phase form, and it now reads: the squared residue vector of a prime is never a covering vector for a stretch as long as its own square gap."
- [1.g.9] Record route (L449-451): "a vector fails iff it is the phase of a column just before a struck run of the wheel of length at least L. When L exceeds the wheel's record ... NO vector fails, squared or not". Stops at L451-457: "When L is below the record (g = 17: 12 < 18) the failing set is the starts of the wheel's runs of length >= L ... So nothing structural excludes the square of a prime from the failing set", and at L467-468: "step 8 for all q is exactly 'the failing set stays empty', i.e. F(q) < q^2/6 for every q (IV.1)."
- [1.g.10] Blind classes (L479-481): "From a square origin, gear h can strike offset i only if -6i or 2 - 6i is a square mod h. Offsets where neither is a square are blind to h for EVERY square origin". Stops at L492-494: "But the pointer is not a guarantee: in some steps no blind-class offset below L is a twin".
- [1.g.11] Top comb (L497-504): "g^2 = t^2 mod h, so h's multiples near the square are h m with m in S just above g^2 / h = g + t + t^2/h". Stops at L506-507: "they are sparse ... and carry no density; the density is the small and middle gears'."
- [1.g.12] Root and square (L511-515): "B(r) <= L(r) at every root, but only because L(r) grows with r (L >= 2r/3) while B is bounded by the wheel's record". Stops at L514-515: "the content is confined to the roots below 1.5 x the record, which are the primes just above g".
- [1.g.13] Two gear fields on one column (L576-577, L591-594): "A column with both members composite is killed by two DIFFERENT gear fields (a gear cannot divide both 6k - 1 and 6k + 1)"; "the left member's least factor g and the right member's least factor h are linked by R - L = 2, so the pair's density is the wheel's count ... which is not the product of the marginals". Stops at L595-597: "the same correction that the singular series makes at the twin cell of F4."
- [1.g.14] Bands (L601-610): "g^2 = r^2 (mod h), and the first strike of h above the square is at e = s h - r^2"; "every band echoes it at 1/q". Stops at L617: "The predicted consequence, a twin desert just below each apex, is NOT there".
- [1.g.15] Exclusion / location statement (L664-666, L713-716): "a twin of (g^2, g'^2) is a survivor of the small comb that is not a product of a prime in (sqrt g, g] with a survivor of the matching short interval near q g, for any q"; "the twins are the offsets that lie on none of the progressions above, every progression being given by g alone". Stops at L684-686: "What is left for the twins is therefore the small comb's open offsets thinned uniformly at the rates of parts R and S; no further structure of the product set has been found that points to the survivors"; part T ends (L720) with no statement that an offset in no progression must exist.
- [1.g.16] E6 (L731): "no field is periodic ... while the overlay of any finite gear set is periodic with period the product of the gears". Completed (PROVED).
- [1.g.17] The union (L745-756): "every relation is an identity (E); the union's coverage is inclusion-exclusion whose correction terms are the joint distribution (F2-F4), and the twin is its (1, 1) cell (F5)". Stops at L753-756: "A proof of F5 by this programme is a proof that the (1, 1) cell of the joint distribution is never empty on a section, which the counts of the single fields cannot give ... and which the sieve cannot give".
- [1.g.18] Singular series as the gears' action (L791-793): "each gear g >= 5 removes 2 of its g classes from the column while independence would remove 1 of g twice; that is the whole correction". Stops at L795-797: "a proof that the cell is non-empty on every section is a proof of the Hardy-Littlewood count's positivity on a section, which no method in print gives."

---

## 2. research/proof/fields_sample_run.md (lines 1-132 read)

### a. OBJECTS

- [2.a.1] New row and old rows of a layer: "Between consecutive prime squares g^2 and g'^2 the gear rows that can strike are the gears up to g. The rows of the gears below g are already running; the only NEW row is g, whose field `higher:g` enters at g^2 (its square)" (L10-12).
- [2.a.2] Old-open column: "A column (n, n+2) in the layer is open to the old rows iff no gear below g divides n or n+2" (L12-13).
- [2.a.3] Toll of the new row: "The new row takes, among those old-open columns, exactly the ones where g divides a member; that strike is g m with m a survivor of the gears below g in [g, g'^2 / g]" (L13-15); "twins in (g^2, g'^2) = old-open columns - toll of the new row, toll <= #survivors m in [g, g'^2/g]" (L18).
- [2.a.4] Flank pair: "for each column k, the row of the smallest gear striking column k-1 and column k+1" (L61-62).
- [2.a.5] Layer: "A layer is window(g') minus window(g) = (g^2, g'^2] for consecutive primes g, g': the numbers the next machine's window adds" (L91-92).
- [2.a.6] Layer grid: "rows the old gears and row g, columns the natural numbers of the layer, x where the gear divides a twin-slot member, - where it divides an even or 3-multiple, T twin members, p single primes" (L93-94).
- [2.a.7] Closing row: "the smallest old gear on a struck member" (L124).

### b. EXACT LAWS

- [2.b.1] "twins in (g^2, g'^2) = old-open columns - toll of the new row, toll <= #survivors m in [g, g'^2/g]" (L18). MEASURED: "layers.py, 166 layers, g from 5 to 997; the assertion 'every old-open column not in the toll is a twin' checked at every layer" (L20-21).
- [2.b.2] Toll statistics over the 166 layers: "toll share of the old-open columns mean 0.015, maximum 1/3 (at 5 -> 7); toll zero in 118 layers; toll never reaches its bound; twins per layer minimum 2, median 41; old-open share of the layer's columns mean 0.076" (L38-40). MEASURED.
- [2.b.3] Flank pairs: "The twins' flank pattern is the wheel's open-column pattern to three decimals" (L77). MEASURED on "numbers 1000 .. 201000, 33,334 columns, 2,129 twins; the wheel prediction over a full period of the gears 5 .. 23" (L66-67).
- [2.b.4] "Row g in its own layer: its strikes on twin-slot members are g p for p the primes in (g, g'^2 / g], nothing else (5: 35; 7: 77, 91, 119; 13: 221, 247; 31: 1147, 1271, 1333; 61: 4087, 4331, 4453; every layer to 3000). Closed form, located." (L108-110). Read off 428 layers, g from 5 to 2999 (L106).
- [2.b.5] "Row h < g in the layer: h times the survivors of the gears below h in (g^2/h, g'^2/h), the nesting D3 read in the layer; for h > g^(2/3) that stretch lies below h^2, so row h's strikes are h p with p prime in (g^2/h, g'^2/h)" (L111-113).
- [2.b.6] "First twin after g^2: offset (left member - g^2) at most 3.05 g (g = 19: 58; g = 53: 160), within g of g^2 in 415 of 428 layers, within 2 g in 426, mean 0.20 g" (L114-115). MEASURED, 428 layers.
- [2.b.7] "Last twin before g'^2: at most 938 below it (g = 2203)" (L118). MEASURED.
- [2.b.8] "Closing row ...: 5 closes 0.250, 7 0.143, 11 0.078, 13 0.060 of the struck members; the wheel's shares" (L124-125). MEASURED.
- [2.b.9] "every old row's strikes are known progressions in offset (phase (-g^2) 6^-1 and (2 - g^2) 6^-1 mod h)" (L131-132).

### c. UNEXPLAINED REGULARITIES

- [2.c.1] "toll zero in 118 layers; toll never reaches its bound" (L39), 166 layers. No mechanism given for the bound never being reached.
- [2.c.2] "twins per layer minimum 2" (L39), 166 layers, g from 5 to 997.
- [2.c.3] First twin "within g of g^2 in 415 of 428 layers, within 2 g in 426" and "at most 3.05 g" (L114-115); the document's reading: "holds with a widening margin and is a loose bound, not a mechanism" (L116-117).

### d. OWNER'S WORDS

- [2.d.1] L4-6: "The owner's request: pick one or two items closed as 'a count, not a location', 'just CRT' or 'no pattern' and see whether the construction gives a lead." Followed through: item 1 (R4.d.i.a) and item 2 (location rules). Outcome (L83-85): "One item re-opened as a located object (item 1 ...). One item closed again (item 2: the wheel)."
- [2.d.2] L85-87 (the owner's prediction as reported): "The construction did what the owner said it would: it split a count into a located part and a periodic part, and it showed at once when a candidate is only the wheel."
- [2.d.3] L89: owner: "try that next", 2026-09-12. Followed through: layer grids over 428 layers (L91-125). Outcome (L127-130): "the layer's composites are fully located in closed form ... The layer as an object is exact bookkeeping; the old wheel's open count in it stays the unknown. OPEN stays on the node, with the lead narrowed".

### e. CLOSINGS

- [2.e.1] L8, the earlier closing of item 1 as recorded here: "R4.d.i.a, the witness after a square (closed: blind classes + ordinary density, a count)". Class (iv). This document re-opens it (L83).
- [2.e.2] L51-54: "the latter is the classic short-interval sieve count; the new part is only that the new row's contribution is located and tiny ... No closed form for the old-open count was found here". Class (iii).
- [2.e.3] L59, the earlier closing of item 2 as recorded here: "Location rules (closed: nine candidate rules all at chance by p = 13)". Class (iv).
- [2.e.4] L77-79: "Closed again in one line: the flanks of a twin are struck by the rows of 5 and 7 at exactly the rate the wheel gives any open column; no location beyond the wheel." Basis: the shares table, "(5, 5) | 0.327 | 0.200 | 0.333", "(7, 5) | 0.138 | 0.057 | 0.133" (L71-72). Class (iv) (rates), with the repo's data quoted.
- [2.e.5] L113: row h < g: "Located by primes, nothing new beyond D3." Closed by reference to an in-repo law (D3); no refuting instance; nearest class (iii).
- [2.e.6] L115-117: "the offset grows like ln^2 g, not like g (ordinary density), so 'a twin within g of every prime square' holds with a widening margin and is a loose bound, not a mechanism." Class (iv).
- [2.e.7] L119-123: "The best centre per layer beats the mean over all centres in 351 of 428 layers, which is the selection of a maximum, not a symmetry: the best centres sit at no formula position (offsets from the midpoint -1, -19, -1, -19, 5, -19, -55, ..., all forced to 5 mod 6). No mirror structure in the twins of a layer." Class (i).
- [2.e.8] L124-125: closing row shares "the wheel's shares". Class (iv).
- [2.e.9] L127-130: "the twins' first and last positions and their symmetry show nothing beyond ordinary density and the wheel. The layer as an object is exact bookkeeping; the old wheel's open count in it stays the unknown." Class (iv).

### f. LOOSE ENDS

- [2.f.1] L47-49: "Step 8 (the section form) needs the same for the section's first layer only, since a twin in (p^2, p'^2) is in the section [p^2, P^2) with P the first prime at or above p^2." Nothing later in the document uses it.
- [2.f.2] L54-57: "the lead is the object to work on next in the construction: the old wheel's open columns between g^2 and g'^2 as offsets from g^2, by row (which gear closes each column of the layer, from which origin), against the caustic law of part Q." The continuation (L89-125) does the grids by row; the comparison "against the caustic law of part Q" is not reported.
- [2.f.3] L130-132: "OPEN stays on the node, with the lead narrowed: the only unlocated quantity in a layer is how many columns the old rows leave open, and every old row's strikes are known progressions in offset (phase (-g^2) 6^-1 and (2 - g^2) 6^-1 mod h)." The document ends here.

### g. CONSTRUCTION ARGUMENTS

- [2.g.1] L10-18: "the only NEW row is g, whose field `higher:g` enters at g^2 ... The new row takes, among those old-open columns, exactly the ones where g divides a member ... Every other old-open column of the layer is a twin (a number below g'^2 with no factor up to g is prime)." Stops at L51-55: "The reduction moves the unknown from 'twins in the layer' to 'old-open columns in the layer', and the latter is the classic short-interval sieve count ... No closed form for the old-open count was found here".
- [2.g.2] L108-110: "Row g in its own layer: its strikes on twin-slot members are g p for p the primes in (g, g'^2 / g], nothing else". Completed ("Closed form, located").
- [2.g.3] L111-113: "for h > g^(2/3) that stretch lies below h^2, so row h's strikes are h p with p prime in (g^2/h, g'^2/h)". Stops at L113: "Located by primes, nothing new beyond D3."
- [2.g.4] L119: "a column mirrors to a column only about a multiple of 6 (the fold has parity)". Stops at L123: "No mirror structure in the twins of a layer."
- [2.g.5] L127-131: "the layer's composites are fully located in closed form (row g by the next primes, row h by D3)". Stops at L129-131: "the old wheel's open count in it stays the unknown ... the only unlocated quantity in a layer is how many columns the old rows leave open".

---

## 3. research/proof/field_proof_draft.md (lines 1-598 read)

### a. OBJECTS

- [3.a.1] Column, gear, machine: "Column n >= 1 holds the pair (6n - 1, 6n + 1). Gear g: a prime g >= 5. Machine q: the gears 5..q (q prime)" (L26-27).
- [3.a.2] Window of q: "the columns n with q < 6n - 1 and 6n + 1 <= q^2, i.e. n from (q + 7)/6 to (q^2 - 1)/6, about q^2/6 columns" (L27-28).
- [3.a.3] Strike and twin slot: "gear g strikes column n when g | 6n - 1 or g | 6n + 1. Twin slot of machine q: a column of the window that no gear of the machine strikes" (L29-30).
- [3.a.4] Fields by the explorer's ids: "`multiples` (row g marks every multiple of g), `squares` (row g marks g^2), `products:j` (members with exactly j prime factors, marked in the row of each factor), `higher:g` (composite members whose smallest gear factor is g), `lower:g` (composite members whose largest gear factor is g)" (L31-34).
- [3.a.5] Painted set: "The painted set of the window is the union of the `multiples` rows; `squares`, `products:j`, `higher:g`, `lower:g` are relabellings of that paint by the shape of the member" (L34-36).
- [3.a.6] Record F(q): "the longest run the machine q can paint anywhere in its period" (L132-133).
- [3.a.7] Holes: "holes of the old machine filled by the new gear's teeth" (L134); "the holes of machine q (its twin candidates)" (L143).
- [3.a.8] MaxGapHyp and CoveringHyp: "`MaxGapHyp` ... 'the longest run of struck columns anywhere in the pattern of the gears 5..q is shorter than the window' ... `CoveringHyp` ... 'no choice of two classes per gear covers the window'" (L109-112).
- [3.a.9] Base, top band, h_B(L): "Split the gears into a base 5..B, whose pattern is held exactly, and a top band (B, q]. Let h_B(L) be the least number of base holes in any window of length L (from one base period)" (L166-168).
- [3.a.10] Residue-collapse census: C_{q'}(L) "the number ... of covered windows of length L of machine q'" (L209); "W_1 the number of windows of q with exactly one hole, N_alt the number whose holes form two interleaved sub-progressions of difference q' at offset 3^{-1} mod q'" (L220-221); alternating window (L222).
- [3.a.11] Twisted machine T and F_T: "along each class c the machine q appears as one two-class pattern T (the twisted machine, same gears, tooth distances (3q')^{-1} mod g) translated by c times q'^{-1} mod the period" (L238-240); "F_T the record of the twisted machine" (L244-245).
- [3.a.12] T(q) and N: "T(q) for the number of twin slots of machine q (twin pairs with lower member in (q, q^2])"; "N the number of twin pairs with lower member in (q^2, q'^2]" (L273-278).
- [3.a.13] Twin stretch: "the stretch of the twin centre s = q + 1: columns 6c^2 + j, |j| <= 2c - 1, members s^2 + 6j -+ 1, 4c - 1 columns at height s^2" (L298-299).
- [3.a.14] Base-open, plugged: "Fix a base level B (here B = floor(sqrt(2s))). A column is base-open when both members are B-rough"; "base-open = twins + plugged, plugged = columns with a P_2 or P_3 member and a B-rough partner" (L304-309). Plug: "a pair (h p, h p -+ 2) with h p a product of two primes above B and the partner B-rough" (L318-319).
- [3.a.15] Region lemma: "The region lemma (a rung exists) is: the plugs do not exhaust the base-open columns" (L311); in field terms L329-331.
- [3.a.16] Goldbach form of a two-prime member: "A member of the stretch that is a product of two primes h <= p equals m^2 - d^2 with m = (h + p)/2 and d = (p - h)/2: it is a Goldbach partition of the even number 2m" (L337-338).
- [3.a.17] share(B): "share(B) = 1 - T/U(B) ~ 1 - 0.79 ln^2 B / ln^2 s" (L376); U(B) the base-open columns (L373-374, L384).
- [3.a.18] G_k: "G_k(B) is the longest window of machine B with at most k holes" (L411-412); "G_0 = F(q); G_1 the largest run-hole-run" (L537).
- [3.a.19] (U'): "every window of (q'^2 - q')/6 columns of machine q holds more than 2 ceil(q'/6) holes ==> E4(q') ==> the window statement for q'" (L460-461); h_q(L) "the least number of holes of machine q in ANY window of length L over its whole period" (L457).
- [3.a.20] Alignable chain: "every maximal chain of consecutive holes of machine q that all lie in the two tooth classes of q'" (L527-528).
- [3.a.21] S_t(q): "the longest stretch of machine q whose interior consecutive hole gaps are all at least t" (L575); t* = ceil((q'-1)/3) (L576).

### b. EXACT LAWS

- [3.b.1] Lemma A "A twin slot of machine q is a twin prime pair": PROVED, kernel `prime_of_unstruck_member`, `window_twin_of_maxGap` (proofs/LadderMaxGap.lean, LadderCovering.lean) (L38-45).
- [3.b.2] Lemma B (widening rule): PROVED, kernel proofs/LadderWidening.lean `widening`, `twin_slot_persists` (L47-55); consequence "A twin slot of machine q is a twin slot of every larger machine" (L57).
- [3.b.3] Lemma C1 (multiples): "In every run of g consecutive columns, row g marks exactly two columns ... and it never marks two adjacent columns"; kernel `two_strike_classes` (proofs/TwinLadder.lean), `struck_classes` (LadderCovering.lean) (L63-68).
- [3.b.4] Lemma C2 (squares): "Row g marks the column of g^2 exactly once in the window, at n = (g^2 - 1)/6" (L70-72). PROVED (elementary) (L61, L508).
- [3.b.5] Lemma C3 (products): "g^2 <= g r <= r^2: the product of an odd pair strikes between the squares of the pair"; j >= 3 factors "adds no new paint" (L74-78). PROVED (elementary).
- [3.b.6] Lemma C4 (higher and lower): "Their unions over g are each the whole painted set. They add no paint" (L80-83). PROVED (elementary).
- [3.b.7] Lemma C5 (no blind gears): "Every gear g >= 5 acts on the window"; kernel `invSix_spec` (L85-86).
- [3.b.8] Lemma D1 (no blocking cycle): "each period contains exactly prod_{g in G} (g - 2) unstruck columns, at least one"; PROVED (CRT); kernel `window_realises_shift` (proofs/RigidShift.lean) "for the phase statement" (L90-96, L509).
- [3.b.9] Lemma E "the window is never painted over": LEMMA (L104-107, L520). "Measured: E holds for every prime q up to 10^8 by the twin-gap tables (largest maximal twin gap 35,640 near 7 x 10^16 against a window of q^2/6 columns), and the stronger MaxGapHyp holds with the machine's exact record F(q) = 34, 88, 91, 103, 118, 145, 160, 179, 213 at q = 23..67 against windows of 84..737 columns" (L113-116).
- [3.b.10] E1 (one row): PROVED, kernel `no_adjacent` (L120-121, L510).
- [3.b.11] E2 (two rows): "the longest run both rows together can paint is exactly 4 if {g, h} = {5, 7}, 3 if exactly one of g, h is 5 or 7, and 2 otherwise"; "PROVED (exact by exhaustion for all 300 pairs of gears up to 101 ...; kernel entry to add)" (L122-131); later "PROVED (kernel `five_consecutive`, `four_consecutive`)" (L484-485, L511).
- [3.b.12] E3: "F(q') <= (h + 1) F(q) + h, with h <= 2 ceil(F(q')/q') and the h teeth at mutual distances 0 or +-3^{-1} modulo q'": PROVED (elementary) (L132-137); "PROVED (2026-09-20)" (L512). Measured exact scans 5..23 (L137-139).
- [3.b.13] E4 "F(q) < (q^2 - q)/6 for every prime q": LEMMA, "This is `MaxGapHyp`" (L142-143). Measured "F = 1, 4, 6, 10, 17, 24, 33, 42, 57 (run convention, q = 5..31), then 88, 91, 103, 118, 145, 160, 179, 213 (gap convention, q = 37..67), about 0.17 q ln^2 q" (L145-147).
- [3.b.14] Self-similarity "(exact)": "`higher:g` ... is exactly g times the set of numbers in [g, q^2/g] coprime to 6 and to every gear below g" (L158-161).
- [3.b.15] Thin-band bound: "F(q) <= max{ L : 2 sum_{B < g <= q} ceil(L/g) >= h_B(L) }", "PROVED from the shapes" (L166-171); kernel `thin_band` (E4e) (L484, L516). Evaluated: "base 17, top {19}: F(19) <= 42 (true 24), and 42 < 57 ...; base 23, top {29}: F(29) <= 89 (true 42), 89 < 135" (L173-175).
- [3.b.16] "F({5,7,g}) = 6 for every g" (L195).
- [3.b.17] Residue-collapse census: "the number of translates in which q' paints every hole of W is exactly: q' if W has no hole; 2 if all holes of W are congruent mod q'; 1 if the holes occupy exactly two residues at difference +-3^{-1} mod q'; 0 otherwise" (L206-208); "F(q') = max{ L : C_{q'}(L) > 0 }" (L211); "Verified exactly ... at q = 11 -> 13 and 13 -> 17 for L = 6..20" (L213-214).
- [3.b.18] "C_{q'}(L) = 2 W_1(q, L) + N_alt(q, q', L) (L > F(q))"; "F(q') = max(G_1(q), largest alternating window)" (L218-222).
- [3.b.19] Twisted translates: "A covered window of q' of length L is therefore: T fully painted on about L/q' consecutive terms at q' - 2 of q' translates, the translates forming an arithmetic progression of shifts with difference q'^{-1} (exact, by CRT)" (L240-242).
- [3.b.20] E4f: "Each non-tooth class alone gives F(q') <= q' (F_T(q; q') + 1)", "Proved consequence" (L244); "PROVED (2026-09-20)" (L517). Measured "F_T = 3, 7, 10, 16, 28 against F(q) = 4, 6, 10, 17, 24 for q = 7..19" (L245-246).
- [3.b.21] "The shifts are equidistributed modulo every gear (as c runs over q' consecutive values, c q'^{-1} mod g covers each residue floor(q'/g) or ceil(q'/g) times)" (L247-249).
- [3.b.22] Lemma E5 (origin square lemma): "PROVED, elementary" (L264); "The new gear q' therefore fills at most ONE hole of machine q inside the window of q', and that hole was never a twin slot. Verified for all 75 consecutive prime pairs to q' = 400 ...: 0 violations, 26 square columns present, no other extra hole" (L268-271); standing "PROVED (elementary; kernel entry to add)" (L518).
- [3.b.23] Window count law "(exact)": "T(q') = T(q) - [q' + 2 prime] + N(q^2, q'^2]" (L273-276).
- [3.b.24] "the window statement fails at q' only if T(q) <= 1 and N(q^2, q'^2] = 0 ... a twin-free interval (q_0^2, q'^2] at least 4 q_0 (T(q_0) - 1) long past the last healthy window" (L283-285).
- [3.b.25] Base and plugs "(exact)": "base-open = twins + plugged" (L304-309). Measured, twin centres 102..2970: "plugged share 0.63, 0.72, 0.71, 0.73, 0.76, 0.70, 0.76, 0.71, 0.76, 0.75, 0.77, 0.81, 0.77 - rising slowly; plug members almost all P_2 (P_3 a few percent), never P_4" (L311-314).
- [3.b.26] "the products field lands h p at one column between h^2 and p^2 (the owner's law)" (L319-320).
- [3.b.27] Goldbach identity "(exact)": "Verified on all 54,027 two-prime members of the stretches of the 74 twin centres in [102, 3000] ..., 0 violations" (L337-342).
- [3.b.28] Top band: "The two-prime members with m = s are exactly the partitions 2s = (s - d) + (s + d) with 1 <= d < sqrt(2s) ... Verified exactly at every one of the 74 twin centres: the set of such members equals the set of such partitions, 0 violations; per centre 2 to 4 short partitions of 2s and 0 to 2 of 2s + 2" (L344-352).
- [3.b.29] Level law: "share(B) = 1 - T/U(B) ~ 1 - 0.79 ln^2 B / ln^2 s, verified (..., three twin centres near 1300-3000): B = s^0.234: measured 0.94-0.95, law 0.96; s^0.5: 0.78-0.80, law 0.80; s^0.8: 0.46-0.56, law 0.49-0.51" (L376-380).
- [3.b.30] "U >= k whenever G_{k-1}(B) < 4c - 1" stated as exact (L409-412).
- [3.b.31] G_k law: "Measured on the machines 5..23, G_k grows linearly in k at the mean hole spacing (slope 4-5 at q = 19, mean spacing 4.27): G_k(B) ~ F(B) + k x ln^2 B / 2.5" (L413-414). MEASURED.
- [3.b.32] Statement (a) measured, machines 11..23: "At L = B^2: 0.92, 0.88, 0.89, 0.88, 0.87 ... At L = B^2/3 ...: 0.86, 0.72, 0.72, 0.71, 0.69 ... At L = B^2/6 (the E4 scale): 0.57, 0.60, 0.64, 0.50, 0.43 in ratio, but 4, 5, 8, 7, 8 in holes against means 7, 8, 13, 14, 19" (L429-434).
- [3.b.33] (U') chain from kernel `thin_band`: "(U') ... ==> E4(q') ==> the window statement for q'" (L453-461); "Verified at every computable consecutive pair ...: F(19) <= 42 < 57, F(23) <= 57 < 84, F(29) <= 89 < 135 (true records 24, 33, 42)" (L464-466).
- [3.b.34] "The record alone gives h_q(L) >= L/(F(q)+1)" (L469).
- [3.b.35] Kernel status, proofs/LadderFields.lean: "`StrikesBy p n`; `no_adjacent` (E1); `strike_distance`, `strike_distance_ge` (E4c ...); `class_count`, `gear_count`, `gear_count_prime` ...; `holes_in_covered_run` (E3' upper half ...); `thin_band` (E4e); `five_consecutive`, `four_consecutive` (E2, with the {5, 7} exception). 0 sorries; axioms propext, Classical.choice, Quot.sound" (L480-485); proofs/LadderWidening.lean: "`widening`, `twin_column_strikers`, `twin_slot_persists` ... `struck_periodic`, `tooth_of_class`, `align_single_hole`, `not_maxGapBelow_of_single_hole`" (L486-488); "Every proved line of this draft is now kernel-checked; the only lemma outside the kernel is E4" (L489-490).
- [3.b.36] Theorem "(conditional on Lemma E)": "For every prime q >= 5 the window of q holds a twin prime pair; hence there are twin primes above every bound"; kernel `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp` "give this from the stronger form E4" (L494-500).
- [3.b.37] Three gears "(exact, first eight gears): 6 with both 5 and 7; 5 with one of them and two gears of tooth distance 4 (11, 13); 4 with one of them and gears of distance 6 or more; 3 with neither" (L522-524); "Initial segments 5..p (run convention): 1, 4, 6, 10, 17, 24, 33 for p = 5, 7, 11, 13, 17, 19, 23" (L525).
- [3.b.38] Exact recursion for the record: "F(q') is the larger of F(q) and, over every maximal chain of consecutive holes of machine q that all lie in the two tooth classes of q', the span from the hole before the chain to the hole after it, less one"; "verified for every step 7..23 over the joint period" (L526-529); restated L544-546 "verified at all six steps".
- [3.b.39] Sandwich E3': "G_1(q) <= F(q') <= G_k(q), k = 2 ceil(F(q')/q')", PROVED (kernel: upper `holes_in_covered_run`, lower `align_single_hole`) (L513, L536-540). "Exact at every step 7..23: G_1 = 3, 6, 10, 15, 24, 30 against F(q') = 4, 6, 10, 17, 24, 33, with equality at 11, 13, 19" (L542-543).
- [3.b.40] E4c: "in a window fully painted by machine q', every interior gap between consecutive holes of machine q is at least (q'-1)/3, every interior run of machine q is at least (q'-4)/3 long, and the holes inside number at most 3L/(q'-1) + 1"; PROVED (kernel `strike_distance`, `strike_distance_ge`) (L514, L558-564).
- [3.b.41] E4d: "F(q') <= S_t*(q) with t* = ceil((q'-1)/3)", "PROVED (2026-09-20)" (L515, L575-576). Measured: "S_t*(q) = 5, 7, 19, 22, 33, 37 against windows 7, 18, 26, 45, 57, 84 (ratios 0.71, 0.39, 0.73, 0.49, 0.58, 0.44)" (L577-578).
- [3.b.42] E4 with its number: "S_ceil((q'-1)/3)(q) < (q'^2 - q')/6 for every pair of consecutive primes q < q' >= 7": LEMMA (L519, L582).

### c. UNEXPLAINED REGULARITIES

- [3.c.1] "from 17 on the record is assembled from several medium runs, not from the old record extended" (L139-140); exact scans 5..23.
- [3.c.2] F(q) "about 0.17 q ln^2 q, against a window of q^2/6; the ratio falls as 1/q" (L147); measured q = 5..67.
- [3.c.3] "F_T = 3, 7, 10, 16, 28 against F(q) = 4, 6, 10, 17, 24 for q = 7..19 - the twisted record is the ordinary record's size" (L245-246).
- [3.c.4] "the partition count of 2s carries the factorisation of s through its singular series ..., while the twin count of the stretch carries none ...: the plugs know the arithmetic of s, the survivors do not" (L360-363).
- [3.c.5] "G_k grows linearly in k at the mean hole spacing (slope 4-5 at q = 19, mean spacing 4.27)" (L413-414); measured on machines 5..23, no mechanism ("If that law held as a theorem", L414).
- [3.c.6] Worst window against the mean: "At L = B^2: 0.92, 0.88, 0.89, 0.88, 0.87 - the worst window holds seven eighths of the mean, stable in B" (L430-431); "the worst window at the E4 scale keeps a nearly flat handful of holes while the mean grows" (L434-435).
- [3.c.7] "Measured to q = 23 the worst window at scale q^2/6 holds 4 to 8 holes against the needed 2 ceil(q'/6) = 4 to 10 - the margin is real but thin at these sizes" (L472-474).
- [3.c.8] "aligned consecutive pairs are 0.1 to 0.3 percent of the holes at q' = 13..23, three to five times rarer than independence would give; chains of at most 3 holes" (L532-534).
- [3.c.9] Sandwich "with equality at 11, 13, 19 - the next record is often just the largest run-hole-run of the current machine" (L543-544).
- [3.c.10] "The S_t table falls fast to t about 6 and then sits on a plateau near F(q) plus one or two isolated flanks" (L578-580).
- [3.c.11] "the record of a small set is a function of the multiset of tooth distances" (L524); stated from the exact three-gear values, first eight gears.

### d. OWNER'S WORDS

- [3.d.1] L3-6: "Owner's direction (2026-09-20): the machine always produces twin slots; no future state can prevent them, because every field of residues has a fixed shape and phase that can never enter a permanent covering state, and no set of gears creates a cycle that always blocks. Write the proof as if these facts hold, as a draft hypothesis, then solidify each lemma one at a time." Followed through: this draft (L8-11). What happened, part by part: "'No future state can prevent them' is this lemma, and it is exact" (Lemma B, L59); "no set of gears blocks every column" proved as D1 (L90-93), then "D1 alone does not give a twin slot in the window. This is the exact point where the draft needs its one open lemma" (L101-102); end state "the only lemma outside the kernel is E4" (L490).
- [3.d.2] L118: "Sub-lemmas proposed for E, one field at a time (the owner's programme)". Followed through: E1, E2, E3 proved; E4 LEMMA (L120-147).
- [3.d.3] L153: heading "The numerator from the shapes (owner's direction, 2026-09-20 16:30)", with L155-156: "The stretch is built from the rows, whose shapes we know; this section derives what can be derived from the shapes alone, verifying only endpoints by table." Followed through: self-similarity, thin-band bound. Outcome (L194-198): "Given: the two-row and three-row records by position analysis ...; the thin-band bound and with it the window statement for machines 19 and 29 without any table of the machine itself. Not given: any bound on the record that does not charge the new gears' overlap at its worst case."
- [3.d.4] L258: heading "The structure at the origin: squares are the only new kills (owner's 'find the structure', 2026-09-20 19:20)". Followed through: Lemma E5 and the window count law (L264-285). Outcome (L293-294): "The lemma left is N(q^2, q'^2] >= 1 for every consecutive pair, or the weaker 'T never descends to 0', which is the same lemma in walk form."
- [3.d.5] L319-320: "the products field lands h p at one column between h^2 and p^2 (the owner's law)". Used as Lemma C3 (L74-76) and in the plug definition (L318-320).
- [3.d.6] L448-452: heading "The whole-range form (owner's direction, 2026-09-20 22:10)"; "the owner's instinct to use the whole period is right in this form". Followed through: (U') (L460-461), verified for machines 19, 23, 29 (L464-467). Outcome (L469-476): "The record alone gives h_q(L) >= L/(F(q)+1) ~ q/ln^2 q holes in a window of q^2/6, short of q/3 by ln^2 q/3 ... This is the sharpest whole-range form on record: it removes the window from the hypothesis and leaves a statement about how the machine's long gaps space themselves over its period."

### e. CLOSINGS

- [3.e.1] L98-102, D1's reach: "The unstruck columns that D1 guarantees may all lie outside the window. So D1 alone does not give a twin slot in the window." Reason written: "The window of q has about q^2/6 columns, while the period of the machine q is the product of its gears, larger than e^{q/2}." No refuting instance and no outside label; none of (i)-(v) fits exactly (an argued limit of reach).
- [3.e.2] L140-141, E3 inequality: "The inequality alone allows F to triple per gear; E4 needs the spacing structure of the old machine's holes." Argued limit; no instance quoted.
- [3.e.3] L163-164, self-similarity: "the count of holes of machine q is the Buchstab identity read column by column. This is the shape calculation of the painted set; it is exact and it is the sieve's identity, no more and no less." Class (iii).
- [3.e.4] L175-178, thin band two gears thick: "the bound is 143 for q = 23 (true 33, window 84) and above 160 for q = 31 (true 57): useless. The bound is exactly the upper half of the sandwich (E3') ... and it is the union bound on the band." Class (i) (the numbers quoted), with a label ("union bound").
- [3.e.5] L186-192: "So every bound the row shapes give on their own charges the overlap at its worst case, and the worst case is the statement to be excluded. The alternation attempt reduces to the same point ... but not their joint residues modulo a gear that is not in the machine." Argued; no refuting instance.
- [3.e.6] L198-200: "the direct counting form of it (the number of covering phase vectors is at most P (1 - d)^L) was tried in docs/covering-bound-route.md and refuted." Closed by citation to another document; the refuting instance is not quoted here.
- [3.e.7] L230-233: "The attempt to bound an alternating window through the smallest gear fails because the holes in a class of q' need not be consecutive terms of the progression (a gap that is a multiple of q' is allowed), so gear 5's free arcs along the progression bound nothing." Argued from the construction; no instance quoted.
- [3.e.8] L245-247, twisted bound: "so the bound is 44, 104, 187, 323, 667 against windows 18, 26, 45, 57, 84: q' times too weak." Class (i).
- [3.e.9] L252-256: "The coupling is the whole content of E4, exactly as the overlap statement in 5a and the alternating window in 5b: three coordinate systems, one fact. The row shapes fix every individual constraint exactly; they do not fix the simultaneous one." Class (iii) ("this is E4", no refuting instance).
- [3.e.10] L287-294: "the window count law is the ladder's region statement written as a conservation law for slots ... The lemma left is N(q^2, q'^2] >= 1 for every consecutive pair". Class (iii) (restated as RegionHyp).
- [3.e.11] L321-327: "the number of base-open columns is bounded BELOW only by a lower-bound sieve, which exists in a stretch of length 4s only for levels below (4s)^{1/4.27}, far below sqrt(2s). This is exactly Chen's switching frame, and it is why Chen's theorem holds on the whole line and not in a stretch". Class (iii).
- [3.e.12] L331-333: "The lemma is a comparison of two counts that the shapes define exactly; the count of plugs is accessible, the count of base-open columns in a stretch is the sifted-set lower bound that the whole record turns on." Class (iv).
- [3.e.13] L382-402, level analysis: "So the two requirements never hold at the same level: the comparison has no admissible B ... It is Chen's switching frame with the interval too short, quantified". Reasons written: "the dimension-2 sifting limit", "the limit is intrinsic (Selberg's examples)", "Bombieri-Vinogradov range", "Elliott-Halberstam-type level". Class (iii).
- [3.e.14] L422-427: "Both are statements about one sifted set at one scale, and neither follows from the rows' individual shapes. Known in the direction of (a): for one class per prime Montgomery-Vaughan (1986) ... controls almost every window but not the worst window; the two-class analogue would say the same." Class (iii).
- [3.e.15] L439-442: "The one lemma has been carried through four exact forms (sparse stretch, alternating window, twisted translates, base-open against plugs) and its obstruction has been located in each: the joint alignment of a sifted set at the scale of its own square." Class (iii).
- [3.e.16] L450-451, the whole period read directly: "Beyond q^2/6 an unstruck column of machine q is a twin candidate, not a twin (its members exceed q^2 and may have prime factors above q); the window is where the machine's verdict is final." Argued from the construction; the idea is then kept in the form (U').
- [3.e.17] L549-552: "Iterating the worst case per gear (each gear removes at most 2 ceil(L/g) holes) is the union bound and loses, because new paint lands mostly on painted columns." Class (iii) (label "union bound") with a one-line reason.
- [3.e.18] L571: "The counting form of it is a sifted-set lower bound". Class (iv).
- [3.e.19] L590-596, section 8: "The record F(q) is the two-class Jacobsthal-type function of the twin sieve. Its free-class relative (... OEIS A072753) is bounded above only by sieve methods ... and the one-class Jacobsthal function only by Iwaniec's exponent 2 with an uncomputed constant ... So E4 asks for an exponent-2 bound with the constant 1/6 for the actual pattern - a bound no sieve gives." Class (iii).

### f. LOOSE ENDS

- [3.f.1] E5 standing (L518): "PROVED (elementary; kernel entry to add)". L489-490 says "Every proved line of this draft is now kernel-checked" (dated 18:20, before section 5e at 19:20) and L439 says "Every proved line of the draft is in the kernel"; no kernel name for E5 or the window count law appears in the document.
- [3.f.2] E3 (L512), E4d (L515), E4f (L517): standing "PROVED (2026-09-20)" with no kernel name given.
- [3.f.3] L365-368: "Relationship to establish (the lemma, third field form). For every twin centre s and B = floor(sqrt(2s)): the number of Goldbach partitions (h, p) ... plus the three-prime plugs, is smaller than the number of base-open columns." Not established in the document.
- [3.f.4] L400-402: "the twin conjecture would follow from a lower bound for U(sqrt(2s)) that beats 1.98 s/(0.79 ln^2 s) x (1 - 1/1.02) - a non-sieve lower bound for pairs of numbers both prime-or-P_2 in the stretch - together with an EH-level bound for the plugs." Nothing later.
- [3.f.5] L414-416: "If that law held as a theorem up to k ~ B^2 / ln^2 B, it would give U >= (B^2/3 - F(B)) x 2.5 / ln^2 B ~ 6.6 s / ln^2 s". The G_k law is measured on machines 5..23 only; nothing later proves or extends it.
- [3.f.6] L444-446: "What would finish the proof is either a lower bound for the holes of machine B in every window of length B^2/3 proportional to the mean, or a direct argument for a hole in the window of length B^2/6 - the same statement at two strengths."
- [3.f.7] L470-476: "(U') is therefore the statement that record-sized gaps do not cluster ... leaves a statement about how the machine's long gaps space themselves over its period." Left as stated.
- [3.f.8] L571-573: "the field form asks why the small gaps 1, 2, 3, 5 of machine q - the most common gaps it has - can never all be absent from a stretch of q'^2/6 columns." Left as a question.
- [3.f.9] L586-588: "The data instrument is the fields explorer and `rigid_record_bisect.py`; the exact rule is W88's loaded record rule. What must not enter: any count of columns, density or sieve bound - E4 is to be proved from the shapes and phases alone." No use of either instrument is reported after this line.
- [3.f.10] L596-598: "The draft's wager is that the shapes and phases of the actual pattern (not free classes) carry it; E2 and E3 are the places to test that wager, exactly, one gear at a time."
- [3.f.11] L531-534: "the record is decided by the hole-gap spectrum of machine q at two specific gap values and by the runs flanking those gaps ... the hole-gap spectrum is the project's wheel gap census (docs/novel, W11, W22-W26, W45)". No further step from the census to E4 in this document.

### g. CONSTRUCTION ARGUMENTS

- [3.g.1] Plain words (L16-22): "Below the square of a gear, the only columns it can strike are ones a smaller gear already struck, or its own home column. So once a column has survived every gear below the square root of its members, it is a twin pair and stays one forever: later gears widen the machine but cannot reach back." Stops at L19-22: "The whole proof therefore rests on one thing: the gears up to q, with the phases they actually have, never paint every column of the window between q and q^2 ... the lemma to establish is that those paintings never close the window."
- [3.g.2] Lemma A (L42-44): "If m were composite, its least prime factor f would satisfy f^2 <= m <= q^2, so f <= q ... then f is a gear of the machine dividing m, so the column is struck." Completed (kernel).
- [3.g.3] Lemma B (L49-59): "If g strikes column n, then either 6n - 1 = g or 6n + 1 = g (the gear's home column), or a gear h < g already strikes column n"; "no gear added later can strike it". Completed (kernel).
- [3.g.4] Lemma C1 (L63-65): "it never marks two adjacent columns: adjacency would need 3^{-1} = +-1 mod g, i.e. g | 2 or g | 4". Completed.
- [3.g.5] Lemma D1 (L90-94): "no set of gears blocks every column, and no joint period is congruent to 0 mod 2 or mod 3: the only gears whose period aligns with the column lattice are 2 and 3, which are not gears." Stops at L98-102: "D1 says a covering state is never permanent ... The unstruck columns that D1 guarantees may all lie outside the window. So D1 alone does not give a twin slot in the window. This is the exact point where the draft needs its one open lemma."
- [3.g.6] E2 (L123-130): "A run of 4 needs the two gears' tooth pairs interleaved as {n, n+2} and {n+1, n+3}, so both distances are 2 ... a run of 5 or more would need a gear to paint 3 columns within 5, impossible below its period". Completed.
- [3.g.7] E3 (L133-136): "A record run of machine q' consists of runs of machine q joined at columns painted only by q' (holes of the old machine filled by the new gear's teeth)". Stops at L140-141: "The inequality alone allows F to triple per gear; E4 needs the spacing structure of the old machine's holes."
- [3.g.8] E4 as a chain statement (L143-145): "the gear q' can join old runs only at holes spaced 0 or +-3^{-1} mod q' apart; E4 says no chain of such joins reaches the window's length." Stops there (LEMMA).
- [3.g.9] Thin band (L168-169): "A covered stretch of length L must have every base hole inside it painted by a top gear, and a top gear g paints at most 2 ceil(L/g) columns of the stretch." Stops at L180-187: "The bound charges every tooth of a top gear as a hit on a base hole ... The bound is tight only if the holes of the base inside the stretch all sit in the two classes of the new gear - which is the alternation law of E4c, i.e. a covered window. So every bound the row shapes give on their own charges the overlap at its worst case, and the worst case is the statement to be excluded."
- [3.g.10] Residue collapse (L204-208, L226-230): "nothing about q' enters except its teeth, and everything else is a census of machine q's windows by the residues of their holes. Each row of machine q constrains those residues not at all (a row leaves g - 2 free classes whose differences cover every residue), so the alternating windows are governed by the joint pattern only." Stops at L230-233: "the holes in a class of q' need not be consecutive terms of the progression ... so gear 5's free arcs along the progression bound nothing."
- [3.g.11] Twisted translates (L237-242): "Gear g strikes it iff k lies in two classes mod g at distance (3q')^{-1} mod g". Stops at L249-250: "which fixes how often each translate meets each tooth of each gear but not whether the runs coincide", and L255-256: "The row shapes fix every individual constraint exactly; they do not fix the simultaneous one."
- [3.g.12] Origin square lemma (L264-269, L278-283): "a product of two primes above q is at least q'^2, with equality only for q' x q' ... The new gear q' therefore fills at most ONE hole of machine q inside the window of q', and that hole was never a twin slot"; "the only slot a machine can lose is the pair (q', q'+2) at the bottom boundary, and every slot gained is a new twin at the top". Stops at L293-294: "The lemma left is N(q^2, q'^2] >= 1 for every consecutive pair, or the weaker 'T never descends to 0'".
- [3.g.13] Base and plugs (L304-307): "A base-open column is a twin unless a member is a product of primes above B - a P_2 = h p with B < h <= p, or a P_3 (no P_4 fits below (s+1)^2 with all factors above sqrt(2s))." Stops at L321-326: "the number of base-open columns is bounded BELOW only by a lower-bound sieve ... the plugs can be counted, the base cannot be bounded from below at the level where the plugs are few", and L396: "the comparison has no admissible B".
- [3.g.14] Goldbach face (L354-357): "each column is plugged by the partitions (h, p) whose product falls on it (and by three-prime products); the twins are the columns no partition reaches while both members stay rough." Stops at L365-368 ("Relationship to establish").
- [3.g.15] Base-open count as machine B at a generic phase (L406-408): "the stretch sits at height s^2 ~ B^4/4, far from machine B's origin, so no square-lemma simplification applies". Stops at L422-425: "Both are statements about one sifted set at one scale, and neither follows from the rows' individual shapes."
- [3.g.16] Whole range (L450-461): "Beyond q^2/6 an unstruck column of machine q is a twin candidate, not a twin ...; the window is where the machine's verdict is final"; "for consecutive primes q < q' the new band is one gear". Stops at L469-470: "The record alone gives h_q(L) >= L/(F(q)+1) ~ q/ln^2 q holes in a window of q^2/6, short of q/3 by ln^2 q/3."
- [3.g.17] Sandwich (L537-538): "A single hole can always be aligned with the next gear q', and q' fills at most 2 ceil(L/q') columns of any run of length L". Stops at L550-553: "is the union bound and loses, because new paint lands mostly on painted columns. So the lemma to establish is the OVERLAP statement: in every window of length q'^2/6, the teeth of the new gear q' cover fewer than all the holes left by 5..q."
- [3.g.18] E4c (L558-564): "the two gaps at which consecutive holes can both be filled by q' are {(q'+1)/3, (2q'-1)/3} or {(q'-1)/3, (2q'+1)/3}, up to multiples of q', and along a chain they alternate". Stops at L566-573 (E4 final form): "This is the lemma the field programme must now establish", and L582 (E4 with its number, LEMMA).
- [3.g.19] Theorem (L497-498): "By E the window has an unstruck column; by A its members are prime; by B nothing later changes that; the windows of the primes q are unbounded (Euclid)". Conditional on Lemma E (L494).

---

## 4. research/proof/field_to_range_2026-09-25.md (lines 1-696 read)

The document describes itself at L3: "This is a record of results only. It does not assess prospects. Nothing under C:/dev/primes was modified."

### a. OBJECTS

- [4.a.1] Copy and M: "Copy j = (30j−1, 30j+1), and M = M_q = q#/30" (L6).
- [4.a.2] Survivors: "S_q = {j : gcd(900j²−1, M) = 1}" (L7).
- [4.a.3] Upper set: "U_q = the primes in (q, isqrt(q#)], and g_max = max U_q" (L8).
- [4.a.4] Acting: "Gear g acts on copy j iff g² ≤ 30j+1" (L9).
- [4.a.5] Teeth: "a_g = 30⁻¹ mod g; t_g = 15⁻¹ = 2a_g mod g; σ_g = m_g = min(t_g, g−t_g)" (L10).
- [4.a.6] "P(j) = lpf(900j²−1)" (L11).
- [4.a.7] "T = the lower legs of revealed copies, i.e. p ≡ 29 (mod 30) with p and p+2 prime" (L12). (The symbol T is also used as T(s) in the height split, L548, and as the striker set T(s_i), L452.)
- [4.a.8] "U = the barrier's untruncated machine (same gears and classes, acting dropped)" (L13).
- [4.a.9] T-rule: "a composite has a prime factor at or below its square root. The range map (3.8) lists these as its consequences: acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime; below-square strikes are redundant" (L14).
- [4.a.10] Field-to-range dictionary: "Copy j is column 5j"; "Gear g ≥ 7 strikes copy j iff j ≡ ±a_g (mod g)"; "A column distance m = 5D becomes a copy distance D"; "Gear 5 is in the lower set and never strikes a copy" (L107-112).
- [4.a.11] Kernel definitions: "StrikesBy p n := p | 6n−1 ∨ p | 6n+1. TwinCentre s := 6 | s ∧ (s−1) and (s+1) are prime. Struck q n := ∃ p prime with 5 ≤ p ≤ q striking n. Gear q p := p is prime ∧ 5 ≤ p ≤ q" (L125); "Kill q u x := x ≡ ±u (mod q) and 4u < q" (L187); "Rung s s′ := TwinCentre s′ ∧ (s−1)² < s′−1 ∧ s′+1 < (s+1)²" (L205).
- [4.a.12] TB(q): "TB(q) ⇔ every j ∈ [1, M_q) has P(j) ≤ q or P(j)² ≤ 30j+1" (L240).
- [4.a.13] Striker set Str_{U_q}(j), ActStr, Home (L245, L297).
- [4.a.14] F_g (set): "F_g = {j : P(j) = g, j not a home copy of g}" (L259). The same symbol is a number at L355: "F_g = min(a_g, g−a_g) = (m·g ± 1)/30".
- [4.a.15] H_q: "H_q = ⌊(⌊√q#⌋+1)/30⌋" (L264).
- [4.a.16] V1 model: "legs 30j±1, gears U_q, cutoff H_q"; representative heights "h(r) = min{j ≡ r (mod M) : q′ | 900j²−1, q′² ≤ 30j+1}"; blame "b ≡ q′", conditions F1–F3 (L267-270). V2: "B = 30 + q#·t ..." (L272-274).
- [4.a.17] Range(q), C_q^act, C_q^free: "Range(q) ⇔ 0 ∉ C_q^act"; "some range survivor has both legs prime" (L307-309); free covers (L317-322).
- [4.a.18] R0, R = R(q; g_1), G_1, G_2, S_σ: "R(q; g_1) = max(R0, the spans of maximal chains of consecutive survivors in g_1's acting teeth)" (L333-335, table L338-344).
- [4.a.19] κ_g: "σ_g = (κ_g·g ± 1)/15, with κ = 1, 2, 4, 7 for g ≡ ±1, ±7, ±11, ±13 (mod 30)" (L377).
- [4.a.20] Comb count c_g(W) (L384); copy E2 record R(g,h) (L386).
- [4.a.21] Γ_q(k) and E_q: "E_q = {g ∈ (q, √q#] : σ_g ≤ Γ_q(4)}" (L393); values of Γ_q(3,4,5) (L410); "j*(S) = ((15S+1)²−1)/30" (L395).
- [4.a.22] Γ_k(i), D_g(i), Δ_k^±: "D_g(i) = max{k : g | Γ_k(i)}, with Γ_k(i) = gcd(30s_i+1, Δ_k⁺)·gcd(30s_i−1, Δ_k⁻) and Δ_k^± = gcd over m < k of P_m(15P_m ∓ 1)" (L444).
- [4.a.23] T(s_i), A(s_i): striker and acting-striker sets of consecutive survivors (L452-453).
- [4.a.24] Nodes: "V_q = T ∩ (q, q#−2]" (L484); "V_q = L_q ⊔ W_q, so Leaf(q) ⇔ L_q = W_q = ∅" (L507); Good(s), NS, NC, RANGE, Reach (L490-497). (The symbol L_q is also the lower gear set in "acting gears of L_q + U_q", L311, L315, L598, and a count "L_q = 0, 1, 3, 10, 26, 93", L35.)
- [4.a.25] M*_29: "With gears 7..29 plus every prime in (29, 29#) except 59 and 61, and acting dropped, the machine spares exactly copy 2" (L505).
- [4.a.26] E(k) and hper: "E(k) = 'no acting gear of G = 7..isqrt(q#) strikes k', and P = the product of G" (L539).
- [4.a.27] d*: "d* = min{d odd : gcd(225d²−1, M) = 1}" (L557).
- [4.a.28] c*: "c* = 10⁻¹ mod M" (L94); copy antipode "(M+1)/2 and its partner (M−1)/2" (L93).
- [4.a.29] Total blame map: "Which acting-based statement forbids a total blame map on the range?" (L636); "The blame b ≡ q′ is total and satisfies F1–F3" (L269).

### b. EXACT LAWS

Verification run (section 0; "Every check below had 0 failures unless a result says otherwise", L25):

- [4.b.1] Lean sources: "All 85 named theorems and defs were found in the cited files"; "0 `sorry` tokens in code in the 16 Ladder*/Mirror/Periodic/TwoTeeth/MergeLaw/AnchorChain files and the 7 Range*.lean files"; "The Lean was not rebuilt" (L28-30).
- [4.b.2] "Survivors: 4, 44, 494, 7424, 126224 at q = 7..19, and 2650724 at q = 23. Each equals prod(g−2) − 1" (L33); revealed copies "4, 19, 152, 1517, 19017 ... 298408"; "L_q = 0, 1, 3, 10, 26, 93 at q = 7..23" (L34-35).
- [4.b.3] "The survivor palindrome j ↔ M−j holds at q = 7..23" (L36).
- [4.b.4] "Revealed ⇔ P(j)² > 30j+1 holds for every j in [1, M). TB(q) is false at every q" (q = 7..19) (L39).
- [4.b.5] "The acting and acting-free patterns of all gears 7..isqrt(q#) differ exactly on the twin copies with 30j−1 ≤ isqrt(q#): 0, 1, 3, 10, 26 copies. No copy is acting-struck but acting-free unstruck" (L40); "Revealed under acting = both legs prime. The acting-dropped spared set = W_q"; "The acting-deleted survivors are exactly the survivors with a composite leg" (L41-42).
- [4.b.6] "E1 analogue: an upper gear that strikes consecutive survivors at gap d divides d(225d²−1)" (L45).
- [4.b.7] Run records over the whole range "identical with and without acting": one upper gear 0, 2, 2, 2, 2; two 0, 3, 4, 4, 4; three 0, 4, 5, 5, not run (q = 7..19) (L46-52); witnesses L54.
- [4.b.8] "Central survivor pairs: (2,5), (36,41), (498,503), (8506,8511), (161656,161667). Each central gap equals d* = 3, 5, 5, 5, 11" (L57).
- [4.b.9] "The three-term shared-striker law holds for every s in [1, M/2)" (L58). "V1: every class has a lap k with q' | 900j²−1 and q'² ≤ 30j+1. The maximum k is 6, 6, 12, 16, 16" (L59).
- [4.b.10] "Γ_2 law, parts (a) and (b), holds on every consecutive survivor pair. Doubled incidences: 2, 14, 214, 3282" (L62). "Lift law ...: 0 failures in 3388, 41800, 150200 and 632200 tests" (L63).
- [4.b.11] "Acting-dropped overlap, first differences": 29, 59, 179, 809 (L65-69).
- [4.b.12] "Tooth and κ law: 2259 primes 7..20000"; "15σ_g = g−1 holds at 275 gears, all ≡ 1 (mod 30)"; "Pair law: primes 7..400"; "Copy E2 formula R(g,h): 351 pairs of gears 7..113. Values: 2 in 276 pairs, 3 in 72, 4 in 3"; "Alternating covers mod 899: 29-first at 463, 31-first at 433"; "F_g law: 78495 primes 7..10⁶" (L72-77).
- [4.b.13] "C_7^free: the best cover over all 143 phases is 3 of 4"; "q = 11 phase c: the uncovered set is {2, 27}, and −kM ≡ c_g (mod g) for k = 22370436767022" (L80-81).
- [4.b.14] "(1197, 1213; 241): 1197 and 1213 are consecutive survivors at q = 107, 109, 113, 127, 131, 137 and 139 ... The legs are 35909 = 149·241, 35911 (prime), 36389 (prime) and 36391 = 151·241, with 241² = 58081" (L82-85).
- [4.b.15] Nodes at 29#: "6469692419, 6469692809 and 6469693079 are twin lower legs. There is no twin copy in (6469693079, 6469694039) and none in (6469694039, 6469694969)" (L88-90).
- [4.b.16] "The copy antipode (M+1)/2 and its partner (M−1)/2 have exactly one machine striker, 7, at every q = 7..113"; c* "revealed: 5 (q = 7) and 54 (q = 11); deleted: 901 ..., 11912 ..., 96997 ... and 743643" (L93-96).
- [4.b.17] "Copy M−1 is deleted by an acting upper gear at q = 11..23"; "There are 20 {59,61}-smooth numbers in (1, 29#]. The only pair at distance 2 is (59, 61)" (L99-100).

Inventory (section 1) with the status caveats "as the sources give them" (L114-121):

- [4.b.18] Status caveats: "E2 exact values: an elementary argument plus exhaustion over gears to 101. The kernel holds only five_consecutive and four_consecutive"; "Three-gear records: exhaustion over the first eight gears"; "E3′ exact recursion: the draft table marks it PROVED, but its text says 'verified 7..23'"; "E5: elementary, with no kernel entry"; "Residue collapse: exact by CRT; the census was verified at 11→13 and 13→17"; "AlmostAll and ShortInterval contain twin counts (flagged)"; "Excluded as single-machine certificates: mirror_exposed11/29, antipode_exposed11/29, periods_odd, LadderCertificate and LadderPratt" (L115-121).
- [4.b.19] G1 kernel (LadderWidening, LadderCovering, LadderDepth): widening_member, widening (Lemma B), twin_column_strikers, twin_slot_persists, prime_of_unstruck_member (Lemma A), leaf_is_sieve_data, each with its statement (L127-132).
- [4.b.20] G1 draft statements: E5 origin square lemma "(elementary; no kernel entry; verified for 75 consecutive pairs to q′ = 400)"; window conservation "T(q′) = T(q) − [q′+2 prime] + N(q², q′²]"; C2; C3; C4; self-similarity (L133-141).
- [4.b.21] G2 kernel: struck_periodic, tooth_of_class, align_single_hole, not_maxGapBelow_of_single_hole (LadderWidening); holes_in_covered_run, thin_band E4e (LadderFields); copy_phase, phase_bijective, hop_iter (AnchorChain); newgap_le, newgap_le_step (MergeLaw); exists_unstruck (LadderCovering) (L146-156).
- [4.b.22] G2 draft statements: E3, E3′, E4c, E4d, residue collapse, E4f (L159-164).
- [4.b.23] G3 kernel (LadderFields unless marked): no_adjacent E1, strike_two ("p strikes n and n+2 ⇒ p ∈ {5, 7}"), alternating_case, five_consecutive E2a, four_consecutive E2b, neighbour_of_hit (AnchorChain), class_count, gear_count (L169-176). Draft: E2 exact; three-gear records "6, 5, 4 or 3 by the tooth-distance multiset; F({5,7,g}) = 6" (L179-180).
- [4.b.24] G4: C1 and C5 (kernel struck_classes, invSix_spec); strike_distance, strike_distance_ge (LadderFields); TwoTeeth: kill_spacing, next_kill_of_lo / next_kill_of_hi, kill_period ("three consecutive kills span exactly q"), spacing_from_lo / spacing_from_hi, kills_gap_ge, fuel_span_cap, fuel_le; AnchorChain: teeth_eq_phase, chain_law ("a common phase exists ↔ y−x ∈ {0, ±d}"), no_two_up / no_two_down; MergeLaw: interior_gap_mod, floor_of_mod (L184-200).
- [4.b.25] G5 kernel files: LadderDichotomy (Good, NoConsecutiveLeaves, NoSingleRung, good_step, chainHyp_of_dichotomy, depthHyp_of_dichotomy, twins_unbounded_of_dichotomy, good_six); LadderDepth; LadderInfinite ("Depth.bound (s+1 ≤ 8^(2^k)) and infinite_iff_depthHyp"); LadderAlmostAll ("chainHyp_of_almostAll (a count hypothesis, flagged)"); LadderShortInterval; LadderProduct; LadderRegion (L205-211).
- [4.b.26] G6: D1 "(§4, CRT)"; Periodic: next_shift, op_shift, index_reduce, gap_mod; Mirror: mirror_gear, antipode_open, self_mirror_unique, even_card_involution, window_count_even, none_of_at_most_one; LadderEuclid: lower_member_rough, lower_member_rough_upto, upper_member_iff (L215-231).

Standing range forms (section 2):

- [4.b.27] G1.1 TB formula: "PROVED; 0 mismatches at q = 7..23; TB(q) false at q = 7..23"; two set forms; "Negation: some j ∈ [1, M) has P(j) > max(q, √(30j+1)). This holds exactly at the revealed range copies, so the negation is the range statement at q" (L239-243).
- [4.b.28] G1.2 Row 3: PROVED; q = 7..23: "A survivor j ∈ [1, M) is revealed ⇔ Str_{U_q}(j) ⊆ {30j±1}" (L244-246).
- [4.b.29] G1.3 Row 1, shadowing (W1): PROVED; tallies at q = 7..23 "home strikes 0, 2, 6, 21, 65, 266; shadowed strikes 0, 7, 92, 1173, 16238, 288945" (L247-249).
- [4.b.30] G1.4 Row 2: PROVED: "h² ≤ 30j+1 ⇔ h² ≤ L. At most one prime factor of L fails to act" (L250).
- [4.b.31] G1.5 Row 4, persistence (W2): "PROVED; 15 pairs in {7..23}" (L251).
- [4.b.32] G1.6 Row 6: "Survivors with 30j+1 ≤ q² are revealed (q = 7..23)" (no status word) (L252).
- [4.b.33] G1.7 Row 7, region law (W3): PROVED: "revealed ⇔ P(j)² > 30j+1"; "In the stratum 30j+1 ≤ q′², the only non-revealed survivor is j = (q′²−1)/30, when q′² ≡ 1 (mod 30) and q′²−2 is prime. Instances: j = 12 at q = 17 (361 = 19²) and j = 28 at q = 23 (841 = 29²)" (L253-255).
- [4.b.34] G1.8 Row 9, conservation on the range: PROVED: "Inside the old range, q′ strikes survivors of q only by acting, except at its home copy"; "At 23→29, R(29) ∩ [1, M_23) = R(23) \ {1}" (L256-258).
- [4.b.35] G1.9 Row 11: PROVED: "Non-revealed survivors = ⊔_{g∈U_q} F_g ... g acts on every member of F_g" (L259).
- [4.b.36] G1.10 Row 10: per-leg acting thresholds; "A two-factor leg g·r with g ≤ r is acted on only by g" (no status word) (L260-262).
- [4.b.37] G1.11 Row 12 (iii), strict form: "PROVED; q = 7..23": "For j > H_q ...: revealed ⇔ no U_q strike. At j = H_q the equivalence fails at q = 11 (j = 1) and q = 13 (j = 5)" (L263-265).
- [4.b.38] G1.12 Row 13, V1: "PROVED; exists for every q ≥ 7"; "The blame b ≡ q′ is total and satisfies F1–F3. Maximum laps: 6, 6, 12, 16, 16, 23 at q = 7..23" (L266-270).
- [4.b.39] G1.13 Row 14, repaired V2: PROVED; "Existence for every q ≥ 7 follows by Dirichlet" (L271-274).
- [4.b.40] G1.14 Row 15, repaired: PROVED: "TB(q) ⇔ no j ∈ [1, M) with 30j−1 > q has both legs prime" (L275-277).
- [4.b.41] G1.15 Row 16: "MEASURED, flagged": "Every leg shape (30j+a, 30j+b) with d ≤ 60 has a revealed survivor at q = 7, 11, 13" (L278).
- [4.b.42] G1 joint redundancy: "PROVED; holds in U": "S_q ∩ ⋃_{i≤k} Str(g_i) = S_q ∩ (⋃_{i≤k} ActStr(g_i) ∪ Home(g_1..g_k))"; "At most one non-acting striker per leg" (L295-300).
- [4.b.43] G2.1 Formula (1) and acting localisation (3): "PROVED; q = 7..23": "Range(q) ⇔ 0 ∉ C_q^act" (L306-309).
- [4.b.44] G2.2 Formula (2): PROVED: "the translate kM + [1, M−1] is fully deleted by acting gears of L_q + U_q ⇔ (−kM mod g)_g ∈ C_q^free. The map k ↦ (−kM mod g)_g is bijective mod prod(U_q)" (L310-313).
- [4.b.45] G2.3 Item (19), joint form: "PROVED; q = 7..23" (L314-316).
- [4.b.46] G2.4 Free covers: "C_7^free = ∅, by exhaustion of 143 phases"; "C_11^free = ∅, by exhaustive branch-and-bound and by HiGHS. The largest cover is 42 of 44 ... which leaves {2, 27} uncovered"; "Emptiness of C^free is sufficient for Range(q), not necessary" (L317-322).
- [4.b.47] G2.5: "Acting deletion persists upward by multiples of P. g_max² ≤ 30M at every q" (L323-325).
- [4.b.48] G2.6: "(4) is definitional. (11): the g / 2 / 1 / 0 translate classification. (13) is CRT. (12): the class distance is (15g)⁻¹ mod p (8184 tests at q = 13)" (L326-330).
- [4.b.49] G2.7 covered-run items: "(6) holes ≤ 2⌈L/g_1⌉ on a covered run: PROVED; counting, flagged. (7) R(q; g_1) = max(R0, ...): PROVED. (8), upper half, R ≤ G_{2⌈R/g_1⌉}: PROVED by the tooth count (counting, flagged). R ≤ G_2 is measured at q = 7..23. (10) S_σ ≥ R: PROVED"; table R0, R, longest run, G1, G2 at q = 7..23 (L331-344).
- [4.b.50] G2.8 E4c origin form: "PROVED where D < g": "g | s+s′, D ≡ ±t_g (mod g), D ≥ σ_g and g ≤ 30D+2. A same-leg pair forces g | D. There were 0 same-leg pairs at q = 11..23" (L346-349).
- [4.b.51] G2.9 Alternating tooth-class instances: MEASURED (q = 17 survivors 1735, 1736, 1737, 1741; q = 23 survivors 27322, 27326, 27327, 27330) (L350-353).
- [4.b.52] G2.10 Item (17): "PROVED; primes to 10⁶": "F_g = min(a_g, g−a_g) = (m·g ± 1)/30 ... 4F_g ≤ g ⇔ m ∈ {1, 7}" (L354-356).
- [4.b.53] G2.11 Item (16): "hop_iter applies on the range. newgap_le's hteeth survives restricting kap to acting strikes" (L357). G2.12 aligning instance at q = 7 (L358-360).
- [4.b.54] G3.1 Tooth law: "PROVED; 2259 gears to 20000" (L376-378).
- [4.b.55] G3.2 Pair law and cofactor law: PROVED: "For 0 < D < g: g strikes j and j+D ⇔ D ∈ {σ_g, g−σ_g} ... Both strikes act ⇔ h ≥ g. The gears at copy distance D ≤ 4 are {7, 11, 23, 29, 31, 59, 61}" (L379-383).
- [4.b.56] G3.3 Comb count: PROVED (L384).
- [4.b.57] G3.4 Copy E2 record: PROVED: "R(g,h) = 2 + [{g,h} ∩ {7, 29, 31} ≠ ∅] + [{g,h} ∈ {{7,11}, {7,23}, {29,31}}]. Checked on 946 pairs of gears 7..211"; triples "560 triples of gears 7..67 give record 3 in 165 triples, 4 in 218, 5 in 155 and 6 in 22" (L385-388).
- [4.b.58] G3.5 Alternating classes: PROVED: "Among gear pairs 7..211, only (29, 31) gives an alternating cover" (L389-391).
- [4.b.59] G3.6 Four-runs: PROVED (cases 1 and 2) (L392-394).
- [4.b.60] G3.7 Repaired (13): PROVED (L395-397).
- [4.b.61] G3.8 Revealed with and without acting: PROVED: "Without acting: revealed ⇔ both legs prime and both > √q#. The differences are 1, 3, 10, 26, 93, 332 at q = 11..29" (L398-401).
- [4.b.62] G3.9 Partial status: "The survivor form of five_consecutive is proved only where Γ_q(5) < q′ (q = 11, 13). The one-gear bound 'no 3 consecutive survivors' is proved only where Γ_q(3) < q′ (q = 11..23)" (L402-404).
- [4.b.63] G3.10 Capacity: "PROVED; counting, flagged" (L405).
- [4.b.64] G3.11 "Measured, identical with and without acting": two gears "3, 4, 4, 4, 4, 4 at q = 11..29"; one gear "2 at q = 11..29"; three gears "4, 5, 5, 6 at q = 11..19 (exhaustive); 6 at q = 23 (acting only)"; Γ_q(3,4,5); "No two-gear 5-run at q = 11..29" (L406-411).
- [4.b.65] G4.1 Centre law: PROVED (L429).
- [4.b.66] G4.2 Tooth sets: PROVED: "Teeth 1 apart occur only at g = 7, and 2 apart only at g = 29, 31. Survivors: 71569574 at q = 29 and 2075517674 at q = 31" (L430-434).
- [4.b.67] G4.3 Spacing, corrected: PROVED: "Any three g-struck copies span ≥ g. On the copy line, three consecutive teeth span exactly g" (L435-438).
- [4.b.68] G4.4 chain laws on the range (teeth_eq_phase, chain_law "apply verbatim with u = a_g and d = 2a_g") (L439). G4.5 Interior gaps: "PROVED by the direct residue argument" (L440-442).
- [4.b.69] G4.6 Γ_k formula: PROVED; "Γ_2 incidences: 0, 2, 14, 214, 3282, 49273 at q = 7..23; 954764 at q = 29; 17261126 at q = 31. Γ_3 = 0 at q = 7..31. Realised depth is 0 at q = 7 and 2 at q = 11..31" (L443-446).
- [4.b.70] G4.7 Bounds: PROVED: "D_g ≥ 2 ⇒ g ≤ 15F_1 + 1. D_g ≥ 3 ⇒ g ≤ min(F_2, (15F_1+1)/8). m_g ≤ (7g+1)/15" (L447-450).
- [4.b.71] G4.8 (16′): "(a)–(d) PROVED; (e) MEASURED": "(e) The unrestricted equality T∩T = A∩A holds at every i for q = 7..31" (L451-456).
- [4.b.72] G4.9 Onset: PROVED: "Acting on the first member of a chain gives acting on every later member. Coincidence holds above (15F_1+1)². There are 0 non-acting doubled pairs at q = 7..31 (measured)" (L457-460).
- [4.b.73] G4.10 "Mirror law and 'the only common centre is copy 0': PROVED" (L461).
- [4.b.74] G4.11 (14) lift law for the new gear q′: PROVED: "q′ doubles exactly one lift when 225G² ≡ 1 (mod q′), and two lifts when q′ | G" (L462-464).
- [4.b.75] G4.12 (15) doubled-pair decomposition: PROVED (L466-468).
- [4.b.76] G4.13 Per-gear minima: "MEASURED count": "every upper gear strikes a survivor at q = 11..23; the minima are 1, 5, 21, 76, 350" (L469).
- [4.b.77] G5.1 Node identity: "PROVED; elementwise at q = 7..29": "V_q = T ∩ (q, q#−2]" (L484).
- [4.b.78] G5.2 Transport: "PROVED / MEASURED": "With acting, overlap agreement holds at all 15 pairs a < t in {7..23}, and at 29→59 (6,155,196 = V_29 \ {59}). With acting dropped it fails at all 15 pairs" (L485-488).
- [4.b.79] G5.3 Lean scratch G5RangeAdj.lean / G5Range.lean "(0 sorries; propext, Classical.choice, Quot.sound)": "NS ⇒ all good ⇒ RANGE ⇒ twins unbounded; RANGE ⇔ all good ⇔ Reach from 29 is unbounded; NS ⇒ NC; leaf_iff_terminal; Reach is an initial segment; not_parent_unique; no_node_region_17" (L489-497).
- [4.b.80] G5.4 Reductions: "RANGE ⇔ V_s ≠ ∅ for every node s ⇔ there are no consecutive nodes a < t with V_a = {t} and V_t = ∅. NS ⇔ |V_s| ≥ 2 for every node s. The converses fail at the order level, by two hand instances" (L498-501).
- [4.b.81] G5.5 Row 8, corrected: MEASURED: "NS holds at all 6,155,198 nodes ≤ 29#−2" (L502-504).
- [4.b.82] G5.6 M*_29: PROVED (L505). G5.7 Split: PROVED (L506-508). G5.8 Product reading: PROVED (L509). G5.9 Region (Lean): "The copy form of RegionHyp fails between 17² and 19². A survivor of machine s with upper leg < (s+2)² is revealed. Flagged as a floor-window statement" (L510-512).
- [4.b.83] G5.10 Counts table: MEASURED |V|, |L|, |W| at q = 7..29; "|V_29| is odd" (L513-525).
- [4.b.84] G6.1 Repaired (4)(c): "PROVED; q = 7..23": "(c) E(k) ∧ ¬E(k+P) exactly when both legs are prime and 30k−1 ≤ isqrt(q#). So hper holds at q = 7 and fails at every q ≥ 11, first at copy 1. Revealed has no period" (L539-544).
- [4.b.85] G6.2 Three-term mirror striker law: "PROVED; q = 7..19 here"; "Height split: T(s)² + T(M−s)² = q# + 2" (L545-548).
- [4.b.86] G6.3 Range copies: PROVED: "Range(q) ⇔ some survivor in [1, M−1] is revealed" (L549-551).
- [4.b.87] G6.4 Lift law: PROVED: "g ∈ U strikes s + kM ⇔ k ≡ −s·M⁻¹ ± (q#)⁻¹ (mod g). g acts on s + kM ⇔ k ≥ 1 or g² ≤ 30s+1" (L552-554). G6.5 pointwise discrepancy "all in lift 0" (L555).
- [4.b.88] G6.6 Coincidence law: PROVED (L556). G6.7 Palindrome: PROVED: central gap = d* = 3, 5, 5, 5, 11, 11 at q = 7..23 (L557).
- [4.b.89] G6.8 Mirror pairs: PROVED: "Range(q) ⇔ some mirror pair of survivors is not doubly deleted" (L558-560). G6.9 Antipodes: PROVED (L561-563). G6.10 Involution lemma: PROVED: "Mirror non-invariance of 'revealed' is shown by instance at q = 11..23" (L564).
- [4.b.90] Section 3 status: "Every item above uses acting only through the T-rule or its listed consequences (acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime), or as a pointwise height inequality"; "No standing statement in any group forbids a total blame map"; "G1 row 12 (ii) and rows 4 and 9 do not use acting essentially" (L628-632).

### c. UNEXPLAINED REGULARITIES

- [4.c.1] Run records "identical with and without acting" (L46); G3.11 "Measured, identical with and without acting" (L406). (Repaired (13), L395-397, is a proved statement about the least number of covering gears with and without acting above j*(S); the measured identity of the records is listed separately.)
- [4.c.2] "No two-gear 5-run at q = 11..29" (L411); two-gear record 4 at q = 13..29 (L407). Open from q = 17 on (L647).
- [4.c.3] "R ≤ G_2 is measured at q = 7..23" (L334).
- [4.c.4] "There were 0 same-leg pairs at q = 11..23" (L349).
- [4.c.5] "Γ_3 = 0 at q = 7..31. Realised depth is 0 at q = 7 and 2 at q = 11..31" (L446).
- [4.c.6] "(e) The unrestricted equality T∩T = A∩A holds at every i for q = 7..31" (L456); it fails at q = 107..139 (L476).
- [4.c.7] "There are 0 non-acting doubled pairs at q = 7..31 (measured)" (L460).
- [4.c.8] "With raw strikes, every upper gear strikes a survivor at q = 11..23; the minima are 1, 5, 21, 76, 350" (L469).
- [4.c.9] "Copy M−1 is deleted by an acting upper gear at q = 11..23" (L99).
- [4.c.10] "Every leg shape (30j+a, 30j+b) with d ≤ 60 has a revealed survivor at q = 7, 11, 13" (L278), MEASURED, flagged.
- [4.c.11] "NS holds at all 6,155,198 nodes ≤ 29#−2" (L504).
- [4.c.12] "Across all s in [1, M/2) at q = 7..19, b(s) = b(M−s) occurs 0, 0, 0, 255 and 1982 times" (L575), listed "Unresolved".
- [4.c.13] V1 "Maximum laps: 6, 6, 12, 16, 16, 23 at q = 7..23" (L270).
- [4.c.14] "TB(q) false at q = 7..23" (L239), i.e. the range statement holds at every machine tested.

### d. OWNER'S WORDS

none. (The only mention of the owner is L465: "Tower flag, left to the owner: this reads the range of q′ as q′ periods of machine q", a flag raised for the owner, not the owner's words; listed under f.)

### e. CLOSINGS

Refuted forms, each as the document gives it:

- [4.e.1] G1, "Row 3 literal header (all copies, U_q gears only)": "q = 11, j = 17: legs 509 and 511 = 7·73; Str_U = ∅, yet j is not revealed. q = 13, j = 3: legs 89 and 91 = 7·13; Str_U = {89}" (L281-283). Class (i).
- [4.e.2] G1, "Row 5 read with U_q″ gears ('a twin slot stays unstruck'): at q″ = 11, copy 1 (29, 31) is struck by 29 and 31, both in U_11" (L284). Class (i).
- [4.e.3] G1, "Row 12, 'all three fail in U': false for (ii)" (L285). No instance quoted.
- [4.e.4] G1, "Row 14 literal ('F3 holds for the built B')": "q = 7: B = 7653900 = 2²·3·5²·31·823, and gears 31 and 823 strike 0 subclasses; q = 11: 3797 | B; q = 13: B/30 is composite and coprime to 30030; q = 17: 16711463 | B" (L286-290). Class (i).
- [4.e.5] G1, "V2 read over U_q and H_q: survivors above H_q that no U_q gear strikes and that are not revealed number 2, 16, 151 and 1591 at q = 7, 11, 13, 17" (L291). Class (i).
- [4.e.6] G1, "Row 15 literal right side: fails for every q ≥ 29, because copy 1 lies in [1, M) and is outside the range" (L292). Class (i) (the instance is copy 1).
- [4.e.7] G2, "(14) Phase to height": "q = 11, H = {13, 17, 19, 23}, L = 8: a direct scan finds 144 realisers in more than one class. Acting instance: K = [[], [29]] is realised at the origin only at x″ = 27 ... The CRT class has no member in [27, 75]" (L363-365). Class (i).
- [4.e.8] G2, "(8) lower half, R ≥ G_1: fails at q = 7 (2 < 3) and q = 13 (6 < 7)" (L366). Class (i).
- [4.e.9] G2, "(5) range half: at q = 7, run [3, 5] holds the single survivor 5, whose legs are both prime, so nothing deletes it at k = 0" (L367); L600 "refuted, because an acting gear cannot delete a prime leg". Class (i).
- [4.e.10] G2, "P-periodicity of revealed status: at P = 6685349671, 29 and 31 act on copy 1+P but not on copy 1" (L368). Class (i).
- [4.e.11] G3, "Original (13): its acting content is not 'cofactor ≥ gear, failing only at cofactor 1'. q = 17, copy 33: 989 = 23·43, and 43 does not act. Copy 50: 1501 = 19·79. q = 19, copy 57: 1711 = 29·59. q = 17, copy 12 has cofactor 1 and is not revealed" (L414-418). Class (i).
- [4.e.12] G3, "(4) 'any pair of E_q can do it': at q = 29, windows with both 211 and 59 occur 0 times, and with 211 and 61 once. Of 1116 eligible ordered combinations, 277 are realised (a count testing the prediction, flagged)" (L419). Class (i), the document flags the test as a count.
- [4.e.13] G3, "Count labels in (2), (4), (6), (7)" (L420), listed under Refuted with no further text. Class (iv) as far as the line says.
- [4.e.14] G3, "The 89 check line: (30·1688−1) mod 89 = 87 and (30·1694+1) mod 89 = 2. The witness itself stands: 89 strikes 1688 on 50641 = 89·569" (L421). Class (i).
- [4.e.15] G4, "'Every upper gear strikes some survivor': at q = 7, gears 11 and 13 strike none of 1, 2, 5, 6" (L472). Class (i).
- [4.e.16] G4, "'Consecutive g-struck survivors are spaced t_g or g−t_g': 23→36 (q = 11, g = 13); 30→47; 33→56; 28→57" (L473). Class (i).
- [4.e.17] G4, "'Three consecutive g-struck survivors span exactly g': q = 11, g = 13, triple 16, 23, 36 with span 20" (L474). Class (i).
- [4.e.18] G4, "'The census decides realised depth': at q = 19, gap 10 gives 58 distinct centre residues mod 149 and 50 mod 151, none of them 0" (L475). Class (i).
- [4.e.19] G4, "Unrestricted (16′) equality: at q = 107..139, gear 241 strikes consecutive survivors 1197 and 1213 but acts on neither. A∩A = ∅ while T∩T = {241}" (L476). Class (i).
- [4.e.20] G5, "Row 8 as printed ('machine 29 only; 59 out of reach'): see the corrected form above" (L528). Replaced by the corrected row (L502-504); no instance at this line.
- [4.e.21] G5, "Range form of parent_unique: 149 is a rung of both 29 and 59" (L529). Class (i).
- [4.e.22] G5, "'Must' as a route constraint (row 13): the 149→179 instance above" (L530; instance at L508). Class (i).
- [4.e.23] G5, "Mirror-closure of V_29: only 509,954 of 6,155,197 revealed copies have a revealed mirror, and the best unit u maps only 1,647,379" (L531). Class (i).
- [4.e.24] G6, "(4)(c) as printed" (L567). No instance at this line; the repaired form says "hper holds at q = 7 and fails at every q ≥ 11, first at copy 1" (L543).
- [4.e.25] G6, "The q = 23 shared-striker line: 11617 is not a single-gear deleter, and 47507 was omitted. The corrected single-gear deleters are 587 (2257 pairs) and 4801 (219 pairs)" (L568). Class (i).
- [4.e.26] G6, "The two-term header (3): q = 7, s = 3, where gear 7 strikes 91 and 119 and both gcds are 1" (L569). Class (i).
- [4.e.27] G6, "Body (1) for q ≥ 29" (L570). No instance quoted.
- [4.e.28] G6, "Mirror pairing with no doubly-deleted pair: q = 11, pair (13, 64): 391 = 17·23 and 1921 = 17·113, with 17 acting on both; pair (16, 61)" (L571-573). Class (i).

Other closings and limits written in the record:

- [4.e.29] L215: "'Where D1 stops': those columns may all lie outside the window." Carried over from the draft; argued, no instance.
- [4.e.30] L265: Row 12 (iii) "At j = H_q the equivalence fails at q = 11 (j = 1) and q = 13 (j = 5)." Class (i).
- [4.e.31] L322: "Emptiness of C^free is sufficient for Range(q), not necessary." No instance quoted at this line.
- [4.e.32] L488: transport "With acting dropped it fails at all 15 pairs. First differences: 29, 59, 179, 809, 3119." Class (i).
- [4.e.33] L501: "The converses fail at the order level, by two hand instances." Class (i); the instances are not quoted.
- [4.e.34] L511: "The copy form of RegionHyp fails between 17² and 19²." Class (i) (kernel name no_node_region_17, L497).
- [4.e.35] L543-544: "hper holds at q = 7 and fails at every q ≥ 11, first at copy 1. Revealed has no period: copy j + pP has lower leg p(1+30P)." Class (i).
- [4.e.36] L564: "Mirror non-invariance of 'revealed' is shown by instance at q = 11..23." Class (i); the instances are not quoted.
- [4.e.37] Items flagged as counts: "chainHyp_of_almostAll (a count hypothesis, flagged)" (L208); "AlmostAll and ShortInterval contain twin counts (flagged)" (L120); "(6) ... PROVED; counting, flagged" (L332); "(8), upper half ... (counting, flagged)" (L334); "Capacity (PROVED; counting, flagged)" (L405); "Per-gear minima (MEASURED count)" (L469). Class (iv) (flagged, not removed).
- [4.e.38] L121: "Excluded as single-machine certificates: mirror_exposed11/29, antipode_exposed11/29, periods_odd, LadderCertificate and LadderPratt." Excluded by kind; no further reason.
- [4.e.39] L629-631: "Every item above uses acting only through the T-rule or its listed consequences ..., or as a pointwise height inequality. G1 records all its items as consequences of T, and so excluded by clause (b). No standing statement in any group forbids a total blame map." Closed by the adjudication's clause (b), cited inside the record; the clause's text is not in this document.
- [4.e.40] L637: "G1: with F1 literal and least-residue heights, the three facts of the question amount to the range statement itself." Class (iii) ("this is the conjecture", in the record's wording "the range statement itself").
- [4.e.41] L640: "Not pursued: base-30 legs with a different finite lower set." Class (v).
- [4.e.42] L656: "Is there an involution preserving the revealed copies? None was found, and parity is closed at node 29." Basis in the record: "|V_29| is odd" (L525). Class (i).
- [4.e.43] L660: "Arbitrary pairings are excluded only by R < D, a count (flagged, q = 7..23)." Class (iv).
- [4.e.44] L680: "The Jacobsthal-type existence route was not completed. It is of counting type." Class (iv).

### f. LOOSE ENDS

Section 4, "Not established (open questions)":

- [4.f.1] "The barrier question. Which acting-based statement forbids a total blame map on the range?" (L636).
- [4.f.2] G1: "Does a variant with legs of size about 30j, real thresholds, cutoff √q# and least-residue heights admit a total blame for some q? None was found for shapes with d ≤ 60 at q ≤ 13" (L639).
- [4.f.3] G2: "Is C_13^free empty? Is C_q^free empty for every q?" (L642-643).
- [4.f.4] G2: "Is there an origin-phase many-gear form of the covered-run laws? None was produced" (L644).
- [4.f.5] G2: "What rule gives the positions of the two-gear alternations?" (L645).
- [4.f.6] G3: "Can two upper gears strike 5 or more consecutive survivors for some q? This is open from q = 17 on" (L647); "Is there a k-gear bound in k alone?" (L648); "Does Case 2 of the four-runs need a gear striking 3 of the 4? UNRESOLVED" (L649).
- [4.f.7] G4: "Does the census admit depth 3 at larger q, and is such a window realised?" (L651); "What law governs the realised centre residues (s_i + s_{i+1}) mod g?" (L652); "Is there a survivor form of 'no blind gears' for any q?" (L653).
- [4.f.8] G5: "NS and NC" (L655); "Is there an involution preserving the revealed copies?" (L656); "A structural link between L_q and W_q was not attempted" (L657).
- [4.f.9] G6: "Body (12)" (L659; also "Unresolved. Body (12)", L575); "Is there a non-affine map pairing the survivors so that no pair is doubly deleted?" (L660); "What law decides the status of c*?" (L661); "How are the deleting gears distributed on doubly-deleted mirror pairs?" (L662).
- [4.f.10] L465: "Tower flag, left to the owner: this reads the range of q′ as q′ periods of machine q." Nothing later in the document.

Section 5, "Unfinished computations":

- [4.f.11] G1: "Row 12 (ii) was checked literally only to q = 19. q = 29 (about 2·10⁸ copies) was not run. The shape search was not run for larger q or d. No Lean entries exist for rows 2, 3, 9, 11–15 or E5" (L667-669).
- [4.f.12] G2: "q = 13 free cover: HiGHS reached its 230 s limit, and the DFS prefix [1, 300] was not decided within 150,000 nodes. q ≥ 17 was not attempted. The offset-2 and offset-3 column forms were not rerun. No Lean for acting-complete, the E4c origin form, the phase bijection, phase to height, or acting localisation" (L672-675).
- [4.f.13] G3: "The 5-run search at q ≥ 31 (6.7·10⁹ copies) was not run, and the designed g-triple search was not run either. Three-gear records at q = 29 were not computed; at q = 23 the search ran with acting only. This record's rerun stopped at q = 17. The Jacobsthal-type existence route was not completed" (L678-680).
- [4.f.14] G4: "Depth for q ≥ 37 was not measured. The bottom-of-range scan covered only copies < 3·10⁵ at q = 37..199. The Γ formula was checked against direct striking only at q ≤ 23 ... No Lean for the centre law, Γ_k, the depth bounds or the transition identity" (L683-685).
- [4.f.15] G5: "Node 59 (59# ≈ 1.9·10²¹) is out of reach. The G5 Lean file is scratch only and not registered in the lakefile. Argued in prose only: the Depth.bound tower, the product readings, the node-window claim, the order non-implications, and the models U′_q and M*_29" (L688-690).
- [4.f.16] G6: "The variant-machine test of the acting clauses at large q was not run. R ≥ D was evaluated only at q = 7..23. Joint identity (2) was enumerated only on six sub-machines. No Lean for the pair law, height split, lift-0 concentration, coincidence law, d*, or non-periodicity of revealed" (L693-696).
- [4.f.17] Section 0: "The Lean was not rebuilt" (L30); three-upper-gear record at q = 19 "not run" (L52).
- [4.f.18] Rows with no status word: Row 6 (L252) and Row 10 (L260-262).

### g. CONSTRUCTION ARGUMENTS

- [4.g.1] T-rule (L14): "a composite has a prime factor at or below its square root", with consequences "acting ⇔ cofactor ≥ gear; revealed ⇔ both legs prime; below-square strikes are redundant". Stops at L629-631: "Every item above uses acting only through the T-rule or its listed consequences ..., or as a pointwise height inequality ... No standing statement in any group forbids a total blame map", and at the open question L636.
- [4.g.2] E5 and window conservation as carried (L134-137): "q′ fills at most one hole of machine q in its window, and that hole was never a twin slot"; "Structurally, the only slot a machine loses is (q′, q′+2), and every slot gained is a new twin at the top." No continuation in this record ("no kernel entry").
- [4.g.3] D1 (L215): "each joint period of a finite gear set contains exactly prod(g−2) ≥ 1 unstruck columns." Stops at the same line: "'Where D1 stops': those columns may all lie outside the window."
- [4.g.4] Shadowing W1 (L248): "Take a survivor j, a leg L and g ∈ U_q with g | L and L < g². Then L = g, or h = lpf(L) satisfies q < h < g and h² ≤ 30j+1." Completed (PROVED).
- [4.g.5] Row 2 (L250): "At most one prime factor of L fails to act." Completed (PROVED).
- [4.g.6] Row 9 (L257): "Inside the old range, q′ strikes survivors of q only by acting, except at its home copy." Completed (PROVED).
- [4.g.7] Row 10 (L262): "A two-factor leg g·r with g ≤ r is acted on only by g."
- [4.g.8] Joint redundancy (L295-300): strikes of the upper gears on survivors equal acting strikes plus home copies; "At most one non-acting striker per leg." Completed (PROVED; holds in U).
- [4.g.9] Formula (2) (L311, L597): "acting is complete at k ≥ 1, since g_max² < 30kM"; the translate is fully deleted iff its phase vector is a free cover. Stops at L322: "Emptiness of C^free is sufficient for Range(q), not necessary", and the open questions L642-643.
- [4.g.10] (5) range half (L367, L600): "nothing deletes it at k = 0"; "an acting gear cannot delete a prime leg". Used as the refutation.
- [4.g.11] Spacing (L436-438): "Consecutive g-struck survivors differ by ≡ 0 (same leg) or ±t_g ... Any three g-struck copies span ≥ g." Completed (PROVED).
- [4.g.12] Onset (L458): "Acting on the first member of a chain gives acting on every later member." Completed (PROVED).
- [4.g.13] Non-periodicity (L544): "Revealed has no period: copy j + pP has lower leg p(1+30P)." Completed.
- [4.g.14] Height split (L548): "T(s)² + T(M−s)² = q# + 2. A gear with g² ≤ (q#+2)/2 acts on at least one member; a gear with g² > (q#+2)/2 acts on at most one." Stops at L575: "Unresolved. Body (12)."
- [4.g.15] Acting in G4 (L607): "Acting enters only as the per-gear onset g² ≤ 30s_i+1, applied on top of tooth-set facts that hold with acting dropped". Stops there (section 3 is a listing).
- [4.g.16] Mirror pairs (L559-560): "Single-gear deletion needs g | q# ∓ 2 with g² ≤ 30s+1. Range(q) ⇔ some mirror pair of survivors is not doubly deleted." Stops at L571-573 (a pairing with no doubly-deleted pair is refuted by instance) and L660 ("Arbitrary pairings are excluded only by R < D, a count").

---

## 5. research/proof/walk_fields.md (lines 1-213 read)

### a. OBJECTS

- [5.a.1] The walk's landing: "One flip from home about the axis k M, M = 6: landing (12k - 1, 12k + 1), the column 2k" (L11).
- [5.a.2] Landing zone: "The landing zone of machine q is the run of k with q < 12k - 1 and 12k + 1 <= q^2 (78 columns at 31, 842 at 101, 13,367 at 401)" (L11-13).
- [5.a.3] The rule: "The rule takes the first k of the zone whose landing no gear up to q strikes" (L13-14).
- [5.a.4] The m-line: the line of k on which "every gear h >= 5 has its two teeth (12 is invertible mod h)" (L30-31).
- [5.a.5] Zone start and L(q): "the zone start k_0 = the first k with 12k - 1 > q"; "Let L(q) be the painted run at the zone start (the k the rule steps past)" (L47-50).
- [5.a.6] Mirror-carried gears (S): table row "their rows are removed from the zone | passage by mirror, exact, capped by the primorial below q^2/2" (L77).
- [5.a.7] Zone-start field: "Origin q, columns the numbers q + d, row h painted where h divides q + d (one class of d per row, d = -q mod h: the top gear fixes every row's phase, as the square fixed it at the square origin)" (L83-85).
- [5.a.8] Sub-machine: "the sub-machine B(q) = the gears up to sqrt(2q)" (L119).
- [5.a.9] Sub-machine record: "R_B, the m-line record of the sub-machine (its longest painted run over a full period)" (L121); "opens = the CRT survivors, prod (h - 2) per period; the record = the largest gap between consecutive opens" (L125-126).
- [5.a.10] Record field: "The wheel of the gears 5..y on the m-line at its worst phase, the longest painted run R_y, drawn as rows (gears) against the columns of the run" (L171-173).
- [5.a.11] Double teeth: "every row paints in 'double teeth': two columns close together, once per period h" (L189-190).

### b. EXACT LAWS

- [5.b.1] multiples of h: "row h paints k = -+12^-1 (mod h), two teeth per period h; on the zone the painted share is 2/h to the third decimal at every machine"; "row h leaves h - 2 of every h consecutive k, and never paints two adjacent k unless h = 5 (teeth 2, 3 mod 5)" (L18-22). Status "exact" (L72).
- [5.b.2] squares: "12k + 1 = g^2 (the left member 12k - 1 is never a square); one k per gear g, and each lies in the row of its g. Contained in the multiples field" (L23-24). Status "exact" (L73).
- [5.b.3] higher:h: "contained in row h; the union over h is exactly the painted set ... they add no paint" (L25-27). Status "exact" (L74).
- [5.b.4] products:j: "the union is exactly the painted set (31: j = 2: 57, 3: 10, 4: 2; 401: 9125, 5355, 1490, 215, 28). No paint of its own" (L28-29). Status "exact" (L75).
- [5.b.5] blind gears: "none ... Every gear of the machine acts on the zone" (L30-32). Status "exact" (L76).
- [5.b.6] Joint fact "(exact, not statistical)": "in every full period of P consecutive k there are exactly prod (h - 2) unpainted k" (L40-41). Zone against the period share: "14 against 14.5 (31), 100 against 94.8 (101), 906 against 913.2 (401)" (L42-43); status "measured" (L78).
- [5.b.7] What stops the walk: "It is stopped only if every k from k_0 to the zone's end is painted: a painted run anchored at the zone start spanning the whole zone. Nothing else can stop it" (L48-49).
- [5.b.8] L(q) on machines 11 to 20000: "mean 8.7, median 6, largest 55 (q = 13007, zone length 14,097,420); the first column above q already lands at 208 machines" (L50-52). Status "measured to 20000" (L79).
- [5.b.9] "L(q) is the distance from q to the first twin above q with midpoint a multiple of 12, in columns of the m-line" (L57-58).
- [5.b.10] "The walk lands for machine q iff L(q) is below the zone length (q^2 - q)/12 ... Kernel: MirrorWalk.walk_lands_of_record already gives the landing from any anchored stretch (take x = k_0); the sharpened hypothesis is the run at k_0 alone" (L62-66).
- [5.b.11] Zone-start exact facts: "only the gears h <= (q + d)/5 can reach offset d. Gears above 2q/5 paint nothing below 2q" (L89-91); "as long as the run at the zone start stays below q offsets, it is painted by the gears up to sqrt(2q) as smallest factors" (L92-95).
- [5.b.12] "Machines 11 to 20000: the run at the zone start spans at most 0.36 q (q = 431) for every q >= 29, and every painted member's smallest gear is at most 0.78 sqrt(2q); the five machines 11 to 23 are the exceptions" (L96-99). MEASURED.
- [5.b.13] "Exact chain": "below 2q, painted by the machine = painted by the sub-machine B(q) ... L(q) <= R_B ... whenever R_B < q/12. More generally, with B the gears up to sqrt(q + l): if R_B < l/12 the run cannot reach l" (L117-123).
- [5.b.14] Sub-machine records "exact over full periods": R_y = 2, 4, 7, 9, 17, 19, 34, 43 at y = 5..29, with R_y / (y^2/24) = 1.92 .. 1.23 (L128-137).
- [5.b.15] "L(q) <= R_{B(q)} at 73 of the 77 machines with sqrt(2q) <= 29 (the four misses are q = 11 .. 23, where the run overshoots 2q)" (L140-141).
- [5.b.16] Phase -q against all phases, primes q to 200,000: y = 13: mean run 1.94 / 2.09, max 9 / 9; y = 17: 2.32 / 2.50, max 17 / 14; y = 19: 2.70 / 2.89, max 19 / 19 (L154-158). MEASURED.
- [5.b.17] Record-field table: R_y, period, record runs in a period (2, 4, 12, 4, 68, 2), first run, single-painter columns, paint per column 1.00 to 1.38, y = 7..23 (L175-182).
- [5.b.18] Tooth separations: "5 at 2, 3 (adjacent); 7 at 3, 4 (adjacent); 11 at 1, 10 (distance 2 across the period); 13 at 1, 12 (distance 2); 17 at 7, 10 (3); 19 at 8, 11 (3); 23 at 2, 21 (4)" (L186-189).
- [5.b.19] "The record runs come in mirror pairs about half the period (the wheel is symmetric about every multiple of every gear): y = 23 has exactly two ... None of the runs from y = 7 up is its own mirror image" (L196-199).

### c. UNEXPLAINED REGULARITIES

- [5.c.1] The zone holds the period share: "14 against 14.5 (31), 100 against 94.8 (101), 906 against 913.2 (401)" (L42-43); "the zone holds the period share to within a few percent | measured" (L78).
- [5.c.2] "L(q) tracks the twin-gap scale near q (ln^2 q / 12: 1.8, 4.0, 7.1, 8.2 at q = 101, 1009, 10007, 19997 against L = 0, 0, 4, 12)" (L52-53).
- [5.c.3] "the run at the zone start spans at most 0.36 q (q = 431) for every q >= 29, and every painted member's smallest gear is at most 0.78 sqrt(2q)" (L96-97); five exceptions q = 11..23.
- [5.c.4] "R_y grows like y^2 (between y^2/20 and y^2/12 here), the same growth as the certified records F(q) of the full machine (6F/q^2 between 0.28 and 0.42)" (L139-140).
- [5.c.5] "L(q) is far below R_B at every one (at q = 419: L = 0, R = 34)" (L142).
- [5.c.6] "A record run is a tiling by double teeth with little overlap: single-painter columns 68 to 100 percent, total paint 1.00 to 1.38 per column" (L191-192).
- [5.c.7] "The centre of the record run sits at a fixed class for the smallest gears (5 at 0 or 2.5, 7 at 0, 2.5, 3 or 4)" (L200-201).
- [5.c.8] "None of the runs from y = 7 up is its own mirror image" (L198-199); record runs per period 2, 4, 12, 4, 68, 2 (L177-182).

### d. OWNER'S WORDS

- [5.d.1] L3-5: "Owner's direction: do not prove that the teeth cannot cover the landing zones; prove that nothing stops the walk from landing. Identify which fields each step of the walk passes through, and for each field prove why it steers toward the landing zone." Followed through: per-field section (L16-36) and summary table (L68-79). Outcome: "the only fields that act on the landing zone are the multiples rows, one per gear" (L34); "It is stopped only if every k from k_0 to the zone's end is painted ... Nothing else can stop it" (L48-49); "The walk lands for machine q iff L(q) is below the zone length (q^2 - q)/12" (L62).
- [5.d.2] L81: heading "The paint just above q (owner: let's do that; 2026-09-13)". Followed through: zone-start field and facts (L83-105). Outcome (L107-111): "the open statement, read at the zone start: the gears up to sqrt(2q), phased by q, cannot paint every aligned column from q up to q^2 ... The question is the length of the painted run at the phase -q of the small gears, which is the twin gap above q."
- [5.d.3] L113: heading "The sub-machine's wheel at phase -q (owner: go; 2026-09-13)". Followed through: exact chain, sub-machine records, phase comparison (L115-162). Outcome (L164-167): "the zone-start reading is exact and it lands on the record route at the sub-machine ... It gives a location (the first aligned twin above q) and a mechanism (the sub-machine lays the paint), and it does not give a reason the record stays below y^2/12."
- [5.d.4] L169: heading "The record as a field (owner: go the field; 2026-09-13)". Followed through: record field for y = 7..23 (L171-202). Outcome (L210-213): "That is a reading, not a proof ... the bound it gives is the budget inequality, not a proof of R_y < y^2/12."

### e. CLOSINGS

- [5.e.1] L24-29, L34-36: squares, higher:h, products:j as acting fields: "Contained in the multiples field"; "they add no paint"; "No paint of its own"; "the squares, the higher fields and the product fields are relabellings of their paint." Class (ii) (stated exact from the construction, status "exact" L73-75).
- [5.e.2] L107-111: "The question is the length of the painted run at the phase -q of the small gears, which is the twin gap above q." Class (iii).
- [5.e.3] L144-149: "Every coordinate we have used (the full window, the square zone, the zone start) leads to the same statement: the record of a wheel of gears up to y stays below y^2/12 ... The record route is the invariant form." Class (iii) (restated as the record route (8c)).
- [5.e.4] L151, L160-162: "Is the phase -q special? No ... The prime phases behave like all phases ... the record is the worst phase, and the zone start is an ordinary one." Basis: the mean / max / share table (L154-158). Class (iv).
- [5.e.5] L164-167: "it does not give a reason the record stays below y^2/12."
- [5.e.6] L210-213: "That is a reading, not a proof: it names the mechanism that makes the record grow like y^2 / (something of ln y) ... but the bound it gives is the budget inequality, not a proof of R_y < y^2/12." Class (iv).

### f. LOOSE ENDS

- [5.f.1] L65-66: "the sharpened hypothesis is the run at k_0 alone" - the kernel name given (MirrorWalk.walk_lands_of_record) is for the anchored-stretch form; no kernel entry is named for the sharpened hypothesis.
- [5.f.2] L77: the "mirror-carried gears (S)" row of the table ("passage by mirror, exact, capped by the primorial below q^2/2") has no section in this document.
- [5.f.3] L107-108: "the open statement, read at the zone start: the gears up to sqrt(2q), phased by q, cannot paint every aligned column from q up to q^2."
- [5.f.4] L166-167: "it does not give a reason the record stays below y^2/12."
- [5.f.5] L200-202: "the run is placed where the double teeth of 5 and 7 interleave with no slack, and the larger gears fill the remaining columns one double tooth each." Read off the field; nothing later uses it.
- [5.f.6] L191-195 and L204-213: the tiling reading ("The gears take turns") ends as "a reading, not a proof"; no later step.

### g. CONSTRUCTION ARGUMENTS

- [5.g.1] One row (L20-22): "row h alone can force at most two consecutive skips per period... exactly, row h leaves h - 2 of every h consecutive k, and never paints two adjacent k unless h = 5 (teeth 2, 3 mod 5)." Completed for one row.
- [5.g.2] Which fields act (L34-36): "the only fields that act on the landing zone are the multiples rows, one per gear ... A step of the walk passes through exactly the rows whose teeth fall on the k it steps over." Completed.
- [5.g.3] Joint period (L40-42): "The rows are independent modulo the product P of the gears: in every full period of P consecutive k there are exactly prod (h - 2) unpainted k." Stops at L41-42: "The zone is one phase of that period (78 of 3.3 x 10^10 at 31; 13,367 of 10^162 at 401)."
- [5.g.4] What can stop the walk (L47-49): "It is stopped only if every k from k_0 to the zone's end is painted: a painted run anchored at the zone start spanning the whole zone. Nothing else can stop it." Stops at L62-64: "The walk lands for machine q iff L(q) is below the zone length (q^2 - q)/12 ... the first aligned twin above q lies below q^2."
- [5.g.5] Just above q (L55-58, L89-95): "every number in (q, 2q) is prime or has a factor below q, so the run at the zone start is decided by the primes just above q"; "The machine of size sqrt(2q) lays the paint at the start of the zone of the machine of size q." Stops at L107-111: "The question is the length of the painted run at the phase -q of the small gears, which is the twin gap above q."
- [5.g.6] Sub-machine chain (L117-123): "below 2q, painted by the machine = painted by the sub-machine B(q) ... L(q) <= R_B ... whenever R_B < q/12." Stops at L144-146: "With B the gears up to sqrt((1 + c) q) the condition is R_B < c q / 12; since R_y is about y^2/20, this needs c > 1.5 and in the limit of large c it is R_y < y^2/12, the record route (8c) on the m-line for the sub-machine."
- [5.g.7] Paint budget of a record run (L204-210): "In a run of R columns each gear h places about 2R/h teeth, so the paint available is about 2R (sum of 1/h over the gears) + 2 pi(y) ... each gear contributes its double tooth about once, and the run length is of the order of the number of teeth the machine can bring to one place". Stops at L210-213: "That is a reading, not a proof ... the bound it gives is the budget inequality, not a proof of R_y < y^2/12."
- [5.g.8] Mirror pairs of record runs (L196-197): "the wheel is symmetric about every multiple of every gear". No continuation.

---

## 6. research/proof/window_fields.md (lines 1-181 read)

### a. OBJECTS

- [6.a.1] "machine q, gears the primes up to q, window (q, q^2], cycle q# (the product of the primes up to q), cycle c = the window shifted by (c - 1) q#" (L11-12).
- [6.a.2] "layer = window(q) minus window(p) = (p^2, q^2]" (L12-13).
- [6.a.3] "mirror of n = q# - n" (L13); "Mirror about q#/2: the column (n, n+2) goes to (q# - n - 2, q# - n)" (L100).
- [6.a.4] "A kill = a composite twin-slot member (n = 1 or 5 mod 6)" (L13-14).
- [6.a.5] "Fields as in the explorer: multiples, squares, products:j, higher:g (kills whose smallest gear is g), higher1:g (g once), lower:g (largest gear g), lower1:g" (L14-15).
- [6.a.6] Openings and eaters: "the machine's open columns, which in cycle 1 are exactly the window's twins" (L30-31); "the eaters are the smallest gear of the member that fell" (L37-38).
- [6.a.7] Order and order ceiling: "Order j = the number of prime factors with multiplicity"; "j_max(window of q) = floor(log_5 q^2) = floor(2 log_5 q)" (L151-155).

### b. EXACT LAWS

- [6.b.1] Cycle 1: "every kill has a gear factor at most q, so the killing fields are exactly higher:g for g = 5 .. q (each one kills, since g^2 is in the window), higher1:g for g < q, squares of the gears 5 .. q, products:j for j up to log_5 (q^2), and lower:g for the largest factors that occur (g up to q^2 / 5). No higher:g with g > q, no square of a gear above q, and no product count beyond log_5 (q^2) can kill in cycle 1, at any size" (L23-27). Stated exact.
- [6.b.2] Cycles 2 and on: "the machine's rows repeat exactly ... Each of them is, in cycle c, a twin again or a kill of one field higher:g with g > q, and no other field can touch it" (L29-32).
- [6.b.3] Openings across cycles, machines 5 to 31, 12 cycles: table of twins-again counts and eaters (L40-50). MEASURED.
- [6.b.4] "the first eater is always the next prime, with the largest count" (L54); zero twins-again "in some cycles (machine 23 cycle 2, machine 31 cycles 3, 4, 12)" (L56-57). MEASURED on the nine machines.
- [6.b.5] Rows of higher:g in a layer: "the rows are g, the primes in (p^2 / g, q^2 / g] (the cofactors of g's strikes in the layer), and the factors of the composite cofactors" (L64-68).
- [6.b.6] "The newest gear q kills in its own layer only at q^2 in the layer (p^2, q^2] (its next strike q q' lies above q^2), so its row set there is {q}: every layer to 31" (L69-70).
- [6.b.7] Verdict table over machines 5 to 31 and 12 cycles (L83-91): higher:g, g <= q "PERIODIC in every machine"; higher:g, g > q "never kills in cycle 1 (exact, all sizes); after that sporadic, never periodic"; higher1:g, g <= q "not periodic"; lower:g, lower1:g "never periodic; each stops killing after a few cycles"; multiples "never periodic; restricted to the machine's rows it is the wheel, periodic by construction"; products:j "never periodic"; squares "kill only in cycle 1 for every machine from 7 on".
- [6.b.8] "No field kind never kills at any scale ... No field genuinely becomes periodic" (L93-96).
- [6.b.9] Mirror of the window's twins: "every window twin's mirror is open to the machine; it is a twin again iff no gear above q strikes it" (L101-102); table of twins again at the mirror: 2 of 2, 3 of 4, 2 of 7, 2 of 9, 2 of 15, 3 of 17, 1 of 21, 4 of 28, 1 of 30 at machines 5..31 (L105-115). MEASURED.
- [6.b.10] Which fields mirror (machines 5 to 31): higher:g, g <= q "494 of 495 (exact)"; multiples, machine rows "494 of 495 (exact)"; higher1:g "331 of 405 = 0.82"; products:j "127 of 495 = 0.26"; squares "0 of 43"; lower:g, lower1:g "1 of 232, 0 of 263" (L126-133). "Every window kill's mirror is a kill (495 of 495 composite): the mirror keeps the small gear" (L135).
- [6.b.11] Order ceiling: "products:j kills in the window (q, q^2] iff 5^j <= q^2 ... (exact; equal to the measured largest killing order at every machine checked: q = 5 .. 59, 101, 211, 401)" (L152-156); "The whole cycle (up to q#) has ceiling floor(log_5 q#), about 0.62 q"; "The window's order steps up by one each time q crosses 5^(k/2): 5, 13, 29, 59, 128, 280, 626" (L158-162).
- [6.b.12] Window kills by order at q = 31, 101, 211: order 2 share 0.82, 0.70, 0.65; "gear x prime above q" 87, 1218, 5578; order 3 share 0.16, 0.25, 0.29; orders >= 4 share 0.01, 0.04, 0.07 (L167-171). MEASURED.

### c. UNEXPLAINED REGULARITIES

- [6.c.1] "the first eater is always the next prime, with the largest count" (L54; again L144), nine machines, no exception stated, no mechanism given (in the table machine 13 shows "17: 12, 19: 12", L45).
- [6.c.2] squares under the mirror: "0 of 43 | q# - g^2 is never a square in range" (L132).
- [6.c.3] "The order-2 kills are mostly a gear times a prime ABOVE q, i.e. a gear times a prime of the window itself (87 of 131 at q = 31, 5578 of 6590 at q = 211)" (L177-179).

### d. OWNER'S WORDS

- [6.d.1] L3-7: "Owner's request: run the layers again but look at what fields kill in the window over many cycles, note how the fields appear, then which rows are the killers in those fields; summarise which fields never kill, which are periodic, which become periodic, which never; list the gears that killed under each field per machine layer; check the window's twins at the window's mirror; and find which fields mirror." Followed through: sections 1 to 5 (L21-138). Outcome (L142-147): "New as a reading: the window across cycles is the machine's fixed openings being eaten only by higher:g fields of the next gears, one field per opening eaten, and no other field ever acts on an opening; the first eater is always q' with the largest count. The mirror separates the fields cleanly into the machine's (exact mirror) and the rest (none). Not new: the periodicity verdicts are the residue facts ...; the mirror survival rate falls as the primes above q thin the mirror, an ordinary density."
- [6.d.2] L149: heading "The order ceiling: which composites can kill in the window (owner's question, 2026-09-12)". Followed through: j_max formula, checked at q = 5..59, 101, 211, 401 (L151-162). Outcome (L173-181): "It fixes the exact list of fields that exist in the window ..., an upper edge of the area the proof has to cover, and that edge is narrow and grows only logarithmically ... the difficulty sits entirely in the two lowest orders, where the cofactors are the primes the statement is about."

### e. CLOSINGS

- [6.e.1] L17-19: "a field that simply stops killing was being read as 'becomes periodic'" (a bug corrected); L95-96: "No field genuinely becomes periodic: every 'becomes periodic' verdict in the raw output is the last three of twelve cycles agreeing while the field has stopped or paused." Class (i) (the raw verdicts re-read) with the residue reason of [6.e.2].
- [6.e.2] L87: higher1:g "not periodic ... 'g exactly once' depends on n mod g^2, and g^2 does not divide q#". Class (ii) (argued from the residues; no kernel name given).
- [6.e.3] L88: lower:g, lower1:g "never periodic; each stops killing after a few cycles | 'largest gear is g' is not a residue property of any period". Argued; no kernel name.
- [6.e.4] L90: products:j "never periodic ... the factor count is not periodic". Argued; no kernel name here.
- [6.e.5] L117-119: "The share falls with q (from all of them at 5 and 7 to one in thirty at 31) as the mirror sits near q# where the gears above q strike at their full rate; the mirror is exact for the machine and carries nothing about the primes above it." Class (i) (the table L105-115) read as a rate (iv).
- [6.e.6] L131: products:j under the mirror "127 of 495 = 0.26 | the factor count of the mirror is unrelated; chance". Class (iv).
- [6.e.7] L133: lower:g, lower1:g under the mirror "1 of 232, 0 of 263 | the largest factor of the mirror is unrelated". Class (i) by the counts.
- [6.e.8] L145-147: "Not new: the periodicity verdicts are the residue facts (g# divides q#; g^2 does not); the mirror survival rate falls as the primes above q thin the mirror, an ordinary density." Class (iv), with the label "residue facts".
- [6.e.9] L176-177: "orders 4 and up are the smooth field (closed form, a few percent of the kills)". Class (iv).
- [6.e.10] L180-181: "the difficulty sits entirely in the two lowest orders, where the cofactors are the primes the statement is about." Class (iii).

### f. LOOSE ENDS

- [6.f.1] L33-35 and L86: higher:g with g > q "appear sporadically"; "where it lands is decided by primes above q". Nothing later gives a rule for which cycles a given higher:g kills in.
- [6.f.2] L54, L144: "the first eater is always q' with the largest count". Recorded as new; no later step.
- [6.f.3] L56-57: cycles with zero twins-again "(machine 23 cycle 2, machine 31 cycles 3, 4, 12)". Recorded; no later step.
- [6.f.4] L178-181: "the window's own primes, handed up, are what closes most of its columns ... the difficulty sits entirely in the two lowest orders". The document ends here.

### g. CONSTRUCTION ARGUMENTS

- [6.g.1] Cycle 1 (L23-27): "every kill has a gear factor at most q, so the killing fields are exactly higher:g for g = 5 .. q ... No higher:g with g > q, no square of a gear above q, and no product count beyond log_5 (q^2) can kill in cycle 1, at any size." Completed.
- [6.g.2] Later cycles (L29-33): "the machine's rows repeat exactly ..., so the only change from cycle to cycle is on the machine's open columns ... Each of them is, in cycle c, a twin again or a kill of one field higher:g with g > q, and no other field can touch it." Stops at L33-35: "they appear sporadically (a given higher:g with g > q kills in some cycles, not in others; none of them is periodic and most kill in one or two of the twelve cycles)", and L86: "where it lands is decided by primes above q".
- [6.g.3] Newest gear in its layer (L69-70): "its next strike q q' lies above q^2", so its row set is {q}. Completed.
- [6.g.4] Periodicity reasons (L85-91): "'smallest gear is g' depends on n mod g#, and g# divides q#"; "'g exactly once' depends on n mod g^2, and g^2 does not divide q#"; "'largest gear is g' is not a residue property of any period"; squares "a square lands in a shifted window only by accident". Completed as verdicts.
- [6.g.5] Mirror (L100-102): "The machine's rows are symmetric under it (g divides n iff g divides q# - n, for every gear up to q), so every window twin's mirror is open to the machine; it is a twin again iff no gear above q strikes it." Stops at L118-119: "the mirror is exact for the machine and carries nothing about the primes above it."
- [6.g.6] Order ceiling (L152-153): "Every gear in a twin slot is at least 5 and 5^j is itself a twin-slot composite ..., so products:j kills in the window (q, q^2] iff 5^j <= q^2". Stops at L180-181: "the difficulty sits entirely in the two lowest orders, where the cofactors are the primes the statement is about."

---

## 7. research/proof/objects_ledger.md (lines 1-569 read; the listed range ends inside the EXHAUST section, after the kernel-status block of its section 2)

The ledger describes itself at L4-6: "Nothing here is new computation. Every line is a fact already on the record, moved under the object it is about and cited by document".

### a. OBJECTS

- [7.a.1] ENGINE: "the primes up to `q`, worked as the anchored machine `{5..q}`: columns, gears, teeth, period, record" (L8-9).
- [7.a.2] MANIFOLD: "the primes in `(q, q#]` as a machine of its own on the raw line, written in its own pair coordinate and never in the engine's; its regions are the smooth zone `[1, Q]` and the quiet zone `(Q, Q^2]`" (L9-12).
- [7.a.3] EXHAUST and CUTS: "every tier above the manifold together: the stack, tier `k + 1` being the primes from the top of tier `k` to tier `k`'s period, and the boundaries between them the CUTS" (L12-14).
- [7.a.4] VALVES: "the engine acting inside the manifold's open set, one valve per family `(s, s')` of the quiet zone, and they are not worked here" (L14-15).
- [7.a.5] Status vocabulary: "`KERNEL` = a Lean theorem in `proofs/`, zero sorries, standard axioms ... `PROOF` = a written proof ... `EXACT` = full periods, exhaustive families, phase reduction, CRT / LP / ILP certificates, with the count. `MEASURED` = holds over a stated range with a stated count of exceptions, no mechanism or no completeness. `TARGET` = wanted, never proved" (L20-25).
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

### b. EXACT LAWS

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
- [7.b.12] M7 the square gate, engine half ("a gear exposes nothing below its own square"): KERNEL `Gear.R_eq_zero_of_below_sq`, `Layer.slot_cap` (L95).

Engine counting (L99-118):

- [7.b.13] M4 period and opening count: PROOF (CRT) (L101). M9 parity of counts: KERNEL `Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one` (L102).
- [7.b.14] M20 the word reduction: KERNEL `WordLegal.chain_iff_word`, `qstar_iff_word`, `jmax`, `akill`, `same_tooth`, `same_tooth_window`, `literal_even_span` (L103).
- [7.b.15] M21 the bare-word cap (`L_bare(M) <= PSORD(q' mod 210) <= 5`): KERNEL `BareAlt.no_bare_run_ge`, `bareAlt_inadmissible_iff`, `S_card`, `psord_le_five`, `psord_ne_four` (L104).
- [7.b.16] M22 literal and Polignac caps: KERNEL `LiteralCap.*`, `LiteralCapTable.*`, `PolignacCap.capOf_le_twelve` (L105).
- [7.b.17] M23 the only bound on `L`: PROOF (written) (L106). M25 phase saturation: EXACT (L107). M26 peel, triple, middle-sum: "PROOF (written; the recorded per-`J` flank envelope's conditional step is flagged in the file)" (L108). M28 the exposure cap: "THEOREM + EXACT m11..m53" (L109).
- [7.b.18] M31 the deletion ladder (`F_2(M) <= F(M+q')`): PROOF (written CRT) (L110). M32 saturation: PROOF (L111). M35 the fusion-rate identity: "PROOF (from docs/proofs/05), 137 cells" (L112).
- [7.b.19] M50 the branching identity: PROOF (L113). M51 what is teeth-free in the merge ("the mean merge order is exactly `q'/(q' - 2)`; the teeth live in the variance and nowhere lower"): PROOF + EXACT (8 real rungs, 42 family member-rungs) (L114).
- [7.b.20] M59 uncoupled sizes: "PROOF + EXACT, 5,505 of 5,505 cells" (L115). M60 the half-column map (FIBRE THEOREM, FIXED-POINT THEOREM "a column is a fixed point of halving iff it is a twin column"): PROOF (L116).
- [7.b.21] M72 `A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`: "PROOF (K <= 6 by reasoning) + certified infeasibility (K <= 10)" (L117). M73 collision laws (SHARED-ARC LAW): PROOF + certificates (L118).

Engine metric (L122-133):

- [7.b.22] M29 the record law: KERNEL `AnchorRecord17.surv_shift`, `record_max`, `F17_eq_18`; `AnchorChain.hop_iter`, `hop_zero`, `hop_one` (L124). M30 the attainment identity `F(M+q') = max(F_2(M), max_{J>=3} Q*_J(M; q'))`: "partly KERNEL, the identity written" (L125).
- [7.b.23] M39 the spare-gear lemma: "PROOF, 0 counterexamples in 13,616 runs" (L126). M40 L4 ("every gear is a sole striker in any above-record stretch"): PROOF (L127).
- [7.b.24] M41 the gear-5 lock: "PROOF (five cases) + exhaustive to `L = 2000`, 62 records, 1.7 million window stretches" (L128).
- [7.b.25] M46 the junction theorem: PROOF (L129). M47 L6 made exact: "PROOF; 0 exceptions in 10.3 million pairs" (L130).
- [7.b.26] M36 the availability gate: "PROOF + EXACT, 137 cells, 68 of 68" (L131). M37 the short-letter row: PROOF (LP duality) (L132).
- [7.b.27] M54 the certified rungs ("the increment law at the six literal steps 11->13 .. 29->31; the case split 31->37 giving `F(37) <= 95`"): KERNEL `Increment.increment_law_literal_steps`, `IncCert23/29/31.F_le`, `CaseCert37.F_le` (L133).

Engine location (L139-145) and transforms (L151-153):

- [7.b.28] M12 the mirror at column 0 (`F_2 >= 2 d_0`): THEOREM (L139). M13 the frontier mirror: "EXACT, 88 of 88" (L140). M53 the position-length frontier: PROOF (L141).
- [7.b.29] M45 records are made at the ends ("m29 `43 = 10+10+23`; m31 `58 = 23+10+25`; m23 `34 = 4+8+15+7`"): "EXACT, 8 rungs" (L142). M24 the corridor: "partly KERNEL" `Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`, `TierA.*` (L143).
- [7.b.30] M42 the slot rule: "EXACT at all eight full periods to m31" (L144). M43 the allocation law at records: "EXACT, 340 of 348 gear-cells over 62 records" (L145).
- [7.b.31] The machine DFT: "PROOF + SCRIPT-VERIFIED; prior art not yet checked" (L151). M68 the `L1` character bound: PROOF (L152). The matrix formulation: "SCRIPT-VERIFIED; prior-art checked per piece" (L153).

Engine rows of section 3 that the ledger marks EXACT:

- [7.b.32] #11 the spectrum recursion: "survival exact at 137 of 137 cells; reproduces the m31 spectrum | EXACT" (L171). #12 the frontier `F(M+q') = max_a (a + Rest(a))`: "8 rungs, 0 exceptions | EXACT" (L172). #13 "the top of the spectrum is pinned to `F_2`, not `F`": "7 machines | EXACT" (L173). #25 the ladder past the scan wall: "EXACT instrument, not a law" (L185).

Manifold, section 2 PROVED. Structure (L306-317):

- [7.b.33] d1 L1 teeth and count: KERNEL `strikesR_iff`, `card_open_residues` (L306). d1 L2 arcs and shield: KERNEL `open_residues`, `not_strikes_neg_one` (L307).
- [7.b.34] d1 L3 the partner law: "KERNEL, no hypothesis" `partner`, `strikes_iff_domino` (L308). d1 L4 the forbidden gap 4: "KERNEL, no hypothesis" `open_of_open_add_four`, `no_gap_four`; "0 in 12 wheels and 27 range machines to `10^7`" (L309).
- [7.b.35] d1 L6 shield, antipodes, clump: KERNEL `shield_open`, `two_open`, `neg_four_open`, `clump_open`, `origin_clump` (L310). d1 L7 the mirror: KERNEL `strikes_mirror`, `open_mirror`, `mirror_fixed_iff` (L311). d1 L8 the symmetry group: KERNEL `symm_not_dvd_mul`, `isolate`, `affine_gear`, `affine_group`, `affine_group_of_unit`, `exists_symmetry`, `sign_count` (L312).
- [7.b.36] d1 L12 the chain law: "KERNEL, no hypothesis" `chain_law` (L313). d1 L13 the merge law: KERNEL `merge_law` (L314). d3 L45 the holes: KERNEL `start_of_start_add_two/three`, `no_start_gap_two_three`, `no_start_gap`, `no_pair_gap_four` (L315).
- [7.b.37] d5 L59 the anchoring dichotomy: "PROOF + EXACT (23 wheels)" (L316). d2 L34 no manifold anchor: "PROOF (a count, not an accident) + EXACT" (L317).

Manifold counting (L323-332):

- [7.b.38] d1 L5 the wheel count: KERNEL `wheel_count`, `card_filter_crt` (L323). d3 L44 the correlation product: KERNEL `corr_prod`, `card_both_residues_eval`, `pair_corr` (L324). d2 L22 the gap census law: "KERNEL (round 37, `TopMachine.gap_census` ...)" (L325).
- [7.b.39] d2 L24 W1 closed: PROOF (L326). d2 L27 the odd census length: PROOF (L327). d5 L51 the odd length, corrected: "PROOF (from the mirror) + EXACT, 15 wheels" (L328).
- [7.b.40] d2 L28 the joint census ("the origin is the machine's unique total collision, and the clump is its shadow"): PROOF (CRT) + EXACT (L329). d2 L29 the collision law: "PROOF (one line) + EXACT, 1,354 triples" (L330).
- [7.b.41] d5 L52 every counting law is a tooth-count law: PROOF + EXACT (L331). d6 L61 the exact count: "PROOF + EXACT, 13 machines, 0 mismatches" (L332).

Manifold metric (L338-367):

- [7.b.42] d1 L10 the two ceilings (run `q' - 3`, chain `q' - 2`): KERNEL `no_long_run`, `run_lt`, `run_attained`, `no_long_chain2`, `chain2_lt`, `chain2_attained` (L338). d5 L53 the ceilings corrected: "PROOF (mechanism) + EXACT, 14 of 14" (L339).
- [7.b.43] d1 L16 the record is a cover: PROOF (L340). d1 L17 the parity law `F_top(G) = 2m - (m mod 2)`: "KERNEL, as an equality" `parity_core`, `parity_upper`, `parity_attained`, `parity_law` (L341). d5 L55 the sharp parity threshold: PROOF + EXACT (L342).
- [7.b.44] d3 L30 the mex form: KERNEL `mex_form`, `mexS_le` (L343). d3 L31 the location bound: KERNEL `mexS_le_parity` (L344). d5 L50 the sharp mex criterion: PROOF (one line) + EXACT (L345). d3 L32 the general mex form: PROOF (L346).
- [7.b.45] d3 L34/L35 the triple machine (`F_3(G) = 3m` exactly): KERNEL `triple_mex_form`, `mexT_le`, `triple_upper`, `triple_attained`, `triple_law` (L347).
- [7.b.46] d3 L33 the counting bound: PROOF, "true at all twelve in-use machines; non-vacuous at two" (L348). d4 L50 where the counting bound dies: "PROOF (Mertens closed form) + EXACT, 35 of 36 machines correct" (L349).
- [7.b.47] d3 L38 the hop collapse: PROOF (L350). d5 L58 the hop collapse transfers: PROOF + EXACT (L351).
- [7.b.48] d4 L46 the gear-zone identity: PROOF (two lines) (L352). d4 L47 the in-use record: PROOF (L353). d4 L48 the proved lower bound: PROOF (L354). d4 L49 no bound in `(q', m)`: PROOF + EXACT (L355). d4 L51 the ceiling on union bounds: PROOF (L356).
- [7.b.49] d4 L53 the core/tail rule: PROOF (L357). d4 L54 the additive form: "PROOF (mechanism ...) + EXACT, 64 of 89" (L358). d5 L56 the anchor rescaling law: "PROOF (mechanism) + EXACT, 30 of 30" (L359). d5 L57 the certified column mex: PROOF (self-certifying) + EXACT (L360).
- [7.b.50] d6 L57 the zone rule: PROOF (two lines), "45 machines ... 0 exceptions" (L361). d6 L58 the two edges: PROOF (L362). d6 L59 the stratification: PROOF (L363). d6 L60 the family decomposition: PROOF (L364). d6 L62 the walk in the zone: PROOF + EXACT (L365). d6 L63 alignments always occur: PROOF (L366). d6 L66 L4 survives onto the range: PROOF (inherited) + EXACT (L367).

Manifold location and transforms (L373-386):

- [7.b.51] d1 L21 / d4 L46 the in-use record lies in the gear zone: PROOF (L373). d4 L55 no saturation: "PROOF (two exact causes) + EXACT" (L374). d6 L58 the zone's lower edge: PROOF + EXACT (L375).
- [7.b.52] d3 L40 the per-gear transform: PROOF + EXACT DFT (L381). d3 L41 full spectral support: PROOF (L382). d3 L42 the parity bias: PROOF (L383). d3 L36 the C-identities: PROOF (L384). d3 L37 the closed form of `C(j)`: PROOF (L385). d1 L11 the run spectrum: PROOF + EXACT (L386).

Manifold rows of section 3 that the ledger now marks proved or exact:

- [7.b.53] #1 d2 L25 the degree law: "the degree law is PROOF on paper; not in the kernel" (L392). #2 d1 L18 universal record multiplicity: "now PROOF via L73/L74 and W95" (L393). #3 d2 L26: "now PROVED as `r(d) = D(d - 1)` (top_machine_7.md L74)" (L394). #4 d2 L31: "the loaded record rule L69 ... PROVED both ways and KERNEL (round 36, `TopMachine.loaded_record_rule`, coprimality alone)" (L395). #5 d2 L30: "EXACT over a finite family, with the mechanism stated ...; not a general theorem" (L396).

Exhaust, section 2 PROVED (L544-568):

- [7.b.54] X1 self-similarity: "FACT (reasoning), MEASURED exhaust_1.md X9 (0 exceptions in 18,095,756 residues)" (L546). X2 the removal law is the self-similarity: FACT (L547).
- [7.b.55] X3 stride containment, the engine half: FACT (one line); KERNEL `stride_containment`, `card_strikes_window_le_two`, `tier_pattern_repeats` (L548, L560-561). X4 stride containment fails for the middle: FACT; KERNEL `not_spans_below` (L549, L561).
- [7.b.56] X5 THE EXHAUST CAP: "PROOF (the sieve-to-the-square-root fact in machine form)"; KERNEL `exhaust_home_or_echo`, `open_iff_twin`, `wheels_open_iff_twin` "unconditional for `2 <= q`" (L550, L561-562).
- [7.b.57] X6 the stack: FACT; KERNEL `stack_eq_primesLE`, `stack_open_iff_twin` (L551, L562-563). X7 no new interactions up the ladder: FACT (L552). X8 the stronger reading is settled negatively: FACT (L553).
- [7.b.58] Kernel status block: "`proofs/MachineStack.lean`, 48 declarations ... zero sorries"; "Round 36 (`cut_succ_gt_four_mul`, `cutMono_of_five_le` ...): `CutMono` is a theorem for every prime `q >= 5` ... so `stack_eq_primesLE`, `exhaust_silent` and `stack_open_iff_twin` are unconditional for every prime base `q >= 5`; O-X1 closed" (L555-568).

### c. UNEXPLAINED REGULARITIES

Engine, section 3 "MEASURED, NO PROOF" ("Each holds with 0 exceptions over the stated range unless the count says otherwise", L157):

- [7.c.1] #1 "`N(v) <= F_2(M)` for every realised gap size `v >= 6`": "full periods to m31, 6.4 billion gaps, 0 exceptions, tight once"; "believed structural; the GLUE LEMMA is proved as its mechanism, the law itself is not" (L161).
- [7.c.2] #2 the J-run outer law `g_1 + g_J <= F_2`: "3,278,972 runs, `J = 3..8`, m13..m23, 0 exceptions"; "believed structural" (L162).
- [7.c.3] #3 the pinned letter, upper half `a_L + r(a_L) <= F(M) + 3`: "9 of 9 rungs, slack 3, 1, 3, 0, 2, 1, 3, 14"; "REAL-TEETH, not structural" (L163).
- [7.c.4] #4 the frontier constant `R_min(L) >= 3.25 L`: "113 period cells ... and 8,375 window cells ..., 0 exceptions"; "the PROVED constant is 1.25; the measured one is 3.25, and it is real-teeth" (L164).
- [7.c.5] #5 "the initial run is the longest blocked run of `[1, W]`": "2,038 of 2,038 rungs, `q = 1427..19,997`" (L165).
- [7.c.6] #6 "`d_0` is the column of the first twin pair above `q`, `d_0 <= q'`, inside the window by 10-58x": "to level 33,317" (L166).
- [7.c.7] #7 record saturation: "68 record occurrences of eight machines, exhaustive"; "structural; stronger than the spare-gear lemma" (L167).
- [7.c.8] #8 the record set is pinned: "m7..m23 (blocking set), m7..m31 (record set sizes 2, 4, 12, 20, 20, 4, 2, 4)"; "structural; says WHERE the record is, not that an opening is forced into the window" (L168).
- [7.c.9] #9 record isolation ("no 41, 42 below 43 at m29; no 56, 57 below 58 at m31; at m37, 89 and 90 certified empty"): 3 machines; "no mechanism" (L169).
- [7.c.10] #10 "every spectrum hole is a phase hole, never a span hole": "7 of 7"; "no mechanism" (L170).
- [7.c.11] #14 adjacency repulsion / the suppression law: "`n1` below the rarity null at 34 of 35 top-band cells"; "structural in 95% of family members ... what stays heuristic is the rate-to-maximum step" (L174).
- [7.c.12] #15 three gear bands at a flank: "the middle band at `0.796 +- 0.004`, constant over `q = 59..997`"; 2.28 million cells; "no mechanism" (L175).
- [7.c.13] #16 the flanks are coupled by the anchor's residue classes: "8.8 million openings, 0 exceptions"; "not by the negation lemma; no mechanism" (L176).
- [7.c.14] #18 the legal-word length mechanism: "no mechanism for the collapse of the legal-window COUNT at the top" (L178).
- [7.c.15] #19 twin gears help the record: "de-twinning LOWERS `F` at every rung (1.10, 1.29, 1.47, 1.70, 1.48, 1.66 at m13..m31) ... 5,383 sets, no exception"; "EXACT, no mechanism" (L179).
- [7.c.16] #20 the real teeth are atypical in gluability: "62.5% against a pooled 9.4%, the 99.6th percentile of 223 comparable m19 members" (L180).
- [7.c.17] #21 where the real machine sits in its family: "`F` at the 17th-26th percentile of the exhaustive tooth-counterfactual distribution, strengthening with depth" (L181).
- [7.c.18] #22 the increment law is not generic: "violated by 13-22% of the family, growing with the machine; pinning the new gear's tooth drops it to 0-6.5%"; "real-teeth" (L182).
- [7.c.19] #23 corridor resonance: "big gaps recur at slot separations 35, 70, 105 with left endpoints pinned to `{10, 12, 18} mod 35`" (L183).
- [7.c.20] #24 "`F/W = 0.25` flat at every computed machine", `y = 7..53`; "the wall's factor of four; no mechanism" (L184).
- [7.c.21] M43 the allocation law at records: "EXACT, 340 of 348 gear-cells over 62 records" (L145); 8 exceptions, none explained in the row.
- [7.c.22] O-M1 data: `L_pad` "grows (0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53)" (L195). O-M5 data: "margin 2.7-3.8, flat" (L238).

Manifold, section 3 "MEASURED, NO PROOF":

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

### d. OWNER'S WORDS

- [7.d.1] L3-4: "The owner's rule of 2026-09-06: no valve work until the engine, the manifold and the exhaust are fully understood, and this ledger is the gate." Followed through: the ledger is built object by object; the valves "are not worked here" (L15); every open item carries a line "Blocks the valves?" (e.g. L200, L213, L225, L234, L241, L249, L423, L440, L452, L459, L477, L489, L506).
- [7.d.2] L8: "The three objects, in the canonical words (owner, 2026-09-06)", with the definitions of ENGINE, MANIFOLD, EXHAUST, VALVES (L8-15) and the retired words (L15-18). Followed through: the three top-level sections.
- [7.d.3] L225-226: "The owner's own correction stands: 'nothing here bounds it' is a brick, not a verdict. This is the single named unrun item on the engine." What happened in the lines read: O-M3's candidates "are named and never run (node 4.i.b.ii)" (L223); L43-45 lists "the engine's monotone functional (O-M3, research/proof/monotone_functional.md)" as "Running as this is written, not counted"; no result appears in L1-569.
- [7.d.4] L459-461: "By the owner's criterion this is not hidden complexity we failed to understand; it is the target itself, named exactly, in the manifold's own coordinate." Applied to O-W4, which is therefore marked "No, and it must not be a gate item."
- [7.d.5] L550: "X5 THE EXHAUST CAP (the owner's cap)": "in `(Q, Q^2]` every third-gear strike is a home strike ... or a duplicate of a bottom or middle strike ...; so an open pair of bottom + middle there is a twin prime, for every `q`, to infinity". Followed through: PROOF, then KERNEL (`exhaust_home_or_echo`, `open_iff_twin`, `wheels_open_iff_twin`, L560-562); "Kernel finding: primality of the exhaust gear is never used in the cap" (L564).

### e. CLOSINGS

- [7.e.1] L162, #2: "drop the middle condition and it breaks at once (glue_covering.md)". Class (i); the instance is not quoted.
- [7.e.2] L163, #3 lower half: "Its LOWER half is REFUTED out of sample at 37->41 (`a_L + r = 77` against `F = 88`)". Class (i).
- [7.e.3] L163, #3 glue route: "only 43 of 63 tooth-counterfactual members obey it, and every step of the glue construction is tooth-invariant, so no glue argument can prove the constant." Class (i) with an argument from the construction.
- [7.e.4] L165, #5: "the conjecture in disguise: it makes the window statement exactly `d_0 <= W`, the first twin above `q`". Class (iii).
- [7.e.5] L166, #6: "the conjecture in disguise (twin-Bertrand at scale `q`)". Class (iii).
- [7.e.6] L168, #8: "says WHERE the record is, not that an opening is forced into the window (node 5d)". Reason written; no instance.
- [7.e.7] L171, #11: "the one-residue case is prior art (paired-holt-recursion)". Class (iii).
- [7.e.8] L172, #12: "`Rest(a) <= q'` would give the budget in one line and FAILS at 29->31 (max rest 34 > 31)". Class (i).
- [7.e.9] L177, #17: "the record is not anchored at the alignment points | m11..m23, distance to the nearest all-teeth column at the random median | thin place 3, DEAD in its sharp reading". Class (iv) (a median against random).
- [7.e.10] L180, #20: "face C's only exception; a which-residues property, not followed". Class (v).
- [7.e.11] L181, #21: "coherence explains nothing (face C2)". Basis: percentiles. Class (iv).
- [7.e.12] L183, #23: "under the escape-distance-1 ceiling (face B1)". Closed by an in-repo label; no instance.
- [7.e.13] L185, #25: "EXACT instrument, not a law". Label.
- [7.e.14] L202-204, O-M1: "Note the honest counter-datum: `L` bounded is not structural on the family (max `L` on the family 1, 3, 3, 3, 5 against the real 0, 1, 1, 1, 2), so a proof must use the teeth." Class (i) (closes the teeth-free route).
- [7.e.15] L214-216, O-M2: "Its ingredient list is known to require the real higher gears' teeth (2f refuted at 23->29 by 62 > 61), so it is not soluble by any teeth-free argument." Class (i).
- [7.e.16] L230-235, O-M4: "the residue obstruction explains 0, 1, 0, 3, 0, 0, 0, 1 of a deficit running 0, 3, 3, 3, 3, 4, 8, 9 and growing - so a per-letter CRT enumeration cannot close it and the certificates are the answer"; "Blocks the valves? No." Class (i).
- [7.e.17] L237-243, O-M5: "no induction step exists"; "it cannot be a gate item: it is strictly STRONGER than the root (it quantifies over gear sets as well as phases), so it is a statement about a family the engine belongs to, not about the engine." Closed as a gate item by argument; no instance.
- [7.e.18] L245-250, O-M6: "`Delta_J` measured in `[-3, +4]` on the real machine and `eps in [-21, +15]` on the family, which killed par trading (2a). Attack. None on the tree. The family measurement is the obstruction ... the per-step formulation is known to over-ask (face E1)." Class (i) (measured ranges).
- [7.e.19] L252-256: "Explicitly NOT open items of the engine, because they are the conjecture in disguise: the budget inequality `F(M+q') <= F(M) + q'` (TARGET, certified rung by rung, never a law); the pair statement `F_2(M) <= F(M) + q'` (... every route to it is twin-Bertrand); `d_0 <= W`; the window statement `F(y) < y^2/6`; `K_columns(W(q)) > pi(q) - 3` (the root in covering language, wall 5a as corrected by 5d)." Class (iii), five statements.
- [7.e.20] L153, matrix formulation: "CRT/Kronecker frame KNOWN; nilpotency-as-longest-run KNOWN technique, Jacobsthal application NOVEL*". Class (iii) labels on the pieces.
- [7.e.21] L328, d5 L51: "document 1's L9 is false as soon as `N_1 = 0`; L51 needs no hypothesis"; also L494 "W9 failing once `N_1 = 0` with W67 the true form". Class (i) (the failing condition named).
- [7.e.22] L342, d5 L55: "document 1's `q' > 2m+1` is sufficient at both parities and NOT necessary at even `m`". Corrected by proof.
- [7.e.23] L343, d3 L30: "hypothesis `2m < g` used only in the openness half; sharp (36 mismatches at `{7,11,13,17}`)". Class (i).
- [7.e.24] L348-349, the counting bound: "true at all twelve in-use machines; non-vacuous at two"; "d4 L50 where the counting bound dies ... where alive it is 40-50x loose". Class (ii) (PROOF, Mertens closed form) with the repo's data.
- [7.e.25] L355, d4 L49: "no bound linear in `m` can hold; measured `F/2m` = 1.50, 2.60, 3.39, 4.02 and still climbing". Class (ii) (PROOF + EXACT).
- [7.e.26] L356, d4 L51: "a union bound over covering patterns controls lengths only to `d <= 2 log N / log q'` ... the in-use record exceeds it by a factor 4 to 520". Class (ii).
- [7.e.27] L358, d4 L54 the additive form: "holds at exactly the sets with an EMPTY core ... and fails at all 25 with a core ... pre-registered as refuted with `{13..41}` named in advance". Class (i).
- [7.e.28] L359, d5 L56: "the manager's note: it is the fold as a coordinate identity, exact and known, kept as FACT". Class (iii).
- [7.e.29] L360, d5 L57: "the uncorrected two-per-gear form is wrong at 12% of positions". Class (i).
- [7.e.30] L374, d4 L55: "the expected saturation does not occur, in either form". Class (ii) ("PROOF (two exact causes) + EXACT, 24 + 12 points").
- [7.e.31] L375, d6 L58: "`Q - sqrt(Q)` is not an edge of anything ... at `q = 5`, `Q = 10^4`, `Q - sqrt Q = 9,900` sits inside one struck block running 161 to 10,006". Class (i).
- [7.e.32] L382, d3 L41: "the spectrum decides the run record and CANNOT decide `F_top`, whose positivity is that of an alternating sum". Class (ii) (PROOF).
- [7.e.33] L385, d3 L37: "`C(j)` is provably NOT a product, because 'all struck' is not a per-gear condition". Class (ii) (PROOF).
- [7.e.34] L395, #4: "Pre-registered threshold `2m + 3` REFUTED (12 of 70)". Class (i).
- [7.e.35] L402, #11: "it refuted the pre-registration that odd `m` would fall short". Class (i) ("10 of 10 wheels").
- [7.e.36] L403, #12: "this is WHY the covering bound goes vacuous in use; pre-registration P3 refuted". Class (i).
- [7.e.37] L404, #13: "the pre-registered ceiling `A <= 400` is refuted (419)". Class (i).
- [7.e.38] L407, #16 d6 L65: "the zone record has NO available upper bound ... the conjecture in disguise, and the record says so exactly: the zone's bottom stratum is the family `(1,1)`, two primes two apart, so bounding the zone record above IS bounding the gaps between twin primes". Class (iii).
- [7.e.39] L409, #18: "non-periodicity belongs to the in-use machine, not to a gear machine as such; the excess is a Buchstab excess". Class (iii).
- [7.e.40] L413-419, O-W1: "CLOSED 2026-09-06: PROVED in top_machine_7.md (L73 ...)". Closed as proved on paper; "Not yet in the kernel". (The "Blocks the valves?" paragraph below it, L423-426, still reads "all three are currently MEASURED for that reason ... This is Slot B's first target.")
- [7.e.41] L428-437, O-W2: "CLOSED 2026-09-06: the loaded record rule L69 ... What remains beneath it is the complexity of `min_U D_L(U)` ... (the classes cannot be decoupled on 3,611 of 5,006 loaded sets): a complexity question, not a structural one." Closed as proved (KERNEL), with the remainder closed by label.
- [7.e.42] L444-453, O-W3: "CLOSED for the universal regime ... It is a computational reach limit, not a structural gap". Closed as proved for one regime; the rest by label.
- [7.e.43] L455-461, O-W4: "Attack. None that is not the conjecture: L65 proves an upper bound is a twin-gap bound ... it is the target itself, named exactly". Class (iii).
- [7.e.44] L482-490, O-W6: "the branch says they are as large as the large-gear wheels already scanned and were out of budget ... Blocks the valves? No." Not run; reason written is budget.
- [7.e.45] L492-497, O-W7: "DISCHARGED 2026-09-06 by research/proof/law_register.md (W1-W85 and X1-X8 with dated prior-art verdicts: 14 known, 18 known variant, 38 new, 22 standard tool, 1 refuted ...)". Closed by the register.
- [7.e.46] L549, X4: "stride containment fails for the middle: the manifold's period `prod (q, Q]` is far above `Q`, so only third-tier gears above THAT period contain a full manifold period, and those are silent on ranges below it". Class (ii) (FACT by reasoning; KERNEL `not_spans_below`).
- [7.e.47] L553, X8: "the stronger reading is settled negatively: 'a bottom period with no third-gear strikes at all' exists by CRT only at heights where gears beyond the avoided set are active; exposure there is not twin-ness". FACT by reasoning; no instance quoted.
- [7.e.48] L568: "O-X1 closed" (`CutMono` proved for every prime `q >= 5`). Closed as proved (KERNEL).

### f. LOOSE ENDS

- [7.f.1] L43-45: "Running as this is written, not counted: the engine's monotone functional (O-M3, research/proof/monotone_functional.md); the register's W95-W102 rows and docs/novel entries." No outcome in L1-569.
- [7.f.2] L108: M26 "the recorded per-`J` flank envelope's conditional step is flagged in the file". L125: M30 "partly KERNEL, the identity written". L143: M24 "partly KERNEL".
- [7.f.3] L151: the machine DFT, "prior art not yet checked".
- [7.f.4] O-M1 (L192-204): "`L(M)` bounded, and `L_pad(M)` bounded ... the padded half `L_pad` is untouched and grows"; attack named ("A uniform cap on `L_pad` of the shape of the bare cap ... or a direct bound on the padded alphabet from the corridor's padding laws"); "Blocks the valves? Yes, as understanding."
- [7.f.5] O-M2 (L206-216): "The chain statement `Q*_J(M) <= F(M) + q'` for `J >= 3`, on the band ... there is no local certificate for that band"; attack named ("Extend the CRT row search / LP-duality certificate scheme from the short-letter row to the whole band"); "It is the one object still open INSIDE the window".
- [7.f.6] O-M3 (L218-226): "Nothing on the tree bounds a dictionary's extremes by its predecessor's ... The candidates are named and never run (node 4.i.b.ii): legal-word density per opening by depth, all-pad density, the order variance."
- [7.f.7] O-M4 (L228-235): "The pinned letter as a law ... the certificates are the answer."
- [7.f.8] O-M5 (L237-243): "`A(K)` exact to `K = 12` ... no induction step exists"; "The residual is a lower bound on the tiler function `h_S(L)`".
- [7.f.9] O-M6 (L245-250): "Named in docs/proofs/README 'Not proved, and said so' and never closed ... Attack. None on the tree."
- [7.f.10] Engine measured rows left with "no mechanism" or unfollowed: #9 (L169), #10 (L170), #15 (L175), #16 (L176), #18 (L178), #19 (L179), #24 (L184); #20 "not followed" (L180); #14 "what stays heuristic is the rate-to-maximum step" (L174).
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

### g. CONSTRUCTION ARGUMENTS

- [7.g.1] Adding a gear (L64-66): "Adding a gear `q'` makes `q'` copies of the period, each opening dying in exactly two of them". Completed (M17, KERNEL).
- [7.g.2] Square-root effectiveness (L73-74): "Inside the window the engine is EFFECTIVE only up to the square root: by theorem (E) a column with `6k - 1 > q` is blocked under `{5..q}` iff blocked under `{5..floor(sqrt(6k + 1))}`." Completed (M6, PROOF).
- [7.g.3] M7 (L95): "a gear exposes nothing below its own square". Completed (KERNEL).
- [7.g.4] M15 (L90): "the blocked run through a column struck by every gear is always exactly 1". Completed.
- [7.g.5] M35 (L112): "an old gap is fused in exactly 4, 3 or 2 of the `q'` copies and is an interior piece in 0, 1 or 2: junction availability never collapses, only piece size does". Completed (PROOF).
- [7.g.6] M46 (L129): "the junction condition is a congruence mod `q'` and the old machine is periodic mod `P` coprime to `q'`, so a junction is an ORDINARY opening and the maximum flank sum at junctions IS `F_2(M)`". Completed (PROOF).
- [7.g.7] M40 (L127): "every gear is a sole striker in any above-record stretch". Completed (PROOF).
- [7.g.8] The glue route (L163): "every step of the glue construction is tooth-invariant, so no glue argument can prove the constant". Stops there.
- [7.g.9] O-M1 (L200-204): "`L` is the only unbounded ingredient of the engine's own grammar; every finite-depth statement about the engine ... is conditional on it." Stops at L202-204: "`L` bounded is not structural on the family ..., so a proof must use the teeth."
- [7.g.10] O-M3 (L218-222): "The closure is proved: the depth-`m` dictionary of `M + q'` with multiplicity is determined by the depth-`K_m` dictionary of `M` ... a deterministic finite-depth recursion on exact objects whose extremes are the records." Stops at L221-222: "Nothing on the tree bounds a dictionary's extremes by its predecessor's."
- [7.g.11] Domino machine (L278-280): "a strike never comes alone - its partner is exactly 2 away - so the manifold is a DOMINO MACHINE, and everything metric follows from that." Completed (d1 L3, KERNEL).
- [7.g.12] Free manifold (L283-285): "the record is `F_top = 2m - (m mod 2)`, decided by the parity of the gear COUNT and not by the gears' sizes at all". Completed (d1 L17, KERNEL). Stops for the loaded case at L432-437 (O-W2).
- [7.g.13] No anchor (L295-298): "folding needs a gear leaving at most two slots, i.e. `g <= 4`; what the smallest gear fixes instead is the metric ... and what the gear count fixes is the record, and neither fixes the other." Completed (d2 L34, d5 L59).
- [7.g.14] Forbidden gap 4 (L309): "`n` and `n + 4` open implies `n + 2` open: a gap of exactly 4 is impossible". Completed (KERNEL).
- [7.g.15] Collision law (L330): "three gears share a position only if two do the same job"; "the record cover is a perfect tiling for even `m` and wastes exactly one unit for odd `m`". Completed for gears `> L + 1`.
- [7.g.16] Parity (L342, L347): "the long letter `g-2` is odd and is the only parity-crossing piece"; "`F_3(G) = 3m` EXACTLY, with no parity defect, because the solid triomino tiles and the gapped domino does not". Completed.
- [7.g.17] Additive form (L358): "a core gear in a longer window contributes `2 ceil(L/g)`, not 2". Used as the reason the additive form fails with a core.
- [7.g.18] No saturation (L374): "`F_range` is LINEAR in the largest gear ..., because the gear zone is `[1, Q]` whatever `N` is; and above the zone added gears keep merging blocks". Completed (PROOF).
- [7.g.19] Spectrum (L382, L385): "the spectrum decides the run record and CANNOT decide `F_top`, whose positivity is that of an alternating sum"; "`C(j)` is provably NOT a product, because 'all struck' is not a per-gear condition". Stops there.
- [7.g.20] Zone record (L407): "the zone's bottom stratum is the family `(1,1)`, two primes two apart, so bounding the zone record above IS bounding the gaps between twin primes". Stops there.
- [7.g.21] Self-similar tiers (L521-523): "Every tier is a machine of the same construction ..., so every manifold law, being stated in `(smallest gear, gear count)` only, applies to it verbatim at its own split." Qualified at L546: "the mex and parity laws only where its smallest gear exceeds `2 m_k` (which fails from tier 3 on)".
- [7.g.22] Home strike or echo, the exhaust cap (L525-527, L550): "a strike by an exhaust gear `p > C` on `n` leaves only two possibilities ..."; "so an open pair of bottom + middle there is a twin prime, for every `q`, to infinity - nothing above `Q` touches the window `(Q, Q^2]`". Completed (KERNEL).
- [7.g.23] Stride containment (L528-533): "it has at most one multiple - hence at most two struck pair positions - inside any window of that period, while the machine's own pattern repeats in full there ... a gear never spans its own tier, and a gear of tier `k + 2` never spans tier `k + 1`." Stops at L533-535: "The stack therefore turns the root into a LADDER OF WINDOWS ..., each rung asking 'machines `1..k+1` leave an open pair in `(P_k, P_k^2]`', with the same missing instrument at every rung."
- [7.g.24] X7 (L552): "theorem (E) already says the effective machine at a column is exact, so the stack's shape is fixed - known machines + one in-use machine ... + valves, on a zone of tranquillity - and the missing instrument is the same at every rung". Stops there.
- [7.g.25] X8 (L553): "'a bottom period with no third-gear strikes at all' exists by CRT only at heights where gears beyond the avoided set are active; exposure there is not twin-ness". Stops there ("settled negatively").

LANE 02 COMPLETE
