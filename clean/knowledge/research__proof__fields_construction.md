# research/proof/fields_construction.md

## Objects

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

## Laws, each with its status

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
- [1.b.68] E8 "the column is hit iff (i, j) != (1, 1)": PROVED by E1-E3 (L733).
- [1.b.69] F1: PROVED (E3) (L739). F2 inclusion-exclusion: "PROVED as an identity (finite inclusion-exclusion)" (L740). F3: "PROVABLE by count" (L741). F4: "this is where step 8 lives" (L742). F5 "the (1, 1) cell is positive in every section": "= step 8. MEASURED to c_5 and to 10^7 on the finer sections. OPEN" (L743).
- [1.b.70] Joint table, twin cell against independence on five sections: ratios 0.86, 0.86, 0.99, 0.92, 0.93, MEASURED (L779-785);

## Regularities whose mechanism is open

- [1.c.1] Field 4 on [121, 16129): "77 / 84 / 0 (no column has both members in field 4)" (L88); "it never hits both members of a column on this section" (L92-93); field 5 "0 both" (L104). mechanism: open. (On the base-5 section the four-factor field has 335 "both members", L120.)
- [1.c.2] "every field's largest least factor is exactly the largest prime g with g^j below the section's top (D4 holds with equality in the sense that the bound is attained: 89 for three factors, 29 for four, 13 for five, 7 for six, 5 for seven)" (L125-127); D5 "MEASURED exact (equality) at p = 11..53" (L142). The bound is proved; the equality is measured with mechanism: open.
- [1.c.3] "the class split of every field is even to within 1%" (L127-128). mechanism: open for the factor-count fields.
- [1.c.4] "every field prefers opposite-class consecutive members (ratios 0.56-0.72 against 1.0 for no preference) and no field runs longer than 8 members in one class" (L159-161). mechanism: open.
- [1.c.5] "the three-factor field's commonest gap is 3 S-steps, not 1, a spacing the semiprime field does not have" (L161-162). mechanism: open.
- [1.c.6] The real squared vector leaves a blind offset "always (27 of 27 steps); its count sits inside the random spread at every step" (L433).
- [1.c.7] Finer statement: "the property is measured (0 exceptions to 10^7) and its only visible reason is the size of the failing set" (L464-465).
- [1.c.8] "the middle gears at phases g^2 mod h with no visible structure" (L522).
- [1.c.9] First-twin depth: "to 5 .. 19 in 2; never deeper" (L540-541); "no first twin is blind past 19" (L546).
- [1.c.10] O (d): "the first twin is below it in 542 of 544 ranges; 19% of all twins" with reading "the first twin arrives long before the newest gear acts" (L559). 2 exceptions, mechanism: open.
- [1.c.13] S (i): band kills by tenth of the range "10.1, 10.0, 10.0, 9.9, 10.0, 10.1, 9.9, 10.0, 10.0, 9.9%: uniform across the strip" (L674); S (iii) "the cofactor y | prime 89.1% of the time; sits in the middle of its strip" (L676). mechanism: open.
- [1.c.14] M3: "B does not depend on d (mean B by d: 3.7 .. 5.4 across d = 2 .. 28 on the wheel 19, no trend)" (L515-516).

## Construction arguments

- [1.g.1] B3 (L36): "the square field cannot cover a stretch: the number of columns it hits in [a, a + l) is at most the number of primes whose squares land there". Completed (PROVED); no stop.
- [1.g.2] B6 (L39): "a gear's first new strike is its square: below p^2 every strike of gear p is an echo of a smaller gear; at p^2 it is new". Completed (PROVED).
- [1.g.3] G1/G2 (L196-200): "the class split is even to within one member because the member g . m has the class of g times the class of m and m runs over the survivors, which alternate"; "m >= g and m < 16129 / g < g^2 means m has no factor below g and is below g^2, so m is prime". Completed as stated.
- [1.g.4] Gear field alone (L229-238): "(m is a single number, so each lower gear removes one residue in h; two classes of the fold)"; "it is the single-tooth wheel of the gears below g ... carried to the line by multiplication by g".
- [1.g.5] Smooth field (L263-270): "the machine {5..g} composing only with itself"; "its gaps grow without bound, so it never covers a section on its own". Stops there (L270).
- [1.g.6] What a gear adds (L313-315): "what gear g adds to the struck set when it is added to the wheel is exactly its part-G field (its strict part plus its powers times higher survivors), and everything else it strikes was already struck." No continuation.
- [1.g.7] Below the next square (L320-323, L343-349): "Below the next prime's square g'^2 every composite member has least factor <= g, so every kill is by the gear field of a gear of the machine"; "a gear strikes its own column only at itself, and it is prime".
- [1.g.8] The unwinding (L390-417): "Every kill in the new range is an element of an earlier range carried up by one gear" (L390-391); "The origin is a square, so the phase of every lower gear's copy is the SQUARE of g's own residue" (L400-401); "the machine's next section is the lower wheel read at the squared position of the gear the lower wheel just produced: the hand-up in phase form" (L412-414).
- [1.g.10] Blind classes (L479-481): "From a square origin, gear h can strike offset i only if -6i or 2 - 6i is a square mod h. Offsets where neither is a square are blind to h for EVERY square origin".
- [1.g.11] Top comb (L497-504): "g^2 = t^2 mod h, so h's multiples near the square are h m with m in S just above g^2 / h = g + t + t^2/h".
- [1.g.12] Root and square (L511-515): "B(r) <= L(r) at every root, but only because L(r) grows with r (L >= 2r/3) while B is bounded by the wheel's record".
- [1.g.13] Two gear fields on one column (L576-577, L591-594): "A column with both members composite is killed by two DIFFERENT gear fields (a gear cannot divide both 6k - 1 and 6k + 1)"; "the left member's least factor g and the right member's least factor h are linked by R - L = 2, so the pair's density is the wheel's count ... which is not the product of the marginals".
- [1.g.14] Bands (L601-610): "g^2 = r^2 (mod h), and the first strike of h above the square is at e = s h - r^2"; "every band echoes it at 1/q".
- [1.g.15] Exclusion / location statement (L664-666, L713-716): "a twin of (g^2, g'^2) is a survivor of the small comb that is not a product of a prime in (sqrt g, g] with a survivor of the matching short interval near q g, for any q"; "the twins are the offsets that lie on none of the progressions above, every progression being given by g alone".
- [1.g.16] E6 (L731): "no field is periodic ... while the overlay of any finite gear set is periodic with period the product of the gears". Completed (PROVED).
- [1.g.17] The union (L745-756): "every relation is an identity (E); the union's coverage is inclusion-exclusion whose correction terms are the joint distribution (F2-F4), and the twin is its (1, 1) cell (F5)".

## The owner's words

- [1.d.1] L3-4: "Owner's instruction: break each striking part out into a field, prove each field's behaviour systematically, then deal with their relationships bit by bit."
- [1.d.2] L169-170: "Owner's instruction: a field type for each gear and its composites, starting with its own square."
- [1.d.3] L243-244: "Owner's instruction (2026-09-12): a field containing just the composites of the gear and the lower gears."
- [1.d.4] L280-282: heading "The fourth kind: each gear's composites of itself and only higher gears" / "Owner's instruction (2026-09-12)."
- [1.d.5] L319-320: "Owner's instruction (2026-09-12): start with the machine {5}, look below 25 across all the fields, then bigger machines, and see which fields locate the twins."
- [1.d.6] L362-364: "Owner's instruction (2026-09-12): not the imprint (CRT, sieve) but the mechanism: pull the machine apart one step at a time, see how each field advances, how the fields' elements shift relative to each other, as numbers, as offsets from an origin."
- [1.d.7] L424-425: "Owner's instruction (2026-09-12): find which squared vectors leave a blind offset inside a stretch as long as g's own square gap."
- [1.d.8] L474 heading "M. Keep looking: what the square origin gives, exactly" (not attributed in the text), and L523-524: "M1 and M2 are the mechanism the owner asked for in the numbers: offsets from the origin that point to where the openings concentrate."
- [1.d.9] L626-627: "Owner's instruction (2026-09-12): each structure says where twins are not, hence where they are; use all of them."
- [1.d.10] L690: "Owner's instruction (2026-09-12): each result has specific locations."

## Open leads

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
