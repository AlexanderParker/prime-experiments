# research/proof/fields_closed_forms.md

## Objects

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

## Laws, each with its status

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

## Regularities whose mechanism is open

- c.1 (L43-44) The longest open run of each gear field: "3, 7, 18, 30, 62, 82, 130 columns for g = 5..23, measured". The scaling "g/6 times the wheel's largest survivor gap" is given; no formula is written for the wheel's largest survivor gap itself.

## Construction arguments

- g.1 (L14-16) "between consecutive primes p < p' the columns (p^2 - 1)/6 + 1 .. (p'^2 - 1)/6 - 1 are all open to the square field, and the square field has no member strictly between p^2 and p'^2." Complete (kernel name given).
- g.2 (L42-46) "the gaps of the gear field are g times the gaps of the wheel's survivors, so the longest open run of columns is g/6 times the wheel's largest survivor gap".
- g.3 (L56-58) "the field's gaps grow without bound, so from any column the next open column is x + 1 or x + 2 except at the finitely many smooth members below any bound." Stopped there.
- g.4 (L67-72) "an interval is free of field j iff for every prime g <= sqrt(y) the interval divided by g is free of field j-1 (the range rule read for opens); the longest field-j-free ranges are alignments of scaled prime gaps".
- g.5 (L73-75) "field j hits only the teeth of the gears g with g^j < P^2 ..., so inside a section the deep fields are located by a few small gears".
- g.6 (L79-84, L88-90) "The gear fields partition the composites of S by least factor ..., so the overlay is their disjoint union ... each term CLOSED"; "every composite is smooth for its largest factor".
- g.7 (L90-94) "Opens: the twins, located by the two-tooth certified mex form ... No formula in n; a bound on the walk is the record of the machine on a stretch, the object of step 8."

## The owner's words

none (no instruction, idea or prediction is attributed to the human in this document; L3 refers to the field types "built in research/proof/fields_construction.md" without attribution).

## Open leads

- f.1 (L93-94) "a bound on the walk is the record of the machine on a stretch, the object of step 8. This is the one open locator that is not closed".
- f.2 (L69-72) "the longest field-j-free ranges are alignments of scaled prime gaps": one instance is given (field 2 on [121, 16129)); nothing further on the alignments in this document.
- f.3 (L22-23) The prime field: "No formula in n on the record".
- f.4 (L44) "(3, 7, 18, 30, 62, 82, 130 columns for g = 5..23, measured)": measured to g = 23 only.
