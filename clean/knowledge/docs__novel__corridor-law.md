# docs/novel/corridor-law.md

## Objects

1. Padded link: "a killed run whose two kills sit a multiple of q' apart (same tooth of the new gear), which costs a gap of at least q' in the old machine" (L5-7).
2. Slot and gear: "Slot k = the pair (6k-1, 6k+1); gear q >= 5 blocks k iff k = +-(6^{-1}) (mod q) (teeth +-u', u' = round(q/6))" (L13-14).
3. Corridor mod 35: "the 15-residue exposed set E = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33} left twin-eligible by gears 5 and 7" (L14-15).
4. `carrier steps`: "the set of base residues r mod 35 such that r and every partial sum r + offset lie in E" (L15-17).
5. Two adjacent equal padded links of gear q': "occupy openings at r, r + g, r + 2g with g = q' mod 35, i.e. a three-term arithmetic progression inside E" (L20-21).
6. Equal shape (1,1) and unequal shapes (1,2)/(2,1): step lists `[g, g]`, `[g, (2g) % 35]`, `[(2g) % 35, g]` (L33-37).
7. Feasible: "not corridor-obstructed; it does not mean the configuration occurs" (L41-42).

## Laws, each with its status

2. `equal_padding_forbidden_classes`: the g < 35 coprime to 35 with `carrier [g, g] = ∅` are `{1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}`; `equal_padding_forbidden_card` = 12 (L23-26). Status: KERNEL-CHECKED, `proofs/TierA.lean`, "kernel `decide`; no `native_decide` in the ledger" (L68-75).
3. `no_adjacent_padded_41 : carrier [41, 41] = ∅` - "at 37->41 (g = 6), r, r+6, r+12 all in E has ZERO solutions" (L30-31, L73). Kernel.
4. `padding_shape_dichotomy : ∀ g < 35, gcd g 35 = 1 → (carrier [g, g] = ∅ ↔ carrier [g, (2g) % 35] ≠ ∅ ∧ carrier [(2g) % 35, g] ≠ ∅)` (L33-34, L76). Kernel.
5. `no_adjacent_equal_padded`: "carrier [q, q] = ∅ implies no two adjacent equal padded links of gear q exist anywhere" (L71-72). Kernel.
6. Completeness "(lateral r17, script-verified)": "a shape with n openings can be blocked by gear q only if q <= 2n, so for n <= 3 openings the mod-35 test IS the entire corridor - these verdicts are complete over ALL moduli, not a mod-35 shadow" (L39-41). (L99 and L151 state the completeness as "n <= 5 openings".)
7. Related shape law: "consecutive padded links separated by j in {0,1} only, feasibility a function of q' mod 210 - is SCRIPT-VERIFIED for every prime to 4000 (lateral r16) but is a separate, weaker-status statement" (L81-83).
8. Related kernel context, `proofs/Corridor.lean`: `exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count` "(294 of the 1225 gap pairs mod 35 are jointly infeasible)", `no_chain_of_forbidden` (L84-86).
9. r16 AP lemma: "no 4 openings in AP with difference q'" (L94-95), named as seeded by this law; status not given in this document.
10. "the r14 padding lemma's spectrum threshold (2q' > F(M)) expires at 37->41" (L55-56).

## Regularities whose mechanism is open

1. The dichotomy: "wherever the equal shape (1,1) is infeasible, both unequal shapes (1,2)/(2,1) are feasible, and vice versa - a perfect complementary split of the 24 classes" (L36-37). Kernel-decided; the document's only account is "the proof is a finite check over 35 residues" (L62). mechanism: open for the complementarity.
2. Exactly half: "12 of the 24 residues mod 35 coprime to 35 forbid the configuration outright" (L9-10). Finite check; reason: open for the count being half.
3. Shape law "padded separations j in {0,1} only" with a `q' mod 210` criterion, zero exceptions "for every prime to 4000" (L81-83, L95); "not kernel-checked" (L112). mechanism: open.

## Construction arguments

2. "two adjacent equal padded links of gear q' occupy openings at r, r + g, r + 2g with g = q' mod 35, i.e. a three-term arithmetic progression inside E" (L20-21), hence impossible for 12 classes "by the (5,7) corridor alone, with no input from the machine's gap spectrum" (L9-10). Completed for the 12 classes; for the other 12
3. "a shape with n openings can be blocked by gear q only if q <= 2n, so for n <= 3 openings the mod-35 test IS the entire corridor" (L39-41). Completed (script-verified).
4. "Padded structure is the sole escape from the literal cap (docs/novel/literal-cap.md), so laws capping padded shapes are what keeps merge runs short." (L91-92).

## Open leads

1. "It marks 41->43 as the first step with NO obstruction of any kind (with F monotone), a banked prediction (first double-padded run at 41->43)." (L96-97). No outcome recorded here.
2. "Polignac-type generality: whether the 12/24 classification transfers to general even gap d (the analogous corridor for the pair {0, d}) is open in the corpus" (L110-111).
3. "the shape law's q' mod 210 criterion is verified to 4000 but not kernel-checked" (L111-112).
4. "part of the padded-span control (C)/(E) infrastructure around the open flank bound (D)" (L108-109).
5. "Method template: state a shape as a step list, compute `carrier`, get a machine-free permanent verdict; completeness for n <= 5 openings means mod 35 suffices." (L98-99). The completeness bound is written "n <= 3" at L40 and "n <= 5" at L99 and L151; the document does not reconcile the two.
