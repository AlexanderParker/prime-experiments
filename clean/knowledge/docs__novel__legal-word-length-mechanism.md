# docs/novel/legal-word-length-mechanism.md

## Objects

2. **Legal letter** - L9-10: "a gap value v is a LEGAL LETTER for g if v mod g is 0, +d or -d with d = 2*6^{-1} mod g".
3. **Legal word** - L10-12: "a word of consecutive gaps of M is LEGAL if every letter is legal and the nonzero classes strictly alternate (padded letters, class 0, are transparent)."
4. **L_g(M)** - L12-15: "the length of the longest legal word that occurs as consecutive gaps of M; it equals A_kill(M -> g) - 1 (the largest number of consecutive M-openings one phase of g deletes, minus one) and J_max(M) - 2 (the depth beyond which the word-legal spectrum Q*_J is empty)."
5. **The naive counting model** - L18-19: "N = prod(q-2) gaps, each in the three classes with probability 3/g, independent".
6. **The refined independent-letter model** - L20-23: "Replacing 3/g by the REAL class densities of the legal alphabet in M's exact gap histogram ... and adding the alternation transfer matrix (growth rate p0 + sqrt(p+ p-))".
7. **The realisability CSP and its two halves** - L38-39: "open constraints: the teeth of the open points; cover constraints: every interior slot blocked".
8. **The cover-only relaxation** - L39-40: "Relaxing ALL open constraints - asking only whether any slot of M blocks the punctured interior".
9. **occ(q'; M)** - L84: "the counted padded-gap census occ(q'; M) that Constructor named".

## Laws, each with its status

All measured; L68: "No proof of either half."
1. **Identity of the three quantities** - L12-15: L_g(M) "equals A_kill(M -> g) - 1 ... and J_max(M) - 2". Checked L63-65: "V2 = D_g - 1 asserted against anchor235/chain_depth.py at g = 7..29 and against the recorded A_kill values at every next-prime cell by research/gate_mechanic_r30.py section C".
2. **Naive model against truth** - L19-20: predicts "8 at m29, 9 at m31, 10 at m37, 13-18 at m47 - where the truth is 3, 3, 2, 4."
3. **Refined model against truth** - L23-25: "brings the independent model to 3.7, 4.0, 4.0 at m29, m31, m37 - within one unit of the truth at every scanned machine."
4. **Window counts, real / model** - L27-32: "for gear 31 on m29 the counts are 8.02e6 / 8.02e6, 13,000 / 15,100, 4 / 279 at lengths 1, 2, 3; for gear 37 on m31 (full lower period, 6.2e9 gaps) 1.148e8 / 1.15e8, 70,964 / 175,000, 216 / 1,610, 0 / 2.5; for gear 41 on m37 the model predicts 3,900 legal 3-windows and there are none, and already the 2-windows are 27 against 10,500 on a 1% sweep".
5. **Gear 41 on m37, 2-words** - L31-32: "every realised 2-word carries the padded letter 41; the pure alternation (14,27) is unrealised".
8. **Screens** - L75-77: "The word vehicle's free screens (alphabet, spectrum caps, phase saturation at every gear) are exactly one length too generous at 7 of 8 machines."
9. **Measurement coverage** - L61-63: "exact cyclic scans at m11..m29, the machine-31 full lower period streamed from the machine-29 memory map, a 12-of-1147-chunk deliberate partial at m37".

## Regularities whose mechanism is open

1. L24-25: the refined independent model is "within one unit of the truth at every scanned machine." No proof.
2. L32-34: "The last unit or two of L are decided by an arithmetic collapse of occurrence counts (a factor 8-400 to infinity) that no density sees." The attribution (to the cover half) is measured, open.
4. L41-43: the pure alternations "are killed by gears 5 and 7 jointly through their open constraints (the corridor mod 35)". Measured.
5. L75-77: the screens "are exactly one length too generous at 7 of 8 machines." The eighth machine is not named and no account is given.
6. L20: the truth sequence "3, 3, 2, 4" (m29, m31, m37, m47) is not monotone; no account given.
7. L31-32: at gear 41 on m37 "every realised 2-word carries the padded letter 41".

## Construction arguments

1. L8-12: the gear's two teeth fix the legal alphabet - "gear q blocks k iff k = +-6^{-1} mod q" gives letters "0, +d or -d with d = 2*6^{-1} mod g" and "the nonzero classes strictly alternate".
2. L21-22: "the legal values are 3-6 specific gap sizes whose frequencies are far below 3/g".
4. L43-45: "So the words that would lengthen L die because their blocked pattern does not occur in M at all (an F_J-type statement about M's blocked runs), or, for the alternation only, because of the corridor."

## Open leads

1. L68: "No proof of either half."
2. L83: "Whether L(M) = A_kill(M -> q') - 1 is bounded (the project's crux)".
3. L83-85: "the size of the counted padded-gap census occ(q'; M) that Constructor named; the deletion-ladder / increment-law slack."
4. L72-75: "the target \"(B) L(M) bounded\" splits into a histogram statement (the class densities of the legal alphabet - three to six gap sizes - fall with the machine like the letter frequencies do) and a one-unit arithmetic collapse; a bound on L needs the first and then the cover half for the last unit." Neither part is taken further here.
6. L90-93: "Not yet checked (no web access in the lane)"; search terms listed.
7. L62-63 and L31: m37 rests on "a 12-of-1147-chunk deliberate partial" / "a 1% sweep"; m47 has a naive prediction and a truth (L20) but no refined-model value (L24 lists m29, m31, m37 only).
