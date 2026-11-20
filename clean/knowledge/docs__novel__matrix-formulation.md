# docs/novel/matrix-formulation.md

## Objects

1. **V_q** - L21: "For each gear (prime q >= 5), on V_q = Z^q".
2. **D_q** - L23: "D_q = diag(teeth {u, -u}), u = 6^{-1} mod q (blocking projector)".
3. **E_q** - L24: "E_q = I - D_q (exposure projector)".
4. **S_q** - L25: "S_q = cyclic shift, S_q e_r = e_{r+1}".
5. **C_q** - L26-27: "C_q = sum_r a_q(r) S_q^r (circulant of the exposure indicator a_q)".
6. **Perm and the machine-level operators** - L29-36: "CRT identifies Z_P (P = prod q) with the tensor product of the V_q: there is an explicit permutation matrix Perm with S_P = Perm^T ( (x)_q S_q ) Perm ...; E_(M) = Perm^T ( (x)_q E_q ) Perm (machine exposure projector); C_(M) = Perm^T ( (x)_q C_q ) Perm (machine circulant)".
7. **c_q(g)** - L44: "c_q(g) = trace(E_q S_q^g E_q S_q^-g) = (C_q C_q^T)[g, 0]".
8. **B and the blocked-walk operator B S** - L55: "B = I - E_M".
9. **Lift-tensor-delete** - L65-67: "adding gear q' is the operator move E_new = E_P (x) E_q', S_new = S_P (x) S_q' on the P x q' tensor grid - the CRT-recombined period of length P q' is never materialised."
10. **Transfer matrix T** - L71-73: "T[g, w] = coef(w) [sum(w) = g] maps the old machine's word-population vector to the new machine's gap histogram by one exact integer mat-vec."
11. **Word-level matrix H** - L77-79: "the square word-level matrix H (fusion coefficients between words) exactly predicts the new machine's WORD populations, pairs included".
12. **Eigen-scale** - L89-90: "The floor q'-2j-2, normalised (q'-2j-2)/(q'-2), is Harvester's eigen-scale".
13. **Per-gear spectrum** - L94-95: "hat_q(j) = -2 cos(2 pi j u / q)".
14. **Renewal operator R** - L192-193: "the renewal operator R = sum_v G_v".

## Laws, each with its status

All script-verified in `research/matrix_machine.py` unless marked; "integer arithmetic throughout ...; floats appear only in the two lines labeled FLOAT" (L140-143).
1. **CRT tensor identities** - L32-39: "all verified as exact integer matrix identities at machine 11 (dim 385) and mod 35."
2. **Open count = trace** - L41-42: "|E(M)| = trace((x)_q E_q) = prod_q trace(E_q) = prod (q-2). Verified == census at machines 11, 13, 17."
3. **Autocorrelation / corridor** - L44-49: "the Wiener-Khinchin identity C_q C_q^T = sum_g c_q(g) S_q^g holds as an exact integer matrix identity - Lateral's three-case law {q-2, q-3, q-4} is the autocorrelation row of the squared circulant. The mod-35 corridor: trace(E_35 S^g E_35 S^-g) = c_5(g) c_7(g) for all g (70/70 exact)".
4. **Depth-sum identity** - L50-54: "sum_j W_j(g) = trace(E_M S_P^g E_M S_P^-g) = prod_q c_q(g) ... Verified exactly against direct window censuses at machines 11 and 13, g = 1..40."
5. **F(M) = nilpotency index of B S** - L55-64: "B S = (x)_q S_q - (x)_q (E_q S_q)"; "Verified by exact matrix powering: dense 385x385 at machine 11 (index 7 = F), sparse exact at machines 13 (index 11) and 17 (index 18); sparse cost 185,782 nnz-ops at machine 17".
6. **Merge law as operator** - L67-70: "F(M+q') = nilpotency index of (I - E_P (x) E_q')(S_P (x) S_q'). Verified at three merge steps: {5,7,11}+13 -> 11, {5,7,11,13}+17 -> 18, {5,...,19}+23 -> 34".
7. **Paired-Holt transfer matrix** - L73-76: "Verified EXACT for every gap value at all four validated rungs ([5,7,11,13]+17, [..17]+19, e=344 +17, and the e=102 one-residue Holt collapse); the diagonal coef((g,)) equals the c-law of item 2 at every value."
8. **Word-level H** - L79-83: "verified for all 150 words of length <= 2 at rung 1, with a closure certificate (zero contributions at source length 9). H is block-triangular by word length (same-length entries are only the diagonal), so its eigenvalues are its diagonal EXACTLY".
9. **Eigenvalue floor law** - L85-88: "coef_diag(w) = q' - #distinct{(t - p) mod q'} >= q' - 2(j+1) (j = word length), with equality iff the j+1 window points are in general position mod q'."
10. **Modal values** (measured) - L89-93: "CONFIRMED attained and modal at lengths 1-3; at length 4 the floor is attained (115 words) but the MODAL value is 8 = floor+1 (118 words)".
11. **DFT diagonalisation** - L94-97: the spectrum "is precisely the eigenvalue list of the circulant C_q of item 2 (FLOAT check < 1e-9 for q = 5, 7, 11, 13 ...)".
12. **Golden characteristic polynomial** - L98-107: "charpoly(C_5) = (x - 3)(x^2 - x - 1)^2" (sympy, exact); "the largest non-Perron |eigenvalue| is phi EXACTLY; phi/3 is an exact eigenvalue ratio, and full character enumeration at machines 35, 385, 5005 finds max non-DC |eig|/DC = phi/3 with multiplicity exactly 2 (gear 5's +-2 mode only; FLOAT, labeled)."
13. **Operation counts** - L170-180: open count "53 diagonal-read ops vs ~170,170 census sieve+scan ops at machine 17 (x3200)"; histogram "x6 ... x11 ... x17 ... x12"; "F by sparse nilpotent powering: 185,782 nnz-ops at machine 17 vs ~1e16 dense-equivalent"; "spectrum: closed form per gear, O(sum q) vs O(P log P) FFT."
15. **Cross-check values** - L143-145: "the F ladder 7/11/18/25/34 (k-frame), open counts prod(q-2), the four paired-Holt rungs, the c-law closed form".

## Regularities whose mechanism is open

1. L196-201: the gap-value Markov chain "over-predicts deep qualifying runs by GROWING factors (x49 at machine 29 depth 3; size floors x4.4/x12.6/x40 with depth) ... the machine is MORE anti-correlated than any pair-based spectral bound." mechanism: open for the extra anti-correlation is given.
2. L90-93: at length 4 the modal value is floor+1 (118 words against 115). Reason attached: "residue collisions mod q' are generic once window sums pass q'. That correction to \"generic = modal\" is a measured event, not a fit."
3. L104-107: "max non-DC |eig|/DC = phi/3 with multiplicity exactly 2" at machines 35, 385, 5005 (attributed to "gear 5's +-2 mode only").
4. L80-81: the closure certificate "zero contributions at source length 9" - stated without account.

## Construction arguments

1. **CRT is a tensor product** - L29-33: "CRT identifies Z_P (P = prod q) with the tensor product of the V_q ... (slot shift = tensor of per-gear cyclic shifts)".
2. **Counts are traces** - L41-42 and L51-52: "prod_q trace(E_q) = prod (q-2)"; "because the trace of a Kronecker product is the product of the per-gear traces."
3. **Blocking is a complement of a product** - L58-61: "B S = (x)_q S_q - (x)_q (E_q S_q) (a DIFFERENCE of two Kronecker products; B itself is NOT a tensor product - blocking is the complement of a product)". L121-124: "why F is a joint-space quantity (the subtrahend factorises, the difference does not)."
4. **Merge without building the period** - L65-67 (quoted under a.9).
5. **Triangularity gives the eigenvalues** - L81-83: "H is block-triangular by word length (same-length entries are only the diagonal), so its eigenvalues are its diagonal EXACTLY".
6. **Floor law** - L85-88 and L91-92: equality "iff the j+1 window points are in general position mod q'"; "residue collisions mod q' are generic once window sums pass q'."
7. **Sparse powering** - L177-179: "the operator has <= one nonzero per column, so exact powering costs O(P) per step".
8. **No contraction on the exact frame** - L192-195 (quoted under e.1).
9. **The interior is a disjunction** - L206-208 (quoted under e.4).
10. **H works across machines only** - L201-202 (quoted under e.5).
---

## The owner's words

1. L5-6: the entry was "Established round 20 (implementation task, human matrix directive)." The directive itself is not quoted anywhere in the document; only this label.

## Open leads

1. L214-215: "Holt's p-independent eigenvector import (flagged unused by Harvester) is the named next step." Not picked up in this document.
2. L212-214 and L219-221: "the well-posed spectral question now lives on the word-level H"; "(D)'s remaining content is an eigen/structure statement about H's non-triangular sector at fixed machine - open."
3. L147-150: "Kernel-checkable candidates (finite integer statements): the Kronecker splitting of B S at a fixed machine; charpoly(C_5) = (x-3)(x^2-x-1)^2; C_q C_q^T = sum_g c_q(g) S_q^g per gear; a fixed rung of the word-level H identity." None is recorded as kernel-checked here.
4. L79-80: the word-level H is verified only "for all 150 words of length <= 2 at rung 1".
5. L216-218: "nilpotency-of-BS is an exact operator characterisation of the paired Jacobsthal value; the golden charpoly is a quotable exact constant of the twin sieve." Not developed.
6. L292-294: arXiv:2512.03288 "unrefereed, claim class far beyond its method - flagged, not endorsed".
