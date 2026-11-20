# docs/novel/farey-chebyshev-spectrum.md

## Objects

2. `A = BS + (BS)^T`: "Let B = diag(blocked), S the slot shift, and A = BS + (BS)^T, the Hermitian part of the blocked walk whose nilpotency index is F(M). A is the adjacency matrix of the graph on Z_P with an edge {k, k+1} exactly when k+1 is blocked." (L28-31).
3. Path graphs `P_g`: "a gap of g slots contributing P_g" (L33-34).
4. The Farey image: distinct eigenvalues "2cos(pi a/b) over reduced fractions a/b in (0,1) with b <= F+1" (L39-40); Hall's distribution "with a HARD GAP at 3/pi^2 of the mean" (L22-23).
5. The sector's other operators: "diag(w) S^t + h.c. with w a 0/1 vector" (L72-73); "the deep window operators (BS)^n = diag(v_n) S^n" (L76-77); "The cross-machine word-level transfer matrix H ... block-triangular with an INTEGER diagonal (q' - #distinct residues)" (L78-80).
6. `Sigma(b) := sum_{g = -1 (mod b)} W_1(g)` (L177).
7. Holes: gap lengths in `1..F` that are not realised (L203-209, table L219-228).
8. The loss rule: "`b` is absent iff every multiple of `b` in `[2, F+1]` is `hole+1`" (L231-232).

## Laws, each with its status

1. PATH-DECOMPOSITION THEOREM: "A is the disjoint union over the machine's gaps of PATH graphs ... spec(A) = union over gaps g, with multiplicity W_1(g), of { 2 cos(pi j/(g+1)) : j = 1..g }" (L33-37). Status: PROVED "(two lines, above)" (L115); "dense `eigvalsh` at machine 11 (385 levels) agrees with the path prediction to 1.3e-15; the path/gap bookkeeping ... is asserted at machines 13/17/19/23" (L117-120).
2. COROLLARY 1 as published: "#distinct = |Farey(F+1)| - 2 = sum_{b=2}^{F+1} phi(b) ~ 3 (F+1)^2/pi^2", with a table for y = 11..37 (L39-54). CORRECTED in round 26 (L203-209): "`#distinct = sum { phi(b) : b >= 2 and b | g+1 for some REALISED gap g }`"; corrected counts 21, 41, 113, 183, 363, 549, 981, 1,813, 2,467 at y = 11..41 against published 21, 45, 119, 211, 383, 603, 1,085, 2,455, 2,595 (L219-228). "Only machine 11 (whose spectrum has no holes) was right." (L230).
3. COROLLARY 2 as published: "s_min/s_mean > 3/pi^2 = 0.30396 - a HARD GAP"; `<r~>` 0.72055 to 0.70460, "The value sits at 0.703, ABOVE GUE" (L56-70). CORRECTED in round 26 (L243-269): on the true level set `<r~>` is 0.7206, 0.6306, 0.6785, 0.6507, 0.6876, 0.6982, 0.6897, 0.6788, 0.6938 at y = 11..41; "`P(s < 0.1 mean) = 0` exactly at every machine"; "`s_min/s_mean` is not monotone and dips below the Hall constant at m37 (0.2422)". Floats, labelled.
4. COROLLARY 3: "Every operator of the form diag(w) S^t + h.c. with w a 0/1 vector has maximum degree 2, hence is a union of paths and cycles, hence has spectrum inside {2cos(pi a/b)} u {2cos(2 pi a/b)}"; the deep window operators "are NILPOTENT, spectrum {0} with multiplicity P at every depth"; `H` "has a bounded, hugely degenerate spectrum" (L72-81). Status: degree-2 argument PROVED (L116).
5. THE DICHOTOMY: "where the spectrum is RICH the operator FACTORISES (Poisson by Berry-Tabor); where the operator does NOT factorise the spectrum is either DEGENERATE (Farey-Chebyshev, or integer) or EMPTY (nilpotent)" (L83-86).
6. THEOREM (multiplicity): "mult(2 cos(pi a/b)) = Sigma(b) := sum_{g = -1 (mod b)} W_1(g), independent of `a`" (L177-178); Mobius inversion "`W_1(b-1) = sum_{t >= 1} mu(t) Sigma(tb)`"; "`F + 1 = max{ b : Sigma(b) > 0 }`" (L184-187). Status: "proved (one paragraph each) and assertion-gated" (L275-276).
7. (i) PARITY: "every eigenvalue multiplicity of `A` is EVEN, except that of the eigenvalue `0` (`b = 2`)", "Asserted exactly at m11..m29 for every `b <= F+1`"; "`A` never has a simple Perron eigenvalue, and the maximal gap never occurs exactly once" (L193-201). Rests on the cited mirror parity law ("the only gap length with an odd count is `1`", L193-194).
8. THE LOSS RULE: "exact at all nine machines ... `loss = sum over holes h of phi(h+1)`, e.g. `phi(85) + phi(88) + phi(90) = 64 + 40 + 24 = 128` at m41 - predicted before the run and matched exactly" (L230-239).
9. Hole lists: y = 13 `{9}`; 17 `{17}`; 19 `{19,24}`; 23 `{24}`; 29 `{41,42}`; 31 `{54,56,57}`; 37 "13 holes (73..87)"; 41 `{84,87,89}` (L219-228).

## Regularities whose mechanism is open

1. "every observed hole lies in the top half of the range (the spectrum fills monotonically from below)" (L233-234): nine machines, zero exceptions, mechanism: open.
2. "The hole list is a spectral observable: an arithmetic-selection object nobody can predict" (L239-241).
3. On the true level set `<r~>` moves between 0.6306 and 0.7206 with no trend stated (L248-257).

## Construction arguments

1. Path decomposition: "Between consecutive openings at slots m and m+g the vertices m..m+g-1 are chained and the edge {m+g-1, m+g} is absent, so A is the disjoint union over the machine's gaps of PATH graphs" (L31-33). Completed.
2. "Every operator of the form diag(w) S^t + h.c. with w a 0/1 vector has maximum degree 2, hence is a union of paths and cycles ...: always degenerate, never repulsive." (L72-75). Completed.
3. The dichotomy: "The growth of the non-tensor sector happens exactly in the nilpotent direction, which has no spectrum at all. So NO operator of this machine can be GUE" (L86-88). The line
4. Multiplicity: "`b | g+1`, and for a FIXED `b` the values of `a` coprime to `b` arise from exactly the gaps `g = -1 (mod b)`, each contributing once" (L174-175). Completed.
5. Parity: "By the mirror parity law ... the only gap length with an odd count is `1`, so `Sigma(b)` is odd iff `b | 2` ... `A` never has a simple Perron eigenvalue, and the maximal gap never occurs exactly once." (L193-201). Completed, resting on the cited law.
6. "deleting levels only lengthens spacings, so a subset of a set with a hard gap keeps it" (L260-261). Completed for the absolute gap; the ratio form

## The owner's words

1. "Round 21 (`eigenvalue-statistics.md`) tested the human's Riemann/GUE hunch on the machine's TENSOR operators and found Poisson" (L11-12). The human's wording is not quoted.

## Open leads

1. "Not yet checked (agent without web access)" (L152); round-26 material "not yet checked" (L277-278).
2. "any spectral attack on F is circular unless it goes through the nilpotent (spectrum-free) direction - which is precisely the arity-free/nilpotency route the round-22 spine is about" (L132-135). Pointer only.
3. "an arithmetic-selection object nobody can predict" (L240): the hole list itself has no rule in this document.
4. The observation that holes lie in the top half ("the spectrum fills monotonically from below", L233-234) is used in the loss rule but open.
5. Section 5's statement "the distinct-level count is an exact function of the paired Jacobsthal value, so a spectral statistic of the operator determines F and vice versa" (L146-148) predates the round-26 correction (L203-209) and is not revised in place.
6. Parity corollary asserted at m11..m29 only (L199).
