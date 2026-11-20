# docs/novel/jk-growth-discriminator.md

## Objects

1. **j_k(P(z))** - L17-20: "the largest gap between consecutive `n` for which every `n + E_i` is coprime to the primorial `P(z)`, maximised over admissible `k`-tuples `E`."
3. **Model (B)** - L51-52: "the layered Erdős–Rankin construction `(P2')`, a **theorem**, `j_k >> z (log z)^{2k-1}` up to `loglog` powers".
4. **The k-axis method** - L46 / L59-61: "TRADE THE z-AXIS FOR THE k-AXIS"; "**The separation is `(log z)^{k-1}` and `k` is free.**"
5. **The D-reduction and m** - L91-95: "With `D = prod_{p <= k+1} p`, j_k(P(z)) = D * (m + 1), m = the longest run [1, m] coverable by k NON-ZERO classes mod p for each prime k+1 < p <= z."
6. **The search** - L105: "Branch on *which prime covers the leftmost uncovered position*."
7. **Canonical form** - L112-116: "Committing prime `p` at position `j` is rejected when an earlier commit `(j', p')` has `j' ≡ j (mod p)` and `p' > p` ... exactly the \"always take the smallest available prime\" ordering survives."
8. **Bound v3 (prefix-window capacity criterion)** - L121-125: "For *every* prefix `[j, x]` of the residual window, the number of still-uncovered positions must not exceed the capacity of the free classes *restricted to that prefix*: for each free prime `p` with `f_p` classes left, the `f_p` largest values of `#{uncovered ≡ r (mod p)}, r ≠ 0`."
9. **delta_k(z), N, model_k(z)** - L149-154: "`delta_k(z) = prod_{p<=z}(1 - min(k,p-1)/p)` (exact, no asymptotics), `P(z)` the primorial, `N = delta_k P`"; "model_k(z) = (P/N) log N = log(N) / delta_k" ("the expected largest gap among `N` points thrown on a cycle of length `P`").
10. **R_k(z)** - L156: "`R_k(z) = j_k(P(z)) / model_k(z)`".
11. **Q_k and the calibrated fraction f_k** - L170-173: "`Q_k = R_k/R_1` (which removes the transient)"; "f_k = log(Q_k(z_1)/Q_k(z_0)) / ((k-1) · log(log z_1 / log z_0))".
12. **a_k, e_k** - L192-193: "Fit `j_k ~ z (log z)^{a_k}` by least squares of `log(j_k/z)` on `log log z` and put `e_k = a_k - k`."
13. **The engines** - L288-295: `jk_cover.py` "reference engine (Python DFS + SAT)"; `jkcov6.rs` "the fast engine (reduced lattice, canonical form, `v3` bound)"; `jkcover.rs` "the unreduced engine, kept as an independent cross-check"; `jk_run.py` "two-phase parallel driver (witness, then seeded split infeasibility proof)".
15. **The ZM ILP and its k-class form** - L430-438: "binary `x_{i,j}` for each prime `p_i` and class `j ∈ {1..p_i−1}`, with `Σ_j x_{i,j} = 1` per prime, a covering constraint per position, and an objective `Σ 2^{m_2−k} y_k`"; "`Σ_j x_{i,j} = 1` becomes `≤ k`". SAT form: `research/jk_sat29.py` (L439-441).
16. **The fitted shape with c** - L392-393: "`z (log z)^{k + c(k-1)}` with `c ≈ 0.45`".

## Laws, each with its status

1. **Exact values** - L25-34 and L341-345. j_3 = 6, 24, 78, 180, 306, 612, 972, 1398 at z = 3..23; j_4 = 30, 150, 420, 1230, 2340, 3810 at z = 5..19; j_5 = 180, 930, 2070, 5490 at z = 7..17. Status L41-44: "exact in both directions: a *witness* ... and an *exhaustive proof* that one more position cannot be covered." Round-29 details L347-350: "`j_3(P(23)) = 1398` — `m = 232`; 7.38e9 nodes"; "`j_4(P(17)) = 2340` — `m = 77`; 351,958 nodes, 0.345 s"; "`j_4(P(19)) = 3810` — `m = 126`; 99,408,318 nodes, 448.8 s".
2. **The D-reduction** - L87-99: "REDUCTION (proved ...)"; "`D = 2` at `k = 1` ..., `D = 6` at `k = 2, 3` ..., `D = 30` at `k = 4, 5`".
3. **Search depth** - L108-109: "the depth is bounded by `sum_p min(k, p-1)`, since each branch commits one class."
4. **Canonical-form effect** - L118-119 (measured): "at `k = 1, z = 29`: 476,683 nodes → 3,801."
5. **Validation** - L132-139: twelve brute-force cases "all equal"; "Fourteen published `A048670` values reproduced exactly (`z = 3..47`)"; "Nine published `A288815`/`A072753` values reproduced exactly (`z = 2..31`)"; SAT engine "agrees with the DFS wherever both reach". L142-143: "Twenty-three published values reproduced exactly".
6. **R_1 calibration** (measured) - L159-162: "`0.590, 0.471, 0.487, 0.411, 0.406, 0.376` over `z = 7..23` and then `0.350, 0.367, 0.354, 0.342, ..., 0.361` all the way to `z = 113` — a small-`z` transient and then **flat to within 4% over eighteen further values**."
7. **R_2 drift** (measured) - L166-168: "`0.791` at `z = 7` to `0.889` at `z = 73` (`0.821 → 0.889` on the clean window `z = 23..73` ...) — a real **+8% drift** where model (A) needs 0% and model (B) needs **+37%**."
8. **f_k table** (measured) - L179-185: 7..13: 1.599 / −0.282 / −0.104 / −0.310; 7..17: 1.116 / 0.229 / – / 0.014; 7..19: 0.882 / 0.251; 23..73: f_2 = 0.257; 7..73: f_2 = 0.720.
9. **a_k, e_k (round 28)** (measured) - L196-202: a_k = 0.921, 2.614, 3.556, 4.757, 6.724; e_k = −0.079, 0.614, 0.556, 0.757, 1.724.
10. **e_k (round 29, corrected)** (measured) - L384: "e_k = -0.08, 0.61, 0.73, 1.45, 1.72 at k = 1, 2, 3, 4, 5"; L390: "e_k / (k-1) = 0.61, 0.37, 0.48, 0.43 at k = 2, 3, 4, 5".
11. **Pre-registered post-transient steps** (measured) - L368-371: "`k=3`, 19 → 23 | 1.2100 | 1.2084 | **−0.13 %** | 0 % | +13.4 %"; "`k=4`, 17 → 19 | 1.4426 | 1.3768 | **−4.56 %** | 0 % | +12.2 %". L374-375: "the pre-registered model-(A) prediction was **1398** and the answer is **1398, exactly, to the unit**, against model (B)'s 1590."
12. **Split-proof rule** - L335-337: "*a branch-and-bound split is a proof only when the incumbent is a fixed point of the run.* If any worker improves it, the parts stop partitioning and the answer is a lower bound."
13. **k = 2 DFS node counts** (exact) - L223-226: 150; 2,577; 53,560; 1,491,366; 55,917,112 at z = 13..29, ratios 17.2, 20.8, 27.8, 37.5; "The ratio itself grows about 1.30× per step" (L228).
14. **k = 3 DFS node counts** - L405-406: "11,740 → 556,927 → 50,867,900 → 7.38e9 at `z = 13, 17, 19, 23`) give per-prime ratios 47.4×, 91.3×, 145.1×, themselves growing ≈1.75× per step".
15. **SAT conflict counts** - L445-452 (k = 2: 131; 1,570; 14,503; 178,618; z = 29: 2,952,407; ratios 12.0×, 9.2×, 12.3×, 16.5×) and L462-467 (k = 3: 8,889; 201,771; 8,710,802; ratios 22.7×, 43.2×). L469-472: "**CaDiCaL proved `j_3(P(23)) = 1398` outright — both directions, one process, no split ... in 831 s on one core**".
16. **Sequence state** - L55-57: "**A072753 and A288815 have both carried exactly 21 terms since June 2017**"; L246-256 record reads (A072753 19 terms at n = 3..21, a(19) "first published as 355 and **corrected to 364**"; A048670 b-file to n = 64).
17. **Model separation at k = 2** - L54-55: the two readings "only separate by 2.6–3.6× at `z = 151..251`".
18. **(P2') finite-range factor** - L208-210: "`(P2')` carries a `C^k/B^{2k}` factor which is about `0.03` at `z = 73, k = 2`; the construction \"does not exist below `log z ~ 300`\"".

## Regularities whose mechanism is open

1. L387-395: "the excess is a **consistent fraction** of what (B) demands — e_k / (k-1) = 0.61, 0.37, 0.48, 0.43 ... the truth looks like `z (log z)^{k + c(k-1)}` with `c ≈ 0.45`: **strictly between (A) (`c = 0`) and (B) (`c = 1`), and at the same place at every `k`**. ... it is the shape a future model has to reproduce." mechanism: open.
2. L373-375: at k = 3, z = 19 → 23 the model-(A) prediction "was **1398** and the answer is **1398, exactly, to the unit**". mechanism: open for the exact hit.
3. L370-371 and L375-376: R_3 moves −0.13 % and R_4 moves −4.56 % ("The `k = 4` step moves the *other way* from (B)."). mechanism: open.
4. L159-164: R_1 "flat to within 4% over eighteen further values" (z up to 113). Read as the method's own bias "≈ 0"; the reason given is that at k = 1 "the two models coincide and the truth is known".
5. L166-168: R_2 "+8% drift" on z = 23..73, between the two models' requirements (0 % and +37 %). mechanism: open.
6. L187-190: "on every matched window `f` falls steeply as `k` rises."
7. L453-454: "The solver's growth ratio is **flatter** than the DFS's at every step." mechanism: open. (For the DFS's own steepening at k = 3 a reason is given, L407-408.)
8. L228: at k = 2 "The ratio itself grows about 1.30× per step." mechanism: open.

## Construction arguments

1. L89-91: "every prime `p <= k+1` has `cap = p-1`: it kills all but one class, the survivors lie in a single class mod `p`, and the problem rescales."
2. L99-101: "**Class 0 is excluded** because a *maximal* covered run has an uncovered position on each side; translating one of them to 0 forbids class 0 at every prime."
3. L106-109: "Every uncovered position has the same option set (a prime whose committed class contained it would already have covered it), so the leftmost position is as good a branching variable as any and gives the tree a prefix structure".
4. L112-115: "`p` was free at that time and the same class covers `j'`, so the identical class set is reachable by committing `p` first."
5. L121-126: the prefix-window capacity bound; "Short prefixes are where large primes are weakest (one position per class)".
6. L314-319: "a worker whose `best` has risen prunes *more* above the split depth, visits *fewer* split-depth nodes, and its global `leafctr` counter diverges from the other workers'. The parts `leafctr % nparts == part` then need not cover the tree."
7. L156-157 and L175-177: "**Model (A) says `R_k` is constant in `z`; model (B) forces it to grow like `(log z)^{k-1}`.**"; "under model (B) `f_k` is the same at every `k`. That equality is the `(k-1)` scaling".
8. L406-408: k = 3 node ratios are "steeper than `k = 2`'s, because each prime carries three classes and the branching factor at every node is larger."
9. L437-438: "**Generalising it to `k` classes is one character**: `Σ_j x_{i,j} = 1` becomes `≤ k`."
10. L475-477: "§9a's defect is a property of *splitting* a branch-and-bound; a single-process UNSAT proof cannot have it."
---

## The owner's words

None. (The first-person sentence quoted at L424-425, "I did not build an ILP, and I do not know how much it would buy.", is the round-28 lane's own statement, not the human's.)

## Open leads

1. L229-230: "`z = 37` ≈ 15 h (**the next purchasable rung for this vehicle**)" (k = 2). Not picked up.
2. L482-483: "`j_3(29)` was **not launched** — a ~17-hour single-threaded job cannot finish inside a round."
3. L491-493: "What none of this settles: a tuned portioned ILP with branch-and-cut, symmetry breaking and warm starts — ZM's actual vehicle — is a different program from this one and was not tested."
4. L394-395: the c ≈ 0.45 shape "is the shape a future model has to reproduce." No model follows.
5. L47, L55: "*one exact `h_2` beyond `p_n = 73`* ... That number has not been bought".
6. L281-282: "The conjecture should be restated with that distinction visible." (The restatement is in jk-family.md L225-238, not in this document.)
7. L275-278: "**(P3)**, \"is the polylog exponent exactly 3?\"" - evidence "about the range, not about the asymptotic".
8. L33-34 and L345: cells left "–": j_5 at z = 19 and 23, j_4 at z = 23, j_3 beyond 23.
9. L259-260: "the new values `180, 306, 612, 972` give a fresh search key." No search with that key is recorded.
