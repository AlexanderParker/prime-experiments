# Theory tree (clean room)

## Project profile

- Tree file: this file. Branch documents and scripts: `work/` (one folder per node).
- Root question: are there infinitely many twin primes? The answer's form, in the owner's
  words: "a known object we can point at and say 'this is always in the window, because the
  machine works this way, and nothing the machine does can prevent it'".
- Vocabulary: `MACHINE.md`. One word per object. Engine, valves, manifold, exhaust; window,
  section, stretch; gear, tooth, strike, opening, column, member; copy, leg, twin node; field
  ids as in the fields explorer.
- Evidence: PROVED (proof or kernel name); MEASURED (range, exception count); FALSE AS STATED
  (statement and instance); OPEN (statement and next test). Exact computation and certificates
  before sampling. Only statements for every machine size count as results.
- Compute: 20 cores, 16 GB, memory is the limit. No sub-agents unless the owner asks.
- Standing directions: `CLAUDE.md`, `OWNER.md`.
- Index of prior results: `knowledge/INDEX.md`. Check the cards a node names before testing, so
  no test is repeated.
- Law register: laws on the cards keep their names. New laws made here are numbered C1, C2, ...
  in this file.

## The tree

- **ROOT.** Infinitely many twin primes. OPEN.
  - **W. The window statement** (the owner's boxing). For every prime q the window (q, q^2]
    holds a twin. Sufficient for the root (PROVED, the frame). OPEN.
  - **R. The RANGE statement** (the owner's target). For every machine q some copy
    (30j - 1, 30j + 1) in (q, q#] has both legs prime. Equivalent to the root. OPEN at K:
    "for every twin node s >= 29 the least twin node t above s exists and satisfies
    t + 2 <= s#". Cards: range_proof, range_generality_ledger, range_line_map, range_kernel,
    range_kernel2, theory_tree.
  - **S. Survival** (line 3 of the owner's argument). "no mechanic of the machine blocks the
    gaps permanently". Lines 1, 2 PROVED; line 4 PROVED from line 3 (`OwnerArgument.lean`).
    OPEN at line 3. Card: loop_algorithms.
  - **T. The walk's termination.** "a landing place exists in (sqrt q, q] for every q". The
    walk's steps PROVED; landings MEASURED on every machine to 20000, 0 exceptions. OPEN.
    Cards: locator, anchors_walk, walk_fields, recursive_walk.
  - **P. The primorial flip.** "the stripes of P_s have a gap at some t at most
    (q^2 - 1)/(2 P_s)". MEASURED: a twin among the landings at all 299 machines 11 to 2000.
    OPEN. Card: recursive_walk.
  - **F. The field proof draft.** Every lemma but E4 in the kernel. OPEN at E4.
    Card: field_proof_draft.
  - **M. The self-similar map.** "turn m of the manifold at Q is the engine's window at
    sqrt((m+1)Q): the same object at every scale". Nothing built on it yet. OPEN: write the map
    as an exact statement between machines and test what it carries from one scale to the next.
  - **X. Existence without position.** "just knowing there exists any position regardless of
    where it's located would be proof." OPEN: an object the window carries by construction.
  - **V. The blind offset.** "which squared vectors leave a blind offset within
    (g'^2 - g^2)/6 columns". Every earlier arrow exact. OPEN. Card: fields_construction.
  - **Y. The moves of the Riemann proof.** Six moves, each beside the machine's nearest object,
    in `RIEMANN.md`. OPEN, first test: write the twin statement for polynomials over a finite
    field in the machine's words and list each device its proof uses beside the machine's
    counterpart.
  - **U. The tools not yet tallied.** Bitwise patterns, transfer matrices, gap-word languages,
    order theory, the torus, generating functions: which have been run on which object. OPEN:
    make the tally from the cards, then run the untried ones.

## Log

- 2026-11-21. Clean room created from the 51-lane reading of the project. No node worked yet.
