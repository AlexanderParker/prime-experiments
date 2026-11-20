# Review 2026-11-14: phase 2, built from the 51 lane files

Coverage: 51 of 51 lanes read (280 tracked markdown files, 13.22 MB). Lane 50's last stretch
(theory_tree.md L5316-6137) was read and written by the managing session; every other lane by a
fresh-context reader. The three set-aside items were not on disk and were read by nobody.

How this file was built. The lists are mechanical: scripts in `tools/` split the lane files by
brief letter and filter by the readers' own tags; nothing was dropped or reworded. What the
managing session has read itself, line by line: section d (owner's words) of lanes 01 to 17; the
filter of owner items with negative follow-through across all 51 lanes; lane 10's island witness;
lane 17's keystone lines; theory_tree.md L5316-6137 in the source. Sections c, e, f, g of the
other lanes have been counted and filtered, not yet read through. That is stated so nothing
below is taken for more than it is.

Correction, 2026-11-21: the splitting script had skipped documents whose headings sat at a
different depth from the rest of their lane file (twelve documents and stretches, about 5% of
the items). It is fixed and the lists were rebuilt. Totals now: 373 documents and stretches;
objects 7,069; laws 9,890; unexplained regularities 3,695; owner's words 1,275; closings 6,109
(tagged label 1,123, tagged count 589); loose ends 3,918; construction arguments 5,088. The
counts quoted below are the earlier ones and run about 5% low.

## 1. The ledger of objects and laws

- `by_letter/a_objects.md`: 6,703 object entries over 361 documents and stretches.
- `by_letter/b_exact_laws.md`: 9,298 law entries, each with its stated status.
- `phase2/ledger_index.md`: per-document counts.
The ledger is in lane order, which is the order of trust: owner's words, constructions, working
documents, agent logs, wall and verdict documents, theory tree. It is not de-duplicated: the
same law recorded in two documents appears twice, with both sources.

## 2. Lines closed by a label or as "a count"

- 5,862 closings recorded. Reader tags: (iii) closed by a label 1,084; (iv) closed as "a count"
  578. All of them: `phase2/closings_label_or_count.md` (449 KB). Every one is reopened by default.
- Ranking: `phase2/rank_documents.md` orders the documents that hold such closings by the number
  of unexplained regularities the reader recorded there, then by the number of exact-count phrases
  ("0 exceptions", "N of N"). It is a count of what readers wrote, not a judgement. Top of the
  order: alignment-rules.md (77 unexplained, 21 label/count closings); rule_register_2026-09-20.md
  (63, 25); agents-shared rounds 20-24 (47, 16); refiled_by_object.md (44, 12); harvest_lanes.md
  (36, 20); objects_ledger.md (35, 11); range_proof.md L298-822 (30, 21); theory_tree.md
  L2893-4057 (27, 30); loop_algorithms.md entries 44-94 (27, 22); theory_tree.md L5316-6137
  (26, 16); theory_tree.md L1-666 (25, 20).
- A caution found while reading, stated as a fact about the items, not a verdict on them: some
  "0 exceptions" items are statements stronger than the target (for example the island witness:
  a twin in the arc of length d above q^2 for every prime q in (1487, 200000], 17,748 primes,
  0 exceptions). The count of exceptions does not by itself say whether an item is a forced
  structure or a rate that has stopped producing exceptions; each has to be read.

## 3. The owner's ideas with no recorded follow-through

Full compilation with quotes and sources: `phase2_owner_ideas.md` (lanes 01-17) and
`phase2/owner_not_followed.md` (all lanes, 45 items by wording). The ones whose record ends
without an outcome:

1. The self-similar map (2026-09-07): "turn m of the manifold at Q is the engine's window at
   sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an ascent."
   Recorded: "ladder retired as a framing; no further development in this document."
2. The walk's termination (owner's corrected assessment, 2026-09-13): "the walk is a working
   locator algorithm ... What is missing is a termination proof: that a landing place exists in
   (sqrt q, q] for every q." No termination proof on record; the direct construction (squares and
   roots) landed 2258 of 2258 with termination "left as one line".
3. The primorial flip walk (2026-09-14): "flip on the machine's primorial, then flip back on
   partial primorials"; a twin among the landings at all 299 machines 11 to 2000; left open as
   "the stripes of P_s have a gap at some t at most (q^2 - 1)/(2 P_s)".
4. Existence without position (the_wall L479): "we don't have to see position ... just knowing
   there exists any position regardless of where it's located would be proof." The wall names
   "an invariant the window carries by construction that forces an opening without naming the
   column" as the target and the island witness as "the only candidate on record"; no
   follow-through on a mechanism for it is recorded there.
5. The tools list (theory-tree skill): bitwise operations on the strike patterns, transfer
   matrices and their eigenstructure, formal languages for gap words, order theory, topology of
   the torus, generating functions. Which were tried is not recorded in that document. (Several
   have documents of their own in docs/novel; a per-tool tally has not been made.)
6. The rule register's list of "experiments asked for as pattern discovery but carried out as
   counts" in 13 documents. "Nothing in the file records these being redone."
7. The frequency and phase look: "ABANDONED EARLY", with the directive of 2026-08-23 asking for
   it to be re-entered; listed among ideas "never followed up" in the harvest archive.
8. The zones (W11: repeating, non-repeating, silent gears): "Named, not yet formalised."
9. One decision left to the owner: the existence clause at every non-top U- prime is "proved
   only by a counting argument ... whether it counts is the owner's decision"; no decision
   recorded, and "Also missing: a residue-level (non-counting) argument for any gear."

## 4. Loose ends

3,731 entries in `by_letter/f_loose_ends.md`. Not yet read through by the managing session
except lane 50 (47 entries, 14 of them in the last stretch).

## 5. The construction arguments

4,792 entries in `by_letter/g_construction_arguments.md`, each with the line where it stopped.
Read so far by the managing session: lane 50's (116). The stopping lines that recur in those:
"it pins a phase, not a length" (gear-5 lock); "what remains is d_0 <= W, the first twin above
q, decided by the bottom machine's diagonal alone" (theorem E); "The flank brick cannot be
fitted by structure at the junction" (junction theorem); "it is a decision procedure, not a
bound: F never enters it" (pinned arithmetic); "Acting enters only as trial division on one
copy" (mirror pairs under acting). This section is the one the owner asked to be read most
closely and it is the largest part still unread.

## 6. Where the record itself stands (from lanes 16, 17, 50)

The owner's last target is the RANGE statement: for every machine q some copy
(30j - 1, 30j + 1) in (q, q#] has both legs prime. On record: 21 kernel modules; RangeWall
(nextprime(X)^2 < X# for every X >= 7); the single unproved statement K ("for every twin node
s >= 29 the least twin node t above s exists and satisfies t + 2 <= s#"), with K <=> RangeAll;
Lemmas 1-28 and N1-N28 proved by argument; fourteen mechanism hypotheses tested exactly with
0 proofs. Not proved.

## 7. Step 3, first pass: the moves in the Riemann note against the machine

The note (alpo.ge/remark.pdf, 4 pages) describes its method as a list of moves. Its Lean archive
was scanned as text and not compiled, at the owner's word. Each move, the machine's nearest
object on record, and status:

| Move in the note | Nearest object on the machine's record | Status here |
|---|---|---|
| A positivity that is equivalent to the target, proved by a determinant | The mean-height identity and Loss/Gain form of not-Range(q) (theory tree c.xxxvi-xxxvii) | Identity on record; no sign forced |
| Multiplicity: make one object vanish many times at each counted point | Sole strikers, waste, record saturation (every gear a sole striker inside a record, 68 of 68) | No analogue of "many times" found |
| An integer divisible by much and small in size must vanish | Congruence locator: "a class silent against [7, X] has N divisible by X#/30", hence at most one per period (RangeWall) | Already used, at multiplicity one |
| Pigeonhole up a tower in which the count is an exact power | The stack by squares, the derivation tower P^k, the (5, 7) tree | Towers on record; none has an exact-power count |
| Seesaw: one measurement taken two ways across a dual pair | Gear and cofactor ("acting is cofactor order"; joint redundancy) | Already used |
| Extra averaging over a family to close the last gap | Tooth-family counterfactuals; dilation of the gap by a unit | Used as a null, never as a proof step |
| Flip and fixed point | Home pair as the one self-mirror survivor; real mirror walks; "multi-step walks reach exactly the landings one flip reaches" | Already on record |

Correction to what the managing session told the owner on 2026-11-21 before the last lanes were
read: the two "candidates" offered then (fixed point of a flip; all flips as one group) are both
on the record already, as the home pair and as the composition law of the mirror walks.

Result of the first pass: no move of the note transfers to a proof step here. The one move with
no counterpart on the record is multiplicity. Not proved; nothing new tested yet.
