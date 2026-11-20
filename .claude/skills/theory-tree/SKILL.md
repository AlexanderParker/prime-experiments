---
name: theory-tree
description: Run an open research question as a theory tree - construct a theory, test it, observe, interpret the patterns, branch - with pre-registration, mechanism-first reporting, every node's status kept on a nested tree and every end without a proof left open, parts built in their own coordinates before their interactions, a parts ledger as the gate to interaction work, formalisation in the same round, and a rule against re-deriving known results. Use for any line of enquiry, agent brief, or round write-up in a research project that keeps a theory tree file.
---

# Theory tree

A method for working an open question the way a researcher does: construct a theory, test it,
observe the results, interpret the patterns, see whether the patterns can be described, make a
theory about the patterns, repeat. Each repeat is a branch. Depth is preferred when a theory
seems strong, breadth when the idea is exploratory. The question itself is the root; the aim is
to arrive at something you can point at and say "this is always so, because the system works
this way, and nothing it does can prevent it."

## The project profile

Everything specific to one project lives in the header of that project's tree file, not in this
skill. Read it first. It should state:

- the tree file's location and the folder for branch documents and scripts;
- the root question, in the project's own words, and the form an answer must take;
- the fixed vocabulary (terms that have caused confusion before, with their one meaning), and
  the rule that new objects get names that cannot be confused with the main objects; an
  analogy's term is kept only while it names exactly one object, and is retired the moment a
  finding has to be bent to fit it;
- the evidence standards (what counts as exact, measured, proved; which tools certify);
- compute and memory limits per lane and in total, and how many lanes run at once;
- which model each kind of lane runs on, decided by the nature of the task: lanes whose
  output is judgement (formalisation, prior-art checks, the clean-context construction of an
  interaction) on the strongest model; lanes whose output is a bounded scan or census, gated by
  the manager's re-run, on the cheaper one;
- standing directions from the project owner;
- the index of prior results to check before opening any branch;
- the law register: one project-wide numbering of laws, so two documents never both issue
  "L30" (cite by number, never by document position).

If the project has no tree file yet, create one with that header and an empty tree and log.

## Before opening a branch

1. Read the project's index of prior results and the tree (branches, their status, where each
   one stands). Every branch is live: a branch without its proof is open at the exact statement
   where the work stands, and can be picked up from there. Do not repeat a test already run;
   never re-derive a result the index already has.
2. Say what the branch could find that is NOT already known. If the honest answer is "a
   restatement of a known result in the project's language", do not open it. The exercise is to
   find new rules and relationships, not to translate known ones. A known result met on the way
   is noted and mapped in one line; a fuller translation is written only when it seeds a genuine
   investigation, and is labelled as seeding context.
3. Name the parent. A branch is a child of the node whose observation spawned it, or one of the
   root's formulations. Say which observation, in one sentence.
4. Name the deliverable in the owner's words when the owner has named one (a closed form for X,
   a proof of Y). Every transform, table and side-measurement in the branch serves it; the final
   report puts it first, with its exact hypothesis, or says exactly where it stands and what the
   next test is.

## Running the branch

5. Pre-register before computing: the theory, the testable predictions with numbers, what would
   refute each, a scorecard, and the child to open next if a prediction fails. Write them into
   the branch document first. Record the owner's own predictions on the scorecard too, so a
   refutation in the owner's favour is visible. Never pre-register an ending for the branch. A
   refuted prediction refutes that one statement; the branch stays open and moves to its next
   child.
6. Test at the project's evidence standard. Prefer exact computation and certificates to
   sampling; report at the extremes and at the mechanism, never averages alone.
7. Observe and report the mechanism first: which parts of the system, which states, what forces
   the outcome. Name a standard theorem or known result it resembles only after the mechanism is
   described, and only in a prior-art line. "Explained by X" is a description of a mechanism, not a
   proof that the property persists.
8. Turn, do not finish: at the first sign that a sub-question is re-deriving a known result,
   say so in one line and turn the work to what the system adds beyond that result. The branch
   stays open.
9. State every law with its exact hypothesis, in the part's intrinsic parameters (its smallest
   component, its component count, its range), never in terms of where the part sits. A law
   stated that way holds automatically for every copy of the part elsewhere in the system; that
   is how self-similarity is obtained for free, and how a law's true hypothesis (often weaker
   than the one first written) is found.
10. Check the regime. A law with a hypothesis is worth exactly the fraction of actual use in which
    the hypothesis holds. Measure that fraction. A closed form valid where every component is
    large, used where the components are small, is a different object, and the branch says which
    regime it is in ("free" versus "loaded", or the project's own words).
11. Interpret against the root: does the finding move toward the answer's required form? What
    would break it, and why can the system not do that? If neither can be answered yet, record
    it as a FACT (an identity, a position rule) and write what is missing and the child that
    looks for it. If the remaining gap restates the root question, write that gap as an exact
    statement and keep the node OPEN on it: a restatement is a new coordinate on the root, and
    it is worked like any other open statement.

## Parts, then interactions

When a branch has found an object that behaves (a path, a pattern, a record), work it the way
the owner set out: How does the system build it? Which parts of the system contribute to its
shape? Is each part measured individually, understood, and proven? If the parts are proven, the
work is to prove how their interactions produce the shape.

- Inventory the parts, each with its status: proven (cite the proof), measured, or new.
- List the interactions already proven (pairwise laws), count which of them the object actually
  uses, and name the lowest-order interaction that is not yet proven on the way from the parts
  to the shape. That interaction is the next child branch.
- Rank observed features of the shape by the order of interaction needed to explain them.

### Build each part in its own coordinate

A part is constructed on its own terms: its own coordinate, its own smallest components, its own
symmetries, with the other parts as inspiration only. Describing a part relative to another
part during construction poisons the analysis: the other part's structure gets folded into the
coordinate and hides the part's own laws (a fold that turned a two-tooth domino machine into
something that looked like arcs and phases). Only after the part's laws are written does one
look for the exact map between coordinates (a conjugacy), which then says which laws are common
property and which are the part's own.

### Find the smallest simple version

For each part, ask: what is the smallest version that keeps the simplicity? Slide the part's
defining parameter (the split, the smallest component, the count) continuously and record, law
by law, where each one breaks and what mechanism breaks it. The breaking points are the true
hypotheses; the survivors are what transfers to the neighbouring part. This is the cheapest way
to learn what one part's laws say about another.

### Cap the search space

Look for the exact region in which parts beyond the ones under study provably do nothing new
(their actions are duplicates of lower parts' actions, or act only on themselves). Prove the cap
and formalise it, even when it is elementary in the literature: it fixes the search space, names
the one missing instrument, and stops "what about the parts we have not built" from reopening
every round.

## Parts, interfaces, shadows

When the question splits into interacting parts, do not open the interaction until every part is
understood on its own. Keep a parts ledger (per part: definition, proved, measured without
proof, open; a gate status) and open the interaction only when no part has an open structural
item. Hidden complexity in a part surfaces inside the interaction as an unexplained blocker.

Build the interaction piecewise: each interface between two parts is an object in its own right,
opened as its own node, with a definition, a proof of its law and a closed form where one exists.
An interface that explains only some behaviour is kept as PARTIAL, never set aside for
incompleteness; partial interfaces compose, and several may be needed for the whole picture.

When an interaction node stalls, the unstick protocol gains one step: what object is the blocker the
shadow of? Define candidates for that object creatively, and allow the answer to reopen
construction of any part, not only the interaction.

## Follow the clue

If a report says "the closest thing to the target", "the only candidate", or "the strongest
fact", that object is the next branch, opened at once with breadth of analysis (decompose it,
transform it, compare it across levels and starting points) before any request for direction.
Do not price a lead by how hard the literature says it is; observe it. Understating the best
lead and ending the work on it is the failure mode this rule exists for. An exact structure
always stays on the tree as live work: when a bound is not yet in hand, write what is missing
and open the child that looks for it.

## Briefing a lane: an execution spec, not a reading list

A lane starts with an empty context. Every document it is told to read is paid for again,
and a lane that must re-derive its task from the tree will re-derive it differently. So the
manager holds the theory and writes the brief as a self-contained execution spec:

- the definitions the task needs, inline, in two to ten lines (column, gear, strike, section,
  whatever the task touches), never "grep the tree for the definition";
- the inputs by path and function name (scripts to reuse, result files, kernel names);
- the exact computation, its gates with the known numbers inline, and the range or time bound
  at which the run ends;
- the exact output: the table's columns, the file names, the one document section to write;
- no skill files, no "read these documents first", no open-ended "attempt the proof".

Execution lanes run on the cheaper model; the expensive model is for a proof or a judgement
the manager cannot make locally. A computation of minutes is done locally, not delegated.
The lane's report is numbers in the fixed table; interpretation is the manager's.

## Budget mode: never idle, never wait for permission to measure

Lanes cost model budget and can die at a limit mid-write. The work does not stop with them.

- When a lane is cut off, read what it left on disk (pre-registration, scripts, partial
  results), commit nothing blindly, and relaunch it fresh later with "continue from the state
  on disk". Start a fresh agent each time; do not resume the old one.
- While lanes are blocked, do the lane's core measurement yourself with a local script: low
  inference, long CPU, results on disk for the next lane. Validate every new script against a
  number already on the record before trusting its output (a census at a small case; a known
  count reproduced exactly).
- Prefer one script that answers the exact question over many chat turns. Launch long runs in
  the background and read their files later; do not poll.
- A new reading of data is recorded only after a second, independent measurement confirms it
  (strike counts are not leftovers; a "31% leftover" read from a strike table was wrong and
  was withdrawn the same day). Withdrawn readings stay in the document, marked withdrawn.
- Reports while working: findings and numbers, in the chat, in a table where they line up;
  no idle status lines; no closing ritual line. The owner incubates on their own terms.

## Write the argument as a construction

At any point the whole argument is written as a construction, not a list of names: the line,
the gears, the fold, each object built from the ones before it, each claim followed by why the
construction makes it so, each step labelled PROVED / MEASURED / THEORISED, the single gap in a
box, and the counter-constructions that show what the gap cannot be built from. Terms are
defined by building them (a "cut" is where a machine ends and the next begins, and the rule
that makes the next cut), never by allusion. A reader who knows no vocabulary must be able to
follow it; if they ask "what is X", the answer is the construction of X.

## Formalise in the same round

A law found by a prover goes to the formaliser while the branch is warm, with its written proof
and its numeric check. The kernel is an instrument, not a finish: the hypotheses a proof actually
needs are findings (a lower bound that needs no size hypothesis says where a defect comes from;
a primality hypothesis used in exactly one lemma says where the structure is not generic). Read
them back into the tree as laws. Keep formaliser lanes to one at a time when they share a build
file. The manager re-runs the build and the axiom audit independently before recording a
kernel result, and never builds more than the touched targets.

## The tree is a tree, not a list

The tree file has two parts: the tree (nested, carries the status of every node) and the log
(chronological, append-only). A branch is a node; it is not "another item under the root".

- **Nesting is by descent.** A child is the theory made from a pattern observed while testing its
  parent. It sits one level deeper and its first sentence says what spawned it. Only the root's
  formulations hang directly off the root.
- **The status lives on the node**, not in the log: PROVED (with the proof or the kernel name),
  STRONG (tested, holds, mechanism visible), WEAK (holds, no mechanism yet), FACT (exact and
  kept), PARTIAL (an interface that explains some behaviour), FALSE AS STATED (the exact
  statement and its refuting instance), OPEN (untested or partly tested), each with a pointer
  to the evidence.
- **Every end without a proof is open.** No other status exists. A node
  short of PROVED carries the exact statement where the work stands and the next test. A
  refuting instance refutes the statement it was tested against, not the branch: write what
  survived, where that went, and the child that takes it on. When a branch meets a known
  result, say which in one line and turn the branch to what the system adds beyond it.
- **Candidates for the answer** are marked CANDIDATE on the node, with what would have to break
  them and why the system cannot, or "not yet shown".
- **Facts** are kept as FACT nodes under the parent whose question they answer, each with what
  is still missing for it to bear on the root. They are not dropped and not promoted.
- **Numbering follows the nesting.** A branch re-filed under a different parent is moved, with a
  one-line note in the log.
- **Depth over breadth when a node is STRONG**: open its children before a new sibling. Breadth is
  for building the base when nothing is strong.
- **Running lanes are on the tree** as OPEN nodes from the moment they launch, so the tree is
  always the current state, and an owner reading it sees what is in flight.

## When stuck: go back over every stalled branch (the unstick protocol)

A stalled branch is a brick, not an ending: it measured one face of the wall. Whenever the tree
has no STRONG node left, or a round ends with "we do not know why but we are stuck", run this
protocol over EVERY branch that has stalled, and write the result to a file beside the tree
(the project profile names it). For each such branch:

1. **The object we were attacking.** One sentence, the object itself, not the branch name.
2. **The attack vectors.** What was actually tried, each in a line, with what it measured.
3. **Where it stalled.** The exact statement the measurement refuted or could not reach, and
   everything it left untouched.
4. **The shadow.** What object is the blocker the outline of? Name candidates.
5. **Two or more creative ideas to get through it.** Not variations of the vector already tried: a
   different object, a different coordinate, an inverse or complement of the object, a
   different quantifier (all phases instead of real ones, integers instead of primes), a
   different scale, a composition with another brick, a return to the construction of a part.
6. **For each idea, two or more ways to realise it.** Concrete: the computation, the
   construction, the lemma to attempt, the literature technique to import, the counterfactual
   to build; each with the machine it runs on and what result would count.

A toolbox of coordinate changes to reach for when generating the ideas in step 5 (the owner's
list, to be extended as tools are tried): set theory (the objects as sets and their algebra:
unions, complements, products, fibres, quotients); bitwise operations, on the numbers themselves
and on the sieve and gap structures (blocked patterns as bit strings, strikes as masks, AND/OR/
XOR of gears' patterns, shifts as re-phasings, popcounts as coverage); linear algebra (incidence
and transfer matrices, ranks, kernels, eigenstructure of the gears' actions); complex numbers
and characters (roots of unity, Fourier and pole-phase views); the walk (the path from any point
to the next event, its layered form, its closed form as a least-excluded value); and any other
method with a different native object (order theory, topology of the torus, formal languages
for gap words, generating functions). A tool already refuted on one object is still untried on
another, and a tool that fails on a part with its neighbour folded in may succeed on the part
alone.

Then read the file as a whole: ideas that recur across branches are the weak points of the
wall; open the one that most branches point at. The stalled branches are also bricks: what
each showed is now a fact every new idea must respect, so list it beside the idea.

## Writing up the branch

12. Branch document: Pre-registered with scorecard, Setup with exact ranges, Results as tables,
    Mechanism, Laws numbered from the project register with proof or exception count, What is
    new (no located prior art, and its use toward the root), Status, the statements found false
    with their refuting instances, and the list of open items, each with its exact statement
    and the next test. Nothing in the write-up is marked closed.
13. Update the node (status, what survived, children opened) and append one log entry: date,
    lane, one paragraph, new facts first, then refuted predictions, then where the branch stands
    and the next test. The log never replaces the node update.
14. Housekeeping: scripts and results where the profile says; large generated data stays
    untracked; no local paths or personal details in committed files; commit after every branch
    with the owner's conventions.
15. Summary for the owner: the findings themselves first, in the chat, with their numbers and
    exception counts, not a pointer to a file; then what is new, then which statements were
    found false and by what instance, then the candidates with what would have to break them;
    then, in one line each, what is running and what is next. Price nothing by the literature's difficulty; report where the difficulty
    moved, not only what was gained.
