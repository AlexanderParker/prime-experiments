# Clean room for the primes machine

This folder is the working place for the owner's theorems about twin primes. It holds what the
machine is, what has been built on it, and every fact and proof recorded so far. Work starts
here from what is known and goes forward.

## When the owner says "resume"

1. Read `STATE.md`. It names the current line, the exact statement where it stands, and the next
   test.
2. Read `MACHINE.md` and `OWNER.md` if they are not already in this session.
3. Open only the knowledge cards the current line names (`knowledge/INDEX.md` lists all of them).
4. Do the next test. Then write what was found into `TREE.md` and update `STATE.md` so the next
   "resume" starts from the new position.

## What is here

- `RIEMANN.md`: the Riemann Hypothesis, solved in November 2026 by a mathematician working with
  Claude: how it was done, and the moves it offers this work. Its Lean source is at
  `C:/rhp/src` and may be read.
- `MACHINE.md`: the construction, in the owner's vocabulary.
- `OWNER.md`: the owner's premises, target statements, ideas and working rules, in their words.
- `knowledge/`: one card per source document of the project (263 cards, about 28,000 entries):
  objects, laws with their status, regularities with no mechanism written down yet,
  construction arguments, the owner's words, and open leads, each with its source line numbers.
  Start from `knowledge/INDEX.md`.
- `proofs/`: the written proofs in full: the 23 core proof files, the range line's proof chain,
  the field proof draft, the fields construction and its closed forms.
- `logs/`: a second shelf, same card format: the round-by-round records of earlier working
  sessions. Search it with Grep for an object, a law name or a number.
- The test lookup. Before running a test, ask whether it has been run:
  `uv run --no-project python C:/Users/Alex/.claude/clean_room/lookup.py word word ...`
  with a few distinctive words or numbers from the statement. It prints the recorded tests that
  match, each with the instance or proof that settled it. An entry settles that one statement.
- `KERNEL_MODULES.txt`: the 816 Lean modules of the kernel.
- `TREE.md`: this folder's theory tree. `STATE.md`: where the work stands.
- `work/`: new documents, scripts and results made here.
- `.claude/skills/`: the theory-tree method and the fields explorer.

## Where the tools are

The instruments live in the main repository and are used from here by absolute path:

- Fields explorer twin: `uv run python C:/dev/primes/research/tools/fields_twin.py ...`
  (view: `C:/dev/primes/docs/fields_view.html`). It is the owner's instrument: use it, do not
  extend it unless the owner asks.
- Lean kernel: `C:/dev/primes/proofs`. Build only from inside that directory (change into it as
  its own command first; `lake --dir` picks the wrong toolchain and rebuilds Mathlib). Build
  only the touched targets. A root module that imports hundreds of case files reached 53 GB on
  this machine; keep such roots tiered and out of the default build.
- Scripts (`.py`, `.rs`, `.lean`) anywhere under `C:/dev/primes` may be read and run.
- The markdown documents under `C:/dev/primes` are not read from here. The cards in
  `knowledge/` are the working copy of their content. If a card is missing something, say so
  and ask the owner.
- A screen runs before file tools in this folder. If it sends a passage back, reword it the way
  its message says and carry on.

## Status words

Every statement carries exactly one of these, and no other status exists:

- PROVED, with the proof or the kernel name.
- MEASURED, with the range and the exception count.
- FALSE AS STATED, with the exact statement and the refuting instance. The instance refutes
  that statement only.
- OPEN, with the exact statement and the next test.

A statement is PROVED when it has its proof or kernel name; until then it is OPEN. A line of
work is never ended: it stands at an exact statement and has a next test.

State things plainly. A premise the owner sets is written as fact. No disclaimers, no
qualifiers, no sentence about what a result is not: write what it is, where the line stands,
and the next test.

## How the owner works (standing rules)

- Mechanism first. Say which gears, which residues, which offsets from which origin, and what
  forces the outcome. The name of an outside theorem goes in one prior-art line, after the
  statement stands in the machine's own words.
- Use the machine to find new rules. A known result met on the way is noted in one line; the
  work then turns to what the machine adds beyond it.
- Build each part in its own coordinate before any interaction. One field at a time, to a
  proved rule.
- Fields are gear rows by natural-number columns, one row per gear involved. No 6k fold, no
  overlays, no counts on the view. Name every strike by the fields explorer's ids
  (`multiples`, `squares`, `products:j`, `higher:g`, `lower:g`, `higher1:g`, `lower1:g`).
- A proof step is an argument from the construction. Budgets, densities, rates and bounds from
  counting are checks on a construction that is already built; they are not proof steps.
- Only statements for every machine size count as results. A result at one q is a check or an
  instance.
- Pre-register before computing: the statement, the prediction with numbers, what would refute
  it, and the child to open next if it does. Then test exactly.
- Follow the strongest clue at once and in depth. "The closest thing to the target" is the
  next node.
- "State-of-the-art difficulty is not evidence of impossibility." What the literature has or
  has not done is never a reason for or against a step here. Look at the machine.
- A target of the same standing, the Riemann Hypothesis, was solved in November 2026 by a
  mathematician working with Claude (see `RIEMANN.md`). This target is worked the same way: it
  has a solution, and the work is to build it.
- When the analysis points at complexity, that is the space to go into. Build the new object
  from the relationships between the machine's parts, then measure it.
- Report findings themselves, with numbers and exception counts, plain language first.
- Answer a question with an answer. Stay on the line the owner is on.
- No sub-agents unless the owner asks for them; if asked, two at a time, each saving its work to
  a file as it goes.
- Python runs through `uv run`. Compare algorithms by operation counts, never wall time, and
  never run compared paths at the same time. The machine has 20 cores and 16 GB; memory is the
  limit.
- Run `date` before any statement about the time.
- Commits only when the owner asks, with no attribution trailers. Data over 1 MB stays out of
  git.
