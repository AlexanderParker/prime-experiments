//! Genetic search for closed-form expressions that reproduce the primes, with a terminal UI.
//!
//! A port of the Python scripts one folder up (`evolve.py`, `hyper.py`, `best.py`, `test.py`,
//! `email_notifier.py`). It reads and writes the same CSV files, so logs from both mix.
//!
//! The two filters, the text form and the logged number format agree with the Python exactly,
//! and so do formula values wherever the Python has one; `tests/golden.rs` checks them against
//! trees evaluated by `evolve.py`.
//!
//! Where it differs from the Python, on purpose:
//!
//! - **Big numbers.** `evolve.py` gives a formula no value once any result in it passes 1e9,
//!   and refuses a power with a base past 1000 or an exponent past 100. Here whole numbers are
//!   exact at any size up to [`value::WHOLE_BITS_LIMIT`] bits (sums, differences, products,
//!   quotients that divide, whole powers, roots of perfect powers), so a formula can pass
//!   through numbers of thousands of digits and come back. A result that is not a whole
//!   number has no value from 2^53 on. See [`value`].
//! - **Whole-number operators.** The search also has `floor`, `ceil`, `round`, `isqrt`,
//!   `(x % y)`, `(x // y)`, `min`, `max`, and the comparisons `(x < y)`,
//!   `(x <= y)` and `(x == y)`, which are 1 where they hold and 0 where they do not
//!   ([`ast::UnaryOp`], [`ast::BinaryOp`]). `%`, `//` and `round` follow Python's rules:
//!   the remainder has the sign of the divisor, and a half rounds to the even neighbour.
//!   The Python scripts cannot read a formula that uses one, so `seeds.csv` no longer goes
//!   back to them once such a seed is saved. No integer constants came with them: a
//!   formula has to make its numbers from `n`. [`patterns`] turns away the shapes that make
//!   a constant with them.
//! - **Three operators are read, and no part of the search.** `primorial(x)` (the product of
//!   the primes at most x), `gcd(x, y)` and `modinv(x, m)` are read and evaluated, so a
//!   formula in an older log can be checked. The search never draws them, and a formula that
//!   holds one has no score ([`ast::UnaryOp::SEARCH`], [`ast::BinaryOp::SEARCH`]). Each has
//!   a loop inside its one node: primorial is read from the table of primes that formulas
//!   are scored against, and the other two run a chain of divisions that sifts n for what
//!   divides it. The search is for a formula that does without either.
//! - **Choice.** `if(c, x, y)` is x where c is not zero and y where it is zero
//!   ([`ast::Node::If`]). Only the case taken has to have a value, so a formula can keep a
//!   part that has none somewhere away from where it has none. The search draws a choice as
//!   often as any one two-operand operator. A choice that takes the same case at every n by
//!   its shape is turned away by [`patterns`].
//! - **Scores are kept, and shared.** A tree is scored once ([`genetic::Scorings`] counts
//!   how often a score was reused): within a run, and with a shared memory
//!   ([`scores::ScoreCache`]) across every run that holds it, on every thread. The UI gives
//!   one memory to all the tuning and best-loop runs of a session; it is kept in RAM, grows
//!   to a size set there and ends with the program. A score depends on the stop limit, the
//!   rule for hits and the match weight, so runs find each other's scores where those are
//!   the same. The score of a tree never changes, so the results are the same.
//! - **Values are kept, and shared.** A second memory ([`values::ValueCache`]) keeps what a
//!   formula's parts come to at each n they were worked out at, for every run that holds it,
//!   whatever rules the run is held to. A part's key is its shape and the n; a change
//!   anywhere beneath a node gives it another shape, so nothing kept for the old node is
//!   taken for the new one. Scoring asks it for parts of at least a set number of nodes
//!   ([`eval::evaluate_with`]): [`values::ValueCache::ASKED_FROM_NODES`] to begin with. The UI
//!   holds one beside the memory of scores and steps that number, also while jobs run. The
//!   results are the same with it and without, whatever the number.
//! - **Trees share their parts.** A child of a crossover or a mutation holds the nodes of its
//!   parents wherever it does not differ from them, and makes new ones only from the change
//!   up to the root ([`ast::Operand`]). Each node keeps its depth, its counts and a hash of
//!   its shape from when it was made, so none of them takes a walk of the tree, and neither
//!   does the key a score is kept under. The trees a run makes are the same, node for node.
//! - **Far check.** `evolve.py` scores a formula 0 when it has no value at `n ** n`, with `n`
//!   the last index it looked at. Once four primes are matched that point is so large that a
//!   formula following the primes has no value there under its cap of 1e9, so it scored 0 and
//!   lost to formulas with two matches. Here the far point is 10 times the stop limit
//!   ([`fitness::FAR_CHECK_FACTOR`]); `tests/far_check.rs` holds the case.
//! - **No value far out is no score.** A score of 0 put a formula with no value at the far
//!   point ahead of every formula that matches nothing, and into the seeds file. Here it has
//!   no score, like a formula the filter turns away: it is never a run's best and never a
//!   seed.
//! - **Leaves.** Every leaf of a random tree is `n`. `evolve.py` draws a named constant for
//!   half its leaves and an integer constant under three in ten powers, roots and logarithms,
//!   and [`patterns`] turns away most trees with an operand that holds no `n`. Named constants
//!   are still read and evaluated, so a seed that holds one keeps working and can pass it on
//!   by crossover.
//! - **One slot per function.** Two formulas that compute the same function carry the same
//!   signature ([`fitness::Fitness::signature`]). The share of a generation that is kept holds
//!   the best formula of each function before a second spelling of any
//!   ([`genetic::run_with`]). In the best loop a run starts from one seed of each function, the
//!   formula a run ends on joins the seeds file only when no seed of its function scores as
//!   well, and a run is marked a new best only when it brings another function than the best
//!   so far ([`best`]). No row is ever taken out of the seeds file.
//! - **A find is a seed at once.** `best.py` adds to the seeds file when a run ends, so a run
//!   that is stopped takes what it found with it. Here a formula that scores better than every
//!   seed in the file goes into the file in the generation it turns up
//!   ([`best::add_seed_if_best`]), and the other workers start their next runs from it.
//! - **Stall limit.** A run of the best loop ends once its best formula has computed the same
//!   function for a set number of generations ([`genetic::Rules::stall_limit`],
//!   [`best::BestConfig::DEFAULT_STALL_LIMIT`]), and the next run starts. Tuning runs do all
//!   their generations.
//! - **Hits at any n, as an option.** By default a score counts the primes matched in a row
//!   from n = 1, as in `evolve.py`. Under [`fitness::HitRule::Anywhere`] every prime matched
//!   up to the stop limit counts, and a formula that misses the first prime is still scored.
//!   Either way a score can also take in closeness ([`fitness::HitRule::InARowClose`],
//!   [`fitness::HitRule::AnywhereClose`]): up to a point at every n after the run for how
//!   near the value comes to the n-th prime, so a curve that runs off from the primes is
//!   drawn back towards them where it has no hits. Both tabs of the UI that start runs have
//!   the setting. The best loop can also use all four rules at once ([`best::Hits::Auto`]):
//!   each run draws closeness or not and in a row or at any n, at even odds, and all runs
//!   share the seeds file, so a formula that one rule brought forward is worked on under the
//!   others. A run is then a new best when it beats the runs that counted hits as it did.
//! - **Tuning ranges.** `hyper.py` draws a population from 50 to 2000, 500 to 10000
//!   generations, a depth from 3 to 30, and the three shares of a generation almost anywhere.
//!   Here tuning draws a population from 1000, 3000 generations or more, a depth from 12 to
//!   20, three to five tenths of a generation made by crossover and under 0.15 of it made of
//!   new random trees ([`hyper::SearchSpace`], [`hyper::CROSSOVER_SHARE`],
//!   [`hyper::RANDOM_SHARE_BELOW`]): the settings of the runs that matched the most primes
//!   in the tuning logs lie there.
//! - **Best loop settings.** `best.py` reads the best row of a tuning log but runs with a
//!   duplicate-mutate rate of 0.15 whatever that row says. Here the row's own rate is used.
//! - **Best loop workers.** `best.py` is one run after another; several copies were started
//!   side by side. Here one loop runs several workers that share the seeds file and one log.
//! - **Parser.** Reads everything the Python parser reads, and also nested log bases,
//!   negative numbers and numbers with an exponent, which the text form can contain.
//! - **Mutation.** A mutation pass that keeps duplicating what it visits is cut off
//!   ([`genetic::MUTATION_LEVEL_LIMIT`], [`genetic::MUTATION_VISIT_LIMIT`]); the Python has no
//!   such cut-off. The limits are far above what the tuning ranges reach.
//! - **Random numbers.** The streams are not Python's, so runs are not repeatable across the
//!   two programs, only within this one (with a fixed seed).
//! - **A plotter.** A second program, `ga5-plot` in the `plot` folder, opens a window that
//!   draws a seed's value (the best seed unless another is picked) beside the n-th prime and
//!   marks where the two are the same. What it draws is worked out in [`plot`].

pub mod ast;
pub mod best;
pub mod eval;
pub mod fitness;
pub mod genetic;
pub mod hyper;
pub mod notify;
pub mod parse;
pub mod patterns;
pub mod plot;
pub mod primes;
pub mod pyfmt;
pub mod review;
pub mod rng;
pub mod scores;
pub mod store;
pub mod tui;
pub mod value;
pub mod values;

/// Any failure of a long-running job: bad settings, an unreadable file, a thread that
/// could not start.
pub type AnyError = Box<dyn std::error::Error + Send + Sync>;

/// Run `work` on the current thread, turning a panic into an error that carries its message.
///
/// The loops run for hours on several threads. A thread that died quietly would leave the
/// others going with nothing to show for it, so a panic ends the whole job, with the reason.
pub(crate) fn catch_panic<T>(work: impl FnOnce() -> Result<T, AnyError>) -> Result<T, AnyError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|text| text.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "no message".to_string());
        Err(format!("internal error, a thread panicked: {message}").into())
    })
}
