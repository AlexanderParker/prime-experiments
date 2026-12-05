//! One memory of scores for a whole session.
//!
//! Under fixed rules a formula's score never changes, so every run on every thread can share
//! one memory of them, tuning runs and best-loop runs alike: a formula one run has scored is
//! not worked out again by another. It lives in RAM and ends with the program.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::ast::{Node, TwoHashes};
use crate::fitness::{Fitness, HitRule};

/// The table of a full part has this many places, seven in eight of them taken.
const PART_PLACES: usize = 1 << 17;

// A place holds a key and its score; `BYTES_PER_PART` counts on their size.
const _: () = assert!(std::mem::size_of::<(u128, Fitness)>() <= 64);

/// What a memory holds and how it has been used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Scores held now.
    pub held: usize,
    /// Scores worked out and put in.
    pub fresh: u64,
    /// Scores asked for and found.
    pub reused: u64,
}

/// The scores of the formulas met so far, by key ([`score_key`]).
///
/// It is split into parts, each behind its own lock, so that threads seldom wait on one
/// another. A part that is full is emptied before it takes the next score; the other parts
/// keep theirs. Parts take up RAM as they fill, not before.
pub struct ScoreCache {
    parts: Box<[Mutex<HashMap<u128, Fitness>>]>,
    scores_per_part: usize,
    held: AtomicUsize,
    fresh: AtomicU64,
    reused: AtomicU64,
}

impl ScoreCache {
    /// The scores one part holds in a memory sized by [`ScoreCache::of_gigabytes`].
    pub const SCORES_PER_PART: usize = PART_PLACES / 8 * 7;

    /// The RAM such a part takes once full: 64 bytes a place for the key and its score, and
    /// one more for the table's own use.
    const BYTES_PER_PART: usize = PART_PLACES * 65;

    /// A memory of `parts` parts (at least one) that hold up to `scores_per_part` scores each
    /// (at least one). The high half of a key picks its part.
    pub fn new(parts: usize, scores_per_part: usize) -> ScoreCache {
        ScoreCache {
            parts: (0..parts.max(1)).map(|_| Mutex::new(HashMap::new())).collect(),
            scores_per_part: scores_per_part.max(1),
            held: AtomicUsize::new(0),
            fresh: AtomicU64::new(0),
            reused: AtomicU64::new(0),
        }
    }

    /// A memory that grows to about this many gigabytes of RAM and no further.
    pub fn of_gigabytes(gigabytes: usize) -> ScoreCache {
        ScoreCache::new((gigabytes << 30) / Self::BYTES_PER_PART, Self::SCORES_PER_PART)
    }

    /// How many scores it can hold at once.
    pub fn room(&self) -> usize {
        self.parts.len() * self.scores_per_part
    }

    fn part(&self, key: u128) -> MutexGuard<'_, HashMap<u128, Fitness>> {
        let index = ((key >> 64) as u64 % self.parts.len() as u64) as usize;
        // Every change to a part is one call on its table, so a thread that died with the
        // lock held left the table whole.
        self.parts[index].lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The score kept under `key`, if there is one.
    pub fn get(&self, key: u128) -> Option<Fitness> {
        let found = self.part(key).get(&key).copied();
        if found.is_some() {
            self.reused.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Keep a score that was just worked out.
    pub fn put(&self, key: u128, fitness: Fitness) {
        self.fresh.fetch_add(1, Ordering::Relaxed);
        let mut part = self.part(key);
        if part.len() >= self.scores_per_part && !part.contains_key(&key) {
            self.held.fetch_sub(part.len(), Ordering::Relaxed);
            part.clear();
        }
        if part.insert(key, fitness).is_none() {
            self.held.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn tally(&self) -> Tally {
        Tally {
            held: self.held.load(Ordering::Relaxed),
            fresh: self.fresh.load(Ordering::Relaxed),
            reused: self.reused.load(Ordering::Relaxed),
        }
    }
}

impl PartialEq for ScoreCache {
    /// A memory equals itself only.
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for ScoreCache {}

impl fmt::Debug for ScoreCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScoreCache")
            .field("parts", &self.parts.len())
            .field("scores_per_part", &self.scores_per_part)
            .field("tally", &self.tally())
            .finish()
    }
}

/// The key of a formula's score under the rules the score depends on. Two trees have one key
/// exactly when they are the same tree scored by the same rules (but for a chance in 2^128).
///
/// A tree keeps a hash of its shape ([`Node::shape`]), so a key costs the same for any tree.
pub fn score_key(hit_rule: HitRule, stop_limit: usize, match_weight_factor: f64, node: &Node) -> u128 {
    TwoHashes::new()
        .take(hit_rule as u64)
        .take(stop_limit as u64)
        .take(match_weight_factor.to_bits())
        .take_two(node.shape())
        .both()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::thread;

    use super::*;
    use crate::ast::{BinaryOp, UnaryOp};
    use crate::fitness::calculate_fitness;
    use crate::parse::parse_expression;

    fn tree(text: &str) -> Node {
        parse_expression(text).unwrap()
    }

    fn key(text: &str) -> u128 {
        score_key(HitRule::InARow, 100, 2.0, &tree(text))
    }

    fn score(text: &str) -> Fitness {
        calculate_fitness(&tree(text), 100, 2.0)
    }

    /// A key that falls in the given part of a memory, whatever its number of parts above `part`.
    fn key_in_part(part: u128, number: u128) -> u128 {
        (part << 64) | number
    }

    #[test]
    fn a_score_put_in_is_given_back() {
        let scores = ScoreCache::new(4, 100);
        assert_eq!(scores.get(key("(n + isqrt(n))")), None);

        scores.put(key("(n + isqrt(n))"), score("(n + isqrt(n))"));
        // One with no score: that it has none is worth keeping too.
        scores.put(key("sin(n)"), score("sin(n)"));

        assert_eq!(scores.get(key("(n + isqrt(n))")), Some(score("(n + isqrt(n))")));
        assert_eq!(scores.get(key("sin(n)")), Some(score("sin(n)")));
        assert_eq!(score("sin(n)").fitness, f64::INFINITY);
        assert_eq!(scores.get(key("cos(n)")), None);
    }

    #[test]
    fn the_same_tree_has_the_same_key_however_it_was_made() {
        let built = Node::binary(BinaryOp::Add, Node::Var, Node::unary(UnaryOp::Isqrt, Node::Var));

        assert_eq!(key("(n + isqrt(n))"), key("(n + isqrt(n))"));
        assert_eq!(score_key(HitRule::InARow, 100, 2.0, &built), key("(n + isqrt(n))"));
    }

    #[test]
    fn trees_that_differ_anywhere_have_different_keys() {
        let texts = [
            "n",
            "sin(n)",
            "cos(n)",
            "sin(sin(n))",
            "(n + isqrt(n))",
            "(isqrt(n) + n)",
            "(n - isqrt(n))",
            "(n + isqrt((n + n)))",
            "((n + isqrt(n)) + n)",
            "(n + floor((n / pi)))",
            "(n + floor((n / e)))",
            "(n + floor((n / 1)))",
            "(n + floor((n / 2)))",
            "(n + floor((n / 2.5)))",
            "(n % isqrt(n))",
            "(n // isqrt(n))",
            "nroot(n, isqrt(n))",
            "log_{isqrt(n)}(n)",
            "if((n < isqrt(n)), n, pi)",
            "if((n < isqrt(n)), pi, n)",
            "if(pi, (n < isqrt(n)), n)",
            "(n + if((n < isqrt(n)), n, pi))",
        ];

        let keys: HashSet<u128> = texts.iter().map(|text| key(text)).collect();

        assert_eq!(keys.len(), texts.len());
    }

    #[test]
    fn a_constant_the_search_placed_has_another_key_than_one_read_from_text() {
        // Both print as (n ** 3), and the one the search placed costs 3 more in the score.
        let read = tree("(n ** 3)");
        let placed = Node::binary(BinaryOp::Pow, Node::Var, Node::Int(3));
        assert_eq!(read.to_string(), placed.to_string());

        assert_ne!(score_key(HitRule::InARow, 100, 2.0, &read), score_key(HitRule::InARow, 100, 2.0, &placed));
    }

    #[test]
    fn the_key_takes_in_the_rules_a_score_depends_on() {
        let node = tree("(n + isqrt(n))");

        let keys = HashSet::from([
            score_key(HitRule::InARow, 100, 2.0, &node),
            score_key(HitRule::Anywhere, 100, 2.0, &node),
            score_key(HitRule::InARow, 101, 2.0, &node),
            score_key(HitRule::InARow, 100, 2.5, &node),
        ]);

        assert_eq!(keys.len(), 4);
    }

    #[test]
    fn the_two_halves_of_a_key_are_hashes_of_their_own() {
        let texts = ["n", "sin(n)", "(n + isqrt(n))", "(isqrt(n) + n)", "if((n < isqrt(n)), n, pi)", "(n % isqrt(n))"];
        let keys: Vec<u128> = texts.iter().map(|text| key(text)).collect();

        let high: HashSet<u64> = keys.iter().map(|key| (key >> 64) as u64).collect();
        let low: HashSet<u64> = keys.iter().map(|key| *key as u64).collect();

        assert_eq!((high.len(), low.len()), (texts.len(), texts.len()));
        assert!(high.is_disjoint(&low));
    }

    #[test]
    fn a_full_part_is_emptied_and_the_score_that_came_next_stays() {
        let scores = ScoreCache::new(1, 3);
        for number in 0..3 {
            scores.put(number, score("(n + isqrt(n))"));
        }
        assert_eq!(scores.tally().held, 3);

        scores.put(3, score("(1 - neg(n))"));

        assert_eq!(scores.tally().held, 1);
        assert_eq!(scores.get(3), Some(score("(1 - neg(n))")));
        assert_eq!(scores.get(0), None);
    }

    #[test]
    fn only_the_part_that_is_full_is_emptied() {
        let scores = ScoreCache::new(2, 2);
        let kept = score("(n + isqrt(n))");
        scores.put(key_in_part(0, 1), kept);
        scores.put(key_in_part(0, 2), kept);
        scores.put(key_in_part(1, 1), kept);

        scores.put(key_in_part(0, 3), kept);

        assert_eq!(scores.get(key_in_part(1, 1)), Some(kept));
        assert_eq!(scores.get(key_in_part(0, 3)), Some(kept));
        assert_eq!(scores.get(key_in_part(0, 1)), None);
        assert_eq!(scores.tally().held, 2);
    }

    #[test]
    fn a_key_put_in_twice_is_held_once() {
        let scores = ScoreCache::new(1, 10);

        scores.put(5, score("(n + isqrt(n))"));
        scores.put(5, score("(n + isqrt(n))"));

        assert_eq!(scores.tally().held, 1);
        assert_eq!(scores.get(5), Some(score("(n + isqrt(n))")));
    }

    #[test]
    fn the_tally_counts_scores_worked_out_and_scores_found() {
        let scores = ScoreCache::new(4, 100);
        assert_eq!(scores.tally(), Tally { held: 0, fresh: 0, reused: 0 });

        scores.put(1, score("(n + isqrt(n))"));
        scores.put(2, score("(1 - neg(n))"));
        for key in [1, 2, 2, 7] {
            scores.get(key);
        }

        assert_eq!(scores.tally(), Tally { held: 2, fresh: 2, reused: 3 });
    }

    #[test]
    fn threads_share_one_memory() {
        let scores = ScoreCache::new(8, 10_000);
        let kept = score("(n + isqrt(n))");
        let numbered = |thread: u128, number: u128| key_in_part(thread * 1000 + number, number);

        thread::scope(|scope| {
            for thread in 0..8 {
                let scores = &scores;
                scope.spawn(move || {
                    for number in 0..1000 {
                        scores.put(numbered(thread, number), kept);
                    }
                });
            }
        });

        assert_eq!(scores.tally().held, 8000);
        for thread in 0..8 {
            for number in 0..1000 {
                assert_eq!(scores.get(numbered(thread, number)), Some(kept));
            }
        }
    }

    #[test]
    fn room_follows_the_gigabytes() {
        let one = ScoreCache::of_gigabytes(1);
        let eight = ScoreCache::of_gigabytes(8);

        // About 75 bytes a score: its key, the score, and the table's spare room.
        assert!((12_000_000..16_000_000).contains(&one.room()), "{} scores in 1 GB", one.room());
        assert!((7.9..8.1).contains(&(eight.room() as f64 / one.room() as f64)));
        assert_eq!(ScoreCache::new(3, 50).room(), 150);
    }

    #[test]
    fn a_full_part_takes_the_table_its_size_was_planned_for() {
        // The size in gigabytes counts on a part that is full having a table of exactly
        // `PART_PLACES` places, and never growing to the next size up.
        let scores = ScoreCache::new(1, ScoreCache::SCORES_PER_PART);
        let kept = score("(n + isqrt(n))");

        for number in 0..3 * ScoreCache::SCORES_PER_PART as u128 {
            scores.put(number, kept);
        }

        let places = scores.parts[0].lock().unwrap().capacity();
        assert_eq!(places, ScoreCache::SCORES_PER_PART);
        assert_eq!(ScoreCache::BYTES_PER_PART, (places / 7 * 8) * 65);
        assert!(scores.tally().held <= ScoreCache::SCORES_PER_PART);
    }

    #[test]
    fn a_memory_equals_itself_only() {
        let scores = ScoreCache::new(1, 1);
        let same: &ScoreCache = &scores;

        assert!(scores == *same);
        assert!(scores != ScoreCache::new(1, 1));
        // Settings that hold a memory compare by it.
        let shared = Arc::new(ScoreCache::new(1, 1));
        assert_eq!(Some(shared.clone()), Some(shared));
    }
}
