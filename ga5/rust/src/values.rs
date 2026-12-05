//! One memory of what formulas' parts come to, for a whole session.
//!
//! A tree's value at an n never changes, and a tree is the same tree wherever it stands: as a
//! formula of its own, or as a part of any number of larger ones. A child of a crossover or a
//! mutation is its parent but for the nodes from one place up to the root, so nearly all of
//! its parts have been worked out before, when the parent was scored. This memory keeps the
//! value of a part at each n it was worked out at, under a key made of the part's shape
//! ([`crate::ast::Node::shape`]) and the n. A change anywhere beneath a node gives the node
//! another shape and so another key: what was kept for the old node is never taken for the
//! new one.
//!
//! Like the memory of scores ([`crate::scores::ScoreCache`]) it is one for every run on every
//! thread, tuning runs and best-loop runs alike, it lives in RAM and it ends with the program.
//! Unlike a score, a value does not depend on the rules a run is held to, so runs under
//! different stop limits, hit rules and match weights find each other's values.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use num_bigint::BigInt;

use crate::ast::TwoHashes;
use crate::value::Value;

/// The table of a full part has this many places, seven in eight of them taken.
const PART_PLACES: usize = 1 << 17;

/// What is kept for a key: a float, a big whole number, or that there is no value there.
enum Kept {
    NoValue,
    Float(f64),
    Big(Box<BigInt>),
}

// A place holds a key and what is kept for it; `BYTES_PER_PART` counts on their size.
const _: () = assert!(std::mem::size_of::<(u128, Kept)>() <= 32);

impl Kept {
    fn of(value: Option<&Value>) -> Kept {
        match value {
            None => Kept::NoValue,
            Some(Value::Float(value)) => Kept::Float(*value),
            Some(Value::Big(value)) => Kept::Big(Box::new(value.clone())),
        }
    }

    fn value(&self) -> Option<Value> {
        match self {
            Kept::NoValue => None,
            Kept::Float(value) => Some(Value::Float(*value)),
            Kept::Big(value) => Some(Value::Big((**value).clone())),
        }
    }

    /// The bytes a big whole number takes outside its place in the table.
    fn big_bytes(&self) -> usize {
        match self {
            Kept::Big(value) => big_bytes(value),
            _ => 0,
        }
    }
}

/// The bytes of a big whole number: its digits, and what holding them apart costs.
fn big_bytes(value: &BigInt) -> usize {
    usize::try_from(value.bits() / 8).unwrap_or(usize::MAX).saturating_add(48)
}

/// A key is two hashes already; its low half serves the table as it is.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(*byte);
        }
    }

    fn write_u128(&mut self, key: u128) {
        self.0 = key as u64;
    }
}

#[derive(Default)]
struct Part {
    table: HashMap<u128, Kept, BuildHasherDefault<KeyHasher>>,
    /// The bytes of the big whole numbers in the table.
    big_bytes: usize,
}

/// What a memory of values holds and how it has been used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValueTally {
    /// Values held now.
    pub held: usize,
    /// Values asked for.
    pub asked: u64,
    /// Values asked for and found.
    pub found: u64,
}

/// The values of the trees met so far, each at the n it was worked out at, by key
/// ([`value_key`]).
///
/// It is split into parts, each behind its own lock, so that threads seldom wait on one
/// another. A part that is full is emptied before it takes the next value, and a part whose
/// big whole numbers pass their allowance lets those go; the other parts keep theirs. Parts
/// take up RAM as they fill, not before.
pub struct ValueCache {
    parts: Box<[Mutex<Part>]>,
    values_per_part: usize,
    big_bytes_per_part: usize,
    asked_from: AtomicUsize,
    held: AtomicUsize,
    asked: AtomicU64,
    found: AtomicU64,
}

impl ValueCache {
    /// A tree of fewer nodes than this is worked out without a look in the memory, unless
    /// the memory is told otherwise ([`ValueCache::asked_from`], or
    /// [`ValueCache::set_asked_from`] once it is in use). Asking takes about as long as
    /// working out a tree of a few dozen nodes.
    ///
    /// The number is an estimate, not a measurement. What has been counted: in the owner's
    /// long runs the memory, asked from 48 nodes, found 18 in a hundred of the values it was
    /// asked for. Runs of 60 generations from random trees alone never asked it at all: no
    /// tree of theirs that got past the filter had more than 34 nodes. In those short runs,
    /// asking from 8 nodes cut the nodes worked out by 6 to 30 in a hundred, at one question
    /// for every five to nine nodes left, and from 4 nodes it halved them, at more than one
    /// question for every two nodes left. Lower numbers have not been tried on a long run.
    pub const ASKED_FROM_NODES: usize = 48;

    /// The values one part holds in a memory sized by [`ValueCache::of_bytes`].
    pub const VALUES_PER_PART: usize = PART_PLACES / 8 * 7;

    /// The bytes of big whole numbers one such part holds: room for 128 of the largest.
    pub const BIG_BYTES_PER_PART: usize = PART_PLACES * 8;

    /// The RAM such a part takes once full: 32 bytes a place for the key and what is kept,
    /// one more for the table's own use, and the big whole numbers.
    const BYTES_PER_PART: usize = PART_PLACES * 33 + Self::BIG_BYTES_PER_PART;

    /// A memory of `parts` parts (at least one) that hold up to `values_per_part` values each
    /// (at least one), with up to `big_bytes_per_part` bytes of big whole numbers among them.
    /// The high half of a key picks its part.
    pub fn new(parts: usize, values_per_part: usize, big_bytes_per_part: usize) -> ValueCache {
        ValueCache {
            parts: (0..parts.max(1)).map(|_| Mutex::new(Part::default())).collect(),
            values_per_part: values_per_part.max(1),
            big_bytes_per_part,
            asked_from: AtomicUsize::new(Self::ASKED_FROM_NODES),
            held: AtomicUsize::new(0),
            asked: AtomicU64::new(0),
            found: AtomicU64::new(0),
        }
    }

    /// A memory that grows to about this many bytes of RAM and no further.
    pub fn of_bytes(bytes: usize) -> ValueCache {
        ValueCache::new(bytes / Self::BYTES_PER_PART, Self::VALUES_PER_PART, Self::BIG_BYTES_PER_PART)
    }

    /// The same memory, asked for trees of at least `nodes` nodes (at least 2: a leaf is never
    /// asked for).
    pub fn asked_from(self, nodes: usize) -> ValueCache {
        self.asked_from.store(nodes.max(2), Ordering::Relaxed);
        self
    }

    /// Ask it for trees of at least `nodes` nodes from now on (at least 2), on every thread
    /// that holds it. What it holds stays: a value is the same whatever size the memory was
    /// asked from. What it was asked for and what it found are counted afresh, so that the
    /// counts tell of the new size alone.
    pub fn set_asked_from(&self, nodes: usize) {
        self.asked_from.store(nodes.max(2), Ordering::Relaxed);
        self.asked.store(0, Ordering::Relaxed);
        self.found.store(0, Ordering::Relaxed);
    }

    /// The fewest nodes of a tree it is asked for: see [`ValueCache::ASKED_FROM_NODES`].
    pub fn asked_from_nodes(&self) -> usize {
        self.asked_from.load(Ordering::Relaxed)
    }

    /// How many values it can hold at once.
    pub fn room(&self) -> usize {
        self.parts.len() * self.values_per_part
    }

    fn part(&self, key: u128) -> MutexGuard<'_, Part> {
        let index = ((key >> 64) as u64 % self.parts.len() as u64) as usize;
        // A thread that died with the lock held was at most part way through emptying the
        // part or counting its big numbers: the part still holds only what was put in it.
        self.parts[index].lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What is kept under `key`: `None` when nothing is, `Some(None)` when it is kept that
    /// there is no value there.
    pub fn get(&self, key: u128) -> Option<Option<Value>> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        let found = self.part(key).table.get(&key).map(Kept::value);
        if found.is_some() {
            self.found.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Keep what was just worked out: a value, or that there is none.
    pub fn put(&self, key: u128, value: Option<&Value>) {
        let kept = Kept::of(value);
        let big_bytes = kept.big_bytes();
        if big_bytes > self.big_bytes_per_part {
            return;
        }
        let mut part = self.part(key);
        if let Some(replaced) = part.table.remove(&key) {
            part.big_bytes -= replaced.big_bytes();
            self.held.fetch_sub(1, Ordering::Relaxed);
        }
        if part.table.len() >= self.values_per_part {
            self.held.fetch_sub(part.table.len(), Ordering::Relaxed);
            part.table.clear();
            part.big_bytes = 0;
        } else if part.big_bytes + big_bytes > self.big_bytes_per_part {
            let before = part.table.len();
            part.table.retain(|_, kept| !matches!(kept, Kept::Big(_)));
            part.big_bytes = 0;
            self.held.fetch_sub(before - part.table.len(), Ordering::Relaxed);
        }
        part.big_bytes += big_bytes;
        part.table.insert(key, kept);
        self.held.fetch_add(1, Ordering::Relaxed);
    }

    pub fn tally(&self) -> ValueTally {
        ValueTally {
            held: self.held.load(Ordering::Relaxed),
            asked: self.asked.load(Ordering::Relaxed),
            found: self.found.load(Ordering::Relaxed),
        }
    }
}

impl PartialEq for ValueCache {
    /// A memory equals itself only.
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for ValueCache {}

impl fmt::Debug for ValueCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValueCache")
            .field("parts", &self.parts.len())
            .field("values_per_part", &self.values_per_part)
            .field("big_bytes_per_part", &self.big_bytes_per_part)
            .field("asked_from", &self.asked_from_nodes())
            .field("tally", &self.tally())
            .finish()
    }
}

/// The key of a tree's value at an n, from the tree's shape ([`crate::ast::Node::shape`]).
/// Two keys are one exactly when they are of the same tree at the same n (but for a chance in
/// 2^128).
pub fn value_key(shape: u128, n: f64) -> u128 {
    TwoHashes::new().take(n.to_bits()).take_two(shape).both()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::thread;

    use num_traits::One;

    use super::*;
    use crate::parse::parse_expression;

    fn shape(text: &str) -> u128 {
        parse_expression(text).unwrap().shape()
    }

    /// A key that falls in the given part of a memory, whatever its number of parts above `part`.
    fn key_in_part(part: u128, number: u128) -> u128 {
        (part << 64) | number
    }

    /// A whole number of this many bits.
    fn big(bits: u64) -> Value {
        Value::Big(BigInt::one() << (bits - 1))
    }

    fn float(value: f64) -> Option<Value> {
        Some(Value::Float(value))
    }

    #[test]
    fn what_is_put_in_is_given_back_as_it_was() {
        let values = ValueCache::new(4, 100, 10_000);
        let huge = Value::Big((BigInt::one() << 5000_u32) - BigInt::from(12345));

        values.put(1, Some(&Value::Float(2.5)));
        values.put(2, Some(&Value::Float(-0.0)));
        values.put(3, Some(&huge));
        // That a formula has no value at an n is worth keeping too.
        values.put(4, None);

        assert_eq!(values.get(1), Some(float(2.5)));
        let Some(Some(Value::Float(zero))) = values.get(2) else { panic!("a float") };
        assert_eq!(zero.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(values.get(3), Some(Some(huge)));
        assert_eq!(values.get(4), Some(None));
    }

    #[test]
    fn nothing_is_found_under_a_key_that_was_never_put() {
        let values = ValueCache::new(4, 100, 10_000);
        values.put(1, Some(&Value::Float(2.5)));
        assert_eq!(values.get(2), None);
    }

    #[test]
    fn a_key_is_of_one_tree_at_one_n() {
        let keys: HashSet<u128> = ["(n + isqrt(n))", "(isqrt(n) + n)", "(n + isqrt((n + n)))"]
            .into_iter()
            .flat_map(|text| [1.0, 2.0, 3.0, 1000.0].map(|n| value_key(shape(text), n)))
            .collect();
        assert_eq!(keys.len(), 12);
        assert_eq!(value_key(shape("(n + isqrt(n))"), 7.0), value_key(shape("(n + isqrt(n))"), 7.0));
    }

    #[test]
    fn the_two_halves_of_a_key_each_tell_trees_and_ns_apart() {
        // The high half picks the part and the low half the place in it.
        let keys: Vec<u128> = (1..=200).map(|n| value_key(shape("(n + isqrt(n))"), f64::from(n))).collect();
        let high: HashSet<u64> = keys.iter().map(|key| (key >> 64) as u64).collect();
        let low: HashSet<u64> = keys.iter().map(|key| *key as u64).collect();
        assert_eq!((high.len(), low.len()), (200, 200));
    }

    #[test]
    fn a_full_part_is_emptied_before_it_takes_another_value() {
        let values = ValueCache::new(1, 3, 10_000);
        for key in 1..=3 {
            values.put(key, Some(&Value::Float(1.0)));
        }
        assert_eq!(values.tally().held, 3);

        values.put(4, Some(&Value::Float(1.0)));

        assert_eq!(values.tally().held, 1);
        assert_eq!((values.get(1), values.get(4)), (None, Some(float(1.0))));
    }

    #[test]
    fn only_the_full_part_is_emptied() {
        let values = ValueCache::new(2, 2, 10_000);
        values.put(key_in_part(0, 1), Some(&Value::Float(1.0)));
        values.put(key_in_part(1, 1), Some(&Value::Float(2.0)));
        values.put(key_in_part(1, 2), Some(&Value::Float(3.0)));

        values.put(key_in_part(1, 3), Some(&Value::Float(4.0)));

        assert_eq!(values.get(key_in_part(0, 1)), Some(float(1.0)));
        assert_eq!(values.get(key_in_part(1, 1)), None);
        assert_eq!(values.get(key_in_part(1, 3)), Some(float(4.0)));
        assert_eq!(values.tally().held, 2);
    }

    #[test]
    fn a_key_put_twice_is_held_once() {
        let values = ValueCache::new(1, 3, 10_000);
        for _ in 0..5 {
            values.put(1, Some(&Value::Float(1.0)));
        }
        assert_eq!(values.tally().held, 1);
        // A full part takes a key it holds without being emptied.
        values.put(2, None);
        values.put(3, None);
        values.put(1, Some(&Value::Float(1.0)));
        assert_eq!(values.tally().held, 3);
    }

    #[test]
    fn big_numbers_past_the_allowance_of_a_part_are_let_go_and_the_rest_stay() {
        // Each big number takes about 1,000 bytes of an allowance of 2,500.
        let values = ValueCache::new(1, 100, 2_500);
        values.put(1, Some(&Value::Float(1.0)));
        values.put(2, None);
        values.put(10, Some(&big(7_600)));
        values.put(11, Some(&big(7_600)));
        assert_eq!(values.tally().held, 4);

        values.put(12, Some(&big(7_600)));

        assert_eq!((values.get(10), values.get(11)), (None, None));
        assert_eq!(values.get(12), Some(Some(big(7_600))));
        assert_eq!((values.get(1), values.get(2)), (Some(float(1.0)), Some(None)));
        assert_eq!(values.tally().held, 3);
        // The allowance is free again.
        values.put(13, Some(&big(7_600)));
        assert_eq!(values.tally().held, 4);
    }

    #[test]
    fn a_big_number_past_the_whole_allowance_is_not_kept() {
        let values = ValueCache::new(1, 100, 500);
        values.put(1, Some(&big(300)));
        values.put(2, Some(&big(65_536)));

        assert_eq!(values.get(1), Some(Some(big(300))));
        assert_eq!(values.get(2), None);
        assert_eq!(values.tally().held, 1);
    }

    #[test]
    fn a_big_number_put_in_place_of_another_frees_what_the_other_took() {
        let values = ValueCache::new(1, 100, 2_500);
        for _ in 0..10 {
            values.put(1, Some(&big(7_600)));
        }
        values.put(2, Some(&big(7_600)));
        // Two are held, and both fit: the ten puts under one key took the room of one.
        assert_eq!((values.get(1), values.get(2)), (Some(Some(big(7_600))), Some(Some(big(7_600)))));
    }

    #[test]
    fn the_tally_counts_what_was_asked_and_what_was_found() {
        let values = ValueCache::new(4, 100, 10_000);
        assert_eq!(values.tally(), ValueTally::default());

        values.put(1, Some(&Value::Float(1.0)));
        values.put(2, None);
        values.get(1);
        values.get(1);
        values.get(2);
        values.get(3);

        assert_eq!(values.tally(), ValueTally { held: 2, asked: 4, found: 3 });
    }

    #[test]
    fn threads_share_one_memory() {
        let values = Arc::new(ValueCache::new(16, 10_000, 100_000));
        let threads: Vec<_> = (0..8_u128)
            .map(|thread| {
                let values = values.clone();
                thread::spawn(move || {
                    for number in 0..1000_u128 {
                        // Half the keys are every thread's, half this thread's own.
                        let key = if number % 2 == 0 { number } else { (thread << 32) | number };
                        values.put(key_in_part(number % 16, key), Some(&Value::Float(number as f64)));
                        assert_eq!(values.get(key_in_part(number % 16, key)), Some(float(number as f64)));
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        // 500 keys in common and 500 a thread.
        assert_eq!(values.tally(), ValueTally { held: 500 + 8 * 500, asked: 8000, found: 8000 });
    }

    #[test]
    fn a_memory_sized_in_bytes_has_room_by_its_size() {
        let (one, four) = (ValueCache::of_bytes(1 << 30), ValueCache::of_bytes(4 << 30));
        // 41 bytes a place, seven places in eight taken.
        assert!((22_000_000..23_500_000).contains(&one.room()), "{}", one.room());
        assert!(four.room() >= 4 * one.room() && four.room() < 4 * one.room() + 4 * ValueCache::VALUES_PER_PART);
        // The smallest memory still has a part.
        assert_eq!(ValueCache::of_bytes(1).room(), ValueCache::VALUES_PER_PART);
    }

    #[test]
    fn a_part_filled_to_its_limit_has_the_table_it_was_planned_with() {
        let values = ValueCache::of_bytes(1);
        for key in 0..ValueCache::VALUES_PER_PART as u128 {
            values.put(key, Some(&Value::Float(1.0)));
        }
        assert_eq!(values.tally().held, ValueCache::VALUES_PER_PART);
        let part = values.parts[0].lock().unwrap();
        assert_eq!(part.table.capacity(), ValueCache::VALUES_PER_PART);
    }

    #[test]
    fn a_memory_is_asked_from_48_nodes_unless_told_otherwise() {
        assert_eq!(ValueCache::new(1, 10, 10).asked_from_nodes(), 48);
        assert_eq!(ValueCache::of_bytes(1).asked_from_nodes(), 48);
        assert_eq!(ValueCache::new(1, 10, 10).asked_from(7).asked_from_nodes(), 7);
        // A leaf is never asked for.
        assert_eq!(ValueCache::new(1, 10, 10).asked_from(0).asked_from_nodes(), 2);
    }

    #[test]
    fn a_memory_in_use_can_be_told_another_size_to_be_asked_from() {
        let values = Arc::new(ValueCache::new(1, 10, 10));
        let held_elsewhere = values.clone();

        values.set_asked_from(7);
        assert_eq!(held_elsewhere.asked_from_nodes(), 7);

        // A leaf is never asked for.
        values.set_asked_from(0);
        assert_eq!(held_elsewhere.asked_from_nodes(), 2);
    }

    #[test]
    fn a_memory_told_another_size_counts_afresh_and_keeps_what_it_holds() {
        let values = ValueCache::new(1, 10, 10);
        values.put(1, Some(&Value::Float(2.0)));
        assert_eq!(values.get(1), Some(Some(Value::Float(2.0))));
        assert_eq!(values.get(2), None);
        assert_eq!(values.tally(), ValueTally { held: 1, asked: 2, found: 1 });

        values.set_asked_from(7);

        assert_eq!(values.tally(), ValueTally { held: 1, asked: 0, found: 0 });
        assert_eq!(values.get(1), Some(Some(Value::Float(2.0))));
    }

    #[test]
    fn a_memory_equals_itself_only() {
        let (one, other) = (ValueCache::new(1, 10, 10), ValueCache::new(1, 10, 10));
        assert!(one == one && one != other);
        assert!(Some(Arc::new(ValueCache::new(1, 10, 10))) != Some(Arc::new(ValueCache::new(1, 10, 10))));
    }
}
