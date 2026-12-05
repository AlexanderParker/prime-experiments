//! Score an expression against the primes. Lower is better.

use std::hash::{DefaultHasher, Hash, Hasher};

use crate::ast::Node;
use crate::eval::{evaluate, evaluate_with};
use crate::patterns::{has_constant_generating_patterns, is_trivial_solution};
use crate::primes::{MAX_INDEX, nth_prime};
use crate::value::{Value, WHOLE_TOLERANCE};
use crate::values::ValueCache;

/// The far check evaluates the expression at this multiple of the stop limit.
///
/// The Python original used n**n here (n being the last index it tested), which zeroed the
/// score of any formula matching four or more primes.
pub const FAR_CHECK_FACTOR: usize = 10;

/// Largest stop limit the prime table supports.
pub const MAX_STOP_LIMIT: usize = MAX_INDEX;

/// A function's signature takes in its values at n = 1 up to this.
pub const SIGNATURE_POINTS: usize = 12;

/// What a prime matched after the run from n = 1 is worth under [`HitRule::Anywhere`].
pub const LATER_HIT_POINTS: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fitness {
    /// The score. Infinite for an expression that is filtered, that holds an operator the
    /// search does not draw, that matches no prime the rule counts, or that has no value at
    /// the far point; otherwise lower for more primes matched.
    pub fitness: f64,
    /// How many primes the expression reproduces in a row from n = 1.
    pub matches: usize,
    /// Node count.
    pub complexity: usize,
    /// Sum of n^weight over the n matched in a row from n = 1.
    pub match_score: f64,
    /// Stands for the function the expression computes: two spellings of one function have
    /// the same signature, and two functions that differ at a point it takes in do not. It
    /// takes in the values at n = 1..=[`SIGNATURE_POINTS`] and at the far point, and how many
    /// primes were matched. `None` where the score is infinite.
    pub signature: Option<u64>,
}

/// Which matched primes a score counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HitRule {
    /// The primes matched in a row from n = 1, and one point for each prime matched in the
    /// stretch after that run, twice the run's length. A formula that misses the first prime
    /// has no score. This is the rule of `evolve.py`.
    #[default]
    InARow,
    /// As [`HitRule::InARow`], and also points for closeness at every n after the run, as
    /// under [`HitRule::AnywhereClose`].
    InARowClose,
    /// The run from n = 1 as before, and [`LATER_HIT_POINTS`] for every prime matched after
    /// it, up to the stop limit. A formula that misses the first prime is scored on the
    /// primes it matches later. Every n up to the stop limit is evaluated, so scoring takes
    /// longer.
    Anywhere,
    /// As [`HitRule::Anywhere`], and also points for how near the value is to the n-th prime
    /// at every n after the run, up to the stop limit ([`closeness_points`]). A curve that
    /// runs off from the primes earns little out there, and one that keeps near them earns
    /// more, hits or no hits. A formula still needs a prime in its place somewhere to be
    /// scored.
    AnywhereClose,
}

impl HitRule {
    /// In the order they are declared in, which [`HitRule::index`] counts by.
    pub const ALL: [HitRule; 4] = [HitRule::InARow, HitRule::InARowClose, HitRule::Anywhere, HitRule::AnywhereClose];

    /// The rule in a few words, for a settings form.
    pub fn label(self) -> &'static str {
        match self {
            HitRule::InARow => "in a row from n = 1",
            HitRule::InARowClose => "in a row + closeness",
            HitRule::Anywhere => "at any n",
            HitRule::AnywhereClose => "at any n + closeness",
        }
    }

    /// The place of the rule in [`HitRule::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// Whether primes matched anywhere after the run count ten, and a formula that misses the
    /// first prime is scored; otherwise the rule of `evolve.py` holds for hits.
    pub fn counts_anywhere(self) -> bool {
        matches!(self, HitRule::Anywhere | HitRule::AnywhereClose)
    }

    /// Whether the score takes in closeness at every n after the run.
    pub fn counts_closeness(self) -> bool {
        matches!(self, HitRule::InARowClose | HitRule::AnywhereClose)
    }
}

/// The most an n after the run earns under a rule that counts closeness. Over a stop limit of
/// 1000 that is at most 1000 points in all, less than one prime more in the run from n = 1 is
/// worth from n = 10 on, so a formula does not give up its run to come nearer the primes.
pub const CLOSENESS_POINTS: f64 = 1.0;

/// What a value `distance` from the `prime` in its place earns under a rule that counts closeness:
/// [`CLOSENESS_POINTS`] on the prime, less in proportion to the distance, and nothing at a
/// distance of the prime's own size or more.
pub fn closeness_points(distance: f64, prime: u64) -> f64 {
    CLOSENESS_POINTS * (1.0 - (distance / prime as f64).min(1.0))
}

/// How a value stands against the prime expected in its place.
struct Comparison {
    /// The value is that prime, to within the tolerance.
    matched: bool,
    /// How far the whole number nearest the value is from the prime. Finite at any size.
    distance: f64,
}

fn compare(value: &Value, expected: u64) -> Comparison {
    let expected = expected as f64;
    match value {
        Value::Float(value) => {
            let rounded = value.round_ties_even();
            let is_whole = (value - rounded).abs() < WHOLE_TOLERANCE;
            Comparison { matched: is_whole && rounded == expected, distance: (rounded - expected).abs() }
        }
        // Past every prime in the table.
        Value::Big(_) => Comparison { matched: false, distance: (value.to_f64() - expected).abs().min(f64::MAX) },
    }
}

/// Score `node` on n = 1..=stop_limit by the rule of `evolve.py`, [`HitRule::InARow`].
pub fn calculate_fitness(node: &Node, stop_limit: usize, match_weight_factor: f64) -> Fitness {
    calculate_fitness_by(HitRule::InARow, node, stop_limit, match_weight_factor)
}

/// Score `node` on n = 1..=stop_limit.
///
/// fitness = -10 * match_score - points for primes matched after the run + nodes
///           + named constants + 3 * integer constants + distance from the first missed prime.
///
/// `rule` says what the primes matched after the run are worth, and whether a formula with
/// no run is scored at all. A formula that holds an operator outside the search (primorial,
/// `gcd`, `modinv`) has no score under either rule.
pub fn calculate_fitness_by(rule: HitRule, node: &Node, stop_limit: usize, match_weight_factor: f64) -> Fitness {
    calculate_fitness_in(None, rule, node, stop_limit, match_weight_factor)
}

/// Score `node` as [`calculate_fitness_by`] does, with a memory of values if one is given:
/// the score is the same, and what the memory holds of the formula's parts is not worked out
/// again ([`evaluate_with`]).
pub fn calculate_fitness_in(
    values: Option<&ValueCache>,
    rule: HitRule,
    node: &Node,
    stop_limit: usize,
    match_weight_factor: f64,
) -> Fitness {
    let complexity = node.count_nodes();
    let unscored =
        |matches, match_score| Fitness { fitness: f64::INFINITY, matches, complexity, match_score, signature: None };
    if node.has_operator_outside_search() || is_trivial_solution(node) || has_constant_generating_patterns(node) {
        return unscored(0, 0.0);
    }

    let value_at = |n: usize| match values {
        Some(values) => evaluate_with(values, node, n as f64),
        None => evaluate(node, n as f64),
    };

    // Matches in a row from n = 1.
    let mut matches = 0;
    let mut match_score = 0.0;
    let mut first_mismatch_penalty = 0.0;
    for n in 1..=stop_limit {
        let Some(result) = value_at(n) else { break };
        let comparison = compare(&result, nth_prime(n));
        if comparison.matched {
            matches += 1;
            match_score += (n as f64).powf(match_weight_factor);
        } else {
            first_mismatch_penalty = comparison.distance;
            break;
        }
    }
    if matches == 0 && !rule.counts_anywhere() {
        return unscored(matches, match_score);
    }

    let Some(far_value) = value_at(stop_limit * FAR_CHECK_FACTOR) else {
        return unscored(matches, match_score);
    };

    // Primes matched after the run, and under closeness how near the values come to them. The
    // n right after the run is the first miss: no hit, though it may be near.
    let hits_counted = if rule.counts_anywhere() {
        (matches + 2)..(stop_limit + 1)
    } else {
        // The stretch after the run, twice the run's length.
        (matches + 1)..(matches * 3 + 1).min(stop_limit + 1)
    };
    let looked_at = if rule.counts_closeness() { (matches + 1)..(stop_limit + 1) } else { hits_counted.clone() };
    let (mut later_hits, mut closeness) = (0, 0.0);
    for n in looked_at {
        let Some(result) = value_at(n) else { continue };
        let comparison = compare(&result, nth_prime(n));
        if hits_counted.contains(&n) {
            later_hits += usize::from(comparison.matched);
        }
        if rule.counts_closeness() {
            closeness += closeness_points(comparison.distance, nth_prime(n));
        }
    }
    let later_points = if rule.counts_anywhere() { later_hits as f64 * LATER_HIT_POINTS } else { later_hits as f64 };
    if matches == 0 && later_hits == 0 {
        return unscored(matches, match_score);
    }

    let fitness = -match_score * 10.0 - later_points - closeness
        + complexity as f64
        + node.count_named_constants() as f64
        + node.count_int_constants() as f64 * 3.0
        + first_mismatch_penalty;
    let signature = signature(&value_at, &far_value, stop_limit, matches, later_hits, closeness);
    Fitness { fitness, matches, complexity, match_score, signature: Some(signature) }
}

/// See [`Fitness::signature`]. Under [`HitRule::AnywhereClose`] it also takes in the closeness, to
/// six places: it is all the score knows of the values past n = [`SIGNATURE_POINTS`], and two
/// functions that part there are two functions to that rule.
fn signature(
    value_at: &dyn Fn(usize) -> Option<Value>,
    far_value: &Value,
    stop_limit: usize,
    matches: usize,
    later_hits: usize,
    closeness: f64,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    for n in 1..=SIGNATURE_POINTS.min(stop_limit) {
        hash_value(value_at(n).as_ref(), &mut hasher);
    }
    hash_value(Some(far_value), &mut hasher);
    (matches, later_hits).hash(&mut hasher);
    ((closeness * 1e6).round() as i64).hash(&mut hasher);
    hasher.finish()
}

/// Take a value into a signature. Two spellings of one function can differ in the last bits
/// of a value that is not whole, so such a value goes in to nine digits.
fn hash_value(value: Option<&Value>, hasher: &mut DefaultHasher) {
    match value {
        None => 0_u8.hash(hasher),
        Some(Value::Float(value)) => {
            1_u8.hash(hasher);
            let rounded = value.round_ties_even();
            if (value - rounded).abs() < WHOLE_TOLERANCE {
                // Adding zero makes one of the two zeros.
                (rounded + 0.0).to_bits().hash(hasher);
            } else {
                format!("{value:.8e}").hash(hasher);
            }
        }
        Some(Value::Big(value)) => {
            2_u8.hash(hasher);
            value.hash(hasher);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_expression;

    fn fitness(text: &str) -> Fitness {
        calculate_fitness(&parse_expression(text).unwrap(), 100, 2.0)
    }

    #[test]
    fn a_formula_keeps_matching_through_big_intermediate_values() {
        // n + 1 by way of (n + 30)^(n + 5) / (n + 30)^(n + 4). At n = 2 the power is 32^7,
        // past the original's cap of 1e9; at the far point it is 1030^1005.
        let score = fitness("((((n + 30) ** (n + 5)) / ((n + 30) ** (n + 4))) - 29)");
        assert_eq!(score.matches, 2);
        // -10 * (1 + 4), 17 nodes, and 4 against the third prime, 5.
        assert_eq!(score.fitness, -50.0 + 17.0 + 1.0);
    }

    #[test]
    fn a_formula_that_holds_primorial_has_no_score() {
        // Each of these follows the primes for a while: 3, 4 and 2 of them.
        let texts = [
            "(n + isqrt(primorial(n)))",
            "(n + isqrt(isqrt(primorial((n + n)))))",
            "(1 + (primorial(n) / primorial((n - 1))))",
        ];
        for text in texts {
            for rule in HitRule::ALL {
                let score = calculate_fitness_by(rule, &parse_expression(text).unwrap(), 100, 2.0);
                assert_eq!((score.fitness, score.signature), (f64::INFINITY, None), "{text} under {rule:?}");
            }
        }
    }

    #[test]
    fn a_formula_that_holds_gcd_or_modinv_has_no_score() {
        // They follow the primes for 2, 7 and 1. The second is from a tuning log.
        let texts = [
            "(n + gcd(isqrt(n), n))",
            "((n // sin(gcd(isqrt(n), n))) + ((cos(n) + n) // sin(gcd(isqrt(n), n))))",
            "(n + modinv(n, (n + 1)))",
        ];
        let scored = |text: &str| {
            let node = parse_expression(text).unwrap();
            HitRule::ALL.into_iter().any(|rule| calculate_fitness_by(rule, &node, 100, 2.0).signature.is_some())
        };
        let with_a_score: Vec<&str> = texts.into_iter().filter(|text| scored(text)).collect();
        assert_eq!(with_a_score, Vec::<&str>::new());
    }

    #[test]
    fn a_formula_with_whole_square_roots_is_scored() {
        // n + isqrt(n + isqrt(n)) is 2, 3, 5, then 6 against 7.
        let score = fitness("(n + isqrt((n + isqrt(n))))");
        assert_eq!(score.matches, 3);
        assert_eq!(score.fitness, -140.0 + 7.0 + 1.0);
    }

    #[test]
    fn a_formula_of_comparisons_is_scored() {
        // n + (isqrt(n) <= isqrt(n + 1)) is n + 1: 2, 3, then 4 against 5.
        let score = fitness("(n + (isqrt(n) <= isqrt((n + (n == isqrt(n))))))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, -50.0 + 12.0 + 1.0);
    }

    #[test]
    fn a_formula_with_a_choice_is_scored() {
        // n + n at 1, n + isqrt(n) after: 2, 3, then 4 against 5.
        let score = fitness("(n + if((n == isqrt(n)), n, isqrt(n)))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, -50.0 + 10.0 + 1.0);
    }

    #[test]
    fn a_choice_spares_a_formula_the_case_that_has_no_value_far_out() {
        // n ** (n * n) has no value at the far point, n = 1000, and is not taken there.
        let score = fitness("(n + if((n < isqrt((n + n))), (n ** (n * n)), isqrt(n)))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, -50.0 + 16.0 + 1.0);
        // Taken there, it leaves the formula without a value, and so without a score.
        assert_eq!(fitness("(n + if((isqrt((n + n)) < n), (n ** (n * n)), isqrt(n)))").fitness, f64::INFINITY);
    }

    // --- hits counted at any n ---

    fn fitness_anywhere(text: &str) -> Fitness {
        calculate_fitness_by(HitRule::Anywhere, &parse_expression(text).unwrap(), 100, 2.0)
    }

    #[test]
    fn with_hits_counted_anywhere_a_prime_after_the_first_miss_counts_ten() {
        // n + 1 to n = 3 and 2n - 1 after: 2, 3, 4, then 7 at n = 4, and no prime in its
        // place after that.
        let text = "if((isqrt(n) - 1), ((2 * n) - 1), (n + 1))";
        let in_a_row = fitness(text);
        assert_eq!(in_a_row.matches, 2);
        // The 7 is in the stretch looked at after the run: one point.
        assert_eq!(in_a_row.fitness, -50.0 - 1.0 + 13.0 + 1.0);

        let anywhere = fitness_anywhere(text);
        assert_eq!(anywhere.matches, 2);
        assert_eq!(anywhere.match_score, 5.0);
        assert_eq!(anywhere.fitness, -50.0 - 10.0 + 13.0 + 1.0);
    }

    #[test]
    fn with_hits_counted_anywhere_a_formula_that_misses_the_first_prime_is_scored() {
        // 2n - 1 is 1 at n = 1, then 3, 5, 7, and falls behind the primes for good.
        let text = "((2 * n) - 1)";
        assert_eq!(fitness(text).fitness, f64::INFINITY);

        let anywhere = fitness_anywhere(text);
        assert_eq!(anywhere.matches, 0);
        // Three hits, 5 nodes, and 1 against the first prime, 2.
        assert_eq!(anywhere.fitness, -30.0 + 5.0 + 1.0);
    }

    #[test]
    fn with_hits_counted_anywhere_a_formula_that_gives_no_prime_in_its_place_scores_infinity() {
        assert_eq!(fitness_anywhere("((2 * n) + 2)").fitness, f64::INFINITY);
    }

    #[test]
    fn with_hits_counted_anywhere_a_formula_with_no_value_far_out_scores_infinity() {
        // 2n - 1 with a part that has no value past n = 500.
        let text = "(((2 * n) - 1) + (0 * acos((n / 500))))";
        assert_eq!(calculate_fitness_by(HitRule::Anywhere, &parse_expression(text).unwrap(), 40, 2.0).matches, 0);
        assert!(calculate_fitness_by(HitRule::Anywhere, &parse_expression(text).unwrap(), 40, 2.0).fitness < 0.0);
        assert_eq!(fitness_anywhere(text).fitness, f64::INFINITY);
    }

    // --- hits at any n and closeness at every n ---

    fn score_by(rule: HitRule, text: &str, stop_limit: usize) -> Fitness {
        calculate_fitness_by(rule, &parse_expression(text).unwrap(), stop_limit, 2.0)
    }

    #[test]
    fn a_value_earns_a_point_for_closeness_by_how_near_it_is_to_its_prime() {
        assert_eq!(closeness_points(0.0, 7), CLOSENESS_POINTS);
        assert_eq!(closeness_points(3.5, 7), CLOSENESS_POINTS / 2.0);
        // As far off as the prime is large, or further: nothing.
        assert_eq!(closeness_points(7.0, 7), 0.0);
        assert_eq!(closeness_points(1e300, 7), 0.0);
    }

    #[test]
    fn with_closeness_a_formula_scores_as_at_any_n_less_its_closeness_after_the_run() {
        // n + 1: 2, 3, then 4 against 5 and further behind from there.
        let text = "(1 - neg(n))";
        let closeness = score_by(HitRule::AnywhereClose, text, 10);
        let anywhere = score_by(HitRule::Anywhere, text, 10);
        assert_eq!(closeness.matches, 2);

        // Every n after the run, the first miss among them: n + 1 is below the n-th prime.
        let earned: f64 = (3..=10).map(|n| (n + 1) as f64 / nth_prime(n) as f64).sum();
        assert!((closeness.fitness - (anywhere.fitness - earned)).abs() < 1e-9, "{closeness:?} {anywhere:?}");
    }

    #[test]
    fn in_a_row_with_closeness_a_formula_scores_as_in_a_row_less_its_closeness_after_the_run() {
        // n + 1: 2, 3, then 4 against 5 and further behind from there.
        let text = "(1 - neg(n))";
        let closeness = score_by(HitRule::InARowClose, text, 10);
        let in_a_row = score_by(HitRule::InARow, text, 10);
        assert_eq!(closeness.matches, 2);

        let earned: f64 = (3..=10).map(|n| (n + 1) as f64 / nth_prime(n) as f64).sum();
        assert!((closeness.fitness - (in_a_row.fitness - earned)).abs() < 1e-9, "{closeness:?} {in_a_row:?}");
    }

    #[test]
    fn in_a_row_with_closeness_a_prime_after_the_run_counts_one() {
        // n + 1 to n = 3, then 2n - 1: 7 at n = 4, in the stretch after a run of 2, one point;
        // closeness at every n from the first miss on.
        let text = "if((isqrt(n) - 1), ((2 * n) - 1), (n + 1))";
        let closeness = score_by(HitRule::InARowClose, text, 100);
        let in_a_row = score_by(HitRule::InARow, text, 100);
        assert_eq!(in_a_row.fitness, -50.0 - 1.0 + 13.0 + 1.0);

        let earned: f64 = (3..=100)
            .map(|n: usize| {
                let value = if n < 4 { n + 1 } else { 2 * n - 1 } as f64;
                closeness_points((value - nth_prime(n) as f64).abs(), nth_prime(n))
            })
            .sum();
        assert!((closeness.fitness - (in_a_row.fitness - earned)).abs() < 1e-9, "{closeness:?} {in_a_row:?}");
    }

    #[test]
    fn in_a_row_with_closeness_a_formula_that_misses_the_first_prime_has_no_score() {
        assert_eq!(score_by(HitRule::InARowClose, "((2 * n) - 1)", 100).fitness, f64::INFINITY);
    }

    #[test]
    fn each_rule_has_its_place_and_says_what_it_counts() {
        for (index, rule) in HitRule::ALL.into_iter().enumerate() {
            assert_eq!(rule.index(), index);
        }
        let counts = |rule: HitRule| (rule.counts_anywhere(), rule.counts_closeness());
        assert_eq!(counts(HitRule::InARow), (false, false));
        assert_eq!(counts(HitRule::InARowClose), (false, true));
        assert_eq!(counts(HitRule::Anywhere), (true, false));
        assert_eq!(counts(HitRule::AnywhereClose), (true, true));
    }

    #[test]
    fn with_closeness_a_prime_matched_after_the_run_still_counts_ten() {
        // n + 1 to n = 3, then 2n - 1: 7 at n = 4.
        let text = "if((isqrt(n) - 1), ((2 * n) - 1), (n + 1))";
        let closeness = score_by(HitRule::AnywhereClose, text, 100);
        let anywhere = score_by(HitRule::Anywhere, text, 100);

        let earned: f64 = (3..=100)
            .map(|n: usize| {
                let value = if n < 4 { n + 1 } else { 2 * n - 1 } as f64;
                (1.0 - ((value - nth_prime(n) as f64).abs() / nth_prime(n) as f64).min(1.0)) * CLOSENESS_POINTS
            })
            .sum();
        assert!((closeness.fitness - (anywhere.fitness - earned)).abs() < 1e-9, "{closeness:?} {anywhere:?}");
        assert!(anywhere.fitness < score_by(HitRule::InARow, text, 100).fitness);
    }

    #[test]
    fn with_closeness_a_curve_as_far_off_as_the_primes_are_large_earns_nothing() {
        // n + 1 to n = 3, where the condition holds, then n ** n: 2, 3, 4 against 5, 256 against 7.
        let text = "if((isqrt(n) == isqrt(isqrt(n))), (1 - neg(n)), (n ** n))";
        let closeness = score_by(HitRule::AnywhereClose, text, 10);

        assert_eq!(closeness.matches, 2);
        // Only the first miss, 4 against 5, earns anything.
        assert_eq!(closeness.fitness, score_by(HitRule::Anywhere, text, 10).fitness - closeness_points(1.0, 5));
    }

    #[test]
    fn with_closeness_a_formula_needs_a_prime_in_its_place_to_be_scored() {
        // Near the primes, and never one of them in its place.
        assert_eq!(score_by(HitRule::AnywhereClose, "((2 * n) + 2)", 100).fitness, f64::INFINITY);
        // 2n - 1 is scored for its three hits after a miss at n = 1.
        assert!(score_by(HitRule::AnywhereClose, "((2 * n) - 1)", 100).fitness.is_finite());
    }

    #[test]
    fn with_closeness_two_functions_that_differ_only_far_from_n_1_have_two_signatures() {
        // n + 1, but for isqrt(n) from n = 16 to 80, where isqrt(isqrt(n)) is 2: the same at
        // n = 1 to 12 and at the far point, 1000.
        let plain = "(1 - neg(n))";
        let changed =
            "if((isqrt(isqrt(n)) == (isqrt(isqrt(isqrt(n))) + isqrt(isqrt(isqrt(n))))), isqrt(n), (1 - neg(n)))";
        let signature = |rule, text| score_by(rule, text, 100).signature;
        assert!(signature(HitRule::Anywhere, changed).is_some());
        assert_eq!(signature(HitRule::Anywhere, plain), signature(HitRule::Anywhere, changed));

        assert_ne!(signature(HitRule::AnywhereClose, plain), signature(HitRule::AnywhereClose, changed));
    }

    #[test]
    fn hits_in_a_row_is_the_rule_unless_another_is_asked_for() {
        assert_eq!(HitRule::default(), HitRule::InARow);
        let node = parse_expression("(n + isqrt((n + isqrt(n))))").unwrap();
        assert_eq!(calculate_fitness(&node, 100, 2.0), calculate_fitness_by(HitRule::InARow, &node, 100, 2.0));
    }

    // --- what a formula computes ---

    #[test]
    fn two_spellings_of_one_function_have_one_signature() {
        let signature = |text| fitness(text).signature;
        assert!(signature("(n + isqrt(n))").is_some());
        assert_eq!(signature("(n + isqrt(n))"), signature("(isqrt(n) + n)"));
        // 2n - sin(pi / n) both ways round: not whole from n = 3 on, where the last bits of
        // the two may differ.
        assert!(signature("((n + n) - sin((pi / n)))").is_some());
        assert_eq!(signature("((n + n) - sin((pi / n)))"), signature("(n - (sin((pi / n)) - n))"));
    }

    #[test]
    fn two_functions_have_two_signatures() {
        let signature = |text| fitness(text).signature;
        assert_ne!(signature("(n + isqrt(n))"), signature("(n + isqrt((n + isqrt(n))))"));
        assert_ne!(signature("(n + isqrt(n))"), signature("((n + n) - sin((pi / n)))"));
    }

    #[test]
    fn formulas_that_part_ways_only_far_out_have_different_signatures() {
        // The whole root taken three times is 1 below n = 256, so the two agree up to there.
        let near = fitness("(n + isqrt(n))");
        let far = fitness("if((isqrt(isqrt(isqrt(n))) - 1), n, (n + isqrt(n)))");
        assert_eq!((far.matches, far.match_score), (near.matches, near.match_score));
        assert!(far.signature.is_some());
        assert_ne!(far.signature, near.signature);
    }

    #[test]
    fn a_formula_without_a_score_has_no_signature() {
        // Caught by the filter; no prime at n = 1; no value far out.
        for text in ["(n - n)", "(n * 3)", "((n + 1) + (0 * acos((n / 500))))"] {
            let score = fitness(text);
            assert_eq!((score.fitness, score.signature), (f64::INFINITY, None), "{text}");
        }
    }

    #[test]
    fn a_big_value_at_the_first_miss_costs_its_distance_from_the_prime() {
        // 2, 3, then 4 + 2 * 3^33 against 5.
        let score = fitness("((n + 1) + (((n - 1) * (n - 2)) * (n ** (n + 30))))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, -50.0 + 17.0 + (11_118_121_133_111_050.0_f64 - 5.0));
    }

    #[test]
    fn a_value_past_every_float_at_the_first_miss_costs_the_largest_finite_penalty() {
        // 2, 3, then 4 + 2 * 3^655, a number of 313 digits.
        let score = fitness("((n + 1) + (((n - 1) * (n - 2)) * (n ** ((5 * n) + 640))))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, f64::MAX);
    }

    #[test]
    fn a_value_past_the_size_limit_is_no_value() {
        // 2, 3, then 3^(3^27): nothing at n = 3, and nothing at the far point.
        let score = fitness("((n + 1) + (((n - 1) * (n - 2)) * (n ** (n ** ((n * n) * n)))))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, f64::INFINITY);
    }

    #[test]
    fn a_formula_with_no_value_far_out_scores_as_one_that_matches_nothing() {
        // n + 1 with a part that has no value past n = 500; the far point is n = 1000.
        let score = fitness("((n + 1) + (0 * acos((n / 500))))");
        assert_eq!(score.matches, 2);
        assert_eq!(score.fitness, fitness("(n * 3)").fitness);
    }
}
