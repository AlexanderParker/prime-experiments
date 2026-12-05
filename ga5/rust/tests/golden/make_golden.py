"""Generate reference data from the Python original for the Rust port's tests.

Usage (from anywhere):
    uv run python make_golden.py <ga5 folder> <output folder>

Writes:
    trees.tsv   one row per expression tree: structure, text form, filter verdicts,
                counts, fitness, and values at fixed n
    floats.tsv  float bit patterns with Python's repr, for the float formatter

The fitness column uses evolve.calculate_fitness with one line changed: the far check
runs at n = 10 * test_limit instead of n**n. That is the Rust port's rule.
"""
import csv
import glob
import inspect
import os
import random
import struct
import sys
import types

GA5 = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])

sys.path.insert(0, GA5)
# best.py imports email_notifier, which pulls in dotenv and the .env file. Not needed here.
sys.modules["email_notifier"] = types.ModuleType("email_notifier")

import evolve  # noqa: E402
import best  # noqa: E402

UNARY = ["abs", "neg", "sin", "cos", "tan", "asin", "acos", "atan"]
LEAVES = ["var", "const", "named_const", "int_const"]

STOP_LIMIT = 100
MATCH_WEIGHT = 2.0
VALUE_POINTS = list(range(1, 21)) + [1000]
MAX_TEXT = 260


def fixed_fitness_function():
    source = inspect.getsource(evolve.calculate_fitness)
    old = "evaluate_ast(node, n**n)"
    assert source.count(old) == 1, "far check line not found in evolve.calculate_fitness"
    source = source.replace(old, "evaluate_ast(node, test_limit * 10)")
    namespace = {}
    exec(source, evolve.__dict__, namespace)
    return namespace["calculate_fitness"]


calculate_fitness_fixed = fixed_fitness_function()


def sexpr(node):
    if node.op == "var":
        return "n"
    if node.op == "const":
        return f"(c {node.value!r})"
    if node.op == "named_const":
        return f"(k {node.value})"
    if node.op == "int_const":
        return f"(i {node.value})"
    if node.op in UNARY:
        return f"({node.op} {sexpr(node.left)})"
    return f"({node.op} {sexpr(node.left)} {sexpr(node.right)})"


def number(value):
    if value is None:
        return "None"
    return repr(float(value))


def flag(value):
    return "1" if value else "0"


def collect_trees():
    trees = []
    seen = set()

    def add(node):
        text = evolve.ast_to_string(node)
        key = sexpr(node)
        if len(text) > MAX_TEXT or key in seen:
            return
        seen.add(key)
        trees.append(node)

    # Expressions recorded in the project's own logs.
    files = sorted(
        glob.glob(os.path.join(GA5, "seeds.csv"))
        + glob.glob(os.path.join(GA5, "hyperparameter_evolution_*.csv"))
        + glob.glob(os.path.join(GA5, "infinite_runs_*.csv"))
    )
    for path in files:
        with open(path, "r", newline="") as handle:
            for row in csv.DictReader(handle):
                node = best.expression_to_ast(row["expression"])
                if node is not None:
                    add(node)

    # Random trees, then mutated and crossed trees, to reach shapes the logs do not hold.
    random.seed(20261205)
    fresh = []
    for max_depth in (1, 2, 3, 4, 5, 6):
        for _ in range(120):
            node = evolve.create_random_ast(0, max_depth)
            fresh.append(node)
            add(node)
    for _ in range(500):
        a = random.choice(fresh)
        b = random.choice(fresh)
        child = evolve.crossover(a, b, max_depth=8)
        child = evolve.mutate_ast(child, mutation_rate=0.5, prune_rate=0.2, duplicate_mutate_rate=0.15, max_depth=8)
        add(child)

    # Hand-built cases for rules the random trees rarely hit.
    def var():
        return evolve.ASTNode(op="var", value="n")

    def named(name):
        return evolve.ASTNode(op="named_const", value=name)

    def const(value):
        return evolve.ASTNode(op="const", value=value)

    def integer(value):
        return evolve.ASTNode(op="int_const", value=value)

    def un(op, child):
        return evolve.ASTNode(op=op, left=child)

    def bi(op, left, right):
        return evolve.ASTNode(op=op, left=left, right=right)

    hand = [
        var(),
        bi("+", var(), integer(1)),
        bi("+", integer(1), var()),
        bi("+", var(), const(1)),
        bi("+", const(1.0), var()),
        bi("+", var(), const(2)),
        bi("+", bi("*", var(), var()), var()),
        bi("+", var(), bi("*", var(), var())),
        bi("-", const(1), un("neg", var())),
        bi("**", var(), integer(2)),
        bi("**", var(), var()),
        bi("**", const(2), var()),
        bi("**", un("neg", var()), bi("/", var(), named("pi"))),
        bi("nroot", var(), integer(2)),
        bi("nroot", un("neg", var()), bi("+", var(), const(2))),
        bi("nroot", un("neg", var()), bi("+", var(), const(1))),
        bi("nroot", var(), bi("-", var(), const(5))),
        bi("logbase", var(), integer(2)),
        bi("logbase", bi("+", var(), const(1)), bi("+", var(), const(2))),
        bi("logbase", bi("*", bi("+", var(), const(3)), bi("+", var(), const(3))), bi("+", var(), const(3))),
        bi("/", var(), bi("-", var(), const(3))),
        bi("/", bi("+", bi("*", var(), named("e")), named("e")), named("e")),
        bi("/", bi("+", named("e"), bi("*", named("e"), var())), named("e")),
        bi("/", bi("-", var(), bi("-", var(), named("phi"))), named("phi")),
        bi("/", bi("*", named("pi"), bi("/", var(), named("pi"))), var()),
        bi("-", var(), bi("/", un("neg", un("cos", var())), un("cos", var()))),
        bi("-", var(), un("cos", bi("-", bi("+", named("pi"), var()), var()))),
        bi("-", var(), un("sin", bi("/", named("pi"), var()))),
        bi("-", bi("*", named("pi"), named("e")), bi("-", named("phi"), var())),
        bi("-", bi("+", var(), bi("*", named("pi"), named("e"))), named("phi")),
        un("cos", un("sin", bi("*", var(), named("pi")))),
        un("cos", bi("*", named("pi"), bi("+", var(), var()))),
        un("asin", un("neg", un("sin", var()))),
        un("asin", bi("/", var(), const(4))),
        un("acos", bi("/", const(1), var())),
        un("atan", un("tan", var())),
        un("abs", var()),
        un("neg", un("neg", var())),
        un("neg", named("pi")),
        bi("+", var(), un("sin", var())),
        bi("+", bi("*", var(), const(2.5)), const(0.5)),
        bi("-", bi("*", var(), const(2)), const(1)),
        bi("+", var(), bi("/", bi("+", var(), const(1)), const(2))),
        bi("/", const(1e-05), var()),
        bi("*", var(), const(1e16)),
        bi("*", var(), const(-3)),
        bi("-", bi("*", var(), var()), bi("-", var(), const(2))),
        bi("+", bi("*", var(), var()), bi("-", const(1), var())),
        bi("+", var(), bi("logbase", bi("*", var(), var()), bi("logbase", var(), named("e")))),
        bi("logbase", var(), bi("logbase", bi("+", var(), named("pi")), bi("+", var(), named("e")))),
    ]
    for node in hand:
        add(node)

    return trees


def write_trees(trees):
    path = os.path.join(OUT, "trees.tsv")
    with open(path, "w", newline="\n", encoding="utf-8") as handle:
        handle.write(
            "sexpr\ttext\treparsed\ttrivial\tpatterns\tdepth\tnodes\tnamed\tints\tvalid_ints\thas_var"
            "\tfitness\tmatches\tcomplexity\tmatch_score\tvalues\n"
        )
        for node in trees:
            text = evolve.ast_to_string(node)
            reparsed = best.expression_to_ast(text)
            fitness, matches, complexity, match_score = calculate_fitness_fixed(
                node, stop_limit=STOP_LIMIT, match_weight_factor=MATCH_WEIGHT
            )
            values = " ".join(number(evolve.evaluate_ast(node, n)) for n in VALUE_POINTS)
            fields = [
                sexpr(node),
                text,
                sexpr(reparsed) if reparsed is not None else "FAIL",
                flag(evolve.is_trivial_solution(node)),
                flag(evolve.has_constant_generating_patterns(node)),
                str(evolve.get_tree_depth(node)),
                str(evolve.count_nodes(node)),
                str(evolve.count_named_constants(node)),
                str(evolve.count_int_constants(node)),
                flag(evolve.validate_int_constants(node)),
                flag(evolve.has_variable(node)),
                number(fitness),
                str(matches),
                str(complexity),
                number(match_score),
                values,
            ]
            assert all("\t" not in field and "\n" not in field for field in fields)
            handle.write("\t".join(fields) + "\n")
    return path, len(trees)


def write_floats():
    values = [
        0.0, 1.0, -1.0, -45.0, 0.5, 2.5, -41.0, 1e-05, 0.0001, 0.00012345, 1e16, 1e15, 123456789012345680.0,
        1.5e20, -2.5e-07, 3.141592653589793, 0.1, 1 / 3, 1040.2181091308594, 5.07249641418457,
        0.5624953012027749, 1e100, 1e-100, 1e22, 9999999999999998.0, 338350.0, float("inf"), float("-inf"),
        float("nan"), 2.0, 100.0, 1e-4 * 0.999, 12345.678,
    ]
    random.seed(7)
    for _ in range(200):
        values.append(random.uniform(-1, 1) * 10 ** random.randint(-20, 20))
    path = os.path.join(OUT, "floats.tsv")
    with open(path, "w", newline="\n", encoding="utf-8") as handle:
        handle.write("bits\trepr\n")
        for value in values:
            bits = struct.unpack(">Q", struct.pack(">d", value))[0]
            handle.write(f"{bits:016x}\t{value!r}\n")
    return path, len(values)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tree_path, tree_count = write_trees(collect_trees())
    float_path, float_count = write_floats()
    print(f"{tree_count} trees -> {tree_path} ({os.path.getsize(tree_path)} bytes)")
    print(f"{float_count} floats -> {float_path} ({os.path.getsize(float_path)} bytes)")
