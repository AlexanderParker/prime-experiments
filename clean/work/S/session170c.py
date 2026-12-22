# Session 170, script c: two mechanism checks on the hold-out tooth members (L = 2, 3).
#   (1) Digit parity B in base N_L is +1 at a tooth member exactly when both factors are = +1 mod N_L (carry-free
#       product (aX + 1)(bX + 1)).
#   (2) Fixed witnesses at a tooth member p1 p2 (p_i = a_i N + e_i): the test passes iff the witness's order at each
#       factor divides the index 6y; listed with the order at each factor and gcd(group order, 6y).
# Run: uv run --no-project --with sympy python session170c.py > session170c_out.txt
from math import gcd
from sympy import factorint, jacobi_symbol, Poly, symbols, factor_list, n_order

X = symbols("X")


def B_parity(m, b):
    d = []
    mm = m
    while mm:
        d.append(mm % b)
        mm //= b
    poly = sum(int(c) * X ** i for i, c in enumerate(d))
    _, fl = factor_list(poly)
    r = sum(e for f, e in fl if Poly(f, X).degree() >= 1)
    return -1 if r % 2 else 1


def lucas_rank(P, Q, p):
    """least k >= 1 with p | U_k(P, Q)."""
    u0, u1, k = 0, 1, 1
    while u1 % p:
        u0, u1 = u1, (P * u1 - Q * u0) % p
        k += 1
    return k


def lucas_U(P, Q, k, m):
    u0, u1 = 0, 1
    # binary method via matrices
    def mul(A, B):
        return [[(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % m, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % m],
                [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % m, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % m]]
    R = [[1, 0], [0, 1]]
    A = [[P % m, (-Q) % m], [1, 0]]
    while k:
        if k & 1:
            R = mul(R, A)
        A = mul(A, A)
        k >>= 1
    return R[1][0]


for L in (2, 3):
    N = 6 * 3 ** L
    F3 = (N - 1) ** 3
    M = 3 ** (L + 1)
    print(f"L = {L}, N = {N}")
    seen = mixed = 0
    rows = []
    w = 1
    while N * w + 1 < F3:
        if w % 3:
            c6 = N * w
            fm, fp = factorint(c6 - 1), factorint(c6 + 1)
            okm = all(p % M in (1, M - 1) for p in fm)
            okp = all(p % M in (1, M - 1) for p in fp)
            if okm and okp:
                for m, f, s in ((c6 - 1, fm, -1), (c6 + 1, fp, 1)):
                    fl = [p for p, e in f.items() for _ in range(e)]
                    if len(fl) == 2:
                        signs = tuple(1 if p % N == 1 else -1 for p in fl)
                        B = B_parity(m, N)
                        plusplus = signs == (1, 1)
                        rows.append((c6, m, fl, signs, B, plusplus))
                        if (B == 1) == plusplus:
                            seen += 1
                        else:
                            mixed += 1
                        # fixed witness at this member
                        if s == 1:
                            orders = [n_order(2, p) for p in fl]
                            groups = [p - 1 for p in fl]
                            passes = pow(2, c6, m) == 1
                            wit = "2^(6y) = 1"
                        else:
                            if jacobi_symbol(5, m) == -1:
                                P, Q = 1, -1
                            else:
                                Q = 2
                                while not (gcd(Q, m) == 1 and jacobi_symbol((1 - 4 * Q) % m, m) == -1):
                                    Q += 1
                                P = 1
                            D = P * P - 4 * Q
                            orders = [lucas_rank(P, Q, p) for p in fl]
                            groups = [p - jacobi_symbol(D % p, p) for p in fl]
                            passes = lucas_U(P, Q, c6, m) == 0
                            wit = f"U_(6y)(P={P}, Q={Q}) = 0"
                        print(f"   6y = {c6:>8} member {m} = {fl[0]} * {fl[1]} signs mod N {signs}: B = {B:+d}; "
                              f"{wit}: {'passes' if passes else 'fails'}; orders {orders}, group orders {groups}, "
                              f"gcd(group, 6y) {[gcd(g, c6) for g in groups]}, order | 6y {[c6 % o == 0 for o in orders]}")
        w += 1
    print(f"   B = +1 exactly at the (+1, +1) teeth: agreements {seen}, disagreements {mixed}")
    print()
