"""Session 45: twin columns of rungs 5..13 certified from the index 6k alone (N - 1 test above, N + 1 test below)."""
import math


def isprime(n):
    return n >= 2 and all(n % f for f in range(2, math.isqrt(n) + 1))


def prime_divisors(n):
    out = []
    f = 2
    while f * f <= n:
        if n % f == 0:
            out.append(f)
            while n % f == 0:
                n //= f
        f += 1
    if n > 1:
        out.append(n)
    return out


def jacobi(a, n):
    a %= n
    t = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                t = -t
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def lucas_U(P, Q, n, N):
    """U_n mod N for U_0 = 0, U_1 = 1, U_(j+1) = P U_j - Q U_(j-1), by powers of [[P, -Q], [1, 0]]."""
    def mul(A, B):
        return [[(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % N, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % N],
                [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % N, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % N]]
    R = [[1, 0], [0, 1]]
    M = [[P % N, (-Q) % N], [1, 0]]
    while n:
        if n & 1:
            R = mul(R, M)
        M = mul(M, M)
        n >>= 1
    return R[1][0]  # M^n = [[U_(n+1), -Q U_n], [U_n, -Q U_(n-1)]]


def upper_certified(k):
    N = 6 * k + 1
    idx = 6 * k
    for q in prime_divisors(idx):
        if not any(pow(a, idx, N) == 1 and math.gcd(pow(a, idx // q, N) - 1, N) == 1 for a in range(1, N)):
            return False
    return True


def lower_certified(k):
    N = 6 * k - 1
    idx = 6 * k
    qs = prime_divisors(idx)
    for P in range(N):
        for Q in range(N):
            if math.gcd(Q, N) != 1:
                continue
            D = P * P - 4 * Q
            if jacobi(D, N) != -1:
                continue
            if lucas_U(P, Q, idx, N) != 0:
                continue
            if all(math.gcd(lucas_U(P, Q, idx // q, N), N) == 1 for q in qs):
                return True
    return False


cols = list(range(2, 48))
up = {k: upper_certified(k) for k in cols}
lo = {k: lower_certified(k) for k in cols}
bad_up = [k for k in cols if up[k] != isprime(6 * k + 1)]
bad_lo = [k for k in cols if lo[k] != isprime(6 * k - 1)]
cert = [k for k in cols if up[k] and lo[k]]
twins = [k for k in cols if isprime(6 * k - 1) and isprime(6 * k + 1)]
print(f"columns {cols[0]}..{cols[-1]}: upper certified iff prime, differences {bad_up}; lower certified iff prime, "
      f"differences {bad_lo}", flush=True)
print(f"columns with both members certified: {cert}", flush=True)
print(f"twin columns: {twins}; differences {sorted(set(cert) ^ set(twins))}", flush=True)
