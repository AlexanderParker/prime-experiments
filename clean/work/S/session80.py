"""Session 80 re-check (seconds): the closed-form tests on the two power-of-2 families.
Left: x + 1 = 4^i (t = (4^i - 1)/3): N = x^3 - 3x - 1 prime iff 3^((N-1)/2) = -1 mod N.
Right: x - 1 = 2^j, j odd >= 3 (t = (2^j + 1)/3): N = x^3 - 3x + 1 prime iff ((1 + sqrt-2)/(1 - sqrt-2))^((N+1)/2) = -1
mod N, computed in Z[sqrt -2] / N."""


def isprime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        y = pow(a, d, n)
        if y in (1, n - 1):
            continue
        for _ in range(s - 1):
            y = y * y % n
            if y == n - 1:
                break
        else:
            return False
    return True


def mul(u, v, n):  # (a + b w)(c + d w), w^2 = -2
    return ((u[0] * v[0] - 2 * u[1] * v[1]) % n, (u[0] * v[1] + u[1] * v[0]) % n)


def pw(u, e, n):
    r = (1, 0)
    while e:
        if e & 1:
            r = mul(r, u, n)
        u = mul(u, u, n)
        e >>= 1
    return r


bad = 0
for i in range(1, 12):
    x = 4 ** i - 1
    N = x ** 3 - 3 * x - 1
    test = pow(3, (N - 1) // 2, N) == N - 1
    bad += test != isprime(N)
    print("left  i", i, "t", x // 3, "prime", isprime(N), "test", test)
for j in range(3, 24, 2):
    x = 2 ** j + 1
    N = x ** 3 - 3 * x + 1
    # alpha/beta = (1 + w)^2 / 3 ; (alpha/beta)^((N+1)/2) = (1+w)^(N+1) * 3^(-(N+1)/2)
    a = pw((1, 1), N + 1, N)
    c = pow(pow(3, (N + 1) // 2, N), -1, N)
    val = ((a[0] * c) % N, (a[1] * c) % N)
    test = val == (N - 1, 0)
    bad += test != isprime(N)
    print("right j", j, "t", x // 3, "prime", isprime(N), "test", test)
print("disagreements:", bad)
