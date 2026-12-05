"""Gate for T3: adjacent parabolas at one column, home conditions dropped (every member value of the window)."""
import math
import sys

_argv = sys.argv
sys.argv = [_argv[0], "none"]
import session29 as S  # noqa: E402
sys.argv = _argv

for s in [int(x) for x in sys.argv[1].split(",")]:
    PS = S.Ps(s)
    P6, W, X0 = 6 * PS, 3 * PS - 2, 36 * S.Ps(s) ** 2
    spf = None
    # brute: j sets of every member value, by trial division up to sqrt N
    jset = {}
    for u in range(-W, W + 1):
        if u % 6 not in (1, 5):
            continue
        N = X0 + u
        js = []
        r = math.isqrt(N)
        for a in range(3, r + 1, 2):
            if N % a == 0:
                js.append((a + N // a) // 2 - P6)
        jset[u] = js
    brute = set()
    for up in jset:
        if up % 6 != 1 or (up - 2) not in jset:
            continue
        for j in jset[up]:
            for jp in jset[up - 2]:
                if abs(j - jp) == 1:
                    brute.add((up, min(j, jp)))
    built = set()
    for t in range(3, math.isqrt(12 * PS + 3) + 3, 2):
        for c, jres in ((-1, 0), (3, 2)):
            K = 12 * PS + c - t * t
            A2, B2, C2 = 1 - 1 / (t * t), 12 * PS - K / (t * t), -K * K / (4 * t * t)
            r = (-B2 + math.sqrt(B2 * B2 - 4 * A2 * C2)) / (2 * A2)
            for j in range(max(0, math.floor(r) - 3), math.ceil(r) + 4):
                if j % 3 != jres or (12 * PS + 2 * j + c) % t:
                    continue
                q = (12 * PS + 2 * j + c) // t - t
                if q < 0 or q % 2:
                    continue
                y = q // 2
                u1 = j * (12 * PS + j) - y * y
                u2 = (j + 1) * (12 * PS + j + 1) - (y + t) ** 2
                if abs(u1) > W or abs(u2) > W or P6 + j - y < 2 or P6 + j + 1 - y - t < 2:
                    continue
                built.add((u1 if c == 3 else u2, j))
    print(f"s = {s}: raw adjacent co-strikes, brute {len(brute)}, built from (t, c) {len(built)}, differences "
          f"{len(brute ^ built)}; t values {sorted({t for t in range(3, 200, 2) for (u, j) in built if (12 * PS + 2 * j + (3 if u % 6 == 1 and (j % 3 == 2) else -1)) % t == 0})[:10]}",
          flush=True)
    print("   pairs (u+, j):", sorted(built)[:10], flush=True)
