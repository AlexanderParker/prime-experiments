"""Gate 2 for T3: for each (t, c), the integral candidates j nearest the root and their max(|u|, |u'|) / W."""
import math
import sys

_argv = sys.argv
sys.argv = [_argv[0], "none"]
import session29 as S  # noqa: E402
sys.argv = _argv

for s in [int(x) for x in sys.argv[1].split(",")]:
    PS = S.Ps(s)
    P6, W = 6 * PS, 3 * PS - 2
    ratios = []
    for t in range(3, math.isqrt(12 * PS + 3) + 3, 2):
        for c, jres in ((-1, 0), (3, 2)):
            K = 12 * PS + c - t * t
            A2, B2, C2 = 1 - 1 / (t * t), 12 * PS - K / (t * t), -K * K / (4 * t * t)
            r = (-B2 + math.sqrt(B2 * B2 - 4 * A2 * C2)) / (2 * A2)
            best = None
            for j in range(max(0, math.floor(r) - 6 * t), math.ceil(r) + 6 * t + 1):
                if j % 3 != jres or (12 * PS + 2 * j + c) % t:
                    continue
                q = (12 * PS + 2 * j + c) // t - t
                if q < 0 or q % 2:
                    continue
                y = q // 2
                u1 = j * (12 * PS + j) - y * y
                u2 = (j + 1) * (12 * PS + j + 1) - (y + t) ** 2
                v = max(abs(u1), abs(u2)) / W
                if best is None or v < best[0]:
                    best = (v, j, u1, u2)
            if best:
                ratios.append((round(best[0], 3), t, c) + best[1:])
    ratios.sort()
    print(f"s = {s}: (t, c) pairs {len(ratios)}; smallest max(|u|,|u'|)/W: {ratios[:8]}", flush=True)
    print(f"   u1 mod 8 and u2 mod 8 at the 8 nearest: {[(x[4] % 8, x[5] % 8, x[2]) for x in ratios[:8]]}", flush=True)
