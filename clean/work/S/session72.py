"""Session 72: arithmetic checks of the statements of steps 1, 4 and the split of step 3 at small q (no enumeration).
- s(q) = sum over 7 <= p <= q of 2/p; m = number of free rows; the capacity ceiling N <= (4 + 6m)/(1 - s) when s < 1.
- L2(q) = least L with P (1 - d)^L < 2, P = prod 5..q of p, d = prod 5..q of (1 - 2/p) (session 65 definition).
- the split at z = sqrt(L2): s_big = sum over sqrt(L2) < p <= q of 2/p (the capacity share of the rows whose pairs
  force no overlap in [1, L2], F3 with p p' > L2)."""
import math


def primes(n):
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


PR = primes(2_000_000)


def L2(q):
    lnP = sum(math.log(p) for p in PR if 5 <= p <= q)
    d = math.prod(1 - 2 / p for p in PR if 5 <= p <= q) if q < 2000 else math.exp(
        sum(math.log1p(-2 / p) for p in PR if 5 <= p <= q))
    return math.ceil((lnP - math.log(2)) / -math.log1p(-d)), d


for q in [19, 23, 29, 31, 101, 1009, 10007, 100003, 1000003]:
    free = [p for p in PR if 7 <= p <= q]
    m = len(free)
    s = sum(2 / p for p in free)
    L, d = L2(q)
    z = math.sqrt(L)
    s_big = sum(2 / p for p in free if p > z)
    ceil_ = (4 + 6 * m) / (1 - s) if s < 1 else None
    print(f"q {q}: m {m}, s {s:.4f}, ceiling {'%.0f' % ceil_ if ceil_ else 'none (s >= 1)'}, L2 {L}, "
          f"L2/q {L / q:.2f}, L2/(q ln^2 q) {L / (q * math.log(q) ** 2):.3f}, sqrt(L2) {z:.0f}, s_big {s_big:.4f}")
