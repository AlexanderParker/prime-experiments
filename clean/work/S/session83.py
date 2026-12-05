"""Session 83 re-check (seconds), q = 31 frame of session 82: the two tests of (K) and the pair (11, 31) at (0, 3).
Test 'as run' (session82.decides): rows outside R get the budget delta minus the slack R used.
Test 'as written': rows outside R get every phase with deficit <= delta."""
import itertools
from session82 import frame, admissible, big


def decides(U, masks, mx, R, budget, written):
    full = (1 << len(U)) - 1
    cand = {p: admissible(masks, mx, p, budget) for p in R}
    for choice in itertools.product(*[cand[p] for p in R]):
        cov, used = 0, 0
        for p, (v, m) in zip(R, choice):
            used += mx[p] - bin(m).count("1") + bin(m & cov).count("1")
            cov |= m
        if used > budget:
            continue
        reach = cov
        for p in big:
            if p not in R:
                for v, m in admissible(masks, mx, p, budget if written else budget - used):
                    reach |= m
        if reach == full:
            return False
    return True


for written in (False, True):
    U, masks, mx = frame(0, 3)
    found = []
    for k in range(1, 8):
        for R in itertools.combinations(big, k):
            if not any(set(F) <= set(R) for F in found) and decides(U, masks, mx, R, 1, written):
                found.append(R)
    print("as written" if written else "as run", {k: [F for F in found if len(F) == k] for k in sorted({len(F) for F in found})})
U, masks, mx = frame(0, 3)
print("pair (11, 31) at (0, 3), slack-1 choices and the columns left under the test as run:")
for (v, m), (v2, m2) in itertools.product(admissible(masks, mx, 11, 1), admissible(masks, mx, 31, 1)):
    used = mx[11] - bin(m).count("1") + mx[31] - bin(m2).count("1") + bin(m & m2).count("1")
    if used <= 1:
        reach = m | m2
        for p in big:
            if p not in (11, 31):
                for w, mm in admissible(masks, mx, p, 1 - used):
                    reach |= mm
        print("  ", (v, v2), "slack", used, "unreached", [U[i] for i in range(len(U)) if not (reach >> i) & 1])
