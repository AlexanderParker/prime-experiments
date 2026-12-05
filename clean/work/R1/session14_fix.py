import sys
sys.argv = ['x', 'none']
exec(open('session14.py', encoding='utf-8').read().split('if which == "t1":')[0])
sys.path.insert(0, '.')
src = open('session13.py', encoding='utf-8').read()
exec(src[src.index('def is_prime'):src.index('def run')])


def first_true(x0, J):
    for j in range(J):
        x = x0 + 6 * j
        if not frame_open_x(x):
            continue
        p = (x - 1) // 6
        if is_prime(p) and is_prime(x) and is_prime(x - 2):
            return j
    return None


HS = [q for q in P if 17 <= q <= 20000]
fam = {f: [] for f in "ABCD"}
for h in HS:
    r = run(h)
    J = (r[4] ** 2 - h * h) // 6
    n = None
    for d in range(1, 200):
        for c in (h - d, h + d):
            if c > 1 and c % 6 in (1, 5) and not ISP[c]:
                n = c
                break
        if n:
            break
    starts = {"A": h * h, "B": n * n, "C": h * h + 6 * J, "D": h * h + 6 * (J // 2)}
    for f, x0 in starts.items():
        j0 = first_true(x0, J)
        fam[f].append((None if j0 is None else j0 / J, h, j0, J))
for f, L in fam.items():
    empty = [(t[1]) for t in L if t[0] is None]
    rat = sorted((t for t in L if t[0] is not None), reverse=True)
    mean = sum(t[0] for t in rat) / len(rat)
    print(f, "empty", empty, "mean %.4f" % mean, "max", round(rat[0][0], 3), rat[0][1], ">0.3:", sum(1 for t in rat if t[0] > 0.3),
          "top5", [(round(a, 3), b) for a, b, c, d in rat[:5]])
