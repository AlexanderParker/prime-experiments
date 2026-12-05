"""Session 21, T2: the mirror view of the twin rows h = 6n - 1 <= 30,000."""
import json
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

src = open("C:/dev/clean/work/R1/session18.py", encoding="utf-8").read()
exec(src[src.index("def is_prime"):src.index("def first_twin")])
ISP = sieve(40000)
P = [int(x) for x in np.nonzero(ISP)[0]]

rows_tw = [h for h in P if 5 <= h <= 30000 and ISP[h + 2]]
bad_rule = bad_twin = 0
obs_m = 0
e_rand = 0.0
e_home = 0.0
first_pos, first_neg = [], []
home_only_share = []
out = {}
for h in rows_tw:
    n = (h + 1) // 6
    L = 4 * n
    ii = np.arange(-2 * n, 2 * n, dtype=np.int64)
    home = np.zeros(L, dtype=bool)
    other = np.zeros(L, dtype=bool)
    rowh = np.zeros(L, dtype=bool)
    N36 = 36 * n * n
    for k in P:
        if k < 5:
            continue
        if k > h:
            break
        inv6 = pow(6, -1, k)
        mark = np.zeros(L, dtype=bool)
        for t in (1, -1):
            cls = ((-N36 - t) * inv6) % k
            a0 = (cls + 2 * n) % k
            mark[a0::k] = True
        if h < 3000:
            direct = (((N36 + 6 * ii + 1) % k) == 0) | (((N36 + 6 * ii - 1) % k) == 0)
            bad_rule += int((direct != mark).sum())
            if n % k == 0:
                hp = set(int(v) for v in ii[mark])
                bad_rule += any((6 * i) % k not in (1, k - 1) for i in hp)
                bad_rule += sum(1 for i in hp if -i not in hp and -2 * n < -i < 2 * n)
        if k == h:
            rowh |= mark
            st = sorted(int(v) for v in ii[mark])
            bad_rule += st != [-2 * n, 0]
        elif n % k == 0:
            home |= mark
        else:
            other |= mark
    struck = home | other | rowh
    O = [int(v) for v in ii[~struck]]
    for i in O:
        x = N36 + 6 * i + 1
        bad_twin += not (is_prime(x) and is_prime(x - 2))
    Os = set(O)
    pos = [i for i in O if i > 0]
    neg = [i for i in O if i < 0]
    first_pos.append(min(pos) if pos else None)
    first_neg.append(max(neg) if neg else None)
    m = sum(1 for i in range(1, 2 * n) if i in Os and -i in Os)
    S = 4 * n - 1
    no = len(O)
    er = (2 * n - 1) * no * (no - 1) / (S * (S - 1))
    fac = 1.0
    for k in P:
        if k < 5:
            continue
        if k > n:
            break
        if n % k == 0:
            fac *= k / (k - 2)
    obs_m += m
    e_rand += er
    e_home += er * fac
    closed = int(struck.sum())
    ho = int((home & ~other & ~rowh).sum())
    if n % 5 and n % 7:
        home_only_share.append(ho / closed if closed else 0)
    out[h] = {"n": n, "open": O, "mirror_pairs": m, "e_rand": er, "home_factor": fac,
              "home_only": ho, "closed": closed, "home_rows": [k for k in P if 5 <= k <= n and n % k == 0]}

json.dump(out, open("C:/dev/clean/work/R1/s21_mirror.json", "w"))
fp = sorted(v for v in first_pos if v is not None)
fn = sorted(-v for v in first_neg if v is not None)
print(f"twin rows: {len(rows_tw)}; rule mismatches (direct, h < 3000; row h) {bad_rule}; open columns not twins {bad_twin}")
print(f"first open i > 0: median {fp[len(fp) // 2]}, max {fp[-1]}; first open i < 0: median -{fn[len(fn) // 2]}, max -{fn[-1]}; "
      f"rows with no open i > 0: {sum(1 for v in first_pos if v is None)}, no open i < 0: {sum(1 for v in first_neg if v is None)}")
print(f"home-only closures (5, 7 not dividing n): max share {max(home_only_share):.3f}, mean {sum(home_only_share) / len(home_only_share):.4f} over {len(home_only_share)} rows")
sd = math.sqrt(e_home)
print(f"mirror pairs: observed {obs_m}; random placement {e_rand:.1f}; home-row model {e_home:.1f} (sd {sd:.1f}, z {(obs_m - e_home) / sd:+.2f}); "
      f"z against random {(obs_m - e_rand) / math.sqrt(e_rand):+.2f}")
# split by whether n has a home row 5 or 7
for lab, cond in (("5 | n", lambda v: v["n"] % 5 == 0), ("7 | n", lambda v: v["n"] % 7 == 0),
                  ("neither 5 nor 7", lambda v: v["n"] % 5 and v["n"] % 7)):
    sel = [v for v in out.values() if cond(v)]
    o = sum(v["mirror_pairs"] for v in sel)
    r = sum(v["e_rand"] for v in sel)
    hm = sum(v["e_rand"] * v["home_factor"] for v in sel)
    print(f"   {lab}: rows {len(sel)}, observed {o}, random {r:.1f}, home model {hm:.1f}")
ex = [(h, v["n"], v["open"][:12], len(v["open"])) for h, v in list(out.items())[:6]]
print("examples (h, n, open i, |O|):", ex)
