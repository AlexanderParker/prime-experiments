"""Session 12: the island family F_K(h) over the run-of-four union, h prime in [41, 2000]."""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "C:/dev/clean/work/R1")
from three_tooth import sieve  # noqa: E402

which = sys.argv[1]
ISP = sieve(10000)
P = [int(x) for x in np.nonzero(ISP)[0]]
NXT = {P[i]: P[i + 1] for i in range(len(P) - 1)}


def run(h):
    r = [h]
    while len(r) < 5:
        r.append(NXT[r[-1]])
    return r


def crt(classes, mod, k, ks):
    out = []
    for c in classes:
        for d in ks:
            for t in range(k):
                v = c + t * mod
                if v % k == d:
                    out.append(v)
                    break
    return sorted(out), mod * k


CL = {}
c13, m13 = [285, 439], 1001
CL[13] = (c13, m13)
CL[17] = crt(c13, m13, 17, [2, 4])
CL[19] = crt(CL[17][0], CL[17][1], 19, [1, 17])

NAMES = {0: "x (6p+1)", 1: "x-1 (p)", 2: "x-2 (6p-1)"}


def strikes(h, j, rj):
    """Direct: every row 2..r(j) striking p = s_h + j, with the member and cofactor."""
    p = (h * h - 1) // 6 + j
    x = 6 * p + 1
    out = []
    for k in P:
        if k > rj:
            break
        if k in (2, 3):
            if p % k == 0:
                out.append((k, "p", p // k))
        else:
            t = x % k
            if t in (0, 1, 2):
                mem = {0: x, 1: p, 2: x - 2}[t]
                out.append((k, NAMES[t], mem // k))
    return out


def rule_small(h, j):
    """Predicted strikes of rows 2, 3, 5."""
    pred = set()
    if j % 2 == 0:
        pred.add(2)
    s3 = {1: 0, 4: 2, 7: 1}[h * h % 9]
    if (s3 + j) % 3 == 0:
        pred.add(3)
    h5 = h * h % 5
    jm = j % 5
    if jm == 1 or (jm in (0, 4) and h5 == 1) or (jm in (2, 3) and h5 == 4):
        pred.add(5)
    return pred


if which == "t1":
    for K in (13, 17, 19):
        print(f"B = {K}: classes {CL[K][0]} mod {CL[K][1]}")
    data = {13: {}, 17: {}, 19: {}}
    bad_rule = bad_low = bad_big = 0
    tot = 0
    for h in [q for q in P if 41 <= q <= 2000]:
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        for K in (13, 17, 19):
            cls, mod = CL[K]
            mem = sorted(j for c in cls for j in range(c, J, mod))
            rec = []
            for j in mem:
                x = h * h + 6 * j
                rj = max(q for q in r[:4] if q * q <= x)
                st = strikes(h, j, rj)
                rows = {k for k, _, _ in st}
                tot += 1
                bad_rule += ({k for k in rows if k <= 5} != rule_small(h, j))
                bad_low += any(7 <= k <= K for k in rows)
                # law X for rows above K
                bad_big += ({k for k in rows if k > K} !=
                            {k for k in P if K < k <= rj and ((h % k) ** 2 + 6 * j) % k in (0, 1, 2)})
                rec.append((j, (x - 1) // 6, rj, st))
            data[K][h] = rec
    print(f"members x h checked: {tot}; rows 2,3,5 rule mismatches {bad_rule}; strikes by rows 7..K {bad_low}; "
          f"rows above K law-X mismatches {bad_big}")
    with open("C:/dev/clean/work/R1/s12_family.json", "w") as f:
        json.dump({str(K): {str(h): v for h, v in d.items()} for K, d in data.items()}, f)
    for K in (13, 17, 19):
        d = data[K]
        nonempty = [h for h in d if d[h]]
        openh = [h for h in d if any(not st for _, _, _, st in d[h])]
        sizes = Counter(len(v) for v in d.values())
        nopen = sum(1 for h in d for _, _, _, st in d[h] if not st)
        print(f"K = {K}: h with F nonempty {len(nonempty)} of {len(d)} (first {nonempty[:1]}); "
              f"|F| distribution {dict(sorted(sizes.items()))}; h with an open member {len(openh)}; open members {nopen}")
        with open(f"C:/dev/clean/work/R1/s12_family_{K}.txt", "w") as f:
            for h in d:
                if not d[h]:
                    continue
                f.write(f"h = {h}: |F| = {len(d[h])}; open: {[p for j, p, rj, st in d[h] if not st]}\n")
                for j, p, rj, st in d[h]:
                    f.write(f"   j = {j} p = {p} row {rj}: " +
                            ("OPEN" if not st else "; ".join(f"{k} | {m} = {k} * {c}" for k, m, c in st)) + "\n")

if which == "t2":
    raw = json.load(open("C:/dev/clean/work/R1/s12_family.json"))
    for K in ("13", "17", "19"):
        d = {int(h): v for h, v in raw[K].items()}
        full = [h for h in sorted(d) if d[h] and all(st for _, _, _, st in d[h])]
        print(f"K = {K}: fully struck at {len(full)} h; smallest {full[:1]}; in [1500, 2000]: "
              f"{sum(1 for h in full if h >= 1500)} of {sum(1 for h in d if h >= 1500)}; largest {full[-1:]}")
        for h in full[:3]:
            print(f"   anatomy h = {h}: " + "; ".join(
                f"j {j} p {p}: " + ", ".join(f"{k} | {m} = {k}*{c}" for k, m, c in st) for j, p, rj, st in d[h]))
        # strikers: small-only vs needing rows above K
        bysize = {}
        for h in full:
            n = len(d[h])
            small_only = all(any(k <= 5 for k, _, _ in st) for _, _, _, st in d[h])
            need_big = sum(1 for _, _, _, st in d[h] if all(k > 5 for k, _, _ in st))
            b = bysize.setdefault(n, [0, 0, 0])
            b[0] += 1
            b[1] += small_only
            b[2] += need_big
        print(f"   by |F| (h fully struck, of them struck by rows 2,3,5 alone, members needing a row above {K}): "
              + "; ".join(f"{n}: {v[0]}, {v[1]}, {v[2]}" for n, v in sorted(bysize.items())))
        # which rows above K do the work (members whose only strikers are above K)
        big = Counter()
        for h in full:
            for j, p, rj, st in d[h]:
                if all(k > 5 for k, _, _ in st):
                    big[min(k for k, _, _ in st)] += 1
        print(f"   smallest striking row of members struck only above {K}: {dict(sorted(big.items())[:25])}")
        if K == "13":
            # from which h on |F_13| >= 2
            hs = sorted(d)
            last1 = max(h for h in hs if len(d[h]) < 2)
            print(f"   |F_13| < 2 last at h = {last1}; |F_13| >= 2 for every h above it up to 2000")
            # members by parity / rows 3, 5 : what is left for rows above 13
            left = []
            for h in hs:
                n = len(d[h])
                rem = [j for j, p, rj, st in d[h] if j % 2 == 1 and 3 not in rule_small(h, j) and 5 not in rule_small(h, j)]
                left.append((h, n, len(rem)))
            print("   (h, |F_13|, members not struck by 2, 3, 5) at h = 41..: "
                  + str([t for t in left if t[0] in (41, 43, 101, 211, 499, 997, 1499, 1999)]))
            tot = sum(t[1] for t in left)
            rem = sum(t[2] for t in left)
            print(f"   all h: {tot} members, {rem} left to rows above 13 ({rem / tot:.3f})")

if which == "t3":
    raw = json.load(open("C:/dev/clean/work/R1/s12_family.json"))
    d = {int(h): v for h, v in raw["13"].items()}
    M = 30030
    RES = {}
    for h9 in (1, 4, 7):
        for h5 in (1, 4):
            s3 = {1: 0, 4: 2, 7: 1}[h9]
            RES[(h9, h5)] = {j for j in range(M) if j % 1001 in (285, 439) and j % 2 == 1 and (s3 + j) % 3 != 0
                             and not (j % 5 == 1 or (j % 5 in (0, 4) and h5 == 1) or (j % 5 in (2, 3) and h5 == 4))}
    bad = 0
    nres = 0
    empty_res = []
    open_small = 0
    by_cls = Counter()
    open_cls = Counter()
    open_nonres = 0
    for h, rec in d.items():
        cls = (h * h % 9, h * h % 5)
        r = run(h)
        J = (r[4] ** 2 - h * h) // 6
        resid = [j for j, p, rj, st in rec if j % M in RES[cls]]
        data_left = [j for j, p, rj, st in rec if not any(k <= 5 for k, _, _ in st)]
        bad += sorted(resid) != sorted(data_left)
        nres += len(resid)
        by_cls[cls] += 1
        opens = [j for j, p, rj, st in rec if not st]
        open_nonres += sum(1 for j in opens if j % M not in RES[cls])
        if opens:
            open_cls[cls] += 1
        if not resid:
            empty_res.append(h)
            if opens:
                print("open member with empty residual at", h)
        if h * h % 5 == 1 and J <= 2287 and opens:
            open_small += 1
    print(f"residual vs data mismatches (h): {bad}; residual members {nres}")
    print(f"h with empty residual: {len(empty_res)} (all fully struck): {empty_res}")
    print(f"open members at h = +-1 mod 5 with J <= 2287: {open_small}; open members outside the residual: {open_nonres}")
    print("h per class (h^2 mod 9, h^2 mod 5):", dict(sorted(by_cls.items())))
    print("h with an open member per class:", dict(sorted(open_cls.items())))
    lastJ = max(h for h in d if (run(h)[4] ** 2 - h * h) // 6 <= 2287)
    print("largest h with J <= 2287:", lastJ)
