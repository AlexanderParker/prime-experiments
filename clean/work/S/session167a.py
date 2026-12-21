"""Session 167, gate: frame facts, the v = 1 row of the band table, the column 660, the four DT2 columns,
and the double-strike law DSO on them. Run: uv run --no-project --with sympy python session167a.py"""
from pathlib import Path
import sympy as sp
from sympy import factorint, isprime

OUT = Path(__file__).with_name("session167a_out.txt")
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def NF(v):
    N = 6 * 3 ** v
    return N, N - 1


def deep(v, m):
    """kernel `deep v m`: every prime factor q >= 5 and q = +-1 mod 3^(v+1)."""
    M = 3 ** (v + 1)
    for q in factorint(abs(m)):
        if q < 5 or (q % M not in (1, M - 1)):
            return False
    return True


def teethP(v, w):
    """all (a, b, e) with a, b >= 1, e = +-1, w = a b N + e (a + b), a <= b."""
    N, F = NF(v)
    res = []
    for a in range(1, (w + 1) // (N - 1) + 2):
        for e in (1, -1):
            num, den = w - e * a, a * N + e
            if num > 0 and num % den == 0:
                b = num // den
                if b >= a:
                    res.append((a, b, e))
    return res


def teethM(v, w):
    """all (a, b) with a, b >= 1, w = a b N + (b - a)  [p- = (aN + 1)(bN - 1)]."""
    N, F = NF(v)
    res = []
    for a in range(1, w // (N - 1) + 2):
        num, den = w + a, a * N + 1
        if num % den == 0:
            b = num // den
            if b >= 1:
                res.append((a, b))
    return res


def fstr(m):
    f = factorint(m)
    return " * ".join(f"{p}^{k}" if k > 1 else f"{p}" for p, k in sorted(f.items()))


# 1. frame facts
out("1. Frame facts")
brief = [4913, 148877, 4173281, 114084125, 3092990993]
for v in range(1, 6):
    N, F = NF(v)
    out(f"v={v}: N={N} = 2*3^(v+1)={2 * 3 ** (v + 1)}, F={F}, F^2={F ** 2}, F^3={F ** 3}, brief {brief[v - 1]}, "
        f"match {F ** 3 == brief[v - 1]}")
a, b, Nn, w, e = sp.symbols("a b N w e")
i1 = sp.expand((a * Nn + 1) * (b * Nn + 1) - (Nn * (a * b * Nn + (a + b)) + 1))
i2 = sp.expand((a * Nn - 1) * (b * Nn - 1) - (Nn * (a * b * Nn - (a + b)) + 1))
i3 = sp.expand((a * Nn + 1) * (b * Nn - 1) - (Nn * (a * b * Nn + (b - a)) - 1))
out(f"(aN+1)(bN+1) - (N(abN + (a+b)) + 1) = {i1}")
out(f"(aN-1)(bN-1) - (N(abN - (a+b)) + 1) = {i2}")
out(f"(aN+1)(bN-1) - (N(abN + (b-a)) - 1) = {i3}")
out()

# 2. the v = 1 row
out("2. The v = 1 row of the band table")
v = 1
N, F = NF(v)
cols = [y for y in range(3 ** v, F ** 3, 3 ** v) if F ** 2 < 6 * y - 1 and 6 * y + 1 < F ** 3]
nosmall = aligned = off = one = both = 0
tt_exc = tzf_exc = twin = 0
aligned_rows = []
for y in cols:
    wv = y // 3 ** v
    pm, pp = 6 * y - 1, 6 * y + 1
    fm, fp = factorint(pm), factorint(pp)
    if all(q >= F for q in fm) and all(q >= F for q in fp):
        nosmall += 1
    if isprime(pm) and isprime(pp):
        twin += 1
    tP, tM = teethP(v, wv), teethM(v, wv)
    for (aa, bb, ee) in tP:
        if abs(wv - aa * bb * N) > aa * bb + 1:
            tzf_exc += 1
    for (aa, bb) in tM:
        if abs(wv - aa * bb * N) > aa * bb + 1:
            tzf_exc += 1
    if deep(v, pm) and deep(v, pp):
        aligned += 1
        # TT on aligned members: composite iff on a tooth
        if (not isprime(pp)) != bool(tP):
            tt_exc += 1
        if (not isprime(pm)) != bool(tM):
            tt_exc += 1
        k = int(bool(tP)) + int(bool(tM))
        if k == 0:
            off += 1
        elif k == 1:
            one += 1
        else:
            both += 1
        aligned_rows.append((y, wv, pm, fstr(pm), tM, pp, fstr(pp), tP))
out(f"columns in the band {len(cols)}; no prime below F in either member {nosmall}; aligned {aligned}; "
    f"off both teeth {off}; on one tooth {one}; on both teeth {both}")
out(f"manager: 256, 74, 49, 32, 16, 1")
out(f"twin columns in the band (direct) {twin}; TT exceptions on aligned members {tt_exc}; "
    f"TZF exceptions (tooth outside its strip) {tzf_exc}")
out("aligned columns at v = 1 (y, w, p-, factors, teeth of p-, p+, factors, teeth of p+):")
for r in aligned_rows:
    out(f"  y={r[0]} w={r[1]} p-={r[2]}={r[3]} M{r[4]} p+={r[5]}={r[6]} P{r[7]}")
out()

# 3. the column 660 and the four DT2 columns, with DSO
out("3. The four DT2 columns and the double-strike law DSO")
cases = [(1, 660), (2, 14697), (2, 17640), (3, 629370)]
for v, y in cases:
    N, F = NF(v)
    wv = y // 3 ** v
    pm, pp = 6 * y - 1, 6 * y + 1
    out(f"v={v} N={N} y={y} 3^v|y {y % 3 ** v == 0} w={wv}; band {F ** 2 < pm and pp < F ** 3}; "
        f"deep {deep(v, pm)}, {deep(v, pp)}")
    out(f"  p- = {pm} = {fstr(pm)}; p+ = {pp} = {fstr(pp)}")
    tM, tP = teethM(v, wv), teethP(v, wv)
    for (c, d) in tM:
        out(f"  p- tooth (a,b)=({c},{d}): ({c}N+1)({d}N-1) = {(c * N + 1) * (d * N - 1)}, origin {c * d}, "
            f"offset {d - c}")
    for (aa, bb, ee) in tP:
        out(f"  p+ tooth (a,b,e)=({aa},{bb},{ee}): ({aa}N{'+' if ee > 0 else '-'}1)({bb}N{'+' if ee > 0 else '-'}1)"
            f" = {(aa * N + ee) * (bb * N + ee)}, origin {aa * bb}, offset {ee * (aa + bb)}")
    for (c, d) in tM:
        for (aa, bb, ee) in tP:
            oM, oP = c * d, aa * bb
            s_m, s_p = d - c, ee * (aa + bb)
            out(f"  DSO: origin difference oP - oM = {oP - oM}; offset difference fM - fP = {s_m - s_p} "
                f"= (oP - oM) * N: {s_m - s_p == (oP - oM) * N}; bounds a+b={aa + bb} <= N+2, |d-c|={abs(d - c)} <= N-3")
            if oP == oM:
                o, s = oP, s_m
                X, Y = c + d, abs(aa - bb)
                out(f"    equal origin o={o}, offset s={s}: s^2-4o={s * s - 4 * o} = (a-b)^2={Y * Y}; "
                    f"s^2+4o={s * s + 4 * o} = (c+d)^2={X * X}; triangle legs {(X + Y) // 2}, {(X - Y) // 2}, "
                    f"hypotenuse {abs(s)}, area {((X + Y) // 2) * ((X - Y) // 2) // 2}")
out()

# 4. the 5-12-13 family w = 30N + 13 at v = 1..5
out("4. The equal-origin family w = 30N + 13 (p+ = (3N+1)(10N+1), p- = (2N+1)(15N-1)) at v = 1..5")
for v in range(1, 6):
    N, F = NF(v)
    wv = 30 * N + 13
    pm, pp = N * wv - 1, N * wv + 1
    fac = [2 * N + 1, 15 * N - 1, 3 * N + 1, 10 * N + 1]
    out(f"v={v} N={N} w={wv}: p+ - (3N+1)(10N+1) = {pp - (3 * N + 1) * (10 * N + 1)}, "
        f"p- - (2N+1)(15N-1) = {pm - (2 * N + 1) * (15 * N - 1)}; in band {F ** 2 < pm and pp < F ** 3}; "
        f"factors 2N+1, 15N-1, 3N+1, 10N+1: " + ", ".join(f"{x} = {fstr(x)}" for x in fac)
        + f"; all prime {all(isprime(x) for x in fac)}")

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
