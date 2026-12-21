"""Session 167, goal test of ZAL (zone segments hold aligned columns), v = 1..5.
Zone segment Z(v, o) = {w : oN + o + 1 < w < (o+1)N - o - 2}, 1 <= o <= floor(N/8), N = 6 * 3^v.
Counts the aligned columns (both members N w -+ 1 all-deep at v) in the union of the segments, the twin columns
there (TZF with K110 (d): the two counts are equal), and the aligned columns in Z(v, 1). Per-segment counts are
not printed. Estimate (HEURISTIC): a column w carries a twin with chance 12 C_2 / (ln N w)^2.
Run: uv run --no-project --with numpy python session167b.py"""
from pathlib import Path
import math
import numpy as np

OUT = Path(__file__).with_name("session167b_out.txt")
lines = []
C2 = 0.6601618158468696


def out(s=""):
    print(s, flush=True)
    lines.append(s)


def primes_upto(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


out("v | N | segments | zone columns | aligned in zone | twin in zone | aligned not twin | TZF check | "
    "aligned in Z(v,1) | Z(v,1) columns | estimate in zone | measured / estimate | min lambda | "
    "predicted empty segments")
pred_empty = {}
for v in range(1, 6):
    N = 6 * 3 ** v
    M = 3 ** (v + 1)
    O = N // 8
    wmin = N + 1
    wmax = (O + 1) * N
    w = np.arange(wmin, wmax + 1, dtype=np.int64)
    members = {-1: N * w - 1, 1: N * w + 1}
    top = int(members[1].max())
    ps = primes_upto(int(math.isqrt(top)) + 1)
    rem = {s: members[s].copy() for s in (-1, 1)}
    bad = {s: np.zeros(len(w), dtype=bool) for s in (-1, 1)}
    comp = {s: np.zeros(len(w), dtype=bool) for s in (-1, 1)}
    for q in ps:
        q = int(q)
        if q < 5:
            continue
        r = pow(N % q, -1, q)
        dq = (q % M) in (1, M - 1)
        for s, t in ((-1, r), (1, (q - r) % q)):
            i0 = (t - wmin) % q
            sl = slice(i0, None, q)
            comp[s][sl] = True
            if not dq:
                bad[s][sl] = True
            else:
                sub = rem[s][sl]
                while True:
                    mk = (sub % q) == 0
                    if not mk.any():
                        break
                    sub[mk] //= q
                rem[s][sl] = sub
    for s in (-1, 1):
        rr = rem[s]
        big = rr > 1
        cls = rr % M
        bad[s] |= big & ~((cls == 1) | (cls == M - 1))
    aligned = ~bad[-1] & ~bad[1]
    twin = ~comp[-1] & ~comp[1]
    o = w // N
    f = w - o * N
    zone = (o >= 1) & (o <= O) & (f > o + 1) & (f < N - o - 2)
    # TZF check: every zone column is more than o' + 1 from every origin o' N, o' = 1 .. O + 2
    tzf_ok = True
    zw = w[zone]
    for op in range(1, O + 3):
        if np.any(np.abs(zw - op * N) <= op + 1):
            tzf_ok = False
    seg1 = zone & (o == 1)
    lam = []
    for oo in range(1, O + 1):
        ws = np.arange(oo * N + oo + 2, (oo + 1) * N - oo - 2, dtype=np.float64)
        lam.append(float(np.sum(12 * C2 / np.log(N * ws) ** 2)))
    est = sum(lam)
    pe = sum(math.exp(-x) for x in lam)
    pred_empty[v] = pe
    a_z = int(np.sum(aligned & zone))
    t_z = int(np.sum(twin & zone))
    ant = int(np.sum(aligned & zone & ~twin))
    out(f"{v} | {N} | {O} | {int(zone.sum())} | {a_z} | {t_z} | {ant} | {'0 exceptions' if tzf_ok else 'FAIL'} | "
        f"{int(np.sum(aligned & seg1))} | {int(seg1.sum())} | {est:.1f} | {a_z / est:.3f} | {min(lam):.2f} | {pe:.3g}")
out()
v0 = None
for v in range(1, 6):
    if all(pred_empty[u] < 0.05 for u in range(v, 6)):
        v0 = v
        break
out(f"v0 (least level with predicted empty segments below 0.05 at it and every level above, to 5): {v0}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
