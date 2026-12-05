"""Session 64, line S (run from work/S).

Parts:
  C1 Lmax      M1 in two teeth, S(L) = sum_(j<=L) (R_j - 1), rows 5..q, every L <= Lmax, every prime q in [L, 3L+1];
               the comb sum S(L) d^2 = sum_(g>1) (c_g/g)(W_g(L) - 4^omega(g) L/g) grouped three ways:
               by omega(g) (T_k), by the smallest row of g (V_p), by the part of g on the rows <= L (G(g_A), summed
               over the g_A with the same largest row)
  CHAIN        Part 2 checks on 5..19, 5..23, 5..29: per class, per L from q to the factor-2 L, the chain misses
               mu_k (exact), mu^U_k (raised shares and used-up rows), delta; the link-free columns; the two-strike
               fact; the link loss against the R + U gain
Two teeth: the row p at the phase u strikes n iff n = u or n = u + h_p mod p (h_p = 3^-1 mod p).
P(0 and j both open at the row p) = 1 - 4/p + u_p(j)/p, u_p(j) = 2 [p | j] + [p | 3j - 1] + [p | 3j + 1].
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def primes_upto(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def u_of(p, j):
    return 2 * (j % p == 0) + ((3 * j - 1) % p == 0) + ((3 * j + 1) % p == 0)


def part_c1(Lmax):
    P = [p for p in primes_upto(3 * Lmax + 1) if p >= 5]
    worst = {"S": (-9, None), "Tk": {}, "V": (-9, None), "GA": (-9, None)}
    pos = {"S": 0, "Tk": {}, "V": 0, "GA": 0}
    cells = 0
    KMAX = 6
    for L in range(1, Lmax + 1):
        j = np.arange(1, L + 1)
        rows_all = [p for p in P if p <= 3 * L + 1]
        U = {p: np.array([u_of(p, int(x)) for x in j], dtype=float) for p in rows_all}
        qs = [q for q in rows_all if q >= L]
        for q in qs:
            rows = [p for p in rows_all if p <= q]
            cells += 1
            # S(L)
            Rj = np.ones(L)
            for p in rows:
                Rj *= (1 - 4 / p + U[p] / p) / (1 - 2 / p) ** 2
            S = float(Rj.sum() - L)
            if S > worst["S"][0]:
                worst["S"] = (S, (L, q))
            if S > 1e-12:
                pos["S"] += 1
            d2 = math.prod((1 - 2 / p) ** 2 for p in rows)
            # T_k: coefficient of t^k in prod (1 - 4/p + t u_p(j)/p), minus L * coefficient in prod (1 - 4/p + 4 t/p^2)
            poly = np.zeros((L, KMAX + 1))
            poly[:, 0] = 1.0
            mean = np.zeros(KMAX + 1)
            mean[0] = 1.0
            for p in rows:
                a = 1 - 4 / p
                new = poly * a
                new[:, 1:] += poly[:, :-1] * (U[p][:, None] / p)
                poly = new
                newm = mean * a
                newm[1:] += mean[:-1] * (4 / p ** 2)
                mean = newm
            for k in range(1, KMAX + 1):
                Tk = float(poly[:, k].sum() - L * mean[k]) / d2
                if k not in worst["Tk"] or Tk > worst["Tk"][k][0]:
                    worst["Tk"][k] = (Tk, (L, q))
                if Tk > 1e-12:
                    pos["Tk"][k] = pos["Tk"].get(k, 0) + 1
            # V_p: the g with smallest row p. sum over g with min row p = C_<p * [d^2_>=p S_>=p - (1-4/p) d^2_>p S_>p]
            # computed from the suffix machines
            suf_R = np.ones(L)
            suf_d2 = 1.0
            Ssuf_prev = 0.0
            d2_prev = 1.0
            Vmax = -9
            for idx in range(len(rows) - 1, -1, -1):
                p = rows[idx]
                suf_R = suf_R * (1 - 4 / p + U[p] / p) / (1 - 2 / p) ** 2
                suf_d2 *= (1 - 2 / p) ** 2
                Ssuf = float(suf_R.sum() - L)
                Cless = math.prod(1 - 4 / r for r in rows[:idx])
                V = Cless * (suf_d2 * Ssuf - (1 - 4 / p) * d2_prev * Ssuf_prev) / d2
                Vmax = max(Vmax, V)
                if V > worst["V"][0]:
                    worst["V"] = (V, (L, q, p))
                Ssuf_prev, d2_prev = Ssuf, suf_d2
            if Vmax > 1e-12:
                pos["V"] += 1
            # G(g_A): rows A = rows <= L, B = rows > L; group by g_A (only g_A with max row r, summed: H_r)
            A = [p for p in rows if p <= L]
            B = [p for p in rows if p > L]
            PB = np.ones(L)
            dB2 = 1.0
            for p in B:
                PB *= 1 - 4 / p + U[p] / p
                dB2 *= (1 - 2 / p) ** 2
            # sum over g_A of (c^A_gA/gA) [sum_j u_gA(j) PB(j) - 4^w/gA L dB2] grouped by largest row r of g_A:
            # = prefix machines of A, as for the largest-row grouping, but with the B factor inside
            pre = np.ones(L)  # prod over A-rows so far of (1 - 4/p + u/p)
            pre_m = 1.0  # prod of (1 - 2/p)^2
            prev = float((PB).sum() - L * dB2)  # g_A = 1 term (the B machine alone)
            Gmax = prev
            if prev > worst["GA"][0]:
                worst["GA"] = (prev / d2, (L, q, 1))
            for i, p in enumerate(A):
                full_prev = float((pre * PB).sum() - L * pre_m * dB2)
                pre = pre * (1 - 4 / p + U[p] / p)
                pre_m *= (1 - 2 / p) ** 2
                full = float((pre * PB).sum() - L * pre_m * dB2)
                Hr = (full - (1 - 4 / p) * full_prev) * math.prod(1 - 4 / r for r in A[i + 1:])
                Gmax = max(Gmax, Hr)
                if Hr / d2 > worst["GA"][0]:
                    worst["GA"] = (Hr / d2, (L, q, p))
            if Gmax > 1e-12:
                pos["GA"] += 1
            # H(g_B): the g grouped by their part on the rows above L (L-dependent grouping)
            PA = np.ones(L)
            dA2 = 1.0
            for p in A:
                PA *= 1 - 4 / p + U[p] / p
                dA2 *= (1 - 2 / p) ** 2
            cB = math.prod(1 - 4 / p for p in B)
            H1 = cB * float(PA.sum() - L * dA2) / d2
            Hrest = S - H1
            cand = set()
            for jj in (range(L) if L <= 60 else []):
                hs = [p for p in B if U[p][jj] > 0]
                for m in range(1, 1 << len(hs)):
                    cand.add(tuple(hs[b] for b in range(len(hs)) if m >> b & 1))
            Hmax_g = -9
            arg = None
            for gb in cand:
                ug = np.ones(L)
                for p in gb:
                    ug *= U[p]
                G = math.prod(gb)
                cBg = math.prod(1 - 4 / p for p in B if p not in gb)
                Hg = cBg / G * float((PA * ug).sum() - L * dA2 * 4 ** len(gb) / G) / d2
                if Hg > Hmax_g:
                    Hmax_g = Hg
                    arg = gb
            trip = [("H1", H1, None), ("Hrest", Hrest, None), ("Hg", Hmax_g, None)]
            if A and B:
                trip += [("H1_AB", H1, None), ("Hrest_AB", Hrest, None)]
            for key, val, extra in trip:
                if key not in worst or val > worst[key][0]:
                    worst[key] = (val, (L, q, arg if key == "Hg" and cand else None))
                if val > 1e-12:
                    pos[key] = pos.get(key, 0) + 1
    out = {"Lmax": Lmax, "cells": cells, "worst": worst, "positive_cells": pos, "sec": round(time.time() - T0, 1)}
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(os.path.join(HERE, f"s64_c1_{Lmax}.json"), "w"), indent=1, default=str)


L2 = {19: 51, 23: 70, 29: 91}  # the least L with P (1 - d)^L < 2 (session 62)


def fixed_cols(a, Lmax):
    return [n for n in range(1, Lmax + 1) if (n + a) % 5 not in (1, 4)]


def part_chain(q, classes=range(5)):
    F = [p for p in primes_upto(q) if p >= 7]
    H = {p: pow(3, -1, p) for p in F}
    nt = math.prod(F)
    strides = [math.prod(F[j + 1:]) for j in range(len(F))]
    ids = np.arange(nt, dtype=np.int64)
    U0 = np.stack([((ids // strides[j]) % p).astype(np.int8) for j, p in enumerate(F)], axis=1)
    del ids
    delta = math.prod(1 - 2 / p for p in F)
    Lend = L2[q]
    res = {"q": q, "free": F, "tuples": nt, "delta": delta, "L2": Lend, "classes": []}
    # step 4 on the fixed columns: least number of fixed columns struck by one phase, per row and L
    two = {}
    for a in classes:
        for L in range(q, Lend + 1):
            cols = fixed_cols(a, L)
            for p in F:
                h = H[p]
                least = min(sum(1 for c in cols if (c - v) % p in (0, h)) for v in range(p))
                win = min(sum(1 for c in range(1, L + 1) if (c - v) % p in (0, h)) for v in range(p))
                key = (p, L)
                two.setdefault(key, [99, 99])
                two[key][0] = min(two[key][0], win)
                two[key][1] = min(two[key][1], least)
    res["two_strike_window_min"] = min(v[0] for v in two.values())
    res["two_strike_fixed_lt2"] = sorted({(p, L) for (p, L), v in two.items() if v[1] < 2})[:40]
    res["two_strike_fixed_lt2_count"] = sum(1 for v in two.values() if v[1] < 2)
    for a in classes:
        cols = fixed_cols(a, Lend)
        u = U0
        alive_n = nt
        T = {p: np.zeros(p, dtype=bool) for p in F}
        Sres = {p: set() for p in F}
        recs = []
        for k, c in enumerate(cols):
            if alive_n == 0:
                break
            lev = np.ones(u.shape[0])
            openc = np.ones(u.shape[0], dtype=bool)
            linked = False
            n_old = 0
            for j, p in enumerate(F):
                r = c % p
                ph = [r, (r - H[p]) % p]  # the two phases on c
                if T[p][ph[0]] or T[p][ph[1]]:
                    linked = True
                old = r in Sres[p]
                n_old += old
                m = int(T[p].sum())
                if old:
                    lv = np.full(p, 1 - 2 / p)
                else:
                    lv = np.where(T[p], 1.0, max(0.0, 1 - 2 / (p - m)) if p - m > 0 else 0.0)
                lev *= lv[u[:, j]]
                openc &= (u[:, j] != ph[0]) & (u[:, j] != ph[1])
            muU = float(lev.mean())
            mu = float(openc.mean())
            recs.append({"c": c, "alive": alive_n, "mu": mu, "muU": muU, "linked": linked, "old_rows": n_old})
            keep = ~openc
            u = u[keep]
            alive_n = int(keep.sum())
            for p in F:
                r = c % p
                T[p][r] = True
                T[p][(r - H[p]) % p] = True
                Sres[p].add(r)
        res["classes"].append({"a": a, "cols": cols, "recs": recs, "end_alive": alive_n})
        print("class", a, "columns run", len(recs), "alive at end", alive_n, round(time.time() - T0, 1), flush=True)
    # per L summary
    summ = []
    for cl in res["classes"]:
        for L in range(q, Lend + 1):
            rr = [r for r in cl["recs"] if r["c"] <= L]
            C = sum(1 for c in cl["cols"] if c <= L)
            dead = len(rr) < C or any(r["mu"] >= 1 for r in rr)
            G = sum(math.log((1 - delta) / (1 - r["muU"])) for r in rr) if all(r["muU"] < 1 for r in rr) else math.inf
            lam = [math.log((1 - r["mu"]) / (1 - r["muU"])) if r["mu"] < 1 else -math.inf for r in rr]
            Lam = sum(lam)
            summ.append({
                "a": cl["a"], "L": L, "C": C, "dead": dead,
                "muU_minus_delta_min": min(r["muU"] - delta for r in rr),
                "linkfree": sum(1 for r in rr if not r["linked"]),
                "linkfree_mu_ge_delta": all(r["mu"] >= delta - 1e-12 for r in rr if not r["linked"]),
                "drops": sum(1 for r in rr if r["mu"] < delta - 1e-12),
                "G": G, "Lam": Lam, "D": Lam - G,
                "first_all_old": next((r["c"] for r in rr if r["old_rows"] == len(F)), None),
            })
    res["summary"] = summ
    tag = "" if list(classes) == list(range(5)) else "_" + "".join(map(str, classes))
    json.dump(res, open(os.path.join(HERE, f"s64_chain_{q}{tag}.json"), "w"), default=str)
    live = [s for s in summ if not s["dead"]]
    print("cells", len(summ), "alive cells", len(live))
    print("min muU - delta", min(s["muU_minus_delta_min"] for s in summ))
    print("linkfree mu >= delta everywhere", all(s["linkfree_mu_ge_delta"] for s in summ))
    if live:
        print("max D over alive cells", max(s["D"] for s in live), "min slack G - Lam", min(s["G"] - s["Lam"] for s in live))
        print("max linkfree", max(s["linkfree"] for s in live), "min linkfree", min(s["linkfree"] for s in live))
    print("dead from L:", {a: min([s["L"] for s in summ if s["a"] == a and s["dead"]], default=None) for a in classes})
    print("two strikes: window min", res["two_strike_window_min"], "fixed < 2 cells", res["two_strike_fixed_lt2_count"])


if __name__ == "__main__":
    if sys.argv[1] == "C1":
        part_c1(int(sys.argv[2]))
    elif sys.argv[1] == "CHAIN":
        part_chain(int(sys.argv[2]), [int(x) for x in sys.argv[3]] if len(sys.argv) > 3 else range(5))
