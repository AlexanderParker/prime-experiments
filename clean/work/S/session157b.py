# Session 157, line S: the UCN reading of a window point Z of A_3. Split Z = z + gamma (z in K_2: the coordinates c_(3k);
# gamma the rest), compute the relative norms N_(3/2)(1 -+ Z) in K_2 exactly (integer coordinates in the c-basis of K_2,
# from the embeddings, then checked by the degree-9 norm), sigma = (N_rel(1 - Z) + N_rel(1 + Z))/2,
# delta = (N_rel(1 + Z) - N_rel(1 - Z))/2, N_2(sigma), and, when sigma is a unit, w = delta/sigma and its members.
# Usage: session157b.py "Z as 27 comma-separated c-coordinates" [more Z ...]
import sys, math
import numpy as np
import sympy as sp

x = sp.symbols('x')


def field(v):
    p = x
    for _ in range(v):
        p = sp.expand(p ** 3 - 3 * p)
    m = sp.Poly(p + 1, x)
    n = 3 ** v; Q = 3 ** (v + 1)
    Js = [J for J in range(1, Q // 2 + 1) if J % 3]
    E = np.array([[1.0] + [2 * math.cos(2 * math.pi * k * J / Q) for k in range(1, n)] for J in Js])
    C = [sp.Integer(1)]; a, b = sp.Integer(2), x
    for k in range(1, n):
        C.append(b); a, b = b, sp.expand(x * b - a)
    return dict(n=n, Q=Q, Js=Js, E=E, m=m, C=C)


def norm(F, coef):
    f = sum(int(c) * F['C'][k] for k, c in enumerate(coef) if c)
    return int(sp.resultant(F['m'].as_expr(), sp.expand(f), x))


def rel_norm(F3, F2, emb):
    """emb: values of an element of K_3 at the embeddings J of F3. Returns its relative norm to K_2 as values at F2's J."""
    out = []
    for J2 in F2['Js']:
        prod = 1.0
        for i, J in enumerate(F3['Js']):
            if (J - J2) % 27 == 0 or (J + J2) % 27 == 0:
                prod *= emb[i]
        out.append(prod)
    return np.array(out)


def to_coords(F2, vals):
    c = np.linalg.solve(F2['E'], vals)
    r = [int(round(t)) for t in c]
    assert max(abs(t - s) for t, s in zip(c, r)) < 1e-4, c
    return r


def mul_coords(F2, a, b):
    return to_coords(F2, (F2['E'] @ np.array(a, float)) * (F2['E'] @ np.array(b, float)))


def main():
    F3 = field(3); F2 = field(2)
    for arg in sys.argv[1:]:
        Z = [int(t) for t in arg.split(',')]
        ev = F3['E'] @ np.array(Z, float)
        print('Z =', Z)
        print('  N(1 - Z) =', norm(F3, [1 - Z[0]] + [-t for t in Z[1:]]), ' N(1 + Z) =', norm(F3, [1 + Z[0]] + Z[1:]))
        z = [Z[k] if k % 3 == 0 else 0 for k in range(27)]
        print('  z (K_2 part, c-basis of K_2) =', [Z[3 * k] for k in range(9)], ' gamma = Z - z has support',
              [k for k in range(27) if k % 3 and Z[k]])
        Nm = to_coords(F2, rel_norm(F3, F2, 1 - ev)); Np = to_coords(F2, rel_norm(F3, F2, 1 + ev))
        sig = [(a + b) // 2 for a, b in zip(Nm, Np)]; dl = [(b - a) // 2 for a, b in zip(Nm, Np)]
        assert all((a + b) % 2 == 0 for a, b in zip(Nm, Np))
        print('  N_rel(1 - Z) =', Nm, ' N_2 =', norm(F2, Nm))
        print('  N_rel(1 + Z) =', Np, ' N_2 =', norm(F2, Np))
        print('  sigma =', sig, ' N_2(sigma) =', norm(F2, sig))
        print('  delta =', dl, ' N_2(delta) =', norm(F2, dl))
        if abs(norm(F2, sig)) == 1:
            sv = F2['E'] @ np.array(sig, float); dv = F2['E'] @ np.array(dl, float)
            w = to_coords(F2, dv / sv)
            print('  sigma is a unit: w = delta/sigma =', w, ' N_2(1 - w) =', norm(F2, [1 - w[0]] + [-t for t in w[1:]]),
                  ' N_2(1 + w) =', norm(F2, [1 + w[0]] + w[1:]))
        print()


if __name__ == '__main__':
    main()
