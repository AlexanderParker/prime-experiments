# Session 163, line S, part 3: the producer forms tried on the 1334 reading rows, and the row that blocks each.
#   T1 the relative CE1 template (z, g) = d (N_rel beta, eps beta^2): gives exactly the rows with sigma = 1 (RCR1).
#   T2 the unit template: sigma a unit (UCN).
#   T3 the image from a point of A_1 (generators twisted by Galois and units), the lift as a function of the image:
#      blocked by any image that carries more than one z.
#   T4 the level-1 shape with an offset, g = lambda beta^2 (lambda in O_1, beta in Z[zeta_9]): n = g gbar a square in O_1.
# Rows in the order of session152a_pts2.txt. Usage: session163c.py   (writes session163c_out.txt)
import os, sys, itertools
from collections import defaultdict
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A

OUT = []


def say(s=''):
    OUT.append(str(s)); print(s, flush=True)


mp.mp.dps = 50
EMB = [(2 * mp.cos(2 * mp.pi * k / 9), 2 * mp.cos(4 * mp.pi * k / 9)) for k in (1, 2, 4)]
M = mp.matrix([[1, e[0], e[1]] for e in EMB]); MI = M ** -1


def is_square_O1(t):
    """t in basis 1, c_1, c_2: is it a square of an element of O_1 (Z[c_1] = O_1)."""
    vals = [t[0] + t[1] * e[0] + t[2] * e[1] for e in EMB]
    if any(v < 0 for v in vals):
        return False
    r = [mp.sqrt(v) for v in vals]
    for s in itertools.product((1, -1), repeat=3):
        y = MI * mp.matrix([s[i] * r[i] for i in range(3)])
        if all(abs(y[i] - mp.nint(y[i])) < mp.mpf(10) ** -30 for i in range(3)):
            return True
    return False


def full(c):
    return ('pair %s, N(1 - Z) = %d, N(1 + Z) = %d, Z = %s; z = %s, g = %s, sigma = %s, delta = %s, N_1(sigma) = %d' % (
        c['pair'], c['Nm'], c['Np'], A.tfmt(c['Z']), A.tfmt(c['z']), A.gfmt(c['g']), A.tfmt(c['sig']), A.tfmt(c['dl']), c['Ns']))


def main():
    say('# Session 163 part 3: the producer forms tried on the reading rows (session163c.py)'); say()
    D = []
    for pr, Aa, Bb, Zc in A.load_rows():
        if pr in ((107, 109), (269, 271)):
            c = A.coords_of_row(Zc); c['pair'] = pr; D.append(c)
    fib = defaultdict(set)
    for c in D:
        fib[(c['pair'], c['sig'], c['dl'])].add(c['z'])
    forms = [
        ('T1 relative CE1 template, sigma = 1 (RCR1)', lambda c: c['sig'] == (1, 0, 0)),
        ('T2 unit template, sigma a unit (UCN)', lambda c: abs(c['Ns']) == 1),
        ('T3 image from A_1, lift a function of the image', lambda c: len(fib[(c['pair'], c['sig'], c['dl'])]) == 1),
        ('T4 level-1 shape with offset, n = g gbar a square in O_1', lambda c: is_square_O1(c['n'])),
    ]
    say('| form | rows it can give (of %d) | rows it cannot give | first row it cannot give |' % len(D))
    say('|---|---|---|---|')
    firsts = []
    for name, f in forms:
        ok = [f(c) for c in D]
        first = next(c for c, o in zip(D, ok) if not o)
        firsts.append((name, first))
        say('| %s | %d | %d | %s |' % (name, sum(ok), len(D) - sum(ok), A.tfmt(first['Z'])))
    say()
    for name, c in firsts:
        say('- %s, first row it cannot give: %s.' % (name, full(c)))
    say()
    # the three-z fibre of T3 in full
    say('The image with three z (T3), every row over it:')
    for c in D:
        if c['sig'] == (-17, -24, -12) and c['dl'] == (-19, -14, -11):
            say('- ' + full(c))
    with open(os.path.join(HERE, 'session163c_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
