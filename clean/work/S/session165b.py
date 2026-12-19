"""Session 165 part 2: idea 39-i(i) on the six test pairs (pre-registered in session165.md section 4.1).

Run: uv run --no-project --with sympy --with mpmath --with python-flint python session165b.py
Output: session165b_out.txt (paths relative to this script).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session163a as A
import session165a as S

OUT = []


def say(s=''):
    OUT.append(s); print(s)


def main():
    say('# Session 165 part 2: idea 39-i(i) on the six test pairs (session165b.py)'); say()
    say('Pre-registered in session165.md section 4.1: through every point (image, z_0) on file, '
        'P(z) = n_0^3 q(z)^2 - q_0^2 n(z)^3 has no root in O_1 other than z_0.'); say()
    test = ((431, 433), (809, 811), (1619, 1621), (1997, 1999), (2267, 2269), (2591, 2593))
    data = []
    for pr, Aa, Bb, Zc in A.load_rows():
        if pr in test:
            c = A.coords_of_row(Zc)
            assert all(c['ok'].values())
            data.append((pr, c))
    say('Rows read: %d.' % len(data)); say()
    det = S.run39(data, test, say)
    if not det:
        say('No point of the six test pairs has a second root of P in K_1 (in O_1 or outside it).')
        say()
    with open(os.path.join(HERE, 'session165b_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
