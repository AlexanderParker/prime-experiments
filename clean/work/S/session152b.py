# Session 152: the level-2 window twins read on A_1 (level-1 lines through 0), by box and unit twists.
import os, sys
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import session151a as s1
import session152a as s2

OUT = s1.OUT


def main():
    S = s1.setup(1)
    s1.say('# Session 152: level-2 window twins on A_1 (session152b.py)')
    s1.say()
    pairs = [(107, 109), (269, 271), (431, 433), (809, 811), (1619, 1621), (1997, 1999), (2267, 2269), (2591, 2593)]
    members = [p for pr in pairs for p in pr]
    _, gens = s1.box_search(S, 30, 4913, members)
    s1.say('Generators of norm p from the box Z in [-30, 30]^3; unit twists with exponents of u_2, u_4 in [-80, 80].')
    s1.say()
    s1.twist(S, gens, pairs, R=80)
    with open(os.path.join(HERE, 'session152b_out.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
