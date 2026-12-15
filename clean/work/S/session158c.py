# Session 158, line S: the law LSF6 at v = 1, 2, 3 on every window twin of level >= v. For each twin pair (6y - 1, 6y + 1)
# with 3^v | y and 6y + 1 < F_v^2 (F_v = 2 * 3^(v+1) - 1), run session158b.py (signed sums of at most six cosines on the full
# index set, complete for the pair by the coset condition) and list the distinct window points with their fewest terms
# and one shortest form.
import os, sys, subprocess, re
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = ['# Session 158: LSF6 at v = %s, every window twin of level >= v (session158c.py %s)' % (', '.join(sys.argv[1:]) or '1, 2, 3', ' '.join(sys.argv[1:])), '',
           '| v | y | pair | window points of at most six terms (distinct elements) | fewest terms per element | one shortest form (Q root: Z) |',
           '|---|---|---|---|---|---|']
    levels = [int(t) for t in sys.argv[1:]] or [1, 2, 3]
    for v in levels:
        W = (2 * 3 ** (v + 1) - 1) ** 2
        ys = [y for y in range(3 ** v, (W - 1) // 6 + 1, 3 ** v) if 6 * y + 1 < W and sp.isprime(6 * y - 1) and sp.isprime(6 * y + 1)]
        for y in ys:
            r = subprocess.run([sys.executable, os.path.join(HERE, 'session158b.py'), str(v), str(6 * y - 1), '3', 'nowrite'],
                               capture_output=True, text=True)
            txt = r.stdout
            m = re.search(r'Distinct elements among the window points: (\d+) .*fewest terms per element: (\[.*\])', txt)
            rows = [l for l in txt.splitlines() if re.match(r'^\| \d+ \| [-+]', l)]
            best = min(rows, key=lambda l: int(l.split('|')[3])) if rows else '-'
            short = '-' if best == '-' else '%s: %s' % (best.split('|')[1].strip(), best.split('|')[2].strip())
            out.append('| %d | %d | %d, %d | %s | %s | %s |' % (v, y, 6 * y - 1, 6 * y + 1, m.group(1) if m else 'ERR', m.group(2) if m else '-', short))
            print(out[-1], flush=True)
    with open(os.path.join(HERE, 'session158c_out%s.txt' % ('_v' + '_'.join(sys.argv[1:]) if sys.argv[1:] else '')), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
