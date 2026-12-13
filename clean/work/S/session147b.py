"""Session 147: the four WL failures (232, 354, 2209, 2628 at level 1) read in full.

For each base: every twin column of level >= 1 in R_1(n), with its walk distance, level and own-window flag; the least
distance of an own-window one; one shortest walk to each nearest landing with every member factored (sympy, no cap).
Output: session147b_out.txt
"""
import session146a as S
from session147a import in_window, F

OUT = "C:/dev/clean/work/S/session147b_out.txt"
lines = ["# Session 147: the four WL failures read in full (session147b.py)", ""]
for n in (232, 354, 2209, 2628):
    c0 = S.leg_column(n, 1)
    dist, pred = S.bfs(c0, 1, False)
    deep = sorted((dist[c], c) for c in dist if c != c0 and S.is_twin(c) and S.v3(c) >= 1)
    win = [(d, c) for d, c in deep if in_window(c)]
    lines.append(f"## n = {n}, leg column {c0} = {S.fstr(c0)}; R_1(n) has {len(dist)} columns")
    lines.append(f"- legs: {6 * c0 - 1} = {S.fstr(6 * c0 - 1, 1)}; {6 * c0 + 1} = {S.fstr(6 * c0 + 1, 1)}")
    lines.append("- twin columns of level >= 1 (distance, column, level, own window): "
                 + "; ".join(f"({d}, {c}, {S.v3(c)}, {'in' if in_window(c) else 'out'})" for d, c in deep))
    lines.append(f"- least distance of an own-window one: {win[0][0] if win else 'none'}"
                 + (f" (column {win[0][1]})" if win else ""))
    dmin = deep[0][0]
    for d, t in deep:
        if d != dmin:
            continue
        w = S.walks_to(pred, t, 5)[0]
        lines.append(f"- a shortest walk to {t}:")
        for x, M, dv in w:
            step = f" entered through {dv} = {S.fstr(dv, 1)} dividing {M}" if dv else ""
            lines.append(f"    {S.colstr(x, 1)}{step}")
    lines.append("")
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
