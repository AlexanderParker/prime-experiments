# research/stack/r8/results_anchors_caustic.md

## Objects

- Family C (caustic) anchors (3-5): "for each ordered pair of distinct gears (g, h), the columns g*g - 2 + 6i for 1 <= i < e(g,h), where e(g,h) is the first i >= 1 at which h strikes; K = {h}; deduplicated by column with K sets merged."
- Base anchors (5-7): "(home a = -1, K = all gears; gear pairs a = g with g, g+2 gears, K = all gears but g and g+2) are merged in by column for the 'C + base' figures."
- `e(g,h)` (4): "the first i >= 1 at which h strikes".
- `K(a)` (9, column "mean |K(a)|"): the merged K set of an anchor column.
- Side-check quantities (19-27): "pairs (g, h) with h < g"; tuples "(g, h, r, e(g,h))"; "the smallest s >= 1 with s*h - r*r > 0 and (s*h - r*r) = 0 mod 6". The file does not define r.

## Laws, each with its status

- Verification failures: 0 at every q.
- Gears fully covered: 3/9, 18/24, 39/45, 71/77, 161/167.
- First uncovered gear: "5 (0/3)" at every q.
- Twins certified (C alone): 0 at every q. Twins certified (C + base): 30, 201, 626, 1789, 8278, equal to total window twins in every row.
- Struck columns certified: 0 at every q.
- Walk length min/median/max: 3 / 5 / 8, 3 / 12 / 16, 3 / 21 / 26, 3 / 33 / 40, 3 / 68 / 79.
- Anchor counts 78, 839, 3655, 12566, 73759; anchors twins / not twins 17 / 61, 103 / 736, 361 / 3294, 904 / 11662, 3913 / 69846; mean |K(a)| 3.40, 7.21, 12.50, 20.46, 41.67.
- Side check, q = 101 only (19-27): 276 pairs with h < g; first ten (g, h, r, e): (7, 5, 2, 1), (11, 5, 1, 1), (11, 7, 4, 2), (13, 5, 3, 1), (13, 7, 6, 1), (13, 11, 2, 3), (17, 5, 2, 1), (17, 7, 3, 2), (17, 11, 6, 5), (17, 13, 4, 2); the s values for the same ten pairs: 2, 5, 4, 3, 6, 2, 2, 3, 6, 4.

## Regularities whose mechanism is open

- The number of gears not fully covered is 6 in every row (3/9, 18/24, 39/45, 71/77, 161/167), and the first uncovered gear is 5 with 0/3 in every row.
- Walk-length minimum is 3 at all five q.
- C alone certifies 0 window twins at every q; C + base certifies every window twin at every q.
- Struck columns certified is 0 at every q.
- In the side check the listed e(g,h) values (1, 1, 2, 1, 1, 3, 1, 2, 5, 2) and s values (2, 5, 4, 3, 6, 2, 2, 3, 6, 4) are printed side by side with no stated relation.

## Open leads

- 17-27: the "Side check (q = 101 only)" prints two lists and stops; no comparison or conclusion is written.
