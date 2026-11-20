# research/stack/r8/results_anchors_blind.md

## Objects

- "Family B (blind-class) anchors" (1), "Built by `research/stack/r8/anchors_blind.py`" (3). The file gives no definition of the family; it is a results table.
- Table columns (5): "anchors", "verification failures", "coverage of 5", "coverage of 7", "twins certified for 5 and 7 (B alone)", "twins certified (B + base)", "total window twins", "struck columns certified", "walk length min/median/max", "anchors twins / not twins", "anchors machine-open / struck".

## Laws, each with its status

- Verification failures: 0 at every q.
- Coverage of 5: 3/3 at every q; coverage of 7: 5/5 at every q.
- "twins certified for 5 and 7 (B alone)": 30, 201, 626, 1789, 8278, equal to "total window twins" 30, 201, 626, 1789, 8278 in every row.
- "twins certified (B + base)": 0 in every row (as tabulated).
- "struck columns certified": 0 in every row.
- Walk length: "n/a" in every row.
- Anchor counts: 49, 709, 3161, 11466, 72701. Anchors twins / not twins: 21 / 28, 196 / 513, 627 / 2534, 1796 / 9670, 8299 / 64402. Anchors machine-open / struck: 21 / 28, 196 / 513, 623 / 2538, 1788 / 9678, 8278 / 64423.
- 13: "Window twins fully certified by family B alone (all gears): q=31: 0, q=101: 0, q=211: 0, q=401: 0, q=1009: 0."

## Regularities whose mechanism is open

- "twins certified for 5 and 7 (B alone)" equals total window twins in all five rows (7-11), 0 exceptions.
- "Window twins fully certified by family B alone (all gears)" is 0 at all five q (13).
- "struck columns certified" is 0 at all five q.
- "anchors twins" and "anchors machine-open" agree at q = 31 and 101 (21, 196) and differ at q = 211, 401, 1009 (627 vs 623; 1796 vs 1788; 8299 vs 8278); at q = 1009 the machine-open count 8278 equals the total window twins 8278.

## Open leads

none stated (no text beyond the table and line 13)
