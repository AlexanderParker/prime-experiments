# research/proof/walk_network.md

## Objects

1. The network: "breadth-first from a start node (a gear pair), one child per anchor option the rule under test allows, children unique to their path (a tree), a child may not be the node just left, a node stops expanding when it reaches the destination" (L3-5).
2. A step (flip): "a step from column n to anchor a flips about (n + a + 2)/2 and carries the gears dividing n + a + 2" (L8-9).
3. The certified set: "the certified set after the step is (C intersect carried) union K(a), what the walk kept plus what the landing place is known open to" (L9-10).
4. Anchor families: "gear pairs and home, squares (K = {g}), blind classes (K = {5, 7}), caustic runs (K = {h}); when several families give the same column their K sets merge" (L10-12).
5. Destination: "a node in the window (q, q^2] certified for every gear" (L12-13).
6. The three rules: "keep (the flip must carry every gear currently certified), carry1 (the flip must carry at least one gear), free (any anchor)" (L13-14).
7. Family-known columns: "Columns in the window whose merged known set covers every gear by the families alone, with no walk at all" (L56-57).
8. The column two after a square: "the numbers (g^2 + 10, g^2 + 12): 179 = 13^2 + 10, 9419 = 97^2 + 10, 143651 = 379^2 + 10" (L71-72).
9. The state search: "Search over states (column, certified set, previous column) instead of the path tree, so depth is not capped by growth" (L92-93).
10. K(t) and M(t): "its own anchor knowledge K(t)"; "M(t) = the product of the lacking gears"; "the class -t - 2 modulo M(t)" (L97-99).
11. The reduced form of the walk: "the landing is the column two after the square of a gear between sqrt q and q" (L129-130).

## Laws, each with its status

1. Machine 13, depth 4, measured (table L20-28): keep "0 of 9"; carry1 pairs only "0 of 9"; carry1 + squares "83,768" nodes, "5 of 9"; + blind "1 of 9"; + caustic "533" nodes, "3 of 9"; all "5 of 9"; free + squares "5 of 9".
2. Machine 31, depth 3, node cap 300,000, measured: "keep 0 under every anchor set; carry1 reaches 5 of 30 with squares (3,163 nodes), 3 of 30 with blind (120,336 nodes), 5 of 30 with caustic (209,692 nodes), 5 of 30 with all (3,000 nodes); free explodes at the cap without reaching more" (L30-33).
3. "keep never works beyond machine 7" (L42), with the reason at L42-44.
4. Final-step law (measured on the destinations found): "Every destination's final step lands on an anchor whose own merged known set already covers every gear, or all but the one or two gears the flip carries" (L50-51).
5. Family-known columns, table L59-69: machine 7: 4 (11, 17, 29, 41); 11: 2; 13: 3; 17: 4; 19, 23: 3; "29 to 97 ... 1 ... 179 (after 13^2, offset +2 columns)"; "101 to 113 ... 2 ... 179; 9419"; 211: 9419; 401: "143651 (after 379^2, offset +2)". Measured.
6. The offset: "The one closed-form part is the offset: the candidate sits at +2 columns after the square, where 5 and 7 are excluded by class and g by distance" (L77-79).
7. Deeper search, measured: "Machine 13 to depth 8: still 5 of 9 (17, 71, 101, 107 never reached). Machine 31 to depth 6: still 5 of 30" (L93-94).
8. "The exact reachability rule. A twin t lands certified only if the final flip carries every gear its own anchor knowledge K(t) lacks, so the previous node must sit in the class -t - 2 modulo M(t) ..., and must itself be certified for them" (L97-99). Table for machine 13 at L103-111. At machine 31: "the lacking products run from 5 to 1,453,336,885 and 25 of the 30 twins have no anchor in their class at all" (L115-116).
9. The 101/107 loop: "101 and 107 are each other's only option for 5 and 7 (101 + 107 + 2 = 210), and neither has 5 and 7 from anywhere else: a closed loop with no entry, so both stay unreached at every depth" (L113-114).
10. Corrected assessment: "Its steps are proved (axis rule, kill rule, certification rule). Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form ... on every machine to 20000" (L127-130). Status: steps "proved"; landing measured to 20000.

## Regularities whose mechanism is open

1. The reduced walk lands "on every machine to 20000" (L129-130). "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q" (L130-131).
2. The family-known column recurs as the column two after a square: "179 = 13^2 + 10, 9419 = 97^2 + 10, 143651 = 379^2 + 10" (L71-72), one such column for machines "29 to 97" (L66). The offset is explained (L78-79); which g gives a twin is not ("when they happen to be twins (g = 7, 13, 97, 379 in range)", L86-87).
3. The reach count is 5 at both machines under carry1 with all anchors: "5 of 9" (L27) and "5 of 30" (L32), unchanged by depth (L93-94). The reachability rule (L97-101) is given as the reason.
4. "free finds nothing carry1 does not" (L47). mechanism: open.

## Construction arguments

2. Why caustic anchors are cheap: "one caustic column is known open to many gears at once" (L49).
3. The +2 offset: "the candidate sits at +2 columns after the square, where 5 and 7 are excluded by class and g by distance" (L78-79).
4. Reachability: "A twin t lands certified only if the final flip carries every gear its own anchor knowledge K(t) lacks, so the previous node must sit in the class -t - 2 modulo M(t) ... The anchors live near the squares ...; the required class is empty of anchors as soon as M(t) is large" (L97-101).
5. The closed loop: "101 and 107 are each other's only option for 5 and 7 (101 + 107 + 2 = 210), and neither has 5 and 7 from anywhere else" (L113-114).
6. The walk as an algorithm: "Its steps are proved (axis rule, kill rule, certification rule)" (L127-128).

## The owner's words

1. The network design: the title attributes the document to the owner ("owner, 2026-09-13", L1) and the text says "Built as described"
2. "owner: go deeper until all are reached" (L90).
3. The accurate statement: the walk is a working locator algorithm. Its steps are proved (axis rule, kill rule, certification rule) ... What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open." (L124-132).

## Open leads

1. "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8" (L130-132). See documents 6-8 of this lane for what follows.
2. The four unreached twins at machine 13 (17, 71, 101, 107) and "25 of the 30" at machine 31 (L94, L115-116): no further anchor family is proposed.
3. Machine 31 was run at "depth 3, node cap 300,000" (L30) and "free explodes at the cap" (L32-33).
4. "No rule was found that produces a destination the anchors did not already contain" (L87-88): stated as an absence, nothing follows.
