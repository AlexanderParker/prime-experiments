# research/proof/anchors_walk.md

## Objects

- D08.a.1 **Flip about an axis** (L12-13): "A flip about an axis A/2 sends column n to A - n - 2 and carries exactly the gears dividing A (openness to those gears agrees at the two ends). Two flips compose to a translation."
- D08.a.2 **Anchor, K(a)** (L14): "An anchor is a column a with a set K(a) of gears to which it is known open by construction."
- D08.a.3 **Base anchors** (L15-16): "home (-1, 1), open to every gear; the gear pairs (g, g+2), open to every gear but their own two members."
- D08.a.4 **Certified / fully certified** (L17-18): "Gear h is certified at n by anchor a iff h is in K(a) and n = a or n = -a - 2 (mod h). A column is fully certified iff every gear is certified by some anchor."
- D08.a.5 **Backward walk** (L20-22): "Backward walk of a killed column: the killer is carried exactly onto the gear pair containing it, on the matching side"; "Backward walk of a twin with the base anchors only".
- D08.a.6 **Family A, squares** (L30): "the g - 1 columns either side of g^2 not struck by g, K = {g}".
- D08.a.7 **Family B, blind classes** (L31): "offsets 5, 10, 12, 17 mod 35 from every square g >= 11, K = {5, 7}".
- D08.a.8 **Family C, caustics** (L32): "the run from g^2 to gear h's first strike, K = {h}, merged over h".
- D08.a.9 **Walk length** (L28 column head): "walk length (anchors per twin)".
- D08.a.10 **Checker / locator** (L56-58): "The walk is a checker. To be a locator it would have to run the other way: choose, for every gear h, an anchor class (a_h or its mirror), and produce the column n with those residues."
- D08.a.11 **Reduced form of the walk; landing place** (L73-75): "in its reduced form (the landing is the column two after the square of a gear between sqrt q and q)"; "a landing place exists in (sqrt q, q]".

## Laws, each with its status

- D08.b.1 **Axis rule** (L12-13): a flip "carries exactly the gears dividing A". Status per L71-72: "Its steps are proved (axis rule, kill rule, certification rule)."
- D08.b.2 **Certification rule** (L17-19): "Certification never certifies a struck column (0 cases at every machine, every family)." Measured, 0 exceptions; listed as proved at L71-72.
- D08.b.3 **Kill rule** (L20-21): "the killer is carried exactly onto the gear pair containing it, on the matching side (0 violations at 13, 31, 101)." Measured, 0 exceptions; listed as proved at L71-72.
- D08.b.4 **Base anchors alone** (L21-24): "certifies gears up to about 2q / ln^2 q, never the large ones (0 twins fully certified at 31 .. 401): a gear h needs about h/2 anchors known open to it, the pairs number about q / ln^2 q." Measured at 31 .. 401.
- D08.b.5 **Family A** (L30), machines 31, 101, 211, 401, 1009: 153,593 anchors at 1009; "0 failures"; gears fully covered "all, every machine"; twins fully certified "all (8278 of 8278), by A alone"; walk length "132 / 144 / 159 for 167 gears"; "7,719 of 153,593" anchors are twins.
- D08.b.6 **Family B** (L31): 72,701 anchors; "0 failures"; gears covered "5 and 7 only, complete from machine 31"; twins "all for gears 5 and 7 by B alone; 0 overall"; "8,299 of 72,701" anchors are twins.
- D08.b.7 **Family C** (L32): 73,759 anchors; "0 failures"; gears covered "every gear >= 23; 5 never (0 of 3), 7 (3 of 5), 11, 13, 17, 19 one short"; twins "0 by C alone (gear 5); all with the base anchors"; walk length "3 / 68 / 79"; "3,913 of 73,759".
- D08.b.8 **Gears per caustic anchor** (L34-35): "3.4, 7.2, 12.5, 20.5, 41.7 at q = 31, 101, 211, 401, 1009." Measured.
- D08.b.9 **Gear 5 has no caustic anchor** (L35-36): "because g^2 is 1 or 4 mod 5 for every g other than 5, so 5 strikes the column right after any square (first strike at column offset 1)." Argued.
- D08.b.10 **Square anchors complete** (L44-49): "the g - 1 columns either side of g^2 run through every residue class mod g, so for any column n there is an anchor in n's class or its mirror class." Argued; verified 0 failures (L30).
- D08.b.11 **Walk length bound** (L64-66): "a window twin is certified by at most one anchor per gear, and by about 0.4 anchors per gear with caustic anchors at q = 1009."
- D08.b.12 **Caustic law side check** (L37-40): "read in the law's own form the recorded first strikes agree, e.g. (g, h) = (11, 5): r = 1, e = 4, 121 + 4 = 125 = 5^3, column offset 1 as found."
- D08.b.13 **Walk as locator, on the record** (L72-74): "Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form ... on every machine to 20000." Measured, 0 exceptions stated.

## Regularities whose mechanism is open

- D08.c.1 (L72-76) The walk "lands on a window twin on every machine tried, and in its reduced form (the landing is the column two after the square of a gear between sqrt q and q) on every machine to 20000." 0 exceptions; "What is missing is a termination proof".
- D08.c.2 (L32) Caustic coverage of the small gears: "5 never (0 of 3), 7 (3 of 5), 11, 13, 17, 19 one short". Only gear 5 is given a reason (L35-36); none for 7 .. 19.
- D08.c.3 (L32) Caustic walk length "3 / 68 / 79" against "132 / 144 / 159" for squares; "they halve the walk length" (L53). Measured; mechanism: open beyond "columns known open to dozens of gears at once" (L52).

## Construction arguments

- D08.g.1 Square anchors (L44-47): "the g - 1 columns either side of g^2 run through every residue class mod g, so for any column n there is an anchor in n's class or its mirror class."
- D08.g.2 Gear 5 and caustics (L35-36): "Gear 5 has no caustic anchor because g^2 is 1 or 4 mod 5 for every g other than 5, so 5 strikes the column right after any square". Complete as stated.
- D08.g.4 Locator direction (L57-61): "That column is fixed mod q# by the choices, and it lies in the window only for the choices whose combined residue is below q^2."
- D08.g.5 Owner's statement of the walk (L70-76): "Its steps are proved (axis rule, kill rule, certification rule)."
- D08.g.6 Flip (L12-13): a flip about A/2 "carries exactly the gears dividing A (openness to those gears agrees at the two ends)". Complete as stated.
---

## The owner's words

- D08.d.1 (L3-5) Recorded as: "Owner's direction: the walk needs steps that offset from a known location and land in a known place with known properties; try three anchor families from the field work, one-off lanes with explicit specs, manager does the inference."
The accurate statement: the walk is a working locator algorithm. Its steps are proved (axis rule, kill rule, certification rule). Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form (the landing is the column two after the square of a gear between sqrt q and q) on every machine to 20000. What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open."

## Open leads

- D08.f.1 (L75-76) "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open."
- D08.f.2 (L32) Caustic gears 7 and 11 ..
- D08.f.3 (L57-61) The locator direction ("choose, for every gear h, an anchor class ... and produce the column n with those residues") is described, not run, in the Inference section; the owner's correction (L72-74) says the walk "lands on a window twin on every machine tried".
