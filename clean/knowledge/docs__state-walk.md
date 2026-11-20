# docs/state-walk.md

## Objects

- State annotation: "Each slot is annotated with one letter per gear - `L`/`R` killing tooth (left/right member), `S` shield, `s` short umbrella, `U` long umbrella - and every kill names its member." (L3-5).
- `mex_jump`: "reproduces the stride with no stepping (mex of the gears' tooth offsets)" (L5-6).
- The walked object: "The maximal stride of the y=19 machine ... 25 slots from open slot 110 to 135, all 24 blocked slots with named killers" (L19-21).
- Anchors: entry anchor (slot 111, triple kill), mid anchor (slot 119, "deep hub, 715 = 5*11*13"), exit anchor (slot 134, triple kill) (L23, L31, L46).

## Laws, each with its status

- `mex_jump` "verified to agree with the walk" (L6).
- The walk listing, slots 111 to 135 with state words and killers (L23-47); slot 135 = (809,811) "ALL UMBRELLAS -> (809,811), twins" (L47).
- "Gear 5 kills 9 of the 24 slots - exactly its 2-per-5 rhythm, the extremal-efficiency law (twin-prime-program.md section 37b)" (L54-55). Status: read from the listing.
- "Twelve of the 24 blocked slots have some gear shielding while another kills" (L57-58).
- "18 of 24 slots die to exactly one gear" (L60).
- "Entry (111) and exit (134) are triple kills, and the mid-run slot 119 = (713,715) is the recurring deep hub 715 = 5*11*13" (L51-52).

## Regularities whose mechanism is open

- "**Maximal strides are bracketed by coincidence hubs.** ... Long strides anchor on many-factor slots." (L51-53). One stride shown; mechanism: open.
- "**Most of the stride is single-point failure.** 18 of 24 slots die to exactly one gear" (L60). mechanism: open.

## Construction arguments

- Shields: "a shield protects its pair from one gear only. The picture of why isolated shields never make twins and only full umbrella stacks do." (L58-59). Stops there.
- Gear 5's load: "Gear 5 kills 9 of the 24 slots - exactly its 2-per-5 rhythm" (L54-55). Stops there.
- Stride with no stepping: "mex of the gears' tooth offsets" (L6). Complete as a tool.
---

## Open leads

- "Long strides anchor on many-factor slots." (L53). Stated from the one y = 19 stride; no other machine is walked in this document.
- "the same shape the chain-condition/fuel analysis found from the gap-word side (docs/chain-conditions.md)" (L61-62). A pointer; no joint statement is made.
