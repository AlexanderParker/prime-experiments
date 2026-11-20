# docs/proofs/23-stack-and-exhaust.md

## Objects

- D01.a.1 **Stack** (L51): "The **stack** is the whole sequence of machines." Plain-words form (L10-11): "The machines are stacked, and each one's gears run from the top of the machine below to the period of the machine below."
- D01.a.2 **Tier** (L51-53): "**Tier 1** is the motor, the primes up to `q`. **Tier `k + 1`** is the primes in `(cut_{k-1}, cut_k]`, where `cut_k` is tier `k`'s **period** -- the product of its gears."
- D01.a.3 **Cut** (L53-56): "the **cuts** are `cut_0 = q`, `cut_1 = q#` (the primorial, tier 1's period), `cut_2` = the wheels' period, and in general cut_k = product of tier k's gears = the lower edge of tier k + 2". Distinguished from rung (L58-59): "\"Cut\" is not \"rung\": a rung is one step `q -> q'` of the ladder."
- D01.a.4 **Motor** (L5-7): "built from the small primes up to some cut; it repeats after a certain number of steps, and that number -- the product of its gears -- is its period."
- D01.a.5 **Wheels** (L7-8, L58): "built from the primes that start where the motor stopped and run up to the motor's period"; "Tier 2 -- the primes in `(q, q#]` -- is the **wheels** of file 22."
- D01.a.6 **Exhaust** (L61): "Every tier above the wheels, taken together." (L30-32: "smoke produced by the tiers below, rising away, and the question is whether it ever comes back down into the engine.")
- D01.a.7 **Home strike** (L63): "a gear striking its own number (`n = g`)". (L34-35: "the one place a large prime can appear".)
- D01.a.8 **Echo** (L63-64): "a strike on a number that a gear of a lower tier already strikes."
- D01.a.9 **Span** (L66-67): "A gear **spans** a machine when its stride -- the gear itself -- is at least that machine's period."
- D01.a.10 **Smooth zone, quiet zone, q-smooth** (L69-70): "For gears `(q, Q]` on a range: the **smooth zone** `[1, Q]`, and the **quiet zone** `(Q, Q^2]`. `n` is **`q`-smooth** when every prime factor of `n` is at most `q`."
- D01.a.11 **Strike, open** in pair view and single-number view (L72-75): "Gear `g` strikes the pair `n` iff `g | n` or `g | n + 2` (`Strikes`); a pair struck by no gear of `G` is **open** (`IsOpen`). In the single-number view `g` strikes `n` iff `g | n` (`StrikesN`), and `n` is open iff no gear strikes it (`OpenNum`)."
- D01.a.12 **primesLE C** (L84): "the set of primes at most `C`".
- D01.a.13 **CutMono q k** (L233-234): "`CutMono q k` -- the cuts are nondecreasing".
- D01.a.14 Lean definitions named (L193-195): "`gearsIoc`, `primesLE`, `cut`, `tier`, `stack`, `Spans`, `Smooth`, `CutMono`; the strike and open predicates are file 22's `Strikes`, `IsOpen`, `StrikesN`, `OpenNum`, reused unchanged."

## Laws, each with its status

Overall status (L189-191): "**Kernel-checked, zero sorries.**  `proofs/MachineStack.lean` (library `MachineStack`, namespace `TopMachine`), 48 declarations. **No `native_decide`, no `Lean.ofReduceBool`, no `decide`**".
- D01.b.1 Cuts are the tier periods. Kernel `tier_prod`, no hypothesis (L199).
- D01.b.2 Gear of tier `k+2` above `cut q k`. Kernel `gear_gt_cut`, `gear_le_cut`, no hypothesis (L200).
- D01.b.3 S1(a) (L89): "for `P < g` and any `x`, the set `{ j < P : g | x + j }` has at most one element". Kernel `card_dvd_window_le_one`, hypothesis `P < g` (L201).
- D01.b.4 S1(b) (L91-92): at most two pair positions struck per window, "one per tooth". Kernel `card_strikes_window_le_two`, hypothesis `P < g` (L202).
- D01.b.5 S1(c) (L94-95): "a gear two tiers up strikes at most two pair positions of any window of the lower tier's period". Kernel `spans_two_below`, `stride_containment`, no hypothesis (L203).
- D01.b.6 S1(d) (L97-98): "`IsOpen` for a gear set is invariant under a shift by any common multiple of its gears, in particular by its period." Kernel `strikes_add_period`, `isOpen_add_period`, `tier_pattern_repeats`, hypothesis "gears divide the shift" (L204).
- D01.b.7 S2 (L100-101): "If every element of `G` is at least 2 and `|G| >= 2` then `g < prod G` for every `g in G`." Kernel `lt_prod_of_two_le` (L205).
- D01.b.8 S2 no self-span. Kernel `not_spans_self`, hypothesis "tier has `>= 2` gears" (L206).
- D01.b.9 S2 no span one tier down (L101-104): a gear of tier `k+2` "spans tier `k + 1` only if it **equals** that period -- impossible when tier `k + 1` has two or more gears." Kernel `gear_le_period_below`, `not_spans_below`, hypothesis "tier below has `>= 2` gears" (L207).
- D01.b.10 S3 home strike or echo (L106-108): "Let `C < n <= C^2` and let `p` be any divisor of `n` with `p > C`. Then `n = p` (a **home strike**) or `n` has a prime factor `r <= C` (an **echo**). No primality of `p` is needed." Kernel `exhaust_home_or_echo` (L208).
- D01.b.11 S3 open iff prime (L108-110): for `2 <= C < n <= C^2`, "n open under all the primes <= C   iff   n is prime". Kernel `openNum_iff_prime` (L209).
- D01.b.12 S3 open iff twin (L112-114): "the pair n open under all the primes <= C   iff   n and n + 2 are twin primes". Kernel `open_iff_twin`, hypothesis `2 <= C < n`, `n + 2 <= C^2` (L210).
- D01.b.13 S3 stack prefix (L116-117): "the union of tiers `1 .. k + 1` is exactly `primesLE (cut q k)` (the cuts being nondecreasing up to `k`)". Kernel `stack_eq_primesLE`, hypothesis `CutMono q k` (L211).
- D01.b.14 S3 exhaust above the cut. Kernel `exhaust_gear_gt_cut`, hypothesis `CutMono q j`, `k <= j` (L212).
- D01.b.15 S3 exhaust silent on the quiet zone. Kernel `exhaust_silent`, hypothesis as D01.b.14 (L213).
- D01.b.16 S3 the stack's window statement. Kernel `stack_open_iff_twin`, hypothesis `CutMono q k`, `2 <= cut q k` (L214).
- D01.b.17 `q <= q#` (L121: "`q <= q#` for every `q` (Bertrand)"). Kernel `le_prod_primesLE`, `cut_zero_le_one`, `cutMono_one`, no hypothesis (L215).
- D01.b.18 Motor + wheels = primes `<= q#` (L121-122). Kernel `stack_one`, no hypothesis (L216).
- D01.b.19 Motor + wheels open iff twin on `(q#, (q#)^2]` (L122-123: "unconditionally for `q >= 2`"). Kernel `wheels_open_iff_twin`, hypothesis `2 <= q` (L217).
- D01.b.20 S4(a) zone law (L127-128): "For `0 < n <= Q`: `n` is open iff `n` is `q`-smooth." Kernel `smooth_zone_num`, `smooth_zone`, `wheels_smooth_zone` (L218).
- D01.b.21 S4(b) quiet zone (L130-131): "For `0 < n <= Q^2`: `n` is open iff `n = s P` with `s` `q`-smooth and `P` either 1 or a prime above `Q`". Kernel `quiet_zone` (L219).
- D01.b.22 Pair view = two number views. Kernel `isOpen_iff_openNum`, no hypothesis (L220).
- D01.b.23 Cut values (L235-237), stated as fact: "the cuts at `q = 3` are `3, 6, 5, 1, ...`, so tier 3 is the single gear `{5}` and tier 4 is empty. At `q = 5` they are `5, 30, 215656441, ...` and climb". `CutMono` "is **false at the bottom for `q = 2, 3`**" (L235).
- D01.b.24 Measured checks (L241-246), "bounded brute force, sympy": cuts at `q = 2, 3, 5, 7, 11`; "`n <= n#` for `n < 400`, 0 failures"; "open-iff-twin law at `C = 30` over all `n` in `(30, 898]`, 0 failures"; "exhaust cap at `C = 30` over all `n` in `(30, 900]` and all their prime factors, 0 failures"; "zone law and the quiet-zone form at `q = 5`, `Q = 30` over `n <= 900`, 0 failures"; "stride containment for gears 31, 37, 101, 1009 over 250 windows of length 30, 0 failures."

## Regularities whose mechanism is open

- D01.c.1 Cut monotonicity above the bottom (L233-239): "**One hypothesis is not derived, and it is not a technicality.**  `CutMono q k` ... is a statement about the density of primes in `(cut q j, cut q (j+1)]`, not about the stack's arithmetic"; at `q = 5` the cuts "climb" (L236-237). No derivation is given; carried as a hypothesis (L238-239, L338-340).

## Construction arguments

- D01.g.1 Stride containment (L13-21): "Every gear up there is bigger than the whole period of the machine down here -- that is exactly what the rule says, because the lower edge of a machine's gear list is the period of the machine two below. A gear bigger than a period has a stride longer than one full turn of that machine. So inside one turn it can catch at most one number, which in pair coordinates is at most two positions". Proved (S1, L135-142).
- D01.g.2 Non-containment (L23-28): "A machine's period is the product of its gears, and a product of two or more numbers each at least two is bigger than any one of them. So no gear ever spans its own machine, and no gear of the next machine up spans the machine below it either ... Room appears exactly two floors up and not before." Proved (S2, L144-150). Exception written at L27-28: "which needs the machine below to be a single gear."
- D01.g.3 Exhaust cap (L32-38): a gear above `C` striking `n = p m` in `(C, C^2]` strikes "**its own number**" or `m` "brings a prime factor at or below the cut with it ... Nothing above the cut removes anything on that stretch that was not already removed." Proved (S3, L152-162).
- D01.g.4 Stack-prefix form (L116-119, L164-168): the union of tiers telescopes to `primesLE (cut q k)` "when the cuts are nondecreasing".
- D01.g.5 The shape repeats (L331-336): "At every cut the question is the same ... Theorem (E) of `position_frontier.md` already says the effective machine at a column is exact, so the stack introduces no new interactions; it turns the window statement into a ladder of the same question at the primorial cuts".

## The owner's words

No direct quotation of the owner in this document. Attributions only:
- D01.d.1 (L360-361) Source line attributes to the owner: "node R4.b.viii (the owner's stack of machines, the stride containment, the owner's cap and its consequence)".

## Open leads

- D01.f.1 (L46-47, L335-336) "the same missing instrument: a bound for the in-use machine"; "**The missing instrument is the same at every cut -- a bound for the in-use machine -- and would be found once and carried up.**" Nothing in the document picks it up.
- D01.f.3 (L309-311) "(i) `q <= q#` is trivial (`q` divides `q#`); **Bertrand is what is actually needed, for tier non-emptiness**, and this file should say so where it says otherwise." The file still says otherwise at L121 ("(Bertrand)"), L170-175 (proof by strong induction with Bertrand), L215 ("`q <= q#` (Bertrand)"), L256-257, L338-339.
- D01.f.5 (L233-239, L338-340) `CutMono` "is not derived"; "carried as a hypothesis and false at `q = 2, 3`". Not picked up.
- D01.f.6 (L320-321) "Nothing in this file bounds a twin-free run, produces an opening, or says anything about where openings are."
