"""Session 67, Part 2 follow-up: balance of the gap words, the letters by column class mod 5, the steps
of each leg arriving at and leaving a twin.  Reads s67_walk.json."""
import json
from collections import Counter

D = json.load(open("C:/dev/clean/work/S/s67_walk.json"))
QS = [5, 7, 11, 13, 17, 19, 23, 29]

for q in QS:
    r = D[str(q)]
    d = Counter(g["nL"] - g["nR"] for g in r["gaps"])
    lens = Counter(g["b"] - g["a"] - 1 for g in r["gaps"])
    print(q, "nL-nR", dict(sorted(d.items())), "gap length", dict(sorted(lens.items())))

# letters by n mod 5, pooled over q = 29 (its window contains the others' gaps)
r = D["29"]
by = Counter()
for g in r["gaps"]:
    for i, c in enumerate(g["word"]):
        n = g["a"] + 1 + i
        by[(n % 5, c)] += 1
print("q=29 letters by n mod 5:", dict(sorted(by.items())))
# balance by gap length parity and by the classes of the two twins
bal = Counter()
for g in r["gaps"]:
    bal[(g["a"] % 5, g["b"] % 5, g["nL"] == g["nR"])] += 1
print("q=29 (a mod 5, b mod 5, equal):", dict(sorted(bal.items())))

# steps: columns from the previous stop of each leg to the twin, and from the twin to the next stop
def stops(r, e):
    # rebuild stops from twin records is not possible; use the word and twins
    pass

q = 29
rows = [p for p in range(5, q + 1) if all(p % k for k in range(2, p))]
top = (q + 1) ** 2


def opn(N):
    return q < N < top and all(N % p for p in rows)


tw = r["twins"]
arr = Counter()
lea = Counter()
for t in tw:
    a = []
    for e in (-1, 1):
        k = 1
        while t - k >= 1 and not opn(6 * (t - k) + e):
            k += 1
        a.append(k if t - k >= 1 and opn(6 * (t - k) + e) else None)
    b = []
    for e in (-1, 1):
        k = 1
        while 6 * (t + k) + e < top and not opn(6 * (t + k) + e):
            k += 1
        b.append(k if 6 * (t + k) + e < top else None)
    arr[(t % 5, tuple(a))] += 1
    lea[(t % 5, tuple(b))] += 1
print("q=29 arriving steps (t mod 5, (left, right)):", dict(sorted(arr.items(), key=str)))
print("q=29 leaving steps (t mod 5, (left, right)):", dict(sorted(lea.items(), key=str)))
