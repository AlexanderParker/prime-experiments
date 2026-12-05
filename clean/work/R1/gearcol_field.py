"""The three-tooth machine as a field on the fields twin, kept outside the twin (owner, 2026-11-21).

Position n is the gear column n, the pair (6n - 1, 6n + 1). Row h is painted at n = 0 (mod h)
for h = 2, 3 and at n = 0, +c_h, -c_h (mod h) for h >= 5.

Usage:
    from gearcol_field import GearcolTwin
    T = GearcolTwin(n0=0, nn=420, ngears=4, q=7); F = T.field('gearcol3')
"""
import sys

sys.path.insert(0, "C:/dev/primes/research/tools")
from fields_twin import Twin  # noqa: E402


def gearcol_mark(h, n, f):
    if n % h == 0:
        return True
    return h > 3 and ((6 * n - 1) % h == 0 or (6 * n + 1) % h == 0)


class GearcolTwin(Twin):
    def _def(self, name):
        if name == "gearcol3":
            return self.gears, gearcol_mark, False
        return super()._def(name)
