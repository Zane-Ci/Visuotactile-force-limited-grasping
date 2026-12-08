"""Published online force: reference-area equivalent, not true contact force.

F_ref = 0.3731 * d**0.6265 * A_ref**0.6554, with A_ref fixed at 79 mm^2.
d is the median marker indentation in millimetres. Do not substitute the
pixel coverage ratio for A_ref.
"""

from __future__ import annotations

A_REF_MM2 = 79.0
K = 0.3731
M = 0.6265
N = 0.6554
F_MAX_N = 3.0


def reference_area_force(indent_mm: float, area_mm2: float = A_REF_MM2) -> float:
    d = float(indent_mm)
    if d <= 0.0:
        return 0.0
    force = K * (d ** M) * (float(area_mm2) ** N)
    return float(min(max(force, 0.0), F_MAX_N))
