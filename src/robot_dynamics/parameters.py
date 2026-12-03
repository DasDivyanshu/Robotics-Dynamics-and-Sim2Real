"""Physical parameters of the planar 2R manipulator, with validation.

Conventions (SI units, radians): x right, y up, gravity along -y.
q1 is measured from +x; q2 is relative to link 1.

Validation assumptions
----------------------
* Each link is modelled as a slender body whose mass lies (approximately)
  along the link axis, with centre of mass at distance ``c`` from its proximal
  joint, 0 < c < l.
* For any mass distribution confined to a segment of length ``l`` with centre
  of mass at ``c``, the moment of inertia about the centre of mass satisfies
  0 <= I <= m * c * (l - c)  (extreme case: mass concentrated at the two ends).
  We enforce 0 < I <= m c (l - c). A uniform rod (I = m l^2/12, c = l/2)
  satisfies this. Bulky links with wide cross-sections can violate the bound;
  pass ``enforce_axial_inertia_bound=False`` to relax it deliberately.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict


class ParameterError(ValueError):
    """Raised when physical parameters are not physically meaningful."""


@dataclass(frozen=True)
class ManipulatorParameters:
    l1: float = 1.0
    l2: float = 1.0
    m1: float = 1.0
    m2: float = 1.0
    c1: float = 0.5
    c2: float = 0.5
    I1: float = 1.0 / 12.0
    I2: float = 1.0 / 12.0
    b1: float = 0.1  # viscous friction coefficient, joint 1 [N m s/rad]
    b2: float = 0.1
    g: float = 9.81
    enforce_axial_inertia_bound: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        vals = self.as_dict()
        for name, v in vals.items():
            if not math.isfinite(v):
                raise ParameterError(f"{name} must be finite, got {v!r}")
        for name in ("l1", "l2", "m1", "m2", "I1", "I2"):
            if vals[name] <= 0:
                raise ParameterError(f"{name} must be > 0, got {vals[name]}")
        for name in ("b1", "b2"):
            if vals[name] < 0:
                raise ParameterError(f"{name} must be >= 0, got {vals[name]}")
        if self.g <= 0:
            raise ParameterError(f"g must be > 0, got {self.g}")
        for l, c, m, I, k in ((self.l1, self.c1, self.m1, self.I1, 1),
                              (self.l2, self.c2, self.m2, self.I2, 2)):
            if not 0 < c < l:
                raise ParameterError(f"c{k} must satisfy 0 < c{k} < l{k}, got {c} (l={l})")
            if self.enforce_axial_inertia_bound and I > m * c * (l - c) * (1 + 1e-12):
                raise ParameterError(
                    f"I{k}={I} exceeds the axial bound m*c*(l-c)={m*c*(l-c)} "
                    f"for a slender link (see module docstring)")

    def as_dict(self) -> Dict[str, float]:
        return {k: float(getattr(self, k)) for k in
                ("l1", "l2", "m1", "m2", "c1", "c2", "I1", "I2", "b1", "b2", "g")}

    def with_changes(self, **kw: float) -> "ManipulatorParameters":
        """Return a validated copy with some fields changed."""
        return replace(self, **kw)
