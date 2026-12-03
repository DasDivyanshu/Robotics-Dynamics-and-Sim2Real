# Physical model

**System:** planar two-link serial manipulator, two revolute joints, in a vertical plane.
**Conventions:** SI units; radians internally; x right, y up; gravity along -y; `q1` from +x, `q2` relative to link 1.

**Parameters** (`ManipulatorParameters`): link lengths `l1, l2`; masses `m1, m2`; COM distances `c1, c2` (from the proximal joint); inertias `I1, I2` about the COM; viscous coefficients `b1, b2`; gravity `g`.
Separate from numerical settings (dt, tolerances, solver), which live in `simulate(...)` arguments and experiment profiles.

**Validation (assumptions).** All values finite; `l, m, I > 0`; `b >= 0`; `g > 0`; `0 < c < l`; and the *slender-link bound* `I <= m c (l - c)` (the largest inertia a mass distribution confined to the link axis can have, with mass at the two ends).
A uniform rod (`I = m l^2/12`, `c = l/2`) satisfies it with a factor 3 margin. Links with a wide cross-section can violate the bound; pass `enforce_axial_inertia_bound=False` deliberately. Random samplers reject invalid draws and count them.

**Assumptions.** Rigid links; ideal frictionless-pivot kinematics (friction enters only as the stated `F(qd)`); no joint limits, backlash or compliance; gravity uniform; actuators are ideal torque sources with symmetric saturation and no dynamics; perfect, noise-free state measurement; sampled-data control with zero-order hold at the integration step.
**External forces:** `tau_ext(t)` generalised forces at the joints (disturbance models: step, pulse, sinusoid), held over each control interval; sign convention: positive adds to joint torque.
**Two models:** the *nominal model* (what the controller uses) and the *reference plant* (what is simulated); both are mathematical models, neither is "reality".
**Limitations:** see [limitations.md](limitations.md).
