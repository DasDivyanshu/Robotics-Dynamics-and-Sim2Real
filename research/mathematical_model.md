# Mathematical model (Stages 1-2)
Conventions: SI, radians, x right, y up, gravity -y, q1 from +x, q2 relative to link 1.

Centres of mass: r1 = c1 (cos q1, sin q1);  r2 = l1 (cos q1, sin q1) + c2 (cos(q1+q2), sin(q1+q2)).

T = 1/2 m1 |r1'|^2 + 1/2 I1 q1'^2 + 1/2 m2 |r2'|^2 + 1/2 I2 (q1'+q2')^2,
V = m1 g y1 + m2 g y2.  Euler-Lagrange: d/dt(dL/dq') - dL/dq = tau - F.

Result: M qdd + C qd + G + B qd = tau, with
M11 = I1 + I2 + m1 c1^2 + m2 (l1^2 + c2^2 + 2 l1 c2 cos q2), M12 = I2 + m2 (c2^2 + l1 c2 cos q2), M22 = I2 + m2 c2^2,
h = m2 l1 c2 sin q2, C = [[-h q2', -h (q1'+q2')], [h q1', 0]],
G1 = (m1 c1 + m2 l1) g cos q1 + m2 c2 g cos(q1+q2), G2 = m2 c2 g cos(q1+q2).

Status: independently re-derived with SymPy; compared at 20 random states in
`tests/validation/test_symbolic_agreement.py`. This establishes consistency of the code with
the Lagrangian model, not agreement with a physical robot.
