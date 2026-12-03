from robot_dynamics import ManipulatorParameters

L1, L2 = 0.5, 0.4
NOMINAL = ManipulatorParameters(l1=L1, l2=L2, m1=1.5, m2=1.0, c1=L1 / 2, c2=L2 / 2,
                                I1=1.5 * L1**2 / 12, I2=1.0 * L2**2 / 12, b1=0.2, b2=0.2)
