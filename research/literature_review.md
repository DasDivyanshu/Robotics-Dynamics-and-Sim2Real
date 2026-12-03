# Literature review (background and positioning)

> **Verification status.** Bibliographic details below were written from memory. This environment had **no network access**, so none
> were checked against publisher records, DOI metadata or Crossref, and **DOIs are deliberately omitted**. Verify each entry before publication.
> The summaries describe widely known results; they are not findings of this repository.

## Robot manipulator dynamics and Lagrangian mechanics
Rigid-link manipulator dynamics follow from the Euler-Lagrange equations, giving `M(q) q'' + C(q,q') q' + G(q) = tau` with `M` symmetric positive definite and
`M' - 2C` skew-symmetric for the Christoffel choice of `C` [Spong2006; Siciliano2009; Craig2005; Lynch2017]. The 2R planar arm is the standard worked example.

## Computed-torque control
Inverse-dynamics (computed-torque) control cancels the nonlinearities with a model and imposes linear error dynamics; its performance depends on model accuracy
[Spong2006; Siciliano2009]. Sensitivity of such schemes to parameter error is a textbook topic and motivates robust and adaptive variants.

## Adaptive robot control
Slotine and Li derived an adaptive manipulator controller based on the linear-in-parameters form of the dynamics and a passivity argument, proving tracking
convergence without requiring parameter convergence [Slotine1987; Slotine1991]. Parameter convergence requires persistent excitation [Sastry1989]. Linear parameterisation and
base (minimal) inertial parameters are discussed in [Atkeson1986; Gautier1990].

## Numerical integration
Explicit and semi-implicit Euler are first order; classical RK4 is fourth order; embedded Runge-Kutta pairs such as Dormand-Prince (RK45, DOP853) control
local error adaptively [Hairer1993; Dormand1980]. Geometric (energy/structure-preserving) integration is a separate topic [Hairer2006]; **not** used here.

## Model uncertainty, identification and sim-to-real
System identification estimates parameters from data [Ljung1999]; excitation design matters. Sim-to-real transfer in robotics, including domain randomisation of simulator parameters,
is surveyed and studied in the learning literature [Tobin2017; Zhao2020]. This repository's randomised-parameter Monte Carlo is a conventional uncertainty study, not a learning-based transfer method.

## Positioning
Everything implemented is established theory. The contribution is a reproducible, openly documented computational study of one small system, including negative and
inconclusive results (see `hypotheses.md`). No novelty claim is made.

## References (unverified; see note above)
- [Spong2006] M. W. Spong, S. Hutchinson, M. Vidyasagar. *Robot Modeling and Control*. Wiley, 2006.
- [Siciliano2009] B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo. *Robotics: Modelling, Planning and Control*. Springer, 2009.
- [Craig2005] J. J. Craig. *Introduction to Robotics: Mechanics and Control*, 3rd ed. Pearson Prentice Hall, 2005.
- [Lynch2017] K. M. Lynch, F. C. Park. *Modern Robotics: Mechanics, Planning, and Control*. Cambridge University Press, 2017.
- [Slotine1987] J.-J. E. Slotine, W. Li. On the adaptive control of robot manipulators. *International Journal of Robotics Research* 6(3), 49-59, 1987.
- [Slotine1991] J.-J. E. Slotine, W. Li. *Applied Nonlinear Control*. Prentice Hall, 1991.
- [Sastry1989] S. Sastry, M. Bodson. *Adaptive Control: Stability, Convergence, and Robustness*. Prentice Hall, 1989.
- [Atkeson1986] C. G. Atkeson, C. H. An, J. M. Hollerbach. Estimation of inertial parameters of manipulator loads and links. *International Journal of Robotics Research* 5(3), 101-119, 1986.
- [Gautier1990] M. Gautier, W. Khalil. Direct calculation of minimum set of inertial parameters of serial robots. *IEEE Transactions on Robotics and Automation* 6(3), 368-373, 1990.
- [Hairer1993] E. Hairer, S. P. Norsett, G. Wanner. *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Springer, 1993.
- [Hairer2006] E. Hairer, C. Lubich, G. Wanner. *Geometric Numerical Integration*, 2nd ed. Springer, 2006.
- [Dormand1980] J. R. Dormand, P. J. Prince. A family of embedded Runge-Kutta formulae. *Journal of Computational and Applied Mathematics* 6(1), 19-26, 1980.
- [Ljung1999] L. Ljung. *System Identification: Theory for the User*, 2nd ed. Prentice Hall, 1999.
- [Tobin2017] J. Tobin et al. Domain randomization for transferring deep neural networks from simulation to the real world. IROS, 2017.
- [Zhao2020] W. Zhao, J. P. Queralta, T. Westerlund. Sim-to-real transfer in deep reinforcement learning for robotics: a survey. IEEE Symposium Series on Computational Intelligence, 2020.
