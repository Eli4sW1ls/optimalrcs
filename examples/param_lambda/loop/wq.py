"""Wolfe-Quapp (WQ) model system of Breebaart et al. 2025 (AIMMD-TIS), as overdamped Langevin (Euler-Maruyama, ASE
OverdampedLangevin) at their settings: kT 1, Delta G 10 kT, dt 0.05, gamma 2.5, m 1.

    U(x) = Delta G / 5 (x0^4 + x1^4 - 2 x0^2 - 4 x1^2 + x0 x1 + 0.3 x0 + 0.1 x1) + sum_j omega_j^2 x_j^2 / 2  (j >= 2)

The paper ran OpenPathSampling's (underdamped) BAOAB; here the dynamics are overdamped (Euler-Maruyama), so the
committor depends on (x0, x1) only (the harmonic dimensions are uncoupled) and the exact committor of the simulated
chain is a 2D grid solve (loop/exact_wq.py). Note mu = dt / (m gamma) = 0.02: the stiffest harmonic dimension
(omega 9.85, k 97) has mu k = 1.94, just inside the Euler-Maruyama stability limit 2; its stationary variance is
kT / (k (1 - mu k / 2)), 33x the Boltzmann value. It does not couple to the committor.

Stationary points of the WQ plane (kT units): minima A (-1.174, 1.477) -13.53, B (1.124, -1.485) -12.74, an
intermediate minimum (-0.822, -1.367) -8.27; saddles (-1.022, -0.116) -2.50 (channel 1: x1 first, then over the small
saddle (-0.303, -1.401) -7.96 into B) and (0.941, 0.131) -1.27 (channel 2: x0 first).

States: circles of radius 0.25 around (-1.15, 1.5) (A) and (1.15, -1.5) (B). The state CV
    s = (d_A - r) / (d_A + d_B - 2 r)
is <= 0 exactly in A, >= 1 exactly in B, continuous, and between 0 and 1 elsewhere (the loop's states are
s <= lambda_A = 0 and s >= lambda_B = 1).
"""
import numpy as np

DG, KT = 10.0, 1.0
C = DG / 5.0
OMEGA = np.array([0.00, 0.00, 1.00, 1.50, 7.57, 4.29, 3.81, 6.41, 7.76, 5.38, 9.85, 7.48, 5.85, 5.14, 4.75, 7.83,
                  5.51, 2.48, 5.18, 7.90, 3.46, 3.40])
CA, CB, R = np.array([-1.15, 1.5]), np.array([1.15, -1.5]), 0.25


def potential2(x0, x1, xp=np):
    return C * (x0 ** 4 + x1 ** 4 - 2 * x0 ** 2 - 4 * x1 ** 2 + x0 * x1 + 0.3 * x0 + 0.1 * x1)


def force2(x0, x1, xp=np):
    return (-C * (4 * x0 ** 3 - 4 * x0 + x1 + 0.3), -C * (4 * x1 ** 3 - 8 * x1 + x0 + 0.1))


def potential_force(x):
    """U and -grad U of the flat coordinate vector x (length 2 or 22)."""
    x = np.asarray(x, float)
    f = np.zeros_like(x)
    u = float(potential2(x[0], x[1]))
    f[0], f[1] = force2(x[0], x[1])
    k = OMEGA[2:len(x)] ** 2
    u += float(0.5 * np.sum(k * x[2:] ** 2))
    f[2:] = -k * x[2:]
    return u, f


def state_cv(x0, x1, xp=np):
    da = xp.hypot(x0 - CA[0], x1 - CA[1])
    db = xp.hypot(x0 - CB[0], x1 - CB[1])
    return (da - R) / (da + db - 2 * R)


def in_a(x0, x1, xp=np):
    return xp.hypot(x0 - CA[0], x1 - CA[1]) <= R


def in_b(x0, x1, xp=np):
    return xp.hypot(x0 - CB[0], x1 - CB[1]) <= R


try:
    from infretis.classes.orderparameter import OrderParameter as _Base
except ImportError:                                   # pragma: no cover
    class _Base:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity


class WQState(_Base):
    """infretis CV source: the state CV s of the particles' first two flat coordinates (x0, x1)."""

    def __init__(self, **kwargs):
        super().__init__(description='Wolfe-Quapp state CV s = (d_A - r)/(d_A + d_B - 2r)', velocity=False)

    def calculate(self, system):
        p = np.asarray(system.pos, float).ravel()
        return [float(state_cv(p[0], p[1]))]
