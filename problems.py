"""Problem definitions for the six demonstration scenarios.

Each problem dict has keys:
    f, gf        – objective and its gradient
    g, gg        – inequality constraints g_i(x)<=0 and their gradients
    h, gh        – equality constraints and their gradients (optional)
    x0_feasible  – strictly feasible starting point (for interior point)
    x0_infeasible – infeasible starting point (for penalty / ALM)
    x_opt        – known optimal solution (or None)
    f_opt        – optimal value (or None)
    bounds       – (xmin, xmax) for 2-D plotting
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  Problem 1: 2-D Path Visualisation (replaces original 4.1)
#  ──────────────────────────────────────────────────────────
#  min  (x1-2.5)^2 + 2*(x2-1.5)^2
#  s.t. x1^2 + x2^2 <= 4     (circle radius 2)
#       x1 >= 0,  x2 >= 0
#
#  Unconstrained min at (2.5, 1.5) — well outside the circle.
#  Constrained min on the circle boundary.
#  The anisotropic objective (coeff 2 on x2) curves the path.
# ═══════════════════════════════════════════════════════════════════════════════

def _p1_f(x):
    x1, x2 = x[0], x[1]
    return (x1 - 2.5) ** 2 + 2.0 * (x2 - 1.5) ** 2

def _p1_gf(x):
    x1, x2 = x[0], x[1]
    return np.array([2 * (x1 - 2.5), 4.0 * (x2 - 1.5)])

# Inequalities: g1(x)=x1^2+x2^2-4<=0, g2=-x1<=0, g3=-x2<=0
_p1_g = [
    lambda x: x[0] ** 2 + x[1] ** 2 - 4.0,
    lambda x: -x[0],
    lambda x: -x[1],
]
_p1_gg = [
    lambda x: np.array([2 * x[0], 2 * x[1]]),
    lambda x: np.array([-1.0, 0.0]),
    lambda x: np.array([0.0, -1.0]),
]

# Known optimum on circle boundary (solved via KKT):
#   KKT: 2(x1-2.5)+2λx1=0, 4(x2-1.5)+2λx2=0, x1²+x2²=4
#   → x1=2.5/(1+λ), x2=3/(2+λ), λ≈0.546754
_p1_xopt = np.array([1.61628792, 1.17797002])

PROBLEM_1 = {
    "f": _p1_f,
    "gf": _p1_gf,
    "g": _p1_g,
    "gg": _p1_gg,
    "h": [],
    "gh": [],
    "x0_feasible": np.array([0.4, 0.3]),
    "x0_infeasible": np.array([2.5, 1.5]),
    "x_opt": _p1_xopt,
    "f_opt": _p1_f(_p1_xopt),
    "bounds": (-0.5, 3.5),
    "name": "2-D Path Visualisation",
    "description": "min (x₁-2.5)²+2(x₂-1.5)²  s.t. x₁²+x₂²≤4, x₁≥0, x₂≥0",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Problem 2: Boundary Optimum (based on 4.2)
#  ────────────────────────────────────────────────────────
#  min  -x1 - 2*x2
#  s.t. x1^2 + x2^2 <= 1,  x1 >= 0, x2 >= 0
#
#  Unconstrained min at (+inf, +inf), so the constraints are active.
#  Constrained optimum on boundary of unit circle, first quadrant.
#  ═══════════════════════════════════════════════════════════════════════════════

def _p2_f(x):
    return -x[0] - 2.0 * x[1]

def _p2_gf(x):
    return np.array([-1.0, -2.0])

_p2_g = [
    lambda x: x[0] ** 2 + x[1] ** 2 - 1.0,
    lambda x: -x[0],
    lambda x: -x[1],
]
_p2_gg = [
    lambda x: np.array([2 * x[0], 2 * x[1]]),
    lambda x: np.array([-1.0, 0.0]),
    lambda x: np.array([0.0, -1.0]),
]

# KKT: optimal direction (1,2), scaled to unit circle
_p2_dir = np.array([1.0, 2.0])
_p2_dir_n = _p2_dir / np.linalg.norm(_p2_dir)
_p2_xopt = _p2_dir_n  # (0.4472, 0.8944)

PROBLEM_2 = {
    "f": _p2_f,
    "gf": _p2_gf,
    "g": _p2_g,
    "gg": _p2_gg,
    "h": [],
    "gh": [],
    "x0_feasible": np.array([0.2, 0.2]),
    "x0_infeasible": np.array([2.0, 3.0]),
    "x_opt": _p2_xopt,
    "f_opt": _p2_f(_p2_xopt),
    "bounds": (-0.5, 3.5),
    "name": "Boundary Optimum",
    "description": "min -x₁-2x₂  s.t. x₁²+x₂²≤1, x₁≥0, x₂≥0",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Problem 4: Strongly Nonlinear Constraints (based on 4.4)
#  ────────────────────────────────────────────────────────
#  min  (x1-1)^2 + (x2-1)^2
#  s.t. exp(x1) + x2^3 <= e + 1     (~3.718+1 from x1=1, x2=1)
#       sin(x1*pi/2) + cos(x2*pi/2) <= 1
#       x1 >= 0, x2 >= 0
#
#  The constraints are highly nonlinear.
# ═══════════════════════════════════════════════════════════════════════════════

def _p4_f(x):
    return (x[0] - 1.0) ** 2 + (x[1] - 1.0) ** 2

def _p4_gf(x):
    return np.array([2 * (x[0] - 1.0), 2 * (x[1] - 1.0)])

import math as _math

_p4_g = [
    lambda x: _math.exp(x[0]) + x[1] ** 3 - (_math.exp(1.0) + 1.0),
    lambda x: _math.sin(x[0] * _math.pi / 2) + _math.cos(x[1] * _math.pi / 2) - 1.0,
    lambda x: -x[0],
    lambda x: -x[1],
]
_p4_gg = [
    lambda x: np.array([_math.exp(x[0]), 3 * x[1] ** 2]),
    lambda x: np.array([_math.pi / 2 * _math.cos(x[0] * _math.pi / 2),
                         -_math.pi / 2 * _math.sin(x[1] * _math.pi / 2)]),
    lambda x: np.array([-1.0, 0.0]),
    lambda x: np.array([0.0, -1.0]),
]

# (1, 1) is feasible (g1=0, g2≈sin(π/2)+cos(π/2)-1=0, x1,x2≥0) and optimal
_p4_xopt = np.array([1.0, 1.0])

PROBLEM_4 = {
    "f": _p4_f,
    "gf": _p4_gf,
    "g": _p4_g,
    "gg": _p4_gg,
    "h": [],
    "gh": [],
    "x0_feasible": np.array([0.1, 1.0]),
    "x0_infeasible": np.array([2.0, 2.0]),
    "x_opt": _p4_xopt,
    "f_opt": _p4_f(_p4_xopt),
    "bounds": (-0.5, 3.0),
    "name": "Strongly Nonlinear Constraints",
    "description": "min (x₁-1)²+(x₂-1)²  s.t. eˣ¹+x₂³≤e+1, sin(πx₁/2)+cos(πx₂/2)≤1, x≥0",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Problem 5: Infeasible Start (based on 4.5)
#  ────────────────────────────────────────────────────────
#  Same as Problem 1, but we compare different starting points.
# ═══════════════════════════════════════════════════════════════════════════════

PROBLEM_5 = PROBLEM_1  # same underlying problem

# Pre-defined infeasible starts of varying severity
INFEASIBLE_STARTS = [
    ("轻-边界外附近", np.array([2.0, 1.0])),
    ("中-明显不可行", np.array([2.5, 1.5])),
    ("重-严重不可行", np.array([3.0, 3.0])),
]


# ═══════════════════════════════════════════════════════════════════════════════
#  Random problem generators (for batch tests)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_random_qp(n=10, m=80, seed=None):
    """Generate a random convex QP:

        min  ½ xᵀQ x + cᵀx
        s.t. A x ≤ b

    Returns a problem dict compatible with methods.py, plus the QP data.
    """
    rng = np.random.RandomState(seed)

    # positive-definite Q
    R = rng.randn(n, n) * 0.5
    Q = R.T @ R + 0.5 * np.eye(n)
    c = rng.randn(n)

    # random linear constraints; make them feasible by picking x0 inside
    x0_feas = rng.randn(n) * 0.3
    A = rng.randn(m, n)
    slack = np.abs(rng.randn(m)) + 1.0
    b = A @ x0_feas + slack  # x0_feas is strictly feasible

    def f(x_):
        return 0.5 * x_.T @ Q @ x_ + c.T @ x_

    def gf(x_):
        return Q @ x_ + c

    g_list = []
    gg_list = []

    for i in range(m):
        ai = A[i]
        bi = b[i]
        g_list.append(lambda x_, i=i: float(A[i] @ x_ - b[i]))
        gg_list.append(lambda x_, i=i: A[i].copy())

    prob = {
        "f": f,
        "gf": gf,
        "g": g_list,
        "gg": gg_list,
        "h": [],
        "gh": [],
        "x0_feasible": x0_feas.copy(),
        "x0_infeasible": rng.randn(n) * 3.0,
        "x_opt": None,
        "f_opt": None,
        "bounds": None,
        "name": "Random QP",
    }
    return prob


def generate_random_qp_batch(n_problems, n=10, m=80, seed=42):
    """Generate a batch of random convex QP problems."""
    rng = np.random.RandomState(seed)
    problems = []
    for i in range(n_problems):
        problems.append(generate_random_qp(n=n, m=m, seed=rng.randint(0, 2 ** 31)))
    return problems


def generate_illcond_qp(n=10, m=30, cond_num=1e6, seed=None):
    """Generate a QP with ill-conditioned constraint matrix."""
    rng = np.random.RandomState(seed)

    # well-conditioned Q
    R = rng.randn(n, n) * 0.5
    Q = R.T @ R + 0.1 * np.eye(n)
    c = rng.randn(n)

    # ill-conditioned constraint matrix via SVD
    U, _, Vt = np.linalg.svd(rng.randn(m, n), full_matrices=False)
    s = np.logspace(0, np.log10(cond_num), min(m, n))
    A = U[:, :min(m, n)] @ np.diag(s) @ Vt
    # Random rotation to make it less trivial
    Rot = np.linalg.qr(rng.randn(n, n))[0]
    A = A @ Rot.T

    x0_feas = rng.randn(n) * 0.2
    slack = np.abs(rng.randn(m)) + 0.5
    b = A @ x0_feas + slack

    def f(x_):
        return 0.5 * x_.T @ Q @ x_ + c.T @ x_

    def gf(x_):
        return Q @ x_ + c

    g_list = []
    gg_list = []
    for i in range(m):
        ai = A[i]
        g_list.append(lambda x_, i=i: float(A[i] @ x_ - b[i]))
        gg_list.append(lambda x_, i=i: A[i].copy())

    prob = {
        "f": f,
        "gf": gf,
        "g": g_list,
        "gg": gg_list,
        "h": [],
        "gh": [],
        "x0_feasible": x0_feas.copy(),
        "x0_infeasible": rng.randn(n) * 5.0,
        "x_opt": None,
        "f_opt": None,
        "bounds": None,
        "name": f"Ill-Conditioned QP (κ≈{cond_num:.0e})",
        "cond_A": cond_num,
    }
    return prob


def generate_illcond_batch(n_problems, n=10, m=30, seed=42):
    """Generate problems with log-spaced condition numbers."""
    rng = np.random.RandomState(seed)
    conds = np.logspace(1, 8, n_problems)
    problems = []
    for i, cnd in enumerate(conds):
        problems.append(generate_illcond_qp(
            n=n, m=m, cond_num=float(cnd),
            seed=rng.randint(0, 2 ** 31)))
    return problems
