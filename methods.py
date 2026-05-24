"""Core implementations of three constrained optimization methods.

- Interior Point (Barrier) Method
- Exterior Penalty Method  
- Augmented Lagrangian Method (ALM)

All methods return: (x_opt, stats) where stats includes path history.
track_inner=True records every inner-iteration point for fine-grained stepping.
"""

import numpy as np
from scipy.optimize import minimize
from timer_utils import Timer


# ── Interior Point (Barrier) Method ──────────────────────────────────────────

def barrier_method(prob, x0, mu0=1.0, tau=0.4, tol=1e-6,
                   max_outer=30, max_inner=300,
                   track_path=True, track_inner=False):
    """Log-barrier interior point method.

    Requires x0 strictly feasible: all g_i(x0) < 0.

    If track_inner=True, every inner BFGS iterate is recorded,
    producing a much finer path for step-by-step visualisation.
    """
    x = np.array(x0, dtype=float)
    mu = mu0
    m = len(prob["g"])
    path = [x.copy()] if track_path else []
    stats = {"outer_iters": 0, "inner_iters": 0, "time": 0.0,
             "final_obj": None, "final_violation": 0.0, "path": path,
             "converged": False}

    timer = Timer("barrier").start()

    for k in range(max_outer):

        def b_obj(x_):
            val = prob["f"](x_)
            for gi in prob["g"]:
                gv = gi(x_)
                if gv >= -1e-15:
                    return 1e100
                val -= mu * np.log(-gv)
            return val

        def b_grad(x_):
            g = np.array(prob["gf"](x_), dtype=float)
            for i, gi in enumerate(prob["g"]):
                gv = gi(x_)
                g -= mu / gv * np.array(prob["gg"][i](x_))
            return g

        cb = None
        if track_path and track_inner:
            def cb(xk):
                path.append(xk.copy())

        res = minimize(b_obj, x, method="BFGS", jac=b_grad,
                       options={"maxiter": max_inner, "gtol": 1e-12},
                       callback=cb)
        x = res.x
        if track_path and not track_inner:
            path.append(x.copy())
        stats["inner_iters"] += res.nit

        mu *= tau
        stats["outer_iters"] = k + 1
        if mu * m < tol:
            stats["converged"] = True
            break

    stats["time"] = timer.stop()
    stats["final_obj"] = prob["f"](x)
    stats["final_violation"] = max(max(0.0, gi(x)) for gi in prob["g"])
    return np.array(x), stats


# ── Exterior Penalty Method ──────────────────────────────────────────────────

def penalty_method(prob, x0, sigma0=1.0, beta=8.0, tol=1e-6,
                   max_outer=50, max_inner=300,
                   track_path=True, track_inner=False):
    """Quadratic exterior penalty method.  Accepts any x0 (feasible or not).

    If track_inner=True, every inner BFGS iterate is recorded.
    """
    x = np.array(x0, dtype=float)
    sigma = sigma0
    g_list = prob["g"]
    h_list = prob.get("h", [])
    path = [x.copy()] if track_path else []
    stats = {"outer_iters": 0, "inner_iters": 0, "time": 0.0,
             "final_obj": None, "final_violation": 0.0, "path": path,
             "converged": False, "sigma_history": [sigma]}

    timer = Timer("penalty").start()

    for k in range(max_outer):

        def p_obj(x_):
            val = prob["f"](x_)
            for gi in g_list:
                val += sigma * max(0.0, gi(x_)) ** 2
            for hj in h_list:
                val += sigma * hj(x_) ** 2
            return val

        def p_grad(x_):
            g = np.array(prob["gf"](x_), dtype=float)
            for i, gi in enumerate(g_list):
                gv = gi(x_)
                if gv > 0:
                    gg_i = prob.get("gg", None)
                    if gg_i:
                        g += 2 * sigma * gv * np.array(gg_i[i](x_))
            for j, hj in enumerate(h_list):
                gh_j = prob.get("gh", None)
                if gh_j:
                    g += 2 * sigma * hj(x_) * np.array(gh_j[j](x_))
            return g

        cb = None
        if track_path and track_inner:
            def cb(xk):
                path.append(xk.copy())

        res = minimize(p_obj, x, method="BFGS", jac=p_grad,
                       options={"maxiter": max_inner, "gtol": 1e-12},
                       callback=cb)
        x = res.x
        if track_path and not track_inner:
            path.append(x.copy())
        stats["inner_iters"] += res.nit

        max_viol = 0.0
        for gi in g_list:
            max_viol = max(max_viol, max(0.0, gi(x)))
        for hj in h_list:
            max_viol = max(max_viol, abs(hj(x)))

        stats["outer_iters"] = k + 1
        stats["sigma_history"].append(sigma)

        if max_viol < tol:
            stats["converged"] = True
            break
        sigma *= beta

    stats["time"] = timer.stop()
    stats["final_obj"] = prob["f"](x)
    stats["final_violation"] = max(max(0.0, gi(x)) for gi in g_list)
    return np.array(x), stats


# ── Augmented Lagrangian Method ──────────────────────────────────────────────

def alm_method(prob, x0, sigma0=1.0, beta=6.0, tol=1e-6,
               max_outer=40, max_inner=300,
               track_path=True, track_inner=False):
    """Augmented Lagrangian / multiplier penalty method.  Accepts any x0.

    If track_inner=True, every inner BFGS iterate is recorded.
    """
    x = np.array(x0, dtype=float)
    sigma = sigma0
    g_list = prob["g"]
    h_list = prob.get("h", [])
    mg = len(g_list)
    mh = len(h_list)
    lam = np.zeros(mg)
    nu = np.zeros(mh)
    path = [x.copy()] if track_path else []
    stats = {"outer_iters": 0, "inner_iters": 0, "time": 0.0,
             "final_obj": None, "final_violation": 0.0, "path": path,
             "converged": False, "sigma_history": [sigma]}

    timer = Timer("alm").start()
    prev_viol = float("inf")

    for k in range(max_outer):

        def alm_obj(x_):
            val = prob["f"](x_)
            for i, gi in enumerate(g_list):
                gv = gi(x_)
                val += lam[i] * gv + 0.5 * sigma * max(0.0, gv) ** 2
            for j, hj in enumerate(h_list):
                val += nu[j] * hj(x_) + 0.5 * sigma * hj(x_) ** 2
            return val

        def alm_grad(x_):
            g = np.array(prob["gf"](x_), dtype=float)
            for i, gi in enumerate(g_list):
                gv = gi(x_)
                gg_i = prob.get("gg", None)
                if gg_i is not None:
                    g += lam[i] * np.array(gg_i[i](x_))
                    if gv > 0:
                        g += sigma * gv * np.array(gg_i[i](x_))
            for j, hj in enumerate(h_list):
                gh_j = prob.get("gh", None)
                if gh_j is not None:
                    g += nu[j] * np.array(gh_j[j](x_))
                    g += sigma * hj(x_) * np.array(gh_j[j](x_))
            return g

        cb = None
        if track_path and track_inner:
            def cb(xk):
                path.append(xk.copy())

        res = minimize(alm_obj, x, method="BFGS", jac=alm_grad,
                       options={"maxiter": max_inner, "gtol": 1e-12},
                       callback=cb)
        x = res.x
        if track_path and not track_inner:
            path.append(x.copy())
        stats["inner_iters"] += res.nit

        for i in range(mg):
            lam[i] = max(0.0, lam[i] + sigma * g_list[i](x))
        for j in range(mh):
            nu[j] = nu[j] + sigma * h_list[j](x)

        max_viol = 0.0
        for gi in g_list:
            max_viol = max(max_viol, max(0.0, gi(x)))
        for hj in h_list:
            max_viol = max(max_viol, abs(hj(x)))

        stats["outer_iters"] = k + 1
        stats["sigma_history"].append(sigma)

        if max_viol < tol:
            stats["converged"] = True
            break

        if max_viol > 0.25 * prev_viol:
            sigma *= beta
        prev_viol = max_viol

    stats["time"] = timer.stop()
    stats["final_obj"] = prob["f"](x)
    stats["final_violation"] = max(max(0.0, gi(x)) for gi in g_list)
    return np.array(x), stats


# ── Phase I: find a strictly feasible point (for interior-point warm-start) ──

def find_feasible_point(prob, x0, max_iter=200):
    """Find a point strictly satisfying g_i(x) < 0 via slack minimisation.

    Returns (feasible_point, iters, path) where path tracks every iterate.
    """
    g_list = prob["g"]
    n = len(x0)

    def slack_obj(x_):
        s = 0.0
        for gi in g_list:
            s += max(0.0, gi(x_) + 1e-4) ** 2
        return s

    path = [np.array(x0, dtype=float).copy()]

    def cb(xk):
        path.append(xk.copy())

    res = minimize(slack_obj, np.array(x0, dtype=float),
                   method="BFGS", options={"maxiter": max_iter, "gtol": 1e-10},
                   callback=cb)
    feas = res.x
    if any(gi(feas) >= 0 for gi in g_list):
        for _ in range(5):
            xr = np.random.randn(n) * 0.5
            p2 = [xr.copy()]
            res2 = minimize(slack_obj, xr, method="BFGS",
                            options={"maxiter": max_iter * 2, "gtol": 1e-10},
                            callback=lambda xk: p2.append(xk.copy()))
            feas2 = res2.x
            if all(gi(feas2) < 0 for gi in g_list):
                return feas2, res2.nit, p2
        return feas, res.nit, path
    return feas, res.nit, path
