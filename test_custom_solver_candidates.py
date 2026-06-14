import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def bfgs_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="BFGS")
    return result.x


def lbfgsb_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="L-BFGS-B")
    return result.x


def powell_then_bfgs(fun, x0):
    x0 = np.asarray(x0, dtype=float)
    first = minimize(
        fun,
        x0,
        method="Powell",
        options={"maxiter": 300, "maxfev": 3000, "xtol": 1e-6, "ftol": 1e-9},
    )
    second = minimize(
        fun,
        first.x,
        method="BFGS",
        options={"maxiter": 300, "gtol": 1e-6},
    )
    return second.x if second.fun <= first.fun else first.x


def nm_then_bfgs(fun, x0):
    x0 = np.asarray(x0, dtype=float)
    first = minimize(
        fun,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 300, "maxfev": 3000, "xatol": 1e-7, "fatol": 1e-9},
    )
    second = minimize(
        fun,
        first.x,
        method="BFGS",
        options={"maxiter": 300, "gtol": 1e-6},
    )
    return second.x if second.fun <= first.fun else first.x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead, bfgs_solver, lbfgsb_solver, powell_then_bfgs, nm_then_bfgs],
        score_only=True,
        silent=True,
    )
    print("scores =", scores)
