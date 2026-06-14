import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def powell_solver(fun, x0):
    result = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="Powell",
        options={"maxiter": 1000, "maxfev": 10000, "xtol": 1e-6, "ftol": 1e-6},
    )
    return result.x


def cobyla_solver(fun, x0):
    result = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="COBYLA",
        options={"maxiter": 1000, "rhobeg": 1.0, "tol": 1e-5},
    )
    return result.x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead_solver, powell_solver, cobyla_solver],
        solver_names=["Nelder-Mead", "Powell", "COBYLA"],
        feature_name="noisy",
        score_only=True,
        silent=True,
    )
    print("scores =", scores)
