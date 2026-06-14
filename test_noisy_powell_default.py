import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def powell_default_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Powell")
    return result.x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead_solver, powell_default_solver],
        solver_names=["Nelder-Mead", "Powell default"],
        feature_name="noisy",
        score_only=True,
        silent=True,
    )
    print("scores =", scores)
