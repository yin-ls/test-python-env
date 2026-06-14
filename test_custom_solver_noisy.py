import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def custom_solver(fun, x0):
    """A simple BFGS-based solver with the same OptiProfiler interface."""
    x0 = np.asarray(x0, dtype=float)
    result = minimize(
        fun,
        x0,
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 1000},
    )

    if np.all(np.isfinite(result.x)):
        return result.x
    return x0


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead_solver, custom_solver],
        solver_names=["SciPy Nelder-Mead", "Custom BFGS"],
        feature_name="noisy",
    )
    print("scores =", scores)
