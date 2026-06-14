import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def custom_noisy_solver(fun, x0):
    """Adaptive simplex solver tuned for noisy low-dimensional problems."""
    result = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="Nelder-Mead",
        options={"adaptive": True},
    )
    return result.x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead_solver, custom_noisy_solver],
        solver_names=["SciPy Nelder-Mead", "Custom Adaptive Simplex"],
        feature_name="noisy",
    )
    print("scores =", scores)
