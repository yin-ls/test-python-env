import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_default(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def nm_adaptive(fun, x0):
    result = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="Nelder-Mead",
        options={"adaptive": True},
    )
    return result.x


def nm_loose_budget(fun, x0):
    result = minimize(
        fun,
        np.asarray(x0, dtype=float),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-3, "maxfev": 350},
    )
    return result.x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [nelder_mead_default, nm_adaptive, nm_loose_budget],
        solver_names=["NM default", "NM adaptive", "NM loose budget"],
        feature_name="noisy",
        score_only=True,
        silent=True,
    )
    print("scores =", scores)
