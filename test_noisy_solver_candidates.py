import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def nelder_mead_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def powell_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="Powell")
    return result.x


def cobyla_solver(fun, x0):
    result = minimize(fun, np.asarray(x0, dtype=float), method="COBYLA")
    return result.x


def median_value(fun, x, samples=5):
    values = []
    for _ in range(samples):
        value = float(fun(x))
        if np.isfinite(value):
            values.append(value)
    if not values:
        return np.inf
    return float(np.median(values))


def noisy_pattern_solver(fun, x0):
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim == 0:
        x = x.reshape(1)

    scale = max(1.0, float(np.linalg.norm(x, ord=np.inf)))
    step = 0.5 * scale
    best = median_value(fun, x, samples=3)

    for _ in range(24):
        improved = False
        for i in range(x.size):
            for direction in (-1.0, 1.0):
                candidate = x.copy()
                candidate[i] += direction * step
                value = median_value(fun, candidate, samples=3)
                if value < best:
                    x = candidate
                    best = value
                    improved = True

        if not improved:
            step *= 0.5
        if step < 1e-5 * scale:
            break

    return x


def powell_then_pattern_solver(fun, x0):
    x0 = np.asarray(x0, dtype=float)
    first = minimize(
        fun,
        x0,
        method="Powell",
        options={"maxiter": 80, "maxfev": 800, "xtol": 1e-3, "ftol": 1e-3},
    )
    x = first.x if np.all(np.isfinite(first.x)) else x0
    pattern_x = noisy_pattern_solver(fun, x)
    return pattern_x


if __name__ == "__main__":
    scores, *_ = benchmark(
        [
            nelder_mead_solver,
            powell_solver,
            cobyla_solver,
            noisy_pattern_solver,
            powell_then_pattern_solver,
        ],
        solver_names=[
            "Nelder-Mead",
            "Powell",
            "COBYLA",
            "Noisy Pattern",
            "Powell + Pattern",
        ],
        feature_name="noisy",
        score_only=True,
        silent=True,
    )
    print("scores =", scores)
