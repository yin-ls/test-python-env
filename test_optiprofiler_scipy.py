import argparse

import numpy as np
from optiprofiler import benchmark
from scipy.optimize import minimize


def solver1(fun, x0):
    """SciPy Nelder-Mead solver wrapper for OptiProfiler."""
    result = minimize(fun, np.asarray(x0, dtype=float), method="Nelder-Mead")
    return result.x


def solver2(fun, x0):
    """SciPy Powell solver wrapper for OptiProfiler."""
    result = minimize(fun, np.asarray(x0, dtype=float), method="Powell")
    return result.x


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark SciPy Nelder-Mead and Powell with OptiProfiler."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller benchmark for a fast smoke test.",
    )
    args = parser.parse_args()

    if args.quick:
        scores, *_ = benchmark(
            [solver1, solver2],
            solver_names=["SciPy Nelder-Mead", "SciPy Powell"],
            maxdim=1,
            score_only=True,
            silent=True,
            n_jobs=1,
        )
    else:
        scores, *_ = benchmark([solver1, solver2])

    print("scores =", scores)


if __name__ == "__main__":
    main()
