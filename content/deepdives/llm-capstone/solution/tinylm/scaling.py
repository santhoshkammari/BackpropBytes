"""Fit L(N) = E + A * N^-alpha and predict a held-out model size."""
import math


def _least_squares(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def fit_power_law(ns, losses, e_grid=80, a_grid=80):
    """Grid search E, closed-form A and alpha for each E, keep the smallest error."""
    ns, losses = [float(n) for n in ns], [float(v) for v in losses]
    if len(ns) < 3:
        raise ValueError("need at least three points")
    xs = [math.log(n) for n in ns]
    lo = min(losses)
    best = None
    for i in range(e_grid):
        E = lo * 0.999 * i / (e_grid - 1)
        if any(L - E <= 1e-9 for L in losses):
            continue
        slope, intercept = _least_squares(xs, [math.log(L - E) for L in losses])
        if slope >= 0:
            continue
        A, alpha = math.exp(intercept), -slope
        pred = [E + A * n ** -alpha for n in ns]
        sse = sum((p - L) ** 2 for p, L in zip(pred, losses))
        if best is None or sse < best["sse"]:
            best = {"E": E, "A": A, "alpha": alpha, "sse": sse,
                    "rmse": math.sqrt(sse / len(ns))}
    if best is None:
        raise ValueError("no positive-exponent fit")
    return best


def predict(fit, n):
    return fit["E"] + fit["A"] * float(n) ** -fit["alpha"]
