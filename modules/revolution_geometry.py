"""Shared coordinates and profile interpolation for surfaces of revolution.

Rotating (g(u), h(u), 0) about the x-axis gives
x(u, v) = (g(u), h(u) cos(v), h(u) sin(v)).
All functions accept NumPy arrays and have no visualization side effects.
"""

import numpy as np


def revolution_coordinates(g_u, h_u, v):
    """Return coordinates with shape (..., 3), broadcasting g(u), h(u), v."""
    g_u, h_u, v = np.broadcast_arrays(g_u, h_u, v)
    return np.stack((g_u, h_u * np.cos(v), h_u * np.sin(v)), axis=-1)


def cubic_hermite_profile(u, knots, radii, slopes):
    """Evaluate a C1 piecewise cubic Hermite radius r(u).

    On an interval of length d, with local coordinate t = (u - u_i) / d,
    r(u) = H00(t) r_i + H10(t) d r'_i
         + H01(t) r_(i+1) + H11(t) d r'_(i+1),
    where H00 = 2t^3 - 3t^2 + 1, H10 = t^3 - 2t^2 + t,
    H01 = -2t^3 + 3t^2 and H11 = t^3 - t^2.
    Outside the knots, extend the nearest endpoint interval polynomial.
    """
    knots = np.asarray(knots, dtype=float)
    radii = np.asarray(radii, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    if knots.ndim != 1 or len(knots) < 2:
        raise ValueError("knots must be a one-dimensional array with at least two values")
    if radii.shape != knots.shape or slopes.shape != knots.shape:
        raise ValueError("knots, radii, and slopes must have the same shape")
    if not np.all(np.diff(knots) > 0):
        raise ValueError("knots must be strictly increasing")

    u = np.asarray(u, dtype=float)
    i = np.clip(np.searchsorted(knots, u, side="right") - 1, 0, len(knots) - 2)
    d = knots[i + 1] - knots[i]
    t = (u - knots[i]) / d
    return (
        (2 * t**3 - 3 * t**2 + 1) * radii[i]
        + (t**3 - 2 * t**2 + t) * d * slopes[i]
        + (-2 * t**3 + 3 * t**2) * radii[i + 1]
        + (t**3 - t**2) * d * slopes[i + 1]
    )


def parallel_angle_halves(view, samples=300):
    """Return front/rear parallel angles for a viewing direction in the yz-plane."""
    phase = np.arctan2(view[2], view[1])
    return (
        np.linspace(phase - np.pi / 2, phase + np.pi / 2, samples),
        np.linspace(phase + np.pi / 2, phase + 3 * np.pi / 2, samples),
    )
