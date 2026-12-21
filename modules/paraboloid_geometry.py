"""Coordinates and derivatives of X(u,v)=(u+v,u-v,s(u²+v²)).

Here s is ``height_scale``. The Cartesian equation is z=s(x²+y²)/2.
X_u=(1,1,2su), X_v=(1,−1,2sv); their cross product never vanishes.
"""

import numpy as np


def paraboloid_points(u, v, height_scale=1.0):
    """Evaluate X(u,v) with broadcastable parameter arrays."""
    u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    return np.stack((u + v, u - v, height_scale * (u**2 + v**2)), axis=-1)


def paraboloid_partials(u, v, height_scale=1.0):
    """Return the two partial derivatives X_u and X_v in Cartesian coordinates."""
    u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    one = np.ones_like(u)
    x_u = np.stack((one, one, 2.0 * height_scale * u), axis=-1)
    x_v = np.stack((one, -one, 2.0 * height_scale * v), axis=-1)
    return x_u, x_v


def circular_rim(phi, parameter_radius, height_scale=1.0):
    """Evaluate the rim u²+v²=parameter_radius² in Cartesian polar angle phi."""
    phi = np.asarray(phi, dtype=float)
    radius = np.sqrt(2.0) * parameter_radius
    return np.stack((radius * np.cos(phi), radius * np.sin(phi),
                     np.full_like(phi, height_scale * parameter_radius**2)), axis=-1)
