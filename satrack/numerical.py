"""A numerical (Cowell) orbit propagator with a choice of force models, used to check what
SGP4's analytical theory captures.

Forces: point-mass Earth, the zonal harmonics J2, J3, J4 (WGS-72 values, as in SGP4), and the
Sun and Moon as point masses with low-precision ephemerides (Montenbruck & Gill, "Satellite
Orbits", section 3.3: about 0.1 degrees for the Moon, 0.01 for the Sun). No drag.
Integration is by scipy's 8th-order Dormand-Prince method at tight tolerance.
"""

from math import cos, radians, sin

import numpy as np
from scipy.integrate import solve_ivp

from .constants import J2, J3, J4, MU, RADIUS_KM

MU_SUN = 1.32712440018e11  # km^3/s^2
MU_MOON = 4902.800
ARCSEC = radians(1.0 / 3600.0)


def _ecliptic_to_equatorial(lon, lat, dist, T):
    eps = radians(23.43929111 - 0.0130042 * T)
    x = dist * cos(lat) * cos(lon)
    y = dist * cos(lat) * sin(lon)
    z = dist * sin(lat)
    return np.array([x, cos(eps) * y - sin(eps) * z, sin(eps) * y + cos(eps) * z])


def sun_position(jd):
    """Geocentric Sun position (km), equator and equinox of date."""
    T = (jd - 2451545.0) / 36525.0
    M = radians(357.5256 + 35999.049 * T)
    lon = radians(282.9400) + M + (6892.0 * sin(M) + 72.0 * sin(2 * M)) * ARCSEC + radians(1.3972 * T)
    r = (149.619 - 2.499 * cos(M) - 0.021 * cos(2 * M)) * 1e6
    return _ecliptic_to_equatorial(lon, 0.0, r, T)


def moon_position(jd):
    """Geocentric Moon position (km), equator and equinox of date."""
    T = (jd - 2451545.0) / 36525.0
    L0 = radians(218.31617 + 481267.88088 * T + 1.3972 * T)
    l = radians(134.96292 + 477198.86753 * T)
    lp = radians(357.52543 + 35999.04944 * T)
    F = radians(93.27283 + 483202.01873 * T)
    D = radians(297.85027 + 445267.11135 * T)
    dL = (22640 * sin(l) - 4586 * sin(l - 2 * D) + 2370 * sin(2 * D) + 769 * sin(2 * l) - 668 * sin(lp)
          - 412 * sin(2 * F) - 212 * sin(2 * l - 2 * D) - 206 * sin(l + lp - 2 * D) + 192 * sin(l + 2 * D)
          - 165 * sin(lp - 2 * D) + 148 * sin(l - lp) - 125 * sin(D) - 110 * sin(l + lp) - 55 * sin(2 * F - 2 * D))
    lon = L0 + dL * ARCSEC
    lat = (18520 * sin(F + lon - L0 + (412 * sin(2 * F) + 541 * sin(lp)) * ARCSEC) - 526 * sin(F - 2 * D)
           + 44 * sin(l + F - 2 * D) - 31 * sin(-l + F - 2 * D) - 25 * sin(-2 * l + F) - 23 * sin(lp + F - 2 * D)
           + 21 * sin(-l + F) + 11 * sin(-lp + F - 2 * D)) * ARCSEC
    r = (385000 - 20905 * cos(l) - 3699 * cos(2 * D - l) - 2956 * cos(2 * D) - 570 * cos(2 * l)
         + 246 * cos(2 * l - 2 * D) - 205 * cos(lp - 2 * D) - 171 * cos(l + 2 * D) - 152 * cos(l + lp - 2 * D))
    return _ecliptic_to_equatorial(lon, lat, r, T)


def zonal_acceleration(r, n_max=4):
    """Gravitational acceleration (km/s^2) of an Earth with zonal harmonics up to J_n_max."""
    x, y, z = r
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    a = -MU * np.asarray(r) / (rn * r2)
    if n_max < 2:
        return a
    zr2 = z * z / r2
    k = -1.5 * J2 * MU * RADIUS_KM ** 2 / rn ** 5
    a = a + k * np.array([x * (1 - 5 * zr2), y * (1 - 5 * zr2), z * (3 - 5 * zr2)])
    if n_max < 3:
        return a
    k = -2.5 * J3 * MU * RADIUS_KM ** 3 / rn ** 7
    a = a + k * np.array([x * (3 * z - 7 * z ** 3 / r2), y * (3 * z - 7 * z ** 3 / r2),
                          6 * z * z - 7 * z ** 4 / r2 - 0.6 * r2])
    if n_max < 4:
        return a
    k = 1.875 * J4 * MU * RADIUS_KM ** 4 / rn ** 7
    a = a + k * np.array([x * (1 - 14 * zr2 + 21 * zr2 * zr2), y * (1 - 14 * zr2 + 21 * zr2 * zr2),
                          z * (5 - 70 / 3 * zr2 + 21 * zr2 * zr2)])
    return a


def third_body(r, s, mu):
    """Perturbing acceleration of a body of gravitational parameter mu at s (direct + indirect)."""
    d = s - r
    return mu * (d / np.linalg.norm(d) ** 3 - s / np.linalg.norm(s) ** 3)


MODELS = {
    "two-body": dict(n_max=0, sun_moon=False),
    "J2": dict(n_max=2, sun_moon=False),
    "J2-J4": dict(n_max=4, sun_moon=False),
    "J2-J4 + Sun + Moon": dict(n_max=4, sun_moon=True),
}


def propagate(r0, v0, jd0, minutes, model="J2-J4 + Sun + Moon", rtol=1e-11):
    """Integrate from (r0, v0) at jd0; returns positions (km) at the given minutes after jd0."""
    opts = MODELS[model]
    minutes = np.asarray(minutes, dtype=float)

    def rhs(t, y):
        r = y[:3]
        a = zonal_acceleration(r, opts["n_max"])
        if opts["sun_moon"]:
            jd = jd0 + t / 86400.0
            a = a + third_body(r, sun_position(jd), MU_SUN) + third_body(r, moon_position(jd), MU_MOON)
        return np.concatenate([y[3:], a])

    sol = solve_ivp(rhs, (0.0, minutes.max() * 60.0), np.concatenate([r0, v0]), method="DOP853",
                    t_eval=minutes * 60.0, rtol=rtol, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:3].T
