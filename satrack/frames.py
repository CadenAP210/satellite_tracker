"""Coordinate frames: TEME -> Earth-fixed -> geodetic and an observer's sky.

TEME (the frame SGP4 works in) differs from the Earth-fixed frame by Earth's rotation, given by
Greenwich mean sidereal time. Polar motion (a few metres) and the equation of the equinoxes
(under 1.2 seconds of time, about 0.5 km at the equator for LEO ground tracks) are ignored,
consistent with SGP4's own accuracy of a kilometre or so.
"""

from math import asin, atan2, cos, degrees, hypot, pi, radians, sin, sqrt

import numpy as np

from .constants import OMEGA_EARTH, WGS84_A, WGS84_F
from .sgp4 import gstime

E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared


def teme_to_ecef(r, v, jd):
    """Rotate TEME position (km) and velocity (km/s) into the Earth-fixed frame."""
    g = gstime(jd)
    c, s = cos(g), sin(g)
    x, y, z = r
    re = np.array([c * x + s * y, -s * x + c * y, z])
    vx, vy, vz = v
    ve = np.array([c * vx + s * vy, -s * vx + c * vy, vz])
    ve += np.array([OMEGA_EARTH * re[1], -OMEGA_EARTH * re[0], 0.0])  # minus omega x r
    return re, ve


def ecef_to_geodetic(r):
    """Latitude, longitude (degrees) and height above the WGS-84 ellipsoid (km)."""
    x, y, z = r
    lon = atan2(y, x)
    p = hypot(x, y)
    lat = atan2(z, p * (1.0 - E2))
    for _ in range(6):  # fixed-point iteration; converges to < 1 mm in 3-4 steps
        sl = sin(lat)
        n = WGS84_A / sqrt(1.0 - E2 * sl * sl)
        h = p / cos(lat) - n if abs(lat) < radians(80) else z / sl - n * (1.0 - E2)
        lat = atan2(z, p * (1.0 - E2 * n / (n + h)))
    return degrees(lat), degrees(lon), h


def geodetic_to_ecef(lat_deg, lon_deg, h_km=0.0):
    lat, lon = radians(lat_deg), radians(lon_deg)
    n = WGS84_A / sqrt(1.0 - E2 * sin(lat) ** 2)
    return np.array([(n + h_km) * cos(lat) * cos(lon), (n + h_km) * cos(lat) * sin(lon),
                     (n * (1.0 - E2) + h_km) * sin(lat)])


class Observer:
    """A place on the ground."""

    def __init__(self, lat_deg, lon_deg, h_km=0.0, name=""):
        self.lat, self.lon, self.h, self.name = lat_deg, lon_deg, h_km, name
        self.ecef = geodetic_to_ecef(lat_deg, lon_deg, h_km)
        la, lo = radians(lat_deg), radians(lon_deg)
        # rows: east, north, up unit vectors in Earth-fixed coordinates
        self.enu = np.array([[-sin(lo), cos(lo), 0.0],
                             [-sin(la) * cos(lo), -sin(la) * sin(lo), cos(la)],
                             [cos(la) * cos(lo), cos(la) * sin(lo), sin(la)]])

    def look(self, r_ecef, v_ecef=None):
        """Azimuth and elevation (degrees), range (km) and range rate (km/s) to a point."""
        d = np.asarray(r_ecef) - self.ecef
        e, n, u = self.enu @ d
        rng = float(np.linalg.norm(d))
        az = degrees(atan2(e, n)) % 360.0
        el = degrees(asin(u / rng))
        rate = float(np.dot(d, v_ecef) / rng) if v_ecef is not None else None
        return az, el, rng, rate


def sun_teme(jd):
    """Unit vector towards the Sun (low-precision solar ephemeris, ~0.01 degrees; mean-of-date
    axes, close enough to TEME for shadow and twilight tests)."""
    n = jd - 2451545.0
    L = radians((280.460 + 0.9856474 * n) % 360.0)
    g = radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + radians(1.915) * sin(g) + radians(0.020) * sin(2 * g)
    eps = radians(23.439 - 0.0000004 * n)
    return np.array([cos(lam), cos(eps) * sin(lam), sin(eps) * sin(lam)])


def sunlit(r_teme, jd):
    """Whether a satellite is in sunlight (cylindrical Earth-shadow model)."""
    s = sun_teme(jd)
    r = np.asarray(r_teme)
    along = float(np.dot(r, s))
    if along > 0:
        return True
    return float(np.linalg.norm(r - along * s)) > WGS84_A


def sun_elevation(observer, jd):
    """The Sun's elevation in degrees as seen by an observer."""
    s = sun_teme(jd) * 1.496e8  # 1 AU in km
    se, _ = teme_to_ecef(s, (0.0, 0.0, 0.0), jd)
    return observer.look(se)[1]
