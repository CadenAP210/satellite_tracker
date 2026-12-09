"""Physical constants.

SGP4 is defined with the WGS-72 Earth model, so the propagator must use these values (with
WGS-84 values the results drift from every other implementation). Geodetic conversions use
WGS-84, as GPS and maps do.
"""

from math import sqrt

# WGS-72, as used by SGP4
MU = 398600.8  # km^3/s^2
RADIUS_KM = 6378.135  # equatorial radius, km
XKE = 60.0 / sqrt(RADIUS_KM ** 3 / MU)  # sqrt(mu) in Earth radii^1.5 per minute
J2 = 0.001082616
J3 = -0.00000253881
J4 = -0.00000165597
J3OJ2 = J3 / J2

# WGS-84 ellipsoid, for latitude/longitude/altitude
WGS84_A = 6378.137  # km
WGS84_F = 1.0 / 298.257223563

# Earth's rotation rate, rad/s
OMEGA_EARTH = 7.292115146706979e-5
