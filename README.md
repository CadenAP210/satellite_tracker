# satrack: satellite tracking with SGP4, from scratch

`satrack` is a pure-Python implementation of **SGP4/SDP4**, the orbit model that two-line
element sets (TLEs) are made for. It also handles the coordinate frames and pass prediction
needed to answer "where is that satellite, and when can I see it?"

It covers:

- **SGP4** for near-Earth orbits and **SDP4** for deep space: lunar-solar perturbations, the
  Lyddane fix for low inclinations, and the 12-hour (Molniya) and 24-hour (geostationary)
  resonance integrators;
- **TLE parsing** with checksums;
- **frames**: TEME → Earth-fixed → latitude/longitude/altitude (WGS-84), and an observer's
  azimuth, elevation, range and range rate;
- **pass prediction**: rise, culmination and set times, plus whether a pass is visible to
  the eye (the satellite is sunlit and the observer's sky is dark);
- a **numerical propagator** (Cowell's method with J2–J4 and the Sun and Moon), used to check
  what the analytical theory captures.

```bash
pip install -e ".[dev,plots]"
python -m satrack passes examples/iss_2008.txt --lat 51.4779 --lon 0 --days 1
```
```
ISS (ZARYA)
  rise 2008-09-20 19:53:47 UTC az 212.5   max el 28.0 at 19:56:22   set az  89.1    311 s
  rise 2008-09-20 21:28:33 UTC az 257.5   max el 83.5 at 21:31:29   set az  82.2    353 s
  ...
```

Pass `--now` together with a current TLE file (for example from CelesTrak) to predict
tonight's passes.

```python
import satrack
sat = satrack.parse(line1, line2)
r, v = sat.propagate(90.0)      # km and km/s in TEME, 90 minutes after the epoch
```

## Verified against the reference implementation

The test set is Vallado's verification set from *Revisiting Spacetrack Report #3*
(AIAA 2006-6753), the standard check for SGP4 implementations. It holds 33 element sets chosen
to exercise every branch: low-perigee drag cases, decaying satellites, Molniya and geostationary
resonances, near-zero inclinations, an orbit with e = 0.97 and a 13-day period, and cases built
to trigger each error code. `tests/data/tcppver.out` is the reference C++ code's output for
them.

| | |
|---|---|
| satellites compared / rows (times) | 32 / 710 |
| largest position difference | **1.2 × 10⁻⁷ km** (0.12 mm) |
| largest velocity difference | 8.5 × 10⁻¹⁰ km/s |
| error behaviour | same codes as the reference: 33334 fails at epoch with code 3, and 29141 decays (code 6) |

Agreement to a tenth of a millimetre is at the level of floating-point rounding. Every branch,
including the resonance integrators and the Lyddane modification, matches the reference
operation for operation. (I also compared against the `sgp4` package on every case's full time
grid, 818 points: largest difference 1.15 × 10⁻⁷ km, with identical error codes.)

**Speed:** 6.2 µs per propagation for a near-Earth orbit and 10 µs for deep space, in pure
Python. The reference C++ code is about 22 times faster (0.28 µs through the `sgp4` package's
compiled extension).

## What does SGP4 leave out?

SGP4 is an *analytical* theory. It truncates the effects of Earth's oblateness, drag, the Sun
and the Moon to closed-form series. To see what that costs, I integrated the equations of
motion numerically with four increasingly complete force models and compared the results with
SGP4 over 3 days, with drag turned off on both sides
(`satrack/numerical.py`, `examples/experiments.py`).

There are two ways to start the numerical run, shown as the two rows of the figure:

- **From SGP4's position and velocity at epoch** (top row). This runs away along-track for the LEO case:
  830 km after 3 days even with the right forces. SGP4 works with *mean* elements, and its
  conversion to an instantaneous (osculating) state keeps only first-order short-period terms.
  The numerical orbit started from that state has a slightly different mean semi-major
  axis, so it drifts. That is why a TLE should never seed a high-precision propagator directly.
- **From an initial state fitted by least squares to SGP4's trajectory** over the 3 days, as an
  orbit determination would do (bottom row). The remaining difference measures how far the
  analytical theory is from the force model.

![Force models](results/force_models.png)

RMS distance from SGP4/SDP4 over 3 days, with a fitted initial state:

| Orbit | two-body | J2 | J2–J4 | J2–J4 + Sun + Moon |
|---|---|---|---|---|
| Vanguard 1 (LEO, 650 × 3,800 km) | 186 km | **1.3 km** | 1.7 km | 1.3 km |
| GPS satellite (MEO, 12 h) | 9.6 km | 0.48 km | 0.48 km | **0.21 km** |
| Molniya 2-14 (12 h, e = 0.69) | 54 km | 8.0 km | 7.2 km | **3.3 km** |
| Italsat 2 (geostationary) | 1.7 km | 1.9 km | 1.9 km | **1.0 km** |

- **J2 matters everywhere.** Earth's equatorial bulge is the dominant perturbation, and
  without it the LEO orbit is off by hundreds of kilometres.
- **The Sun and Moon matter for deep-space orbits only.** They halve the residual for GPS
  and Molniya and do nothing for the LEO case. That is why SGP4 switches to SDP4, with
  lunar-solar terms, for orbital periods of 225 minutes or more.
- **J3 and J4 don't help.** For Vanguard they make the match slightly *worse* (1.3 → 1.7 km).
  SGP4 includes J3 and J4 only through secular rates and one long-period J3 term. The
  numerical model includes all of their effects, and SGP4 doesn't have the rest to match.
- What's left (around 1 km for LEO and GEO, a few km for the eccentric Molniya orbit) is the
  analytical theory's truncation error. It sits below the error of the TLEs themselves, which
  is typically 1–3 km at epoch and grows by a few km per day.

## Example: the ISS over Greenwich

The element set is the ISS TLE of 20 September 2008, the example used in many TLE references. It
is in `examples/iss_2008.txt`.

![ISS ground track and passes](results/iss.png)

Over 3 days, 13 passes rise above 10°. Only two are visible to the eye:
21 Sep 18:46 UTC (max 15°) and 22 Sep 19:11 UTC (max 30°). Both come at dusk, when the observer is
in darkness but the ISS, 350 km up, is still in sunlight. The later evening passes go
almost overhead (83–86°) but are in Earth's shadow, and the morning passes come in daylight.

**Drag**: SGP4 models atmospheric drag through the B* coefficient. Two verification cases show
it working. Delta 1 debris (perigee 379 km, B* = 1.3 × 10⁻⁴) loses 13 km of apogee in 30 days.
SL-14 debris (B* = 0.135) falls from 316 km and re-enters after 7.1 hours, where the propagator
reports decay (error 6), as the reference does.

## How it works

| File | Contents |
|---|---|
| `satrack/sgp4.py` | SGP4/SDP4: initialisation, deep-space terms (`dscom`, `dsinit`, `dspace`, `dpper`) and propagation, following Vallado et al. (2006) with WGS-72 constants |
| `satrack/tle.py` | TLE parsing, checksums, Julian dates |
| `satrack/frames.py` | Sidereal time, TEME → Earth-fixed, geodetic coordinates, observer look angles, Sun direction and Earth's shadow |
| `satrack/passes.py` | Pass search: coarse scan, bisection for rise and set, golden-section search for culmination |
| `satrack/numerical.py` | Cowell propagator: zonal harmonics, low-precision Sun and Moon ephemerides, DOP853 |
| `examples/experiments.py` | Reproduces every number and figure here |

`pytest` runs 15 tests:

- the verification set and error codes;
- that resonance integration doesn't depend on the order of calls;
- TLE parsing and checksums;
- sidereal time at J2000;
- geodetic round trips and look angles;
- Sun direction at the equinox and the solstice;
- that the zonal accelerations equal the gradient of the potential;
- that the numerical and analytical models agree;
- that rise and set fall at the requested elevation and culmination is the maximum;
- the command line.

## Limits

- Frames ignore polar motion and the equation of the equinoxes. Both are well below SGP4's own
  accuracy.
- TLE times are treated as UTC, with no UT1 correction (under 1 s).
- Pass prediction samples elevation at most every 30 s, so it can miss a pass that lasts
  less than that above the minimum elevation.
- Visibility uses a cylindrical shadow model, so a pass at the edge of twilight can be misjudged by a few seconds.

The verification files in `tests/data` are from Vallado et al. (2006), as distributed with the
reference code.

## License

MIT. See [LICENSE](LICENSE).
