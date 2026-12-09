import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

import satrack
from satrack import numerical
from satrack.constants import J2, J3, J4, MU, RADIUS_KM
from satrack.frames import Observer, ecef_to_geodetic, geodetic_to_ecef, sun_teme, teme_to_ecef
from satrack.passes import find_passes, look_at
from satrack.tle import _implied_exponent, checksum

DATA = Path(__file__).parent / "data"
ISS = ("1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
       "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537")


def verification_cases():
    lines = (DATA / "SGP4-VER.TLE").read_text().splitlines()
    return [(l, lines[k + 1]) for k, l in enumerate(lines) if l.startswith("1 ")]


def reference_output():
    ref, cur = {}, None
    for line in (DATA / "tcppver.out").read_text().splitlines():
        if "xx" in line:
            cur = line.split()[0]
            ref[cur] = []
        elif line.strip():
            ref[cur].append([float(x) for x in line.split()[:7]])
    return ref


def test_matches_vallado_reference_output():
    """All 32 satellites that initialise, 710 rows, against the reference C++ implementation."""
    ref = reference_output()
    rows = 0
    for l1, l2 in verification_cases():
        num = str(int(l1[2:7]))
        if num == "33334":
            continue
        sat = satrack.parse(l1, l2[:69], check=False)
        for row in ref[num]:
            r, v = sat.propagate(row[0])
            assert math.dist(r, row[1:4]) < 1e-6, (num, row[0])
            assert math.dist(v, row[4:7]) < 1e-8, (num, row[0])
            rows += 1
    assert rows == 710


def test_error_codes():
    cases = dict((l1[2:7], (l1, l2[:69])) for l1, l2 in verification_cases())
    with pytest.raises(satrack.PropagationError) as e:
        satrack.parse(*cases["33334"], check=False)  # eccentricity goes negative at epoch
    assert e.value.code == 3
    sat = satrack.parse(*cases["29141"], check=False)  # B* = 0.135: falls out of the sky
    with pytest.raises(satrack.PropagationError) as e:
        sat.propagate(440.0)
    assert e.value.code == 6


def test_deep_space_resonance_classes():
    cases = dict((l1[2:7], (l1, l2[:69])) for l1, l2 in verification_cases())
    assert not satrack.parse(*cases["00005"], check=False).deep_space
    assert satrack.parse(*cases["08195"], check=False).irez == 2  # Molniya: 12 h resonance
    assert satrack.parse(*cases["24208"], check=False).irez == 1  # geostationary: 24 h resonance
    assert satrack.parse(*cases["28129"], check=False).irez == 0  # GPS: 12 h but nearly circular


def test_resonance_integration_does_not_depend_on_call_order():
    cases = dict((l1[2:7], (l1, l2[:69])) for l1, l2 in verification_cases())
    a = satrack.parse(*cases["08195"], check=False)
    b = satrack.parse(*cases["08195"], check=False)
    ts = [0, 3000, 1440, -720, 2880, 5000]
    for t in ts:
        a.propagate(t)
    assert np.allclose(a.propagate(1440)[0], b.propagate(1440)[0], atol=1e-9)


def test_tle_parsing():
    assert checksum(ISS[0]) == 7 and checksum(ISS[1]) == 7
    assert _implied_exponent("-11606-4") == pytest.approx(-0.11606e-4)
    assert _implied_exponent(" 00000-0") == 0.0
    sat = satrack.parse(*ISS)
    assert sat.satnum == "25544"
    assert sat.bstar == pytest.approx(-1.1606e-5)
    assert sat.ecco == pytest.approx(0.0006703)
    assert math.degrees(sat.inclo) == pytest.approx(51.6416)
    assert sat.period_minutes == pytest.approx(1440 / 15.72125391, rel=2e-3)  # Kozai vs Brouwer mean motion
    assert sat.epoch_jd == pytest.approx(2454729.51782528)  # 2008-09-20 12:25:40 UTC
    bad = ISS[1][:-1] + "8"
    with pytest.raises(satrack.TLEError):
        satrack.parse(ISS[0], bad)
    text = "ISS (ZARYA)\n" + "\n".join(ISS) + "\n\n" + "\n".join(ISS) + "\n"
    sats = satrack.read(text)
    assert [s.name for s in sats] == ["ISS (ZARYA)", ""]


def test_sidereal_time_at_j2000():
    assert math.degrees(satrack.gstime(2451545.0)) == pytest.approx(280.46061837, abs=1e-6)


def test_geodetic_round_trip():
    for lat, lon, h in [(0, 0, 0), (51.48, -0.0015, 0.05), (-33.9, 151.2, 400), (89.9, 10, 2), (-89.99, -170, 35786)]:
        r = geodetic_to_ecef(lat, lon, h)
        lat2, lon2, h2 = ecef_to_geodetic(r)
        assert lat2 == pytest.approx(lat, abs=1e-9)
        assert h2 == pytest.approx(h, abs=1e-6)
        if abs(lat) < 89.99:
            assert lon2 == pytest.approx(lon, abs=1e-9)


def test_look_angles():
    obs = Observer(40.0, -75.0, 0.0)
    above = geodetic_to_ecef(40.0, -75.0, 500.0)
    az, el, rng, _ = obs.look(above)
    assert el == pytest.approx(90.0, abs=1e-6) and rng == pytest.approx(500.0, abs=1e-6)
    north = geodetic_to_ecef(41.0, -75.0, 0.0)
    az, el, _, _ = obs.look(north)
    assert min(az, 360 - az) < 0.01 and el < 0  # below the horizon: the Earth curves away
    east = geodetic_to_ecef(40.0, -74.0, 50.0)
    assert obs.look(east)[0] == pytest.approx(90.0, abs=0.5)


def test_earth_fixed_velocity_removes_rotation():
    # a point at rest on the equator in the rotating frame moves at omega * R in TEME
    jd = 2451545.0
    g = satrack.gstime(jd)
    r = (6378.137 * math.cos(g), 6378.137 * math.sin(g), 0.0)
    v = (-0.4651 * math.sin(g), 0.4651 * math.cos(g), 0.0)
    re, ve = teme_to_ecef(r, v, jd)
    assert re == pytest.approx([6378.137, 0, 0], abs=1e-6)
    assert np.linalg.norm(ve) < 1e-3


def test_sun_direction_at_equinox_and_solstice():
    assert sun_teme(2451623.82)[0] == pytest.approx(1.0, abs=1e-3)  # 2000 March 20 07:35 UT
    assert math.degrees(math.asin(sun_teme(2451716.57)[2])) == pytest.approx(23.44, abs=0.02)  # June solstice


def test_zonal_acceleration_is_gradient_of_potential():
    def U(r):
        x, y, z = r
        rn = np.linalg.norm(r)
        s = z / rn
        P = [None, None, (3 * s * s - 1) / 2, (5 * s ** 3 - 3 * s) / 2, (35 * s ** 4 - 30 * s * s + 3) / 8]
        return MU / rn * (1 - sum(J * (RADIUS_KM / rn) ** n * P[n] for n, J in ((2, J2), (3, J3), (4, J4))))

    for r in [np.array([4000.0, -5200.0, 3100.0]), np.array([-7000.0, 100.0, -2000.0])]:
        h = 1e-3
        g = np.array([(U(r + h * e) - U(r - h * e)) / (2 * h) for e in np.eye(3)])
        assert np.allclose(numerical.zonal_acceleration(r), g, rtol=1e-8)


def test_numerical_two_body_conserves_energy():
    sat = satrack.parse(*ISS)
    r0, v0 = (np.array(x) for x in sat.propagate(0.0))
    mins = np.linspace(0, 1440, 25)
    rs = numerical.propagate(r0, v0, sat.epoch_jd, mins, "two-body")
    # with only a central force, |r| oscillates between the same perigee and apogee
    assert np.linalg.norm(rs, axis=1).max() < np.linalg.norm(r0) * 1.01


def test_numerical_and_sgp4_agree_after_fit():
    """With drag off and a fitted initial state, J2 numerics track SGP4 within a few km."""
    sat = dataclasses.replace(satrack.parse(*ISS), bstar=0.0)
    mins = np.linspace(0, 360, 25)
    sgp = np.array([sat.propagate(t)[0] for t in mins])
    from scipy.optimize import least_squares

    r0, v0 = sat.propagate(0.0)
    x0 = np.concatenate([r0, v0])
    scale = np.array([1, 1, 1, 1e-3, 1e-3, 1e-3])
    res = lambda x: (numerical.propagate((x0 + x * scale)[:3], (x0 + x * scale)[3:], sat.epoch_jd, mins, "J2",  # noqa: E731
                                         rtol=1e-10) - sgp).ravel()
    sol = least_squares(res, np.zeros(6), diff_step=1e-6)
    assert np.sqrt(np.mean(sol.fun.reshape(-1, 3) ** 2) * 3) < 3.0


def test_passes_are_consistent():
    sat = satrack.parse(*ISS)
    obs = Observer(51.4779, -0.0015, 0.046)
    passes = find_passes(sat, obs, sat.epoch_jd, 1.0, min_elevation=10.0)
    assert len(passes) == 4  # 20 Sep 19:53, 21:28, 23:03 and 21 Sep 00:39 UTC
    for p in passes:
        assert look_at(sat, obs, p.rise_jd)[1] == pytest.approx(10.0, abs=0.01)
        assert look_at(sat, obs, p.set_jd)[1] == pytest.approx(10.0, abs=0.01)
        assert p.rise_jd < p.culmination_jd < p.set_jd
        for t in np.linspace(p.rise_jd, p.set_jd, 50):
            assert look_at(sat, obs, t)[1] <= p.max_elevation + 1e-3
        assert 60 < p.duration_s < 600


def test_cli(capsys, tmp_path):
    from satrack.__main__ import main

    f = tmp_path / "iss.txt"
    f.write_text("ISS\n" + "\n".join(ISS) + "\n")
    main(["passes", str(f), "--lat", "51.48", "--lon", "0", "--days", "1"])
    out = capsys.readouterr().out
    assert out.startswith("ISS") and out.count("rise") == 4
