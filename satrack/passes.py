"""Pass prediction: when a satellite rises above, culminates in and sets below an observer's
horizon (or a minimum elevation).

Elevation is sampled coarsely, every 30 seconds or less, which cannot miss a LEO pass above a
few degrees. Each rise and set is then refined by bisection to under 0.1 s, and the culmination by
golden-section search.
"""

from dataclasses import dataclass
from math import sqrt

from .frames import sun_elevation, sunlit, teme_to_ecef
from .sgp4 import PropagationError

SECOND = 1.0 / 86400.0


@dataclass
class Pass:
    rise_jd: float
    rise_az: float
    culmination_jd: float
    max_elevation: float
    culmination_az: float
    set_jd: float
    set_az: float
    visible: bool  # sunlit satellite, observer in darkness (Sun below -6 degrees) at culmination

    @property
    def duration_s(self):
        return (self.set_jd - self.rise_jd) * 86400.0


def look_at(sat, observer, jd):
    r, v = sat.at_jd(jd)
    re, ve = teme_to_ecef(r, v, jd)
    return observer.look(re, ve)


def _elevation(sat, observer, jd):
    return look_at(sat, observer, jd)[1]


def _bisect(f, a, b, tol=0.1 * SECOND):
    fa = f(a)
    while b - a > tol:
        m = 0.5 * (a + b)
        if (f(m) > 0) == (fa > 0):
            a, fa = m, f(m)
        else:
            b = m
    return 0.5 * (a + b)


def _golden_max(f, a, b, tol=0.5 * SECOND):
    g = (sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    m = 0.5 * (a + b)
    return m, f(m)


def find_passes(sat, observer, jd_start, days, min_elevation=0.0, step_s=None):
    """All passes reaching `min_elevation` degrees between jd_start and jd_start + days."""
    if step_s is None:
        step_s = min(30.0, sat.period_minutes * 60.0 / 200.0)
    step = step_s * SECOND
    f = lambda jd: _elevation(sat, observer, jd) - min_elevation  # noqa: E731
    passes = []
    jd, prev = jd_start, f(jd_start)
    rise = jd_start if prev > 0 else None
    end = jd_start + days
    while jd < end:
        nxt_jd = min(jd + step, end)
        try:
            nxt = f(nxt_jd)
        except PropagationError:
            break
        if prev <= 0 < nxt:
            rise = _bisect(f, jd, nxt_jd)
        elif prev > 0 >= nxt and rise is not None:
            set_ = _bisect(f, jd, nxt_jd)
            passes.append(_make_pass(sat, observer, rise, set_))
            rise = None
        jd, prev = nxt_jd, nxt
    return passes


def _make_pass(sat, observer, rise, set_):
    culm, max_el = _golden_max(lambda jd: _elevation(sat, observer, jd), rise, set_)
    r, _ = sat.at_jd(culm)
    visible = sunlit(r, culm) and sun_elevation(observer, culm) < -6.0
    return Pass(rise, look_at(sat, observer, rise)[0], culm, max_el, look_at(sat, observer, culm)[0],
                set_, look_at(sat, observer, set_)[0], visible)
