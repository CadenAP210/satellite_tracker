"""Command line: predict passes or print positions for satellites in a TLE file.

    python -m satrack passes stations.txt --lat 51.48 --lon 0 --days 2 --min-el 10
    python -m satrack where stations.txt --minutes 0 90 10
"""

import argparse
from datetime import datetime, timedelta, timezone

from . import read
from .frames import Observer, ecef_to_geodetic, teme_to_ecef
from .passes import find_passes
from .tle import jday


def _cal(jd):
    return (datetime(2000, 1, 1, 12) + timedelta(days=jd - 2451545.0)).strftime("%Y-%m-%d %H:%M:%S")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="satrack")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passes", help="passes over an observer")
    p.add_argument("tle_file")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--alt-km", type=float, default=0.0)
    p.add_argument("--days", type=float, default=1.0)
    p.add_argument("--min-el", type=float, default=10.0)
    p.add_argument("--start", help="UTC start, YYYY-MM-DDTHH:MM (default: the element set's epoch)")
    p.add_argument("--now", action="store_true", help="start at the current time")
    w = sub.add_parser("where", help="sub-satellite point and altitude")
    w.add_argument("tle_file")
    w.add_argument("--minutes", type=float, nargs=3, default=[0, 90, 10], metavar=("START", "STOP", "STEP"))
    args = ap.parse_args(argv)

    with open(args.tle_file) as f:
        sats = read(f.read())
    if args.cmd == "passes":
        obs = Observer(args.lat, args.lon, args.alt_km)
        for sat in sats:
            start = sat.epoch_jd
            if args.now or args.start:
                t = datetime.now(timezone.utc) if args.now else datetime.fromisoformat(args.start)
                start = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
            print(f"{sat.name or sat.satnum}")
            for ps in find_passes(sat, obs, start, args.days, args.min_el):
                print(f"  rise {_cal(ps.rise_jd)} UTC az {ps.rise_az:5.1f}   max el {ps.max_elevation:4.1f} "
                      f"at {_cal(ps.culmination_jd)[11:]}   set az {ps.set_az:5.1f}   {ps.duration_s:4.0f} s"
                      + ("   visible" if ps.visible else ""))
    else:
        t0, t1, dt = args.minutes
        for sat in sats:
            print(f"{sat.name or sat.satnum}")
            t = t0
            while t <= t1 + 1e-9:
                r, v = sat.propagate(t)
                jd = sat.epoch_jd + t / 1440.0
                lat, lon, h = ecef_to_geodetic(teme_to_ecef(r, v, jd)[0])
                print(f"  {_cal(jd)} UTC  lat {lat:7.2f}  lon {lon:8.2f}  alt {h:8.1f} km")
                t += dt


if __name__ == "__main__":
    main()
