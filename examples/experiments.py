"""Reproduces every number and figure in the README.

    python examples/experiments.py      -> results/results.json and results/*.png
"""

import dataclasses
import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import satrack  # noqa: E402
from satrack import numerical  # noqa: E402
from satrack.frames import Observer, ecef_to_geodetic, sunlit, teme_to_ecef  # noqa: E402
from satrack.passes import find_passes, look_at  # noqa: E402

RESULTS = root / "results"
VER = root / "tests" / "data"
ISS = ("ISS (ZARYA)",
       "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
       "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537")


def calendar(jd):
    return datetime(2000, 1, 1, 12) + timedelta(days=jd - 2451545.0)


def verification():
    """Every case of Vallado's verification set against the reference C++ output (tcppver.out)."""
    ref, cur = {}, None
    for line in (VER / "tcppver.out").read_text().splitlines():
        if "xx" in line:
            cur = line.split()[0]
            ref[cur] = []
        elif line.strip():
            ref[cur].append([float(x) for x in line.split()[:7]])
    lines = (VER / "SGP4-VER.TLE").read_text().splitlines()
    worst_r = worst_v = 0.0
    rows = sats = 0
    init_errors = []
    for k, l1 in enumerate(lines):
        if not l1.startswith("1 "):
            continue
        l2 = lines[k + 1]
        try:
            sat = satrack.parse(l1, l2[:69], check=False)
        except satrack.PropagationError as e:
            init_errors.append((l1[2:7], e.code))
            continue
        sats += 1
        for row in ref[str(int(l1[2:7]))]:
            r, v = sat.propagate(row[0])
            worst_r = max(worst_r, math.dist(r, row[1:4]))
            worst_v = max(worst_v, math.dist(v, row[4:7]))
            rows += 1
    return dict(satellites=sats, rows=rows, max_position_error_km=worst_r, max_velocity_error_km_s=worst_v,
                init_errors=init_errors)


def speed():
    out = {}
    sat = satrack.parse(*ISS[1:])
    ts = np.linspace(0, 1440, 20000)
    t = time.perf_counter()
    for x in ts:
        sat.propagate(x)
    out["satrack_us_per_call_near_earth"] = (time.perf_counter() - t) / len(ts) * 1e6
    lines = (VER / "SGP4-VER.TLE").read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("1 08195"))
    deep = satrack.parse(lines[k], lines[k + 1][:69], check=False)
    t = time.perf_counter()
    for x in ts:
        deep.propagate(x)
    out["satrack_us_per_call_deep_space"] = (time.perf_counter() - t) / len(ts) * 1e6
    try:
        from sgp4.api import Satrec
        ref = Satrec.twoline2rv(*ISS[1:])
        t = time.perf_counter()
        for x in ts:
            ref.sgp4_tsince(x)
        out["vallado_cpp_us_per_call_near_earth"] = (time.perf_counter() - t) / len(ts) * 1e6
    except ImportError:
        pass
    return out


def fit_initial_state(sat, minutes, sgp, model):
    """Least-squares initial state whose numerical trajectory best matches SGP4's positions."""
    from scipy.optimize import least_squares

    r0, v0 = sat.propagate(0.0)
    x0 = np.concatenate([r0, v0])
    scale = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])  # km and m/s steps of similar effect

    def residual(x):
        y = x0 + x * scale
        return (numerical.propagate(y[:3], y[3:], sat.epoch_jd, minutes, model, rtol=1e-10) - sgp).ravel()

    sol = least_squares(residual, np.zeros(6), x_scale=1.0, diff_step=1e-6, xtol=1e-10, ftol=1e-12)
    y = x0 + sol.x * scale
    return y[:3], y[3:]


def force_models():
    """SGP4/SDP4 against numerical integration with increasingly complete force models.

    Drag is turned off (B* = 0) in SGP4, so both sides model the same physics. Two ways to start
    the integration: from SGP4's own state at epoch, and from the initial state fitted by least
    squares to SGP4's trajectory over the whole span (what an orbit determination would do).
    """
    lines = (VER / "SGP4-VER.TLE").read_text().splitlines()
    cases = [("00005", "Vanguard 1: LEO, 650 x 3800 km"), ("28129", "GPS (NAVSTAR 53): MEO, 12 h"),
             ("08195", "Molniya 2-14: 12 h, e = 0.69"), ("24208", "Italsat 2: geostationary")]
    days = 3
    minutes = np.linspace(0, days * 1440, days * 48 + 1)  # every 30 minutes
    out = {}
    colors = ["#bbbbbb", "#e07a5f", "#2e86ab", "#1b4965"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for col, (num, label) in enumerate(cases):
        k = next(i for i, l in enumerate(lines) if l.startswith("1 " + num))
        sat = satrack.parse(lines[k], lines[k + 1][:69], check=False)
        sat = dataclasses.replace(sat, bstar=0.0)
        sgp = np.array([sat.propagate(t)[0] for t in minutes])
        r0, v0 = sat.propagate(0.0)
        rec = out[num] = {"label": label, "deep_space": sat.deep_space, "from_epoch_state": {}, "fitted": {}}
        for model, color in zip(numerical.MODELS, colors):
            err = np.linalg.norm(numerical.propagate(np.array(r0), np.array(v0), sat.epoch_jd, minutes, model) - sgp,
                                 axis=1)
            rec["from_epoch_state"][model] = {"after_1_day_km": float(err[48]), "after_3_days_km": float(err[-1])}
            axes[0, col].semilogy(minutes / 1440, np.maximum(err, 1e-3), color=color, label=model, lw=1.4)
            fr, fv = fit_initial_state(sat, minutes, sgp, model)
            err = np.linalg.norm(numerical.propagate(fr, fv, sat.epoch_jd, minutes, model) - sgp, axis=1)
            rec["fitted"][model] = {"rms_km": float(np.sqrt(np.mean(err ** 2))), "max_km": float(err.max())}
            axes[1, col].semilogy(minutes / 1440, np.maximum(err, 1e-3), color=color, label=model, lw=1.4)
            print(f"  {num} {model:20s} from epoch: {rec['from_epoch_state'][model]['after_3_days_km']:9.2f} km"
                  f"   fitted rms: {rec['fitted'][model]['rms_km']:8.3f} km", flush=True)
        axes[0, col].set_title(label, fontsize=10)
        axes[1, col].set_xlabel("days")
    for row, text in enumerate(["started from SGP4's\nstate at epoch", "initial state fitted\nto SGP4's trajectory"]):
        axes[row, 0].set_ylabel(f"{text}\ndistance from SGP4 (km)")
        for ax in axes[row]:
            ax.set_ylim(1e-2, 1e4)
            ax.grid(alpha=0.3, which="both")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Numerical integration with four force models against the analytical SGP4/SDP4 theory "
                 "(3 days, drag off)", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "force_models.png", dpi=130)
    return out


def iss_passes():
    name, l1, l2 = ISS
    sat = satrack.parse(l1, l2, name)
    obs = Observer(51.4779, -0.0015, 0.046, "Royal Observatory, Greenwich")
    passes = find_passes(sat, obs, sat.epoch_jd, 3, min_elevation=10.0)
    table = [dict(rise_utc=calendar(p.rise_jd).strftime("%Y-%m-%d %H:%M:%S"), max_elevation=round(p.max_elevation, 1),
                  rise_az=round(p.rise_az), set_az=round(p.set_az), duration_s=round(p.duration_s),
                  visible=p.visible) for p in passes]

    # ground track for three orbits, coloured by sunlight
    jds = sat.epoch_jd + np.arange(0, 3 * sat.period_minutes, 0.5) / 1440
    pts = []
    for jd in jds:
        r, v = sat.at_jd(jd)
        re, _ = teme_to_ecef(r, v, jd)
        lat, lon, h = ecef_to_geodetic(re)
        pts.append((lat, lon, h, sunlit(r, jd)))
    pts = np.array(pts)
    fig = plt.figure(figsize=(17, 5))
    ax = fig.add_axes([0.045, 0.11, 0.5, 0.8])
    lon = pts[:, 1].copy()
    lat = pts[:, 0].copy()
    breaks = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    lon = np.insert(lon, breaks, np.nan)
    lat = np.insert(lat, breaks, np.nan)
    ax.plot(lon, lat, color="#cccccc", lw=0.8)
    ax.scatter(pts[:, 1], pts[:, 0], c=np.where(pts[:, 3] > 0, "#f2a541", "#1b4965"), s=2)
    ax.plot(obs.lon, obs.lat, "r*", ms=10)
    ax.text(obs.lon + 3, obs.lat + 2, "Greenwich", color="r", fontsize=9)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.grid(alpha=0.3)
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title(f"ISS ground track, 3 orbits from {calendar(sat.epoch_jd):%Y-%m-%d %H:%M} UTC "
                 "(orange: sunlit, blue: in Earth's shadow)", fontsize=10)

    # sky plot of the passes
    ax2 = fig.add_axes([0.6, 0.11, 0.22, 0.76], projection="polar")
    ax2.set_theta_zero_location("N")
    ax2.set_theta_direction(-1)
    for p in passes:
        ts = np.linspace(p.rise_jd, p.set_jd, 80)
        look = np.array([look_at(sat, obs, t)[:2] for t in ts])
        if p.visible:
            ax2.plot(np.radians(look[:, 0]), 90 - look[:, 1], lw=2.2,
                     label=f"{calendar(p.rise_jd):%d %b %H:%M} UTC, max {p.max_elevation:.0f}°")
            ax2.plot(np.radians(look[0, 0]), 90 - look[0, 1], "o", color=ax2.lines[-1].get_color(), ms=4)
        else:
            ax2.plot(np.radians(look[:, 0]), 90 - look[:, 1], color="#bbbbbb", lw=0.9)
    ax2.plot([], [], color="#bbbbbb", lw=0.9, label="not visible (daylight or\nsatellite in shadow)")
    ax2.set_rlim(0, 80)
    ax2.set_yticks([0, 30, 60, 80])
    ax2.set_yticklabels(["90°", "60°", "30°", "10°"], fontsize=8)
    ax2.set_title("All 13 passes above 10° over Greenwich in 3 days\n(dot marks the rise)", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.12, 0.75))
    fig.savefig(RESULTS / "iss.png", dpi=130)
    return dict(observer=obs.name, passes=table,
                altitude_km=dict(min=float(pts[:, 2].min()), max=float(pts[:, 2].max())))


def decay():
    """Altitude range of two decaying cases in the verification set, with SGP4's drag model."""
    lines = (VER / "SGP4-VER.TLE").read_text().splitlines()
    out = {}
    for num, label in [("06251", "Delta 1 debris, B* = 1.3e-4"), ("29141", "SL-14 debris, B* = 0.135")]:
        k = next(i for i, l in enumerate(lines) if l.startswith("1 " + num))
        sat = satrack.parse(lines[k], lines[k + 1][:69], check=False)
        ts, alt = [], []
        t = 0.0
        while t < 30 * 1440:
            try:
                r, v = sat.propagate(t)
            except satrack.PropagationError as e:
                out[num] = dict(label=label, decayed_after_days=t / 1440, error_code=e.code)
                break
            jd = sat.epoch_jd + t / 1440
            alt.append(ecef_to_geodetic(teme_to_ecef(r, v, jd)[0])[2])
            ts.append(t / 1440)
            t += 2.0
        else:
            out[num] = dict(label=label, decayed_after_days=None)
        out[num]["altitude_range_first_day_km"] = [float(min(alt[:720])), float(max(alt[:720]))]
        out[num]["altitude_range_last_day_km"] = [float(min(alt[-720:])), float(max(alt[-720:]))]
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    results = {}
    only = sys.argv[1:]
    old = json.loads((RESULTS / "results.json").read_text()) if (RESULTS / "results.json").exists() else {}
    for name, f in [("verification", verification), ("speed", speed), ("force_models", force_models),
                    ("iss", iss_passes), ("decay", decay)]:
        if only and name not in only:
            results[name] = old.get(name)
            continue
        t = time.perf_counter()
        results[name] = f()
        print(f"{name} ({time.perf_counter() - t:.1f} s):", json.dumps(results[name], indent=1), flush=True)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
