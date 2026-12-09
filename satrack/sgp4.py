"""The SGP4/SDP4 orbit propagator.

This follows the reference algorithm of Vallado, Crawford, Hujsak and Kelso, "Revisiting
Spacetrack Report #3" (AIAA 2006-6753): SGP4 for near-Earth orbits (period under 225 minutes)
and SDP4 for deep-space orbits, which adds lunar-solar perturbations and the 12-hour and
24-hour resonance terms. It uses the WGS-72 constants and the "improved" operations mode, as
the reference C++ code does by default.

Times are minutes since the element set's epoch. Positions come out in km and velocities in
km/s, in the TEME frame (true equator, mean equinox of date): the frame two-line elements
are defined in.
"""

from dataclasses import dataclass, field
from math import atan2, cos, fabs, fmod, pi, sin, sqrt

from .constants import J2, J3OJ2, J4, RADIUS_KM, XKE

TWOPI = 2 * pi
X2O3 = 2.0 / 3.0


class PropagationError(Exception):
    """The propagator cannot continue; `code` matches the reference implementation's error codes.

    1: mean eccentricity out of range, 2: mean motion went negative, 3: perturbed eccentricity
    out of range, 4: semi-latus rectum negative, 6: the satellite has decayed (radius below one
    Earth radius).
    """

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class Satellite:
    """A satellite initialised from mean elements, ready to propagate."""

    satnum: str
    epoch_jd: float  # Julian date (UTC) of the elements
    bstar: float
    ecco: float
    inclo: float  # radians
    nodeo: float
    argpo: float
    mo: float
    no_kozai: float  # radians per minute
    name: str = ""
    state: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        _init(self)

    @property
    def deep_space(self):
        return self.method == "d"

    @property
    def period_minutes(self):
        return TWOPI / self.no_unkozai

    def propagate(self, tsince):
        """Position (km) and velocity (km/s) in TEME, `tsince` minutes after the epoch."""
        return _sgp4(self, tsince)

    def at_jd(self, jd):
        """Position and velocity at a Julian date (UTC)."""
        return _sgp4(self, (jd - self.epoch_jd) * 1440.0)


def gstime(jdut1):
    """Greenwich mean sidereal time in radians (IAU 1982 model)."""
    tut1 = (jdut1 - 2451545.0) / 36525.0
    temp = (-6.2e-6 * tut1 * tut1 * tut1 + 0.093104 * tut1 * tut1
            + (876600.0 * 3600 + 8640184.812866) * tut1 + 67310.54841)
    temp = fmod(temp * (pi / 180.0) / 240.0, TWOPI)  # 360/86400 = 1/240, seconds to degrees
    if temp < 0.0:
        temp += TWOPI
    return temp


def _init(s):
    """sgp4init: everything that depends only on the elements."""
    ecco, inclo, argpo, mo = s.ecco, s.inclo, s.argpo, s.mo
    s.error = 0
    s.method = "n"
    s.irez = 0
    s.atime = s.xli = s.xni = 0.0
    epoch = s.epoch_jd - 2433281.5  # days since 1950 Jan 0

    # --- initl: recover the "un-Kozai'd" mean motion and semi-major axis
    eccsq = ecco * ecco
    omeosq = 1.0 - eccsq
    rteosq = sqrt(omeosq)
    cosio = cos(inclo)
    cosio2 = cosio * cosio
    ak = (XKE / s.no_kozai) ** X2O3
    d1 = 0.75 * J2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq)
    del_ = d1 / (ak * ak)
    adel = ak * (1.0 - del_ * del_ - del_ * (1.0 / 3.0 + 134.0 * del_ * del_ / 81.0))
    del_ = d1 / (adel * adel)
    s.no_unkozai = no = s.no_kozai / (1.0 + del_)
    ao = (XKE / no) ** X2O3
    sinio = sin(inclo)
    po = ao * omeosq
    con42 = 1.0 - 5.0 * cosio2
    s.con41 = -con42 - cosio2 - cosio2
    posq = po * po
    rp = ao * (1.0 - ecco)
    s.gsto = gstime(epoch + 2433281.5)

    ss = 78.0 / RADIUS_KM + 1.0
    qzms2t = ((120.0 - 78.0) / RADIUS_KM) ** 4
    temp4 = 1.5e-12

    s.isimp = 1 if rp < (220.0 / RADIUS_KM + 1.0) else 0
    sfour = ss
    qzms24 = qzms2t
    perige = (rp - 1.0) * RADIUS_KM
    # for perigees below 156 km the atmospheric-density parameter s is adjusted
    if perige < 156.0:
        sfour = perige - 78.0
        if perige < 98.0:
            sfour = 20.0
        qzms24 = ((120.0 - sfour) / RADIUS_KM) ** 4
        sfour = sfour / RADIUS_KM + 1.0
    pinvsq = 1.0 / posq

    tsi = 1.0 / (ao - sfour)
    s.eta = eta = ao * ecco * tsi
    etasq = eta * eta
    eeta = ecco * eta
    psisq = fabs(1.0 - etasq)
    coef = qzms24 * tsi ** 4
    coef1 = coef / psisq ** 3.5
    cc2 = coef1 * no * (ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
                        + 0.375 * J2 * tsi / psisq * s.con41 * (8.0 + 3.0 * etasq * (8.0 + etasq)))
    s.cc1 = cc1 = s.bstar * cc2
    cc3 = 0.0
    if ecco > 1.0e-4:
        cc3 = -2.0 * coef * tsi * J3OJ2 * no * sinio / ecco
    s.x1mth2 = 1.0 - cosio2
    s.cc4 = 2.0 * no * coef1 * ao * omeosq * (
        eta * (2.0 + 0.5 * etasq) + ecco * (0.5 + 2.0 * etasq)
        - J2 * tsi / (ao * psisq) * (-3.0 * s.con41 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
                                     + 0.75 * s.x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq)) * cos(2.0 * argpo)))
    s.cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq)
    cosio4 = cosio2 * cosio2
    temp1 = 1.5 * J2 * pinvsq * no
    temp2 = 0.5 * temp1 * J2 * pinvsq
    temp3 = -0.46875 * J4 * pinvsq * pinvsq * no
    s.mdot = no + 0.5 * temp1 * rteosq * s.con41 + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4)
    s.argpdot = (-0.5 * temp1 * con42 + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4)
                 + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4))
    xhdot1 = -temp1 * cosio
    s.nodedot = xhdot1 + (0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2)) * cosio
    xpidot = s.argpdot + s.nodedot
    s.omgcof = s.bstar * cc3 * cos(argpo)
    s.xmcof = 0.0
    if ecco > 1.0e-4:
        s.xmcof = -X2O3 * coef * s.bstar / eeta
    s.nodecf = 3.5 * omeosq * xhdot1 * cc1
    s.t2cof = 1.5 * cc1
    if fabs(cosio + 1.0) > 1.5e-12:
        s.xlcof = -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio)
    else:
        s.xlcof = -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / temp4
    s.aycof = -0.5 * J3OJ2 * sinio
    s.delmo = (1.0 + eta * cos(mo)) ** 3
    s.sinmao = sin(mo)
    s.x7thm1 = 7.0 * cosio2 - 1.0

    # --- deep space: periods of 225 minutes or more
    if TWOPI / no >= 225.0:
        s.method = "d"
        s.isimp = 1
        tc = 0.0
        ds = _dscom(epoch, ecco, argpo, tc, inclo, s.nodeo, no)
        s.ds = ds
        s.ecco, s.inclo, s.nodeo, s.argpo, s.mo = _dpper(s, 0.0, True, s.ecco, s.inclo, s.nodeo, s.argpo, s.mo)
        _dsinit(s, ds, tc, xpidot, eccsq)

    if s.isimp != 1:
        cc1sq = cc1 * cc1
        s.d2 = d2 = 4.0 * ao * tsi * cc1sq
        temp = d2 * tsi * cc1 / 3.0
        s.d3 = d3 = (17.0 * ao + sfour) * temp
        s.d4 = d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * cc1
        s.t3cof = d2 + 2.0 * cc1sq
        s.t4cof = 0.25 * (3.0 * d3 + cc1 * (12.0 * d2 + 10.0 * cc1sq))
        s.t5cof = 0.2 * (3.0 * d4 + 12.0 * cc1 * d3 + 6.0 * d2 * d2 + 15.0 * cc1sq * (2.0 * d2 + cc1sq))

    _sgp4(s, 0.0)  # as the reference does: catches elements that fail immediately


def _dscom(epoch, ep, argpp, tc, inclp, nodep, np_):
    """Lunar and solar terms that depend only on the epoch and the orbit (dscom)."""
    zes, zel = 0.01675, 0.05490
    c1ss, c1l = 2.9864797e-6, 4.7968065e-7
    zsinis, zcosis = 0.39785416, 0.91744867
    zcosgs, zsings = 0.1945905, -0.98088458

    d = {}
    nm = np_
    em = ep
    snodm, cnodm = sin(nodep), cos(nodep)
    sinomm, cosomm = sin(argpp), cos(argpp)
    sinim, cosim = sin(inclp), cos(inclp)
    emsq = em * em
    betasq = 1.0 - emsq
    rtemsq = sqrt(betasq)

    day = epoch + 18261.5 + tc / 1440.0
    xnodce = fmod(4.5236020 - 9.2422029e-4 * day, TWOPI)
    stem, ctem = sin(xnodce), cos(xnodce)
    zcosil = 0.91375164 - 0.03568096 * ctem
    zsinil = sqrt(1.0 - zcosil * zcosil)
    zsinhl = 0.089683511 * stem / zsinil
    zcoshl = sqrt(1.0 - zsinhl * zsinhl)
    gam = 5.8351514 + 0.0019443680 * day
    zx = 0.39785416 * stem / zsinil
    zy = zcoshl * ctem + 0.91744867 * zsinhl * stem
    zx = atan2(zx, zy)
    zx = gam + zx - xnodce
    zcosgl, zsingl = cos(zx), sin(zx)

    # first pass: solar terms; second pass: lunar terms
    zcosg, zsing, zcosi, zsini = zcosgs, zsings, zcosis, zsinis
    zcosh, zsinh = cnodm, snodm
    cc = c1ss
    xnoi = 1.0 / nm
    for lsflg in (1, 2):
        a1 = zcosg * zcosh + zsing * zcosi * zsinh
        a3 = -zsing * zcosh + zcosg * zcosi * zsinh
        a7 = -zcosg * zsinh + zsing * zcosi * zcosh
        a8 = zsing * zsini
        a9 = zsing * zsinh + zcosg * zcosi * zcosh
        a10 = zcosg * zsini
        a2 = cosim * a7 + sinim * a8
        a4 = cosim * a9 + sinim * a10
        a5 = -sinim * a7 + cosim * a8
        a6 = -sinim * a9 + cosim * a10

        x1 = a1 * cosomm + a2 * sinomm
        x2 = a3 * cosomm + a4 * sinomm
        x3 = -a1 * sinomm + a2 * cosomm
        x4 = -a3 * sinomm + a4 * cosomm
        x5 = a5 * sinomm
        x6 = a6 * sinomm
        x7 = a5 * cosomm
        x8 = a6 * cosomm

        z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3
        z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4
        z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4
        z1 = 3.0 * (a1 * a1 + a2 * a2) + z31 * emsq
        z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq
        z3 = 3.0 * (a3 * a3 + a4 * a4) + z33 * emsq
        z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5)
        z12 = -6.0 * (a1 * a6 + a3 * a5) + emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5))
        z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6)
        z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7)
        z22 = 6.0 * (a4 * a5 + a2 * a6) + emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8))
        z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8)
        z1 = z1 + z1 + betasq * z31
        z2 = z2 + z2 + betasq * z32
        z3 = z3 + z3 + betasq * z33
        s3 = cc * xnoi
        s2 = -0.5 * s3 / rtemsq
        s4 = s3 * rtemsq
        s1 = -15.0 * em * s4
        s5 = x1 * x3 + x2 * x4
        s6 = x2 * x3 + x1 * x4
        s7 = x2 * x4 - x1 * x3

        if lsflg == 1:
            ss1, ss2, ss3, ss4, ss5, ss6, ss7 = s1, s2, s3, s4, s5, s6, s7
            sz1, sz2, sz3 = z1, z2, z3
            sz11, sz12, sz13 = z11, z12, z13
            sz21, sz22, sz23 = z21, z22, z23
            sz31, sz32, sz33 = z31, z32, z33
            zcosg, zsing, zcosi, zsini = zcosgl, zsingl, zcosil, zsinil
            zcosh = zcoshl * cnodm + zsinhl * snodm
            zsinh = snodm * zcoshl - cnodm * zsinhl
            cc = c1l

    d["zmol"] = fmod(4.7199672 + 0.22997150 * day - gam, TWOPI)
    d["zmos"] = fmod(6.2565837 + 0.017201977 * day, TWOPI)

    # solar terms
    d["se2"] = 2.0 * ss1 * ss6
    d["se3"] = 2.0 * ss1 * ss7
    d["si2"] = 2.0 * ss2 * sz12
    d["si3"] = 2.0 * ss2 * (sz13 - sz11)
    d["sl2"] = -2.0 * ss3 * sz2
    d["sl3"] = -2.0 * ss3 * (sz3 - sz1)
    d["sl4"] = -2.0 * ss3 * (-21.0 - 9.0 * emsq) * zes
    d["sgh2"] = 2.0 * ss4 * sz32
    d["sgh3"] = 2.0 * ss4 * (sz33 - sz31)
    d["sgh4"] = -18.0 * ss4 * zes
    d["sh2"] = -2.0 * ss2 * sz22
    d["sh3"] = -2.0 * ss2 * (sz23 - sz21)
    # lunar terms
    d["ee2"] = 2.0 * s1 * s6
    d["e3"] = 2.0 * s1 * s7
    d["xi2"] = 2.0 * s2 * z12
    d["xi3"] = 2.0 * s2 * (z13 - z11)
    d["xl2"] = -2.0 * s3 * z2
    d["xl3"] = -2.0 * s3 * (z3 - z1)
    d["xl4"] = -2.0 * s3 * (-21.0 - 9.0 * emsq) * zel
    d["xgh2"] = 2.0 * s4 * z32
    d["xgh3"] = 2.0 * s4 * (z33 - z31)
    d["xgh4"] = -18.0 * s4 * zel
    d["xh2"] = -2.0 * s2 * z22
    d["xh3"] = -2.0 * s2 * (z23 - z21)

    d.update(sinim=sinim, cosim=cosim, em=em, emsq=emsq, nm=nm,
             s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, ss1=ss1, ss2=ss2, ss3=ss3, ss4=ss4, ss5=ss5,
             sz1=sz1, sz3=sz3, sz11=sz11, sz13=sz13, sz21=sz21, sz23=sz23, sz31=sz31, sz33=sz33,
             z1=z1, z3=z3, z11=z11, z13=z13, z21=z21, z23=z23, z31=z31, z33=z33)
    # the long-period terms at epoch (peo ... pho) are zero in the reference code
    d.update(peo=0.0, pinco=0.0, plo=0.0, pgho=0.0, pho=0.0)
    return d


def _dpper(s, t, init, ep, inclp, nodep, argpp, mp):
    """Long-period lunar-solar periodics (dpper). At initialisation they are not applied."""
    d = s.ds
    zns, zes, znl, zel = 1.19459e-5, 0.01675, 1.5835218e-4, 0.05490

    zm = d["zmos"] if init else d["zmos"] + zns * t
    zf = zm + 2.0 * zes * sin(zm)
    sinzf = sin(zf)
    f2 = 0.5 * sinzf * sinzf - 0.25
    f3 = -0.5 * sinzf * cos(zf)
    ses = d["se2"] * f2 + d["se3"] * f3
    sis = d["si2"] * f2 + d["si3"] * f3
    sls = d["sl2"] * f2 + d["sl3"] * f3 + d["sl4"] * sinzf
    sghs = d["sgh2"] * f2 + d["sgh3"] * f3 + d["sgh4"] * sinzf
    shs = d["sh2"] * f2 + d["sh3"] * f3

    zm = d["zmol"] if init else d["zmol"] + znl * t
    zf = zm + 2.0 * zel * sin(zm)
    sinzf = sin(zf)
    f2 = 0.5 * sinzf * sinzf - 0.25
    f3 = -0.5 * sinzf * cos(zf)
    sel = d["ee2"] * f2 + d["e3"] * f3
    sil = d["xi2"] * f2 + d["xi3"] * f3
    sll = d["xl2"] * f2 + d["xl3"] * f3 + d["xl4"] * sinzf
    sghl = d["xgh2"] * f2 + d["xgh3"] * f3 + d["xgh4"] * sinzf
    shll = d["xh2"] * f2 + d["xh3"] * f3

    if init:
        return ep, inclp, nodep, argpp, mp

    pe = ses + sel - d["peo"]
    pinc = sis + sil - d["pinco"]
    pl = sls + sll - d["plo"]
    pgh = sghs + sghl - d["pgho"]
    ph = shs + shll - d["pho"]
    inclp = inclp + pinc
    ep = ep + pe
    sinip, cosip = sin(inclp), cos(inclp)

    if inclp >= 0.2:
        ph = ph / sinip
        pgh = pgh - cosip * ph
        argpp = argpp + pgh
        nodep = nodep + ph
        mp = mp + pl
    else:
        # Lyddane modification for low inclinations
        sinop, cosop = sin(nodep), cos(nodep)
        alfdp = sinip * sinop
        betdp = sinip * cosop
        dalf = ph * cosop + pinc * cosip * sinop
        dbet = -ph * sinop + pinc * cosip * cosop
        alfdp = alfdp + dalf
        betdp = betdp + dbet
        nodep = fmod(nodep, TWOPI)
        xls = mp + argpp + cosip * nodep
        dls = pl + pgh - pinc * nodep * sinip
        xls = xls + dls
        xnoh = nodep
        nodep = atan2(alfdp, betdp)
        if fabs(xnoh - nodep) > pi:
            nodep = nodep + TWOPI if nodep < xnoh else nodep - TWOPI
        mp = mp + pl
        argpp = xls - mp - cosip * nodep
    return ep, inclp, nodep, argpp, mp


def _dsinit(s, d, tc, xpidot, eccsq):
    """Deep-space secular rates and resonance coefficients (dsinit)."""
    q22, q31, q33 = 1.7891679e-6, 2.1460748e-6, 2.2123015e-7
    root22, root44, root54 = 1.7891679e-6, 7.3636953e-9, 2.1765803e-9
    root32, root52 = 3.7393792e-7, 1.1428639e-7
    rptim = 4.37526908801129966e-3  # Earth rotation, rad/min
    znl, zns = 1.5835218e-4, 1.19459e-5

    cosim, sinim, emsq, nm = d["cosim"], d["sinim"], d["emsq"], d["nm"]
    em = d["em"]
    inclm = s.inclo
    no = s.no_unkozai

    s.irez = 0
    if 0.0034906585 < nm < 0.0052359877:
        s.irez = 1  # 24-hour (geosynchronous) resonance
    if 8.26e-3 <= nm <= 9.24e-3 and em >= 0.5:
        s.irez = 2  # 12-hour (Molniya) resonance

    # solar terms
    ses = d["ss1"] * zns * d["ss5"]
    sis = d["ss2"] * zns * (d["sz11"] + d["sz13"])
    sls = -zns * d["ss3"] * (d["sz1"] + d["sz3"] - 14.0 - 6.0 * emsq)
    sghs = d["ss4"] * zns * (d["sz31"] + d["sz33"] - 6.0)
    shs = -zns * d["ss2"] * (d["sz21"] + d["sz23"])
    if inclm < 5.2359877e-2 or inclm > pi - 5.2359877e-2:
        shs = 0.0
    if sinim != 0.0:
        shs = shs / sinim
    sgs = sghs - cosim * shs

    # lunar terms
    s.dedt = ses + d["s1"] * znl * d["s5"]
    s.didt = sis + d["s2"] * znl * (d["z11"] + d["z13"])
    s.dmdt = sls - znl * d["s3"] * (d["z1"] + d["z3"] - 14.0 - 6.0 * emsq)
    sghl = d["s4"] * znl * (d["z31"] + d["z33"] - 6.0)
    shll = -znl * d["s2"] * (d["z21"] + d["z23"])
    if inclm < 5.2359877e-2 or inclm > pi - 5.2359877e-2:
        shll = 0.0
    s.domdt = sgs + sghl
    s.dnodt = shs
    if sinim != 0.0:
        s.domdt = s.domdt - cosim / sinim * shll
        s.dnodt = s.dnodt + shll / sinim

    theta = fmod(s.gsto + tc * rptim, TWOPI)
    for k in ("d2201", "d2211", "d3210", "d3222", "d4410", "d4422", "d5220", "d5232", "d5421", "d5433",
              "del1", "del2", "del3", "xfact", "xlamo"):
        setattr(s, k, 0.0)

    if s.irez != 0:
        aonv = (nm / XKE) ** X2O3
        if s.irez == 2:
            cosisq = cosim * cosim
            em = s.ecco
            emsq = eccsq
            eoc = em * emsq
            g201 = -0.306 - (em - 0.64) * 0.440
            if em <= 0.65:
                g211 = 3.616 - 13.2470 * em + 16.2900 * emsq
                g310 = -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc
                g322 = -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc
                g410 = -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc
                g422 = -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc
                g520 = -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc
            else:
                g211 = -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc
                g310 = -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc
                g322 = -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc
                g410 = -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc
                g422 = -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc
                if em > 0.715:
                    g520 = -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc
                else:
                    g520 = 1464.74 - 4664.75 * em + 3763.64 * emsq
            if em < 0.7:
                g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc
                g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc
                g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc
            else:
                g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc
                g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc
                g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc

            sini2 = sinim * sinim
            f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq)
            f221 = 1.5 * sini2
            f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq)
            f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq)
            f441 = 35.0 * sini2 * f220
            f442 = 39.3750 * sini2 * sini2
            f522 = 9.84375 * sinim * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
                                      + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq))
            f523 = sinim * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
                            + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq))
            f542 = 29.53125 * sinim * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq))
            f543 = 29.53125 * sinim * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq))
            xno2 = nm * nm
            ainv2 = aonv * aonv
            temp1 = 3.0 * xno2 * ainv2
            temp = temp1 * root22
            s.d2201 = temp * f220 * g201
            s.d2211 = temp * f221 * g211
            temp1 = temp1 * aonv
            temp = temp1 * root32
            s.d3210 = temp * f321 * g310
            s.d3222 = temp * f322 * g322
            temp1 = temp1 * aonv
            temp = 2.0 * temp1 * root44
            s.d4410 = temp * f441 * g410
            s.d4422 = temp * f442 * g422
            temp1 = temp1 * aonv
            temp = temp1 * root52
            s.d5220 = temp * f522 * g520
            s.d5232 = temp * f523 * g532
            temp = 2.0 * temp1 * root54
            s.d5421 = temp * f542 * g521
            s.d5433 = temp * f543 * g533
            s.xlamo = fmod(s.mo + s.nodeo + s.nodeo - theta - theta, TWOPI)
            s.xfact = s.mdot + s.dmdt + 2.0 * (s.nodedot + s.dnodt - rptim) - no
            emsq = d["emsq"]

        if s.irez == 1:
            g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq)
            g310 = 1.0 + 2.0 * emsq
            g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq)
            f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim)
            f311 = 0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim)
            f330 = 1.0 + cosim
            f330 = 1.875 * f330 * f330 * f330
            del1 = 3.0 * nm * nm * aonv * aonv
            s.del2 = 2.0 * del1 * f220 * g200 * q22
            s.del3 = 3.0 * del1 * f330 * g300 * q33 * aonv
            s.del1 = del1 * f311 * g310 * q31 * aonv
            s.xlamo = fmod(s.mo + s.nodeo + s.argpo - theta, TWOPI)
            s.xfact = s.mdot + xpidot - rptim + s.dmdt + s.domdt + s.dnodt - no

        s.xli = s.xlamo
        s.xni = no
        s.atime = 0.0


def _dspace(s, t, tc, em, argpm, inclm, mm, nodem):
    """Deep-space secular effects and resonance integration (dspace)."""
    fasx2, fasx4, fasx6 = 0.13130908, 2.8843198, 0.37448087
    g22, g32, g44, g52, g54 = 5.7686396, 0.95240898, 1.8014998, 1.0508330, 4.4108898
    rptim = 4.37526908801129966e-3
    stepp, stepn, step2 = 720.0, -720.0, 259200.0
    no = s.no_unkozai

    dndt = 0.0
    theta = fmod(s.gsto + tc * rptim, TWOPI)
    em = em + s.dedt * t
    inclm = inclm + s.didt * t
    argpm = argpm + s.domdt * t
    nodem = nodem + s.dnodt * t
    mm = mm + s.dmdt * t
    nm = no

    if s.irez != 0:
        # the resonance terms are integrated numerically from epoch in 720-minute steps;
        # the integrator state is kept so later calls can continue from it
        if s.atime == 0.0 or t * s.atime <= 0.0 or fabs(t) < fabs(s.atime):
            s.atime = 0.0
            s.xni = no
            s.xli = s.xlamo
        delt = stepp if t > 0.0 else stepn
        ft = 0.0
        while True:
            xli, xni, atime = s.xli, s.xni, s.atime
            if s.irez != 2:
                xndt = (s.del1 * sin(xli - fasx2) + s.del2 * sin(2.0 * (xli - fasx4))
                        + s.del3 * sin(3.0 * (xli - fasx6)))
                xldot = xni + s.xfact
                xnddt = (s.del1 * cos(xli - fasx2) + 2.0 * s.del2 * cos(2.0 * (xli - fasx4))
                         + 3.0 * s.del3 * cos(3.0 * (xli - fasx6)))
                xnddt = xnddt * xldot
            else:
                xomi = s.argpo + s.argpdot * atime
                x2omi = xomi + xomi
                x2li = xli + xli
                xndt = (s.d2201 * sin(x2omi + xli - g22) + s.d2211 * sin(xli - g22)
                        + s.d3210 * sin(xomi + xli - g32) + s.d3222 * sin(-xomi + xli - g32)
                        + s.d4410 * sin(x2omi + x2li - g44) + s.d4422 * sin(x2li - g44)
                        + s.d5220 * sin(xomi + xli - g52) + s.d5232 * sin(-xomi + xli - g52)
                        + s.d5421 * sin(xomi + x2li - g54) + s.d5433 * sin(-xomi + x2li - g54))
                xldot = xni + s.xfact
                xnddt = (s.d2201 * cos(x2omi + xli - g22) + s.d2211 * cos(xli - g22)
                         + s.d3210 * cos(xomi + xli - g32) + s.d3222 * cos(-xomi + xli - g32)
                         + s.d5220 * cos(xomi + xli - g52) + s.d5232 * cos(-xomi + xli - g52)
                         + 2.0 * (s.d4410 * cos(x2omi + x2li - g44) + s.d4422 * cos(x2li - g44)
                                  + s.d5421 * cos(xomi + x2li - g54) + s.d5433 * cos(-xomi + x2li - g54)))
                xnddt = xnddt * xldot
            if fabs(t - atime) >= stepp:
                s.xli = xli + xldot * delt + xndt * step2
                s.xni = xni + xndt * delt + xnddt * step2
                s.atime = atime + delt
            else:
                ft = t - atime
                break
        nm = s.xni + xndt * ft + xnddt * ft * ft * 0.5
        xl = s.xli + xldot * ft + xndt * ft * ft * 0.5
        if s.irez != 1:
            mm = xl - 2.0 * nodem + 2.0 * theta
        else:
            mm = xl - nodem - argpm + theta
        dndt = nm - no
        nm = no + dndt
    return em, argpm, inclm, mm, nodem, nm


def _sgp4(s, tsince):
    temp4 = 1.5e-12
    vkmpersec = RADIUS_KM * XKE / 60.0
    t = tsince

    # secular gravity and atmospheric drag
    xmdf = s.mo + s.mdot * t
    argpdf = s.argpo + s.argpdot * t
    nodedf = s.nodeo + s.nodedot * t
    argpm = argpdf
    mm = xmdf
    t2 = t * t
    nodem = nodedf + s.nodecf * t2
    tempa = 1.0 - s.cc1 * t
    tempe = s.bstar * s.cc4 * t
    templ = s.t2cof * t2

    if s.isimp != 1:
        delomg = s.omgcof * t
        delmtemp = 1.0 + s.eta * cos(xmdf)
        delm = s.xmcof * (delmtemp * delmtemp * delmtemp - s.delmo)
        temp = delomg + delm
        mm = xmdf + temp
        argpm = argpdf - temp
        t3 = t2 * t
        t4 = t3 * t
        tempa = tempa - s.d2 * t2 - s.d3 * t3 - s.d4 * t4
        tempe = tempe + s.bstar * s.cc5 * (sin(mm) - s.sinmao)
        templ = templ + s.t3cof * t3 + t4 * (s.t4cof + t * s.t5cof)

    nm = s.no_unkozai
    em = s.ecco
    inclm = s.inclo
    if s.method == "d":
        em, argpm, inclm, mm, nodem, nm = _dspace(s, t, t, em, argpm, inclm, mm, nodem)

    if nm <= 0.0:
        raise PropagationError(2, f"mean motion {nm} is not positive")
    am = (XKE / nm) ** X2O3 * tempa * tempa
    nm = XKE / am ** 1.5
    em = em - tempe
    if em >= 1.0 or em < -0.001:
        raise PropagationError(1, f"mean eccentricity {em} out of range")
    if em < 1.0e-6:
        em = 1.0e-6
    mm = mm + s.no_unkozai * templ
    xlm = mm + argpm + nodem
    nodem = fmod(nodem, TWOPI)
    argpm = fmod(argpm, TWOPI)
    xlm = fmod(xlm, TWOPI)
    mm = fmod(xlm - argpm - nodem, TWOPI)

    sinim, cosim = sin(inclm), cos(inclm)

    # lunar-solar periodics
    ep, xincp, argpp, nodep, mp = em, inclm, argpm, nodem, mm
    sinip, cosip = sinim, cosim
    aycof, xlcof = s.aycof, s.xlcof
    con41, x1mth2, x7thm1 = s.con41, s.x1mth2, s.x7thm1
    if s.method == "d":
        ep, xincp, nodep, argpp, mp = _dpper(s, t, False, ep, xincp, nodep, argpp, mp)
        if xincp < 0.0:
            xincp = -xincp
            nodep = nodep + pi
            argpp = argpp - pi
        if ep < 0.0 or ep > 1.0:
            raise PropagationError(3, f"perturbed eccentricity {ep} out of range")
        sinip, cosip = sin(xincp), cos(xincp)
        aycof = -0.5 * J3OJ2 * sinip
        if fabs(cosip + 1.0) > 1.5e-12:
            xlcof = -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip)
        else:
            xlcof = -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / temp4

    # long-period periodics
    axnl = ep * cos(argpp)
    temp = 1.0 / (am * (1.0 - ep * ep))
    aynl = ep * sin(argpp) + temp * aycof
    xl = mp + argpp + nodep + temp * xlcof * axnl

    # Kepler's equation in the equinoctial-like variables
    u = fmod(xl - nodep, TWOPI)
    eo1 = u
    tem5 = 9999.9
    ktr = 1
    while fabs(tem5) >= 1.0e-12 and ktr <= 10:
        sineo1, coseo1 = sin(eo1), cos(eo1)
        tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl
        tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5
        if fabs(tem5) >= 0.95:
            tem5 = 0.95 if tem5 > 0.0 else -0.95
        eo1 = eo1 + tem5
        ktr += 1

    # short-period preliminary quantities
    ecose = axnl * coseo1 + aynl * sineo1
    esine = axnl * sineo1 - aynl * coseo1
    el2 = axnl * axnl + aynl * aynl
    pl = am * (1.0 - el2)
    if pl < 0.0:
        raise PropagationError(4, f"semi-latus rectum {pl} is negative")
    rl = am * (1.0 - ecose)
    rdotl = sqrt(am) * esine / rl
    rvdotl = sqrt(pl) / rl
    betal = sqrt(1.0 - el2)
    temp = esine / (1.0 + betal)
    sinu = am / rl * (sineo1 - aynl - axnl * temp)
    cosu = am / rl * (coseo1 - axnl + aynl * temp)
    su = atan2(sinu, cosu)
    sin2u = (cosu + cosu) * sinu
    cos2u = 1.0 - 2.0 * sinu * sinu
    temp = 1.0 / pl
    temp1 = 0.5 * J2 * temp
    temp2 = temp1 * temp

    if s.method == "d":
        cosisq = cosip * cosip
        con41 = 3.0 * cosisq - 1.0
        x1mth2 = 1.0 - cosisq
        x7thm1 = 7.0 * cosisq - 1.0

    # short-period periodics
    mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) + 0.5 * temp1 * x1mth2 * cos2u
    su = su - 0.25 * temp2 * x7thm1 * sin2u
    xnode = nodep + 1.5 * temp2 * cosip * sin2u
    xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u
    mvt = rdotl - nm * temp1 * x1mth2 * sin2u / XKE
    rvdot = rvdotl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / XKE

    # orientation vectors
    sinsu, cossu = sin(su), cos(su)
    snod, cnod = sin(xnode), cos(xnode)
    sini, cosi = sin(xinc), cos(xinc)
    xmx = -snod * cosi
    xmy = cnod * cosi
    ux = xmx * sinsu + cnod * cossu
    uy = xmy * sinsu + snod * cossu
    uz = sini * sinsu
    vx = xmx * cossu - cnod * sinsu
    vy = xmy * cossu - snod * sinsu
    vz = sini * cossu

    if mrt < 1.0:
        raise PropagationError(6, "the satellite has decayed")
    r = (mrt * ux * RADIUS_KM, mrt * uy * RADIUS_KM, mrt * uz * RADIUS_KM)
    v = ((mvt * ux + rvdot * vx) * vkmpersec, (mvt * uy + rvdot * vy) * vkmpersec,
         (mvt * uz + rvdot * vz) * vkmpersec)
    return r, v
