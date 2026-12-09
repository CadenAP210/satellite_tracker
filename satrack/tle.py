"""Reading two-line element sets (TLEs).

A TLE is the standard format for publishing a satellite's mean orbital elements, for example
by CelesTrak and Space-Track:

    ISS (ZARYA)
    1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927
    2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537

Each line ends in a modulo-10 checksum. Exponents are implied ("-11606-4" is -0.11606e-4).
"""

from math import floor, pi

from .sgp4 import Satellite

DEG = pi / 180.0
MINUTES_PER_DAY = 1440.0


class TLEError(ValueError):
    pass


def checksum(line):
    """Digits count their value, minus signs count one, everything else zero."""
    total = 0
    for c in line[:68]:
        if c.isdigit():
            total += int(c)
        elif c == "-":
            total += 1
    return total % 10


def _implied_exponent(field):
    """'-11606-4' -> -0.11606e-4, ' 00000-0' -> 0."""
    field = field.strip()
    if not field:
        return 0.0
    sign = -1.0 if field[0] == "-" else 1.0
    field = field.lstrip("+-")
    mantissa, exponent = field[:-2], field[-2:]
    return sign * float("0." + mantissa) * 10.0 ** int(exponent)


def jday(year, mon, day, hr=0, minute=0, sec=0.0):
    """Julian date of a Gregorian calendar date (valid 1900 to 2100)."""
    return (367.0 * year - floor(7 * (year + floor((mon + 9) / 12.0)) * 0.25) + floor(275 * mon / 9.0)
            + day + 1721013.5 + ((sec / 60.0 + minute) / 60.0 + hr) / 24.0)


def parse(line1, line2, name="", check=True):
    """Parse a two-line element set into an initialised Satellite."""
    line1, line2 = line1.rstrip(), line2.rstrip()
    if len(line1) < 69 or len(line2) < 69 or line1[0] != "1" or line2[0] != "2":
        raise TLEError("not a two-line element set")
    if check:
        for n, line in ((1, line1), (2, line2)):
            if not line[68].isdigit() or checksum(line) != int(line[68]):
                raise TLEError(f"checksum mismatch on line {n}")
    satnum = line1[2:7].strip()
    if line2[2:7].strip() != satnum:
        raise TLEError("the two lines are for different satellites")

    yy = int(line1[18:20])
    year = 2000 + yy if yy < 57 else 1900 + yy  # the format's two-digit-year rule
    epoch_days = float(line1[20:32])
    epoch_jd = jday(year, 1, 0) + epoch_days

    bstar = _implied_exponent(line1[53:61])
    inclo = float(line2[8:16]) * DEG
    nodeo = float(line2[17:25]) * DEG
    ecco = float("0." + line2[26:33].strip())
    argpo = float(line2[34:42]) * DEG
    mo = float(line2[43:51]) * DEG
    no_kozai = float(line2[52:63]) * 2.0 * pi / MINUTES_PER_DAY  # rev/day -> rad/min

    return Satellite(satnum=satnum, epoch_jd=epoch_jd, bstar=bstar, ecco=ecco, inclo=inclo, nodeo=nodeo,
                     argpo=argpo, mo=mo, no_kozai=no_kozai, name=name.strip())


def read(text, check=True):
    """All element sets in a text, with or without name lines."""
    lines = [l.rstrip() for l in text.splitlines() if l.strip() and not l.startswith("#")]
    sats, name, i = [], "", 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            sats.append(parse(lines[i], lines[i + 1], name, check))
            name, i = "", i + 2
        else:
            name, i = lines[i], i + 1
    return sats
