# Original template provided by ML for Microscopy Hackathon 3
# Original author: Roberto Reis (@rmsreis)
# Source: https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/02-auto-alignment/baseline_submission.py


"""Baseline for Challenge 2: TEM-view's public example (tools/temview-py/examples/auto_focus_stig.py) as a
submission. TEM focus and stigmation only; the corrector is left as found. Beat it."""
import math

GOOD_FIT = 0.4


def _measure(tem):
    r = tem.analyze("fit_ctf")["result"]
    ok = r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25
    return r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"], ok


def _signed(tem, step=20):
    df1, a, ang, ok = _measure(tem)
    knob = tem.state()["defocus_nm"]
    tem.set(defocus_nm=knob + step)
    df2, _, _, ok2 = _measure(tem)
    tem.set(defocus_nm=knob)
    if ok2 and abs((df2 - df1) + step) < abs((df2 - df1) - step):
        df1 = -df1
    return df1, a, ang, ok


def _stig(tem, a_nm, a_deg, cap=60):
    a_nm = min(a_nm, cap)
    k = tem.state()["aberrations"]
    kx, ky = k["A1"] * math.cos(math.radians(2 * k["A1a"])), k["A1"] * math.sin(math.radians(2 * k["A1a"]))
    mx, my = a_nm * math.cos(math.radians(2 * a_deg)), a_nm * math.sin(math.radians(2 * a_deg))
    nx, ny = kx - mx, ky - my
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))


def _move(tem, target, measured):
    tem.set(defocus_nm=tem.state()["defocus_nm"] + (target - measured))


def align(tem, task):
    if task["id"] != "tem-focus-stig":
        return
    target = task["target"]["df_true_nm"]
    start = tem.state()["defocus_nm"]
    for off in (0, -60, 60, -120, 120):
        tem.set(defocus_nm=start + off)
        df, a, ang, ok = _signed(tem)
        if ok:
            break
    else:
        return
    _move(tem, -80, df)
    last = None
    for _ in range(4):
        df, a, ang, ok = _measure(tem)
        if ok:
            last = df
            if a > 0.3:
                _stig(tem, a, ang)
    if last is not None:
        _move(tem, target, last)
    df, a, ang, ok = _signed(tem)
    if ok:
        _move(tem, target, df)
