"""How the constants in replay.py were found (needs scipy).

Fits the "Passivated FAMA" column of sheet "Figure 5b" with

    J = Jph - J0*(exp((V + J*Rs)/(n*kT/q)) - 1) - (V + J*Rs)/Rsh + s*z[row],   J0 = Jph/(exp(Voc/(n*kT/q)) - 1)

where z = numpy.random.default_rng(42).standard_normal(1300). Step 1 leaves all six constants free
(T = 300 K). Step 2 fixes the four that came out round and fits Jph and Rs only. Step 3 counts the
cells reproduced at the printed precision on a grid of (Jph, Rs) around the fit; replay.py uses the
best grid point.
"""
import csv

import numpy as np
from scipy.optimize import least_squares
from scipy.special import wrightomega

DATA = "Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv"
rows = list(csv.DictReader(open(DATA, newline="")))
V = np.array([float(r["V"]) for r in rows])
P = np.array([float(r["Passivated FAMA"]) for r in rows])
z = np.random.default_rng(42).standard_normal(len(V))
KT_Q = 1.380649e-23 * 300 / 1.602176634e-19


def diode(jph, rs, rsh, a, voc):
    """Explicit single-diode solution (Lambert W, via the Wright omega function)."""
    j0 = jph / (np.exp(voc / a) - 1)
    L = np.log(rs * j0 * rsh / (a * (rs + rsh))) + rsh * (rs * (jph + j0) + V) / (a * (rs + rsh))
    return (rsh * (jph + j0) - V) / (rs + rsh) - a / rs * np.real(wrightomega(L))


def fit(f, q0):
    return least_squares(lambda q: f(q) - P, q0, x_scale=np.abs(q0), xtol=1e-15, ftol=1e-15, gtol=1e-15).x


def count(curve):
    return int(np.sum(np.round(curve, 5) == P))


m6 = lambda q: diode(q[0], q[1], q[2], q[3] * KT_Q, q[4]) + q[5] * z
q = fit(m6, np.array([25.0, 0.002, 9.0, 1.3, 1.19, 0.03]))
r = m6(q) - P
print("Step 1, six constants free (least squares):")
for name, val in zip(["Jph (mA/cm2)", "Rs (kOhm cm2)", "Rsh (kOhm cm2)", "n (at T = 300 K)", "Voc (V)", "s (mA/cm2)"], q):
    print(f"   {name:18s} {val:.8g}")
print(f"   rms residual {np.sqrt(np.mean(r ** 2)):.2e}, largest {np.abs(r).max():.2e} "
      f"(5-decimal rounding alone: rms {5e-6 / np.sqrt(3):.2e}, largest 5.0e-06)")

m2 = lambda q: diode(q[0], q[1], 10.0, 1.2 * KT_Q, 1.198) + 0.02 * z
q2 = fit(m2, q[:2])
r2 = m2(q2) - P
print("\nStep 2, Rsh = 10, n = 1.2, Voc = 1.198, s = 0.02 fixed; Jph and Rs fitted:")
print(f"   Jph = {q2[0]:.10g}, Rs = {q2[1]:.10g}; rms residual {np.sqrt(np.mean(r2 ** 2)):.2e}, largest {np.abs(r2).max():.2e}; "
      f"{count(m2(q2))} of {len(P)} cells reproduced at 5 decimals")

best = (0, None, None)
for jph in np.round(q2[0] + np.arange(-15, 16) * 1e-7, 7):
    for rs in np.round(q2[1] + np.arange(-30, 31) * 1e-11, 11):
        c = count(m2([jph, rs]))
        if c > best[0]:
            best = (c, jph, rs)
print(f"\nStep 3, grid of Jph (step 1e-7) and Rs (step 1e-11) around step 2: best {best[0]} of {len(P)} cells "
      f"at Jph = {float(best[1])!r}, Rs = {float(best[2])!r}")
print("   With the noise term left out, or with z offset by one row, step 2's fit leaves:")
for label, zz in [("no noise term", 0 * z), ("z[row + 1]", np.r_[z[1:], np.random.default_rng(42).standard_normal(len(V) + 1)[-1]])]:
    mf = lambda q: diode(q[0], q[1], 10.0, 1.2 * KT_Q, 1.198) + 0.02 * zz
    qq = fit(mf, q2)
    rr = mf(qq) - P
    print(f"   {label:14s} rms residual {np.sqrt(np.mean(rr ** 2)):.4f} mA/cm2, {count(mf(qq))} of {len(P)} cells reproduced")

# Newton's method (as in replay.py) against the explicit solution, at the step 3 constants
a = 1.2 * KT_Q
j0 = best[1] / (np.exp(1.198 / a) - 1)
newton = []
for v in V:
    j = best[1]
    for _ in range(100):
        vd = v + j * best[2]
        j = j - (best[1] - j0 * (np.exp(vd / a) - 1) - vd / 10.0 - j) / (-j0 * best[2] / a * np.exp(vd / a) - best[2] / 10.0 - 1)
    newton.append(j)
print(f"\nNewton's method and the explicit solution differ by at most {np.max(np.abs(np.array(newton) - diode(best[1], best[2], 10.0, a, 1.198))):.1e} mA/cm2")
print(f"Maximum power of the curve without noise: {np.max(V * diode(best[1], best[2], 10.0, a, 1.198)):.4f} mW/cm2")
