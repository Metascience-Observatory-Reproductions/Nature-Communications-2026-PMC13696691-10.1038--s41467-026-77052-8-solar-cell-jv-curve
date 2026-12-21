"""Regenerate the "Passivated FAMA" column of the Source Data sheet "Figure 5b" and compare it cell by cell.

The column (current density of the passivated FAMA solar cell, mA/cm2, at 1,300 voltages from
1.2 V down to -0.099 V) equals a single-diode solar-cell curve plus 0.02 x NumPy default_rng(42)
normal draws, one draw per row in row order, printed to 5 decimals.

NumPy only. Writes compare.csv; exits 1 if a cell counted as reproduced differs from the sheet.
"""
import csv
import sys

import numpy as np

DATA = "Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv"

# Single-diode model: J = Jph - J0*(exp((V + J*Rs)/(n*kT/q)) - 1) - (V + J*Rs)/Rsh
K_B = 1.380649e-23          # J/K
Q = 1.602176634e-19         # C
T = 300.0                   # K
N_IDEAL = 1.2               # ideality factor
A = N_IDEAL * K_B * T / Q   # n*kT/q, V
VOC = 1.198                 # V, sets J0 = Jph/(exp(Voc/A) - 1)
RSH = 10.0                  # shunt resistance, kOhm cm2 (V per mA/cm2)
JPH = 25.0449705            # photocurrent, mA/cm2 (fitted, see README)
RS = 0.00220038925          # series resistance, kOhm cm2 (fitted, see README)
NOISE = 0.02                # mA/cm2 per standard normal draw
NOT_CLAIMED = {"5", "8"}    # sheet rows C5 and C8: 0.55 and 0.54 units of the 5th decimal off (README, "Not explained")
J0 = JPH / (np.exp(VOC / A) - 1)


def diode_current(v):
    """Solve the implicit single-diode equation for J at voltage v (Newton's method)."""
    j = JPH
    for _ in range(100):
        vd = v + j * RS
        g = JPH - J0 * (np.exp(vd / A) - 1) - vd / RSH - j
        dg = -J0 * RS / A * np.exp(vd / A) - RS / RSH - 1
        step = g / dg
        j = j - step
        if step == 0:
            break
    return j


def main():
    with open(DATA, newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    volts = np.linspace(1.2, -0.099, n)
    z = np.random.default_rng(42).standard_normal(n)
    generated = np.array([diode_current(v) for v in volts]) + NOISE * z

    out, n_ok, missed, bad = [], 0, [], []
    for i, r in enumerate(rows):
        pub = float(r["Passivated FAMA"])
        assert abs(float(r["V"]) - volts[i]) < 1e-9, "voltage grid differs from the sheet"
        gen = float(generated[i])
        d = pub - gen
        ok = round(gen, 5) == pub
        n_ok += ok
        if not ok:
            missed.append((r["sheet_row"], pub, gen))
            if r["sheet_row"] not in NOT_CLAIMED:
                bad.append(r["sheet_row"])
        out.append([r["sheet_row"], i, r["V"], r["Passivated FAMA"], repr(gen), "0" if d == 0 else f"{d:.2e}"])

    with open("compare.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet_row", "draw", "V", "published", "generated", "diff"])
        w.writerows(out)

    print(f"Sheet 'Figure 5b', column 'Passivated FAMA': {n} cells (rows 4-{n + 3}), draws 0-{n - 1} of default_rng(42).")
    for row, pub, gen in missed:
        print(f"  {'not claimed' if row in NOT_CLAIMED else 'MISMATCH'}: C{row} published {pub:.5f}, generated {gen:.7f} (off by {abs(pub - gen) * 1e5:.2f} units of the 5th decimal)")
    print(f"Largest |published - generated|: {np.max(np.abs([float(o[3]) - float(o[4]) for o in out])):.2e}")
    n_claimed = n - len(NOT_CLAIMED)
    print(f"{n_claimed - len(bad)} of {n_claimed} claimed cells of 'Passivated FAMA' reproduced at the printed precision "
          f"({len(NOT_CLAIMED)} further cells are not claimed).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
