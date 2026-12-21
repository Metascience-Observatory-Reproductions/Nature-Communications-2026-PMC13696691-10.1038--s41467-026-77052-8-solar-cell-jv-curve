"""Checks on the Source Data sheets "Figure 5b" and "Figure 5c" that need no fitted curve.

Reads the transcription of sheet "Figure 5b" in this repository and, for observation 1, the four
J-V columns of sheets "Figure 5b" and "Figure 5c" (Figure 5c is transcribed in figure5c.csv).
Observation 6 reads figure_comparison.csv, written by make_overlays.py.
"""
import csv

import numpy as np

DATA = "Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv"
rows = list(csv.DictReader(open(DATA, newline="")))
V = np.array([float(r["V"]) for r in rows])
FAMA = np.array([float(r["FAMA"]) for r in rows])
PASS = np.array([float(r["Passivated FAMA"]) for r in rows])
rows_c = list(csv.DictReader(open("figure5c.csv", newline="")))
CS = np.array([float(r["CsFAMA"]) for r in rows_c])
PCS = np.array([float(r["Passivated CsFAMA"]) for r in rows_c])
n = len(V)
plateau = V <= 0.8 + 1e-9            # rows where the curve is nearly a straight line


def on_grid(c, step):
    """Cells equal (to 5 decimals) to a whole multiple of `step`."""
    return int(np.sum(np.abs(c - np.round(np.round(c / step) * step, 5)) < 1e-9))


def med_d2(c):
    return float(np.median(np.abs(np.diff(c[plateau], 2))))


print("1. Current resolution. Cells that are whole multiples of 1/140 mA/cm2 (0.00714 = 0.001/0.14; the Methods give a 0.14 cm2 mask):")
for name, c in [("Figure 5b, FAMA", FAMA), ("Figure 5b, Passivated FAMA", PASS),
                ("Figure 5c, CsFAMA", CS), ("Figure 5c, Passivated CsFAMA", PCS)]:
    print(f"   {name:30s} {on_grid(c, 1 / 140):5d} of {len(c)}")

z = np.random.default_rng(42).standard_normal(n + 5)
print("\n2. Point-to-point noise on the plateau (rows with V <= 0.8 V, "
      f"{plateau.sum()} cells): median |second difference|, mA/cm2")
print(f"   FAMA as published                                   {med_d2(FAMA):.6f}")
print(f"   Passivated FAMA as published                        {med_d2(PASS):.6f}")
print(f"   Passivated FAMA minus 0.02 x z[row], default_rng(42) {med_d2(PASS - 0.02 * z[:n]):.6f}")
for k in (-2, -1, 1, 2):
    zz = np.random.default_rng(42).standard_normal(n + 5)
    shifted = zz[k:k + n] if k > 0 else np.r_[np.zeros(-k), zz[:n + k]]
    print(f"   ... minus 0.02 x z[row {k:+d}]                         {med_d2(PASS - 0.02 * shifted):.6f}")
d2p = np.diff(PASS[plateau], 2)
best = (1.0, None)
for seed in range(1001):
    if seed == 42:
        continue
    zs = np.random.default_rng(seed).standard_normal(n)
    d2z = np.diff(zs[plateau], 2)
    s = float(d2p @ d2z / (d2z @ d2z))                   # best scale for this seed
    m = med_d2(PASS - s * zs)
    best = min(best, (m, seed))
print(f"   lowest value over seeds 0-1000 except 42 (each with its own best scale): {best[0]:.6f} (seed {best[1]})")
d2z = np.diff(z[:n][plateau], 2)
print(f"   scale fitted on the plateau's second differences for seed 42: {d2p @ d2z / (d2z @ d2z):.6f}")
print("   The 5-decimal rounding alone gives second differences of up to 2e-5 (median about 5e-6).")


def params(J):
    """Jsc (J at 0 V), Voc (linear interpolation of the zero crossing), FF and PCE (100 mW/cm2)."""
    jsc = float(J[np.argmin(np.abs(V))])
    i = np.where(np.diff(np.sign(J)) != 0)[0][0]           # sign change between rows i and i+1
    voc = float(V[i] + (V[i + 1] - V[i]) * (0 - J[i]) / (J[i + 1] - J[i]))
    pmax = float(np.max(V * J))
    v_last = float(V[i + 1]) if J[i + 1] > 0 else float(V[i])   # last voltage with positive current
    return jsc, voc, pmax / (jsc * voc), pmax / (jsc * v_last), v_last, V[i], V[i + 1]


# printed in the panel (outlined glyphs in the PDF, read from the rendered page 9)
inset = {"FAMA": ("Control", 24.36, 1.162, 0.792, 22.41), "Passivated FAMA": ("Passivated", 25.01, 1.197, 0.838, 25.08)}
print("\n3. Photovoltaic parameters printed in the Fig. 5b panel, and recomputed from the sheet:")
for name, J in [("FAMA", FAMA), ("Passivated FAMA", PASS)]:
    jsc, voc, ff, ff_last, v_last, va, vb = params(J)
    pmax = float(np.max(V * J))
    lab, pj, pv, pf, pp = inset[name]
    print(f"   {name} (panel row '{lab}'):")
    print(f"      Jsc  printed {pj:.2f}   sheet at 0 V {jsc:.5f}")
    print(f"      Voc  printed {pv:.3f}  sheet: sign change between {va:.3f} and {vb:.3f} V, interpolated {voc:.4f}, last V with J > 0 {v_last:.3f}")
    print(f"      FF   printed {pf:.3f}  max(V*J)/(Jsc*Voc): {ff:.5f} with the interpolated Voc, {ff_last:.5f} with the last V with J > 0")
    print(f"      PCE  printed {pp:.2f}  max(V*J) of the sheet {pmax:.4f} mW/cm2 at {V[np.argmax(V * J)]:.3f} V (100 mW/cm2 illumination)")
print("   Results text: \"passivation increases the PCE from 22.41% to 25.08% for the FAMA PSC\".")

print("\n4. Voltage grid: V runs from 1.2 to -0.099 V in steps of 0.001 V:",
      bool(np.all(np.abs(V - np.round(np.linspace(1.2, -0.099, n), 3)) < 1e-12)), f"({n} rows)")

print("\n5. Rows with J < 0 (beyond Voc): FAMA", int((FAMA < 0).sum()), "rows (V >=",
      f"{V[FAMA < 0].min():.3f} V); Passivated FAMA", int((PASS < 0).sum()), f"rows (V >= {V[PASS < 0].min():.3f} V)")

print("\n6. Fig. 5b in the article PDF against the sheet (figure_comparison.csv, from make_overlays.py):")
for r in csv.DictReader(open("figure_comparison.csv")):
    print(f"   {r['curve']:16s} {r['plotted_squares']} plotted squares ({r['unclipped_squares']} not clipped by the axes); "
          f"{r['unclipped_within_tolerance']} of {r['unclipped_squares']} within {r['tolerance']} of their sheet row; "
          f"dV {r['dV_min']} to {r['dV_max']} V; dJ median {r['dJ_median']} (range {r['dJ_min']} to {r['dJ_max']}) mA/cm2")
