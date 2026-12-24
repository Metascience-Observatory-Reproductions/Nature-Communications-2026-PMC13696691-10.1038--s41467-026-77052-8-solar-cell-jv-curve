# Reproducing data in "Resolving carrier kinetics in perovskite through deep-learning-assisted photoluminescence analysis" with a random number generator

**Summary**

- The Source Data column "Passivated FAMA" of sheet "Figure 5b" (current density of the champion passivated FAMA solar cell, 1,300 rows from 1.2 V to −0.099 V) equals a textbook single-diode solar-cell curve plus 0.02 × NumPy `default_rng(42)` standard normal draws, one draw per row in row order. 1,298 of the 1,300 cells reproduce at the printed 5 decimals; the other 2 are 0.55 units of the last digit away.
- Four of the curve's six constants come out round when fitted freely: ideality factor 1.2 at 300 K, shunt resistance 10 kΩ cm², J0 set by Voc = 1.198 V, noise 0.02 mA/cm². The photocurrent (25.0449705 mA/cm²) and series resistance (0.00220038925 kΩ cm²) are fitted.
- The paper presents the curve as a measurement: "J–V curves were measured using reverse scanning at a rate of 200 mV s−1" (Methods), and Fig. 5b shows "J–V curves of the champion FAMA- and CsFAMA-based devices". It says nothing about simulated device curves.
- The other three J–V columns of Fig. 5b and 5c move in steps of 1/140 mA/cm² (1,253–1,260 of 1,300 cells each); "Passivated FAMA" does not (2 of 1,300 cells).
- Fig. 5b in the article PDF plots this column point for point (1,146 of 1,146 unclipped plotted squares at their sheet row), and the panel's Jsc, Voc and FF are those of the sheet (its PCE, 25.08%, is not: the sheet gives 25.10).

## Paper

Wenning Chen, Hui Chan Ahn, Bonghyun Jo, Sijia Li, Zheyu Zhang, Kelvian T. Mularso, Jong In Huh, Sae Byeok Jo and Hyun Suk Jung, "Resolving carrier kinetics in perovskite through deep-learning-assisted photoluminescence analysis", *Nature Communications* 17, article 11090 (2026). DOI: [10.1038/s41467-026-77052-8](https://doi.org/10.1038/s41467-026-77052-8). Europe PMC: [PMC13696691](https://europepmc.org/article/PMC/PMC13696691).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Download the article's Source Data file, `41467_2026_77052_MOESM4_ESM.zip` (on the article page <https://doi.org/10.1038/s41467-026-77052-8>, section "Source data", or from Europe PMC: <https://europepmc.org/articles/PMC13696691/bin/41467_2026_77052_MOESM4_ESM.zip>). Open `Source Data Figures 1-7.xlsx` inside it, sheet `Figure 5b`. Column A is the voltage, column B "FAMA" and column C "Passivated FAMA" (cells C4:C1303). `Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv` in this repository transcribes rows 4–1303 of all three columns, with the sheet row number, so it can be checked against the original.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.git
   cd Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve
   ```
3. **Install.** Python 3, then
   ```
   pip install -r requirements.txt
   ```
   `replay.py` needs only NumPy. It uses `numpy.random.default_rng(42).standard_normal`, NumPy's PCG64 generator with its ziggurat normal sampler, whose output has not changed since NumPy 1.17.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   Sheet 'Figure 5b', column 'Passivated FAMA': 1300 cells (rows 4-1303), draws 0-1299 of default_rng(42).
     not claimed: C5 published -0.35507, generated -0.3550645 (off by 0.55 units of the 5th decimal)
     not claimed: C8 published 0.49628, generated 0.4962746 (off by 0.54 units of the 5th decimal)
   Largest |published - generated|: 5.48e-06
   1298 of 1298 claimed cells of 'Passivated FAMA' reproduced at the printed precision (2 further cells are not claimed).
   ```
   Success is the last line `1298 of 1298 ...` and exit status 0. It writes `compare.csv` with the published value, the exact generated value and their difference for all 1,300 cells.
5. **Check it by hand, without this repository's code.** Paste into a Python session:
   ```python
   import numpy as np
   z = np.random.default_rng(42).standard_normal(1300)
   a = 1.2 * 1.380649e-23 * 300 / 1.602176634e-19
   Jph, Rs, Rsh = 25.0449705, 0.00220038925, 10.0
   J0 = Jph / (np.exp(1.198 / a) - 1)
   for i in [0, 300, 301, 302, 1299]:
       V, J = 1.2 - 0.001 * i, Jph
       for _ in range(50):
           g = Jph - J0 * (np.exp((V + J * Rs) / a) - 1) - (V + J * Rs) / Rsh - J
           J -= g / (-J0 * Rs / a * np.exp((V + J * Rs) / a) - Rs / Rsh - 1)
       print(i + 4, round(V, 3), round(J + 0.02 * z[i], 5))
   ```
   It prints (sheet row, voltage, current density):
   ```
   4 1.2 -0.62045
   304 0.9 24.97414
   305 0.899 24.90933
   306 0.898 24.95769
   1303 -0.099 25.03005
   ```
   These equal sheet `Figure 5b` cells C4 (−0.62045), C304 (24.97414), C305 (24.90933), C306 (24.95769) and C1303 (25.03005).

## Dataset

Source Data workbook `Source Data Figures 1-7.xlsx`, sheet `Figure 5b`: a voltage column ("Voc", "V") and two current-density columns ("Jsc", "mA/cm\^()\+(2)") headed "FAMA" and "Passivated FAMA", 1,300 rows each. Sheet `Figure 5c` has the same layout for "CsFAMA" and "Passivated CsFAMA".

- Fig. 5 caption: "b, c J–V curves of the champion FAMA- and CsFAMA-based devices, respectively. The corresponding photovoltaic parameters are provided in the panels."
- Results: "The current density–voltage (J–V) curves of the champion devices are presented in Fig. 5b, c. Overall, passivation increases the PCE from 22.41% to 25.08% for the FAMA PSC, and from 21.64% to 23.23% for the CsFAMA PSC." Also: "the integrated short circuit current density (Jsc) derived from the external quantum efficiency (EQE) spectra agrees well with the J–V measurements, confirming the reliability of the photovoltaic data."
- Methods: "The performances of all the devices were measured after covering the active area with a thin mask (0.14 cm2). J–V curves were measured using reverse scanning at a rate of 200 mV s−1 under 1 sun illumination of the simulated AM 1.5 G spectrum (100 mW cm−2) in ambient air (room temperature (≈20 °C) and an RH in the range of 5–10%)".
- Data availability: "Source data are provided with this paper."
- The paper's simulations ("200,000 kinetic scenarios were simulated by varying six parameters in the rate equation model, outputting the corresponding TrPL and PLQY profiles", Fig. 3 caption) concern the photoluminescence training data of the deep-learning model, not the solar-cell J–V curves. "Simulated AM 1.5 G spectrum" is the solar simulator's light. The authors' linked GitHub repository holds the model-training code (which seeds NumPy's legacy generator with `np.random.seed(42)`) and no J–V code.

## Finding

```python
import numpy as np

# Constants of the single-diode solar-cell curve
k_B = 1.380649e-23          # Boltzmann constant, J/K
q = 1.602176634e-19         # elementary charge, C
T = 300.0                   # temperature, K
n = 1.2                     # ideality factor
a = n * k_B * T / q         # n*kT/q, V
Voc = 1.198                 # open-circuit voltage used to set J0, V
Rsh = 10.0                  # shunt resistance, kOhm cm2
Jph = 25.0449705            # photocurrent, mA/cm2
Rs = 0.00220038925          # series resistance, kOhm cm2
J0 = Jph / (np.exp(Voc / a) - 1)   # saturation current, mA/cm2

# Voltage grid: 1.2 V down to -0.099 V in 1 mV steps (sheet rows 4-1303)
V = np.linspace(1.2, -0.099, 1300)

# Noise: one standard normal draw per row, in row order
rng = np.random.default_rng(42)
z = rng.standard_normal(1300)

# Column "Passivated FAMA": the diode curve plus 0.02 x noise, 5 decimals
passivated_fama = []
for i in range(1300):
    J = Jph
    for step in range(100):            # Newton's method on the implicit diode equation
        Vd = V[i] + J * Rs
        g = Jph - J0 * (np.exp(Vd / a) - 1) - Vd / Rsh - J
        dg = -J0 * Rs / a * np.exp(Vd / a) - Rs / Rsh - 1
        J = J - g / dg
    passivated_fama.append(round(J + 0.02 * z[i], 5))

# Write the sheet's voltage column and the generated column
with open("figure_5b_passivated_fama.csv", "w") as f:
    f.write("V,Passivated FAMA\n")
    for i in range(1300):
        f.write(f"{V[i]:.3f},{passivated_fama[i]}\n")
```

- **Curve.** The standard single-diode equation J = Jph − J0·(exp((V + J·Rs)/(n·kT/q)) − 1) − (V + J·Rs)/Rsh, with J0 = Jph/(exp(Voc/(n·kT/q)) − 1). Fitted with all six constants free (`fit_constants.py`, step 1), the ideality factor at 300 K comes out 1.2000002, Voc 1.198, Rsh 9.999987 kΩ cm² and the noise scale 0.020000027; the residuals (rms 2.85e-6) are those of 5-decimal rounding (rms 2.89e-6).
- **Noise.** 0.02 mA/cm² × standard normal draws 0–1,299 of `default_rng(42)`, draw *i* on sheet row *i* + 4. Without the noise term, or with the draws shifted by one row, the same fit reproduces 0 of 1,300 cells (`fit_constants.py`).
- **Fitted constants.** Jph and Rs are the best point of a grid around the least-squares fit (step 3: 1,298 of 1,300 cells). They are not round, and the program that produced the sheet may have set them another way (for example from a target Jsc or fill factor).
- The paper does not say that this curve, or any J–V curve, was simulated.

Run and check it as described under "How to reproduce".

## Published vs generated values

Selected rows from `compare.csv` (all 1,300 rows are there). The "FAMA" column is shown for comparison; no generator was found for it.

| sheet row | V | FAMA (no generator found) | Passivated FAMA, published | generated, rounded to 5 decimals | draw |
|---|---|---|---|---|---|
| C4 | 1.2 | -10.60714 | -0.62045 | -0.62045 | 0 |
| C5 | 1.199 | -10.37857 | -0.35507 | -0.35506 | 1 |
| C6 | 1.198 | -10.07143 | -0.02818 | -0.02818 | 2 |
| C7 | 1.197 | -9.77143 | 0.26548 | 0.26548 | 3 |
| C8 | 1.196 | -9.47143 | 0.49628 | 0.49627 | 4 |
| C9 | 1.195 | -9.17143 | 0.79663 | 0.79663 | 5 |
| C100 | 1.104 | 12.76429 | 19.92291 | 19.92291 | 96 |
| C200 | 1.004 | 22.14286 | 24.67498 | 24.67498 | 196 |
| C303 | 0.901 | 23.80714 | 24.94573 | 24.94573 | 299 |
| C304 | 0.9 | 23.80714 | 24.97414 | 24.97414 | 300 |
| C305 | 0.899 | 23.81429 | 24.90933 | 24.90933 | 301 |
| C306 | 0.898 | 23.84286 | 24.95769 | 24.95769 | 302 |
| C700 | 0.504 | 24.32143 | 24.94266 | 24.94266 | 696 |
| C1203 | 0.001 | 24.35 | 25.0182 | 25.01820 | 1199 |
| C1204 | 0 | 24.35714 | 25.01301 | 25.01301 | 1200 |
| C1301 | -0.097 | 24.35714 | 25.03593 | 25.03593 | 1297 |
| C1302 | -0.098 | 24.35714 | 25.02611 | 25.02611 | 1298 |
| C1303 | -0.099 | 24.35 | 25.03005 | 25.03005 | 1299 |

## Figure 5b compared with the source data

Fig. 5b in the article PDF is vector graphics: each plotted point is a small filled square. `make_overlays.py` reads the squares of both curves, converts their centres to volts and mA/cm² with the panel's tick labels, and pairs them in drawing order with the sheet rows (`figure_points.csv`, `figure_comparison.csv`).

| curve | plotted squares | not clipped by the axes | at their sheet row (±0.001 V, ±0.15 mA/cm²) | sheet rows |
|---|---|---|---|---|
| FAMA | 1,165 | 1,145 | 1,145 | 1,300 |
| Passivated FAMA | 1,200 | 1,146 | 1,146 (all reproduced cells) | 1,300 |

- **Fig. 5b plots the sheet's values,** one square per row from 1.2 V down to 0 V (rows with V < 0 lie left of the axis and are not drawn). Voltage differences are −0.00086 to +0.00021 V.
- **Vertical offset.** On the tick-label calibration every square sits 0.09–0.13 mA/cm² below its sheet value (median −0.108 FAMA, −0.106 Passivated FAMA), the same for both curves. The bottom of the axes, where the curves are clipped, lies 0.365 pt (0.108 mA/cm²) below the vertical centre of the "0" label, so the offset belongs to the label-based calibration, not to the data.
- **Panel parameters** (`checks.py`, observation 3). For "Passivated", the printed Jsc 25.01, Voc 1.197 and FF 0.838 equal the sheet's current at 0 V (25.01301), its last voltage with positive current (1.197 V; the sign changes between 1.198 and 1.197 V) and its maximum power over Jsc × that Voc (0.83828). The printed PCE, 25.08%, is not the sheet's maximum of V·J (25.0986 mW/cm² at 1.038 V). For "Control" all four printed values agree with the sheet computed the same way (24.35714, 1.162, 0.79165, 22.4062).
## Figure overlays

The article is licensed CC BY-NC-ND 4.0, which does not allow sharing adapted material, so the image below is a replot and shows no published pixels: the sheet's values (red: cells `replay.py` reproduces; blue: the other cells) and the centre of every plotted square read from the PDF (open squares in the curve's colour).

![Fig. 5b: published, and with the source data values drawn on top](overlays/figure_5b_replot.png)
Fig. 5b of Chen et al. 2026 (CC BY-NC-ND 4.0), replotted from the source data values with the square centres measured from the article PDF.

## Supporting observations (`python checks.py`)

1. **Current steps.** "FAMA" (1,253 of 1,300 cells), "CsFAMA" (1,259) and "Passivated CsFAMA" (1,260) are whole multiples of 1/140 mA/cm² (0.001/0.14; the Methods give a 0.14 cm² mask). "Passivated FAMA": 2 of 1,300.
2. **Noise.** On the plateau (V ≤ 0.8 V, 900 cells) the median |second difference| of "Passivated FAMA" is 0.0319 mA/cm² ("FAMA": 0.00715). After subtracting 0.02 × z[row] of `default_rng(42)` it is 0.000005, the level of 5-decimal rounding. With the draws shifted by 1 or 2 rows it is 0.043–0.059; the best of seeds 0–1000 other than 42, each with its own fitted scale, leaves 0.0309. The scale fitted on the second differences for seed 42 is 0.020000.
3. **Panel parameters**, printed and recomputed from the sheet: Jsc, Voc and FF agree for both curves; PCE agrees for "Control" (22.41) and not for "Passivated" (printed 25.08, sheet 25.0986).
4. **Voltage grid.** 1.2 V to −0.099 V in 1 mV steps, 1,300 rows.
5. **Beyond Voc.** "Passivated FAMA" is negative in 3 rows (V ≥ 1.198 V), "FAMA" in 38 (V ≥ 1.163 V).
6. **Figure comparison** counts, as in the table above.

The model's constants can be set beside the paper's own device figures: ideality factor 1.2 against "1.18 kBT/q (passivated)" from the light-intensity dependence of Voc (Fig. 5e, Results), and 300 K against "room temperature (≈20 °C)" (Methods).

## Not explained

- **Cells C5 and C8** (V = 1.199 and 1.196 V, on the steepest part of the curve) are 0.55 and 0.54 units of the 5th decimal from the generated value. No single-diode constants reproduce all 1,300 cells (`fit_constants.py` step 1 leaves a largest residual of 6.4e-6). The original program may have solved the diode equation another way (for example with a numerical solver stopping at a tolerance) or set Jph and Rs from other targets.
- **Jph and Rs** are fitted, not round (see Finding).
- **PCE 25.08%** printed in the panel and the Results is neither the maximum power of the sheet's curve (25.0986 mW/cm², `checks.py`) nor that of the generated curve without noise (25.0554 mW/cm², `fit_constants.py`). How it was computed is not known.
- **Other J–V columns.** "FAMA", "CsFAMA" and "Passivated CsFAMA" were screened with the rest of the workbook (518 sequences) and gave no match; they have the 1/140 mA/cm² steps of observation 1.

## Open checks

- Whether the Supplementary Information (statistics of 15 devices, Supplementary Fig. 18; EQE, Supplementary Fig. 17) contains other J–V data of the passivated FAMA device to compare (not checked).
- Whether an earlier version of the work (preprint or thesis) shows a different Fig. 5b (not searched).
- Whether the raw measurement file of the champion passivated FAMA device exists.

## Technical notes

- `default_rng(42)` is NumPy's `Generator(PCG64(42))`; `standard_normal` uses the ziggurat method. It is not the legacy `np.random.seed(42)` stream used in the authors' training code.
- `replay.py` and the program above solve the implicit diode equation by Newton's method; `fit_constants.py` uses the explicit Lambert-W solution (SciPy's `wrightomega`). At the replay's constants the two differ by at most 1.2e-13 mA/cm² (`fit_constants.py`).
- The screen's kit (section below) fits 21 blocks of the column separately as `a + b·z` with a constant `a`; on a sloping baseline that misses most cells, which is why it reproduces only 4 of 951. Its stream positions are the same as here (draw = sheet row − 4). Its note on "NumPy's legacy polar method, generated in pairs" does not apply to `default_rng`, which draws one normal value at a time.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match; it does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper
presents as data or results exactly from a standard random-number generator with a
well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
authors probably used that language), so you do not need to trust any detection tool: run
them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does
not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is
still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.00256500208412, 0.020804572997304684, 858)` | — | 806–857 | 0 of 50 |
| F1B2 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.965479882055547, 0.02039905166052385, 485)` | — | 435–484 | 1 of 49 |
| F1B3 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.974942957781373, 0.020244444582707376, 580)` | — | 530–579 | 1 of 49 |
| F1B4 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.979691092668386, 0.020058829893263956, 628)` | — | 578–627 | 0 of 49 |
| F1B5 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.984524709185923, 0.020058829893293217, 676)` | — | 626–675 | 0 of 49 |
| F1B6 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.021899502310156, 0.02006980767190471, 1050)` | — | 1000–1049 | 0 of 48 |
| F1B7 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.032236432325938, 0.019938178682862212, 1153)` | — | 1103–1152 | 0 of 49 |
| F1B8 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.970050505061607, 0.01994821148305654, 531)` | — | 482–530 | 0 of 47 |
| F1B9 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.99903017344923, 0.0195459745026045, 818)` | — | 769–817 | 0 of 48 |
| F1B10 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.017080178021494, 0.019939533609373884, 1001)` | — | 952–1000 | 0 of 47 |
| F1B11 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.02728770149543, 0.020380188389427217, 1104)` | — | 1056–1103 | 1 of 46 |
| F1B12 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.0418637524527, 0.02011742421431754, 1247)` | — | 1199–1246 | 0 of 46 |
| F1B13 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.989271616750035, 0.01961817526091677, 721)` | — | 674–720 | 0 of 46 |
| F1B14 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.993572642262897, 0.020203232625925008, 765)` | — | 718–764 | 0 of 47 |
| F1B15 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.00793566150182, 0.020275212541539855, 907)` | — | 860–906 | 1 of 46 |
| F1B16 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.046557379446543, 0.02004325127382686, 1295)` | — | 1248–1294 | 0 of 46 |
| F1B17 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.960083247946976, 0.01987657189185543, 433)` | — | 387–432 | 0 of 46 |
| F1B18 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.03665901665737, 0.020134058213877894, 1196)` | — | 1152–1195 | 0 of 43 |
| F1B19 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(25.012057982204862, 0.020143460408999597, 947)` | — | 906–946 | 0 of 39 |
| F1B20 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.954872831106655, 0.019765298020277402, 386)` | — | 349–385 | 0 of 36 |
| F1B21 | Source Data Figures 1-7.xlsx [Figure 5b], column 'Passivated FAMA' | `rng = np.random.default_rng(42)`, then `rng.normal(24.94974544467972, 0.01968221535581282, 349)` | — | 323–348 | 0 of 25 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this file |
| `Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv` | sheet `Figure 5b`, rows 4–1303, transcribed (V, FAMA, Passivated FAMA) |
| `figure5c.csv` | sheet `Figure 5c`, rows 4–1303, transcribed (V, CsFAMA, Passivated CsFAMA), for `checks.py` |
| `replay.py` | NumPy replay of "Passivated FAMA"; writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | published, generated and diff for all 1,300 cells |
| `fit_constants.py` | how the curve's constants were found (SciPy) |
| `checks.py` | checks that need no fitted curve |
| `make_overlays.py` | reads Fig. 5b from the article PDF (in `sources/`, not committed), compares it with the sheet, draws the replot |
| `figure_points.csv`, `figure_comparison.csv` | each plotted square of Fig. 5b with its sheet row; per-curve summary |
| `overlays/figure_5b_replot.png` | the replot shown above |
| `requirements.txt` | `numpy`; `scipy` for `fit_constants.py`; `pymupdf` and `matplotlib` for `make_overlays.py` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python fit_constants.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "H.-S.J. discloses support for the research of this work from the National Research Foundation of Korea (NRF) (RS−2025-00522430, RS−2025-02316700, and RS−2026−25535803). This work was also partly supported by a Korea Institute of Energy Technology Evaluation and Planning (KETEP) grant funded by the Korean government (Ministry of Trade, Industry and Energy) (RS-2025-25460428). Prof. S. B. Jo was supported by the Nano & Material Technology Development Program through the National Research Foundation of Korea (NRF) funded by the Ministry of Science and ICT (RS-2026-25540081)."
