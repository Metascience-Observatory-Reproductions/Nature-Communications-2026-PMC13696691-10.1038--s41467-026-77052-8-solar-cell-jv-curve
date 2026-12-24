"""Compare Fig. 5b of the article PDF with the Source Data sheet "Figure 5b".

Fig. 5b is vector graphics: every plotted point is a small filled square. This script reads the
squares of the two curves ("FAMA", light orange; "Passivated FAMA", dark red) from page 9 of
sources/<doi>.pdf, converts their centres to volts and mA/cm2 with the panel's tick labels, pairs
them in drawing order with the sheet rows, and writes

  figure_points.csv           one row per plotted square: position, paired sheet row, differences
  figure_comparison.csv       one row per curve: counts and differences
  overlays/figure_5b_replot.png   the sheet's values replotted with the measured square centres
                                  (no published pixels: the article is CC BY-NC-ND)
  sources/overlays_local/figure_5b_overlay.png  the published panel with the sheet drawn on top
                                  (kept locally, not committed)

Run replay.py first (reads compare.csv to colour the reproduced cells).
"""
import csv
import os

import fitz  # PyMuPDF
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PDF = "sources/10.1038--s41467-026-77052-8.pdf"
DATA = "Nature-Communications-2026-PMC13696691-10.1038--s41467-026-77052-8-solar-cell-jv-curve.csv"
PAGE = 8                                    # page 9 (0-based 8)
PANEL = fitz.Rect(228, 48, 380, 172)        # crop of panel b, PDF points
PLOT = fitz.Rect(250, 55, 375, 148)         # plotting area (with margin)
LEGEND = fitz.Rect(256.236, 70.242, 334.943, 89.406)  # legend box (black stroked rectangle)
CURVES = {"FAMA": (0.98823, 0.57255, 0.44314), "Passivated FAMA": (0.79608, 0.094118, 0.11372)}
TOL_V, TOL_J = 0.001, 0.15                  # agreement tolerance, V and mA/cm2


def calibration(page):
    """Axis calibration from the panel's own tick labels (the labels are outlined glyphs).

    x: the decimal point of each label "0.0" ... "1.2" sits centred under its tick.
    y: the vertical centre of the glyphs "0" and the "5" of "25" (left of the axis).
    """
    dots = sorted((r.x0 + r.x1) / 2 for r in
                  (fitz.Rect(d["rect"]) for d in page.get_drawings()
                   if d.get("fill") and max(d["fill"]) < 0.3 and len(d["items"]) == 1 and d["items"][0][0] == "re")
                  if r.intersects(fitz.Rect(250, 153, 375, 155)))
    assert len(dots) == 7, dots                 # labels 0.0, 0.2, ..., 1.2
    glyphs = [fitz.Rect(d["rect"]) for d in page.get_drawings()
              if d.get("fill") and max(d["fill"]) < 0.3 and fitz.Rect(d["rect"]).x0 > 246 and fitz.Rect(d["rect"]).x1 < 250.5
              and fitz.Rect(d["rect"]).y1 < 148]
    y_label = {round(25 - 5 * i): (g.y0 + g.y1) / 2 for i, g in enumerate(sorted(glyphs, key=lambda g: g.y0))}
    assert sorted(y_label) == [0, 5, 10, 15, 20, 25], y_label
    xv = lambda x: (x - dots[0]) / ((dots[-1] - dots[0]) / 1.2)
    yv = lambda y: (y_label[0] - y) / ((y_label[0] - y_label[25]) / 25)
    xp = lambda v: dots[0] + v * (dots[-1] - dots[0]) / 1.2
    yp = lambda j: y_label[0] - j * (y_label[0] - y_label[25]) / 25
    return xv, yv, xp, yp, dots, y_label


def squares(page, colour):
    out = []
    for d in page.get_drawings():
        f = d.get("fill")
        if not f or len(d["items"]) != 1 or d["items"][0][0] != "re":
            continue
        if max(abs(a - b) for a, b in zip(f, colour)) > 0.002:
            continue
        r = d["items"][0][1]
        if not r.intersects(PLOT) or LEGEND.contains(r):
            continue
        out.append(r)
    return out


def main():
    doc = fitz.open(PDF)
    page = doc[PAGE]
    xv, yv, xp, yp, dots, y_label = calibration(page)
    rows = list(csv.DictReader(open(DATA, newline="")))
    V = np.array([float(r["V"]) for r in rows])
    reproduced = {r["sheet_row"] for r in csv.DictReader(open("compare.csv")) if round(float(r["generated"]), 5) == float(r["published"])}

    points, summary = [], []
    visible = np.where(V >= -1e-9)[0]          # rows plotted inside the axes (V from 1.2 down to 0)
    for col, colour in CURVES.items():
        J = np.array([float(r[col]) for r in rows])
        sq = squares(page, colour)
        rows_k = visible[len(visible) - len(sq):]  # squares are drawn in row order; the first rows (J < 0) are clipped away
        full = np.array([r.width > 3.1 and r.height > 3.1 for r in sq])
        cx = np.array([(r.x0 + r.x1) / 2 for r in sq]); cy = np.array([(r.y0 + r.y1) / 2 for r in sq])
        dv = xv(cx) - V[rows_k]; dj = yv(cy) - J[rows_k]
        for i, k in enumerate(rows_k):
            points.append([col, i, round(cx[i], 3), round(cy[i], 3), int(full[i]), rows[k]["sheet_row"],
                           f"{xv(cx[i]):.5f}", f"{yv(cy[i]):.4f}", rows[k][col], f"{dv[i]:.5f}" if full[i] else "", f"{dj[i]:.4f}" if full[i] else ""])
        ok = full & (np.abs(dv) <= TOL_V) & (np.abs(dj) <= TOL_J)
        summary.append({
            "panel": "5b", "curve": col, "sheet_rows": len(rows),
            "plotted_squares": len(sq), "unclipped_squares": int(full.sum()),
            "unclipped_within_tolerance": int(ok.sum()), "tolerance": f"+-{TOL_V} V, +-{TOL_J} mA/cm2",
            "dV_min": f"{dv[full].min():.5f}", "dV_max": f"{dv[full].max():.5f}",
            "dJ_median": f"{np.median(dj[full]):.4f}", "dJ_min": f"{dj[full].min():.4f}", "dJ_max": f"{dj[full].max():.4f}",
            "reproduced_cells_plotted": sum(rows[k]["sheet_row"] in reproduced for k in rows_k[full]) if col == "Passivated FAMA" else 0,
        })

    with open("figure_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["curve", "square", "x_pt", "y_pt", "unclipped", "sheet_row", "V_from_figure", "J_from_figure", "J_sheet", "dV", "dJ"])
        w.writerows(points)
    with open("figure_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    gap = 144.938 - y_label[0]   # bottom of the axes (end of the right-hand axis line) minus centre of the "0" label
    print(f"Bottom of the axes lies {gap:.3f} pt below the centre of the '0' label = {gap * 25 / (y_label[0] - y_label[25]):.3f} mA/cm2 on this calibration")
    for s in summary:
        print(f"Fig. 5b {s['curve']}: {s['unclipped_within_tolerance']} of {s['unclipped_squares']} unclipped plotted squares equal "
              f"their sheet row ({s['tolerance']}); median J offset {s['dJ_median']} mA/cm2")

    # --- replot (committed): the sheet's values and the square centres measured from the PDF -------------
    os.makedirs("overlays", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    for col, colour in CURVES.items():
        J = np.array([float(r[col]) for r in rows])
        P = [p for p in points if p[0] == col and p[4] == 1]
        ax.plot([float(p[6]) for p in P], [float(p[7]) for p in P], "s", ms=4, mfc="none", mec=colour, mew=0.6,
                label=f"{col}: plotted squares in the PDF ({len(P)} unclipped)")
        if col == "Passivated FAMA":
            rep = np.array([r["sheet_row"] in reproduced for r in rows])
            ax.plot(V[rep], J[rep], ".", ms=1.5, color="red", label=f"{col}: sheet cells reproduced by replay.py ({rep.sum()})")
            ax.plot(V[~rep], J[~rep], ".", ms=4, color="blue")
        else:
            ax.plot(V, J, ".", ms=1.5, color="blue", label=f"{col}: sheet values (no generator found)")
    ax.set_xlim(xv(253.765), xv(372.104)); ax.set_ylim(yv(144.938), yv(58.259))
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Current density (mA/cm$^2$)")
    s0, s1 = summary
    ax.set_title(f"Fig. 5b replotted from Source Data sheet 'Figure 5b'\n"
                 f"{s0['unclipped_within_tolerance'] + s1['unclipped_within_tolerance']} of {s0['unclipped_squares'] + s1['unclipped_squares']} "
                 f"unclipped plotted squares equal a sheet row (±{TOL_V} V, ±{TOL_J} mA/cm²)", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout(); fig.savefig("overlays/figure_5b_replot.png"); plt.close(fig)

    # --- local overlay on the published panel (not committed) -----------------------------------------------
    os.makedirs("sources/overlays_local", exist_ok=True)
    zoom = 6
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=PANEL)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.8), dpi=110)
    for a in axs:
        a.imshow(img); a.axis("off")
    to_px = lambda x, y: ((x - PANEL.x0) * zoom, (y - PANEL.y0) * zoom)
    for col in CURVES:
        J = np.array([float(r[col]) for r in rows])
        m = (V >= 0) & (J >= 0)
        px, py = to_px(xp(V[m]), yp(J[m]))
        colr = "yellow" if col == "Passivated FAMA" else "blue"  # yellow: red would not show on the dark red curve
        axs[1].plot(px, py, ".", ms=0.8, color=colr, label=f"sheet column '{col}'")
    axs[0].set_title("Fig. 5b as published")
    axs[1].set_title("with the Source Data values drawn on the panel's tick-label calibration")
    axs[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig("sources/overlays_local/figure_5b_overlay.png"); plt.close(fig)


if __name__ == "__main__":
    main()
