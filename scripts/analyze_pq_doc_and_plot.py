#!/usr/bin/env python3
"""
Verified quantitative audit, LOO-CV validation, def2-SVP vs def2-TZVPD+D3BJ parity,
and publication-grade vector figure generation for:
  Pirolo (2026), "Biomimetic Plastoquinone Sigma-Spacer Reprogramming for
  Electrochemical pH-Swing Direct Ocean Capture: Iso-Charge Redox Tuning,
  Diffuse Triple-Zeta Benchmarking, and Anionic-Cationic pKa Divergence" (v1.0).

License: PolyForm Noncommercial License 1.0.0
Author: Andrés Sebastián Pirolo (ORCID: 0009-0004-3899-1222)
"""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INTER = Path("/working_dir/c_0d2dcf4f4d376125/artifacts/file_generation/ttl=63d/intermediate")
SVP_JSON = Path("/working_dir/c_0d2dcf4f4d376125/downloads/pq_doc_results.json")
TZ_JSON = Path("/working_dir/c_0d2dcf4f4d376125/downloads/pq_doc_tzvpd_audit.json")

HA_TO_EV = 27.211386245988
HA_TO_KCAL = 627.509474

META = {
    "BQ":           ("Control (Exp. Anchor)", 0,  0.285, 9.85),
    "PQ_core":      ("Control (PQ-9 core)",   0,  0.170, None),
    "PQ_trimethyl": ("Control (PQ-9 ring)",   0,  0.110, None),
    "Duroquinone":  ("Control (Blocked)",     0,  0.050, 11.20),
    "BQ_SO3":       ("Ring-Conjugated",      -1,  0.360, None),
    "BQ_25_diSO3":  ("Ring-Conjugated",      -2,  None,  None),
    "PQ_SO3":       ("Ring-Conjugated (C0)", -1,  None,  None),
    "PQ_F":         ("Ring-Conjugated",       0,  None,  None),
    "NQ_SO3":       ("Ring-Conjugated (NQ)", -1,  None,  None),
    "PQ_CH2SO3":    ("Sigma-Spacer (C1)",    -1,  None,  None),
    "PQ_C2H4SO3":   ("Sigma-Spacer (C2)",    -1,  None,  None),
    "PQ_C3H6SO3":   ("Sigma-Spacer (C3)",    -1,  None,  None),
    "PQ_C2H4COO":   ("Sigma-Spacer (C2-COO)",-1,  None,  None),
    "PQ_C2H4NMe3":  ("Sigma-Spacer (C2-Cat)",+1,  None,  None),
}

svp_raw = json.loads(SVP_JSON.read_text(encoding="utf-8"))["species"]
tz_raw  = json.loads(TZ_JSON.read_text(encoding="utf-8"))["tzvpd"]
e_oh_b3 = svp_raw["OH_minus"]["b3lyp_ha"]

rows = []
for name, (fam, z, exp_e7, exp_pka1) in META.items():
    sq, sqh2, sqhm, sqoh = (
        svp_raw[f"{name}__q"], svp_raw[f"{name}__qh2"],
        svp_raw[f"{name}__qh_m"], svp_raw[f"{name}__q_oh"]
    )
    assert sq["b3lyp_conv"] and sqh2["b3lyp_conv"] and sqhm["b3lyp_conv"] and sqoh["b3lyp_conv"]
    raw_b3_V  = -((sqh2["b3lyp_ha"] - sq["b3lyp_ha"]) * HA_TO_EV) / 2.0
    raw_pbe_V = -((sqh2["pbe_ha"]   - sq["pbe_ha"])   * HA_TO_EV) / 2.0
    dg_dep_b3 = (sqhm["b3lyp_ha"] - sqh2["b3lyp_ha"]) * HA_TO_KCAL
    dg_oh_b3  = (sqoh["b3lyp_ha"] - (sq["b3lyp_ha"] + e_oh_b3)) * HA_TO_KCAL
    rows.append({
        "mediator": name, "family": fam, "z": z, "exp_E7": exp_e7, "exp_pKa1": exp_pka1,
        "raw_b3_V": raw_b3_V, "raw_pbe_V": raw_pbe_V,
        "dG_dep_kcal": dg_dep_b3, "dE_OH_kcal": round(dg_oh_b3, 2),
        "omega_eV": sq["parr_omega_eV"], "lumo_eV": sq["lumo_eV"],
    })

by_name = {r["mediator"]: r for r in rows}

# 1) SVP Calibration + LOO-CV (5 anchors)
anc5 = [r for r in rows if r["exp_E7"] is not None]
off_svp = float(np.mean([r["exp_E7"] - r["raw_b3_V"] for r in anc5]))
for r in rows:
    r["E7_SVP_V"]  = round(r["raw_b3_V"] + off_svp, 3)
    r["E81_SVP_V"] = round(r["E7_SVP_V"] - 0.05916 * 1.1, 3)

mae_svp_in = float(np.mean([abs(r["E7_SVP_V"] - r["exp_E7"]) for r in anc5]) * 1000.0)
loo_svp_errs = []
for hold in anc5:
    tr_off = float(np.mean([r["exp_E7"] - r["raw_b3_V"] for r in anc5 if r["mediator"] != hold["mediator"]]))
    loo_svp_errs.append(abs((hold["raw_b3_V"] + tr_off) - hold["exp_E7"]) * 1000.0)
mae_svp_loo = float(np.mean(loo_svp_errs))

# Relative pKa (SVP) vs BQ and vs PQ_C3H6SO3 (iso-charge z=-1)
dg_bq_svp = by_name["BQ"]["dG_dep_kcal"]
dg_c3_svp = by_name["PQ_C3H6SO3"]["dG_dep_kcal"]
for r in rows:
    r["dpKa_vs_BQ_SVP"] = round((r["dG_dep_kcal"] - dg_bq_svp) / 1.364, 2)
    r["dpKa_vs_C3_SVP"] = round((r["dG_dep_kcal"] - dg_c3_svp) / 1.364, 2)

# 2) TZVPD + D3BJ Audit (7 key species)
TZ_NAMES = ["BQ", "Duroquinone", "BQ_SO3", "PQ_SO3", "PQ_CH2SO3", "PQ_C3H6SO3", "PQ_C2H4NMe3"]
tz_rows = []
for n in TZ_NAMES:
    sq, sqh2, sqhm = tz_raw[f"{n}__q"], tz_raw[f"{n}__qh2"], tz_raw[f"{n}__qh_m"]
    assert sq["b3lyp_conv"] and sqh2["b3lyp_conv"] and sqhm["b3lyp_conv"]
    raw_tz = -((sqh2["b3lyp_ha"] - sq["b3lyp_ha"]) * HA_TO_EV) / 2.0
    dg_tz  = (sqhm["b3lyp_ha"] - sqh2["b3lyp_ha"]) * HA_TO_KCAL
    tz_rows.append({
        "mediator": n, "z": sq["charge"], "exp_E7": by_name[n]["exp_E7"],
        "raw_tz_V": raw_tz, "dG_dep_tz": dg_tz,
    })
tz_by = {r["mediator"]: r for r in tz_rows}
anc3_tz = [r for r in tz_rows if r["exp_E7"] is not None]
off_tz = float(np.mean([r["exp_E7"] - r["raw_tz_V"] for r in anc3_tz]))
dg_bq_tz = tz_by["BQ"]["dG_dep_tz"]
dg_c3_tz = tz_by["PQ_C3H6SO3"]["dG_dep_tz"]
for r in tz_rows:
    r["E7_TZVPD_V"]       = round(r["raw_tz_V"] + off_tz, 3)
    r["E81_TZVPD_V"]      = round(r["E7_TZVPD_V"] - 0.05916 * 1.1, 3)
    r["dpKa_vs_BQ_TZ"]    = round((r["dG_dep_tz"] - dg_bq_tz) / 1.364, 2)
    r["dpKa_vs_C3_TZ"]    = round((r["dG_dep_tz"] - dg_c3_tz) / 1.364, 2)

mae_tz_in = float(np.mean([abs(r["E7_TZVPD_V"] - r["exp_E7"]) for r in anc3_tz]) * 1000.0)
loo_tz_errs = []
for hold in anc3_tz:
    tr_off = float(np.mean([r["exp_E7"] - r["raw_tz_V"] for r in anc3_tz if r["mediator"] != hold["mediator"]]))
    loo_tz_errs.append(abs((hold["raw_tz_V"] + tr_off) - hold["exp_E7"]) * 1000.0)
mae_tz_loo = float(np.mean(loo_tz_errs))

# 3) Linear fits: Sigma-Spacer (C0..C3) and Cross-Functional Parity
c_n = np.array([0, 1, 2, 3], dtype=float)
e_c_svp = np.array([by_name[k]["E7_SVP_V"] for k in ["PQ_SO3", "PQ_CH2SO3", "PQ_C2H4SO3", "PQ_C3H6SO3"]])
sl_e_svp, int_e_svp = [float(x) for x in np.polyfit(c_n, e_c_svp, 1)]
r_e_svp = float(np.corrcoef(c_n, e_c_svp)[0, 1])

c_n_tz = np.array([0, 1, 3], dtype=float)
e_c_tz = np.array([tz_by[k]["E7_TZVPD_V"] for k in ["PQ_SO3", "PQ_CH2SO3", "PQ_C3H6SO3"]])
sl_e_tz, int_e_tz = [float(x) for x in np.polyfit(c_n_tz, e_c_tz, 1)]
r_e_tz = float(np.corrcoef(c_n_tz, e_c_tz)[0, 1])

r_pbe_b3 = float(np.corrcoef([r["raw_b3_V"] for r in rows], [r["raw_pbe_V"] for r in rows])[0, 1])

STATS = {
    "n_quinones": len(rows),
    "n_species_svp": len(svp_raw),
    "n_species_tzvpd": len(tz_raw),
    "mae_svp_in_mV": round(mae_svp_in, 1),
    "mae_svp_loo_mV": round(mae_svp_loo, 1),
    "mae_tz_in_mV": round(mae_tz_in, 1),
    "mae_tz_loo_mV": round(mae_tz_loo, 1),
    "slope_E_svp_V_per_CH2": round(sl_e_svp, 4),
    "r2_E_svp_CH2": round(r_e_svp ** 2, 4),
    "slope_E_tz_V_per_CH2": round(sl_e_tz, 4),
    "r2_E_tz_CH2": round(r_e_tz ** 2, 4),
    "r_pbe_vs_b3lyp_E0": round(r_pbe_b3, 4),
}

print("=== PLASTOQUINONE DOC AUDIT SUMMARY ===")
for k, v in STATS.items():
    print(f"  {k}: {v}")

# Export verified JSON and CSV
with open(INTER / "pq_doc_verified_dataset.json", "w", encoding="utf-8") as f:
    json.dump({"statistics": STATS, "svp_14": rows, "tzvpd_7": tz_rows}, f, indent=2)

with open(INTER / "pq_doc_verified_dataset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mediator", "family", "z", "exp_E7", "E7_SVP_V", "E81_SVP_V",
                "dpKa_vs_BQ_SVP", "dpKa_vs_C3_SVP", "dE_OH_kcal", "parr_omega_eV",
                "E7_TZVPD_V", "E81_TZVPD_V", "dpKa_vs_BQ_TZ", "dpKa_vs_C3_TZ"])
    for r in rows:
        tzm = tz_by.get(r["mediator"], {})
        w.writerow([
            r["mediator"], r["family"], r["z"], r["exp_E7"], r["E7_SVP_V"], r["E81_SVP_V"],
            r["dpKa_vs_BQ_SVP"], r["dpKa_vs_C3_SVP"], r["dE_OH_kcal"], r["omega_eV"],
            tzm.get("E7_TZVPD_V"), tzm.get("E81_TZVPD_V"), tzm.get("dpKa_vs_BQ_TZ"), tzm.get("dpKa_vs_C3_TZ"),
        ])

# ---------------------------------------------------------------------------
# PUBLICATION-GRADE VECTOR FIGURES (PURE WHITE BACKGROUND)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#991B1B"
SLATE = "#475569"

# FIGURE 1: SIGMA-SPACER LINEAR REDOX LAW (SVP & TZVPD) + PBE/B3LYP PARITY
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300,
                               gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})

xn = np.linspace(-0.15, 3.15, 50)
ax1.plot(xn, sl_e_svp * xn + int_e_svp, color=NAVY, ls="--", lw=1.2, alpha=0.85,
         label=f"def2-SVP fit ({sl_e_svp:+.3f} V/CH$_2$, $R^2={r_e_svp**2:.3f}$)")
ax1.plot(xn, sl_e_tz * xn + int_e_tz, color=TEAL, ls="-", lw=1.5,
         label=f"def2-TZVPD+D3BJ ({sl_e_tz:+.3f} V/CH$_2$, $R^2={r_e_tz**2:.3f}$)")

ax1.scatter(c_n, e_c_svp, s=58, color=NAVY, marker="o", edgecolor="white", zorder=4)
ax1.scatter(c_n_tz, e_c_tz, s=68, color=TEAL, marker="D", edgecolor="white", zorder=5)
ax1.axhline(by_name["PQ_trimethyl"]["E7_SVP_V"], color=SLATE, ls=":", lw=1.0,
            label=r"$\mathrm{PQ_{trimethyl}}$ control (+0.079 V)")

for xi, k in zip([0, 1, 2, 3], ["C0: PQ-SO$_3^-$", "C1: PQ-CH$_2$SO$_3^-$", "C2: PQ-C$_2$H$_4$SO$_3^-$", "C3: PQ-C$_3$H$_6$SO$_3^-$"]):
    y_val = e_c_svp[xi]
    ax1.annotate(k, (xi, y_val), xytext=(4, 7 if xi != 3 else 10), textcoords="offset points",
                 fontsize=7.0, color=NAVY, fontweight="bold" if xi == 1 else "normal")

ax1.set_xticks([0, 1, 2, 3])
ax1.set_xticklabels(["0\n(C0)", "1\n(C1)", "2\n(C2)", "3\n(C3)"], fontsize=8.0)
ax1.set_xlim(-0.3, 3.65)
ax1.set_ylim(0.01, 0.43)
ax1.set_xlabel(r"Aliphatic $\sigma$-Spacer Length $n$ ($\mathrm{CH_2}$ units)", fontsize=8.6)
ax1.set_ylabel(r"$E^\circ_{\mathrm{pH7}}$ vs. SHE (V)", fontsize=8.6)
ax1.set_title(r"(a) Iso-Charge ($z=-1$) $\sigma$-Spacer Redox Law", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax1.grid(ls=":", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

# Panel B: PBE vs B3LYP parity across all 14 quinones
x_raw_b3 = np.array([r["raw_b3_V"] for r in rows])
y_raw_pb = np.array([r["raw_pbe_V"] for r in rows])
sl_pb, int_pb = [float(x) for x in np.polyfit(x_raw_b3, y_raw_pb, 1)]
xp = np.linspace(min(x_raw_b3) - 0.04, max(x_raw_b3) + 0.04, 50)
ax2.plot(xp, sl_pb * xp + int_pb, color=AMBER, lw=1.3, ls="--", label=f"Linear fit ($r = {r_pbe_b3:.4f}$)")
for r in rows:
    col = TEAL if "Sigma" in r["family"] else (CRIMSON if "Ring" in r["family"] else NAVY)
    ax2.scatter(r["raw_b3_V"], r["raw_pbe_V"], s=56, color=col, edgecolor="white", lw=0.6, zorder=4)
ax2.text(0.05, 0.94, f"$N = 14$ quinones\n$r = {r_pbe_b3:.4f}$ ($R^2 = {r_pbe_b3**2:.4f}$)\nZero Born bias ($z \\to z$)",
         transform=ax2.transAxes, va="top", fontsize=7.5,
         bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))
ax2.set_xlabel(r"Raw $E_{\mathrm{red}}$ (B3LYP/def2-SVP, V)", fontsize=8.6)
ax2.set_ylabel(r"Raw $E_{\mathrm{red}}$ (PBE/def2-SVP, V)", fontsize=8.6)
ax2.set_title("(b) Cross-Functional Parity (PBE vs. B3LYP)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax2.grid(ls=":", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

fig.savefig(INTER / "pq_fig1_sigma_spacer_law.pdf", facecolor="#FFFFFF", bbox_inches="tight")
plt.close(fig)

# FIGURE 2: TRIPLE-ZETA DIFFUSE BENCHMARK (14.1 mV MAE) & RELATIVE pKa SHIFT
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300,
                               gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.30})

# Panel A: Experimental vs Predicted E° (SVP vs TZVPD+D3BJ)
ax1.plot([0, 0.46], [0, 0.46], color=SLATE, ls="--", lw=0.9, label="1:1 Experimental Parity")
for r in anc5:
    ax1.scatter(r["exp_E7"], r["E7_SVP_V"], s=52, color=NAVY, marker="o", alpha=0.80,
                label=f"def2-SVP (MAE = {mae_svp_in:.1f} mV, LOO = {mae_svp_loo:.1f} mV)" if r["mediator"] == "BQ" else None, zorder=3)
for r in anc3_tz:
    ax1.scatter(r["exp_E7"], r["E7_TZVPD_V"], s=74, color=TEAL, marker="D", edgecolor="white", lw=0.6,
                label=f"def2-TZVPD+D3BJ (MAE = {mae_tz_in:.1f} mV, LOO = {mae_tz_loo:.1f} mV)" if r["mediator"] == "BQ" else None, zorder=5)
    ax1.annotate(r["mediator"].replace("_", "-"), (r["exp_E7"], r["E7_TZVPD_V"]),
                 xytext=(-36 if r["mediator"] == "BQ_SO3" else 6, -11 if r["mediator"] == "BQ_SO3" else 4),
                 textcoords="offset points", fontsize=7.3, fontweight="bold", color=TEAL)

ax1.set_xlim(0.0, 0.46)
ax1.set_ylim(0.0, 0.46)
ax1.set_xlabel(r"Experimental $E^\circ_{\mathrm{pH7}}$ vs. SHE (V)", fontsize=8.6)
ax1.set_ylabel(r"Predicted $E^\circ_{\mathrm{pH7}}$ vs. SHE (V)", fontsize=8.6)
ax1.set_title("(a) Triple-Zeta Diffuse Benchmark Calibration", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax1.grid(ls=":", alpha=0.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

# Panel B: Relative dpKa vs BQ at def2-TZVPD+D3BJ
tz_order = ["PQ_SO3", "PQ_CH2SO3", "BQ_SO3", "Duroquinone", "PQ_C3H6SO3", "PQ_C2H4NMe3", "BQ"]
yt = np.arange(len(tz_order))
dpkas = [tz_by[k]["dpKa_vs_BQ_TZ"] for k in tz_order]
cols_tz = [TEAL if "CH2" in k or "C3" in k else (CRIMSON if "NMe3" in k else (AMBER if "SO3" in k else NAVY)) for k in tz_order]

ax2.axvline(0, color=SLATE, lw=0.9, ls=":")
ax2.barh(yt, dpkas, height=0.55, color=cols_tz, zorder=3)
for i, v in enumerate(dpkas):
    ax2.text(v + 0.18 if v >= 0 else v - 0.18, yt[i], f"{v:+.2f}",
             va="center", ha="left" if v >= 0 else "right", fontsize=7.5, fontweight="bold", color=cols_tz[i])

ax2.annotate(r"Anion vs. Cation: $\Delta\mathrm{p}K_a = -7.35$",
             xy=(0.59, 5), xytext=(3.8, 5.2),
             arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
             fontsize=7.2, fontweight="bold", color=CRIMSON)

ax2.set_yticks(yt)
ax2.set_yticklabels([k.replace("_", "-") for k in tz_order], fontsize=7.8)
ax2.invert_yaxis()
ax2.set_xlim(-0.8, 11.4)
ax2.set_xlabel(r"Relative Acidity $\Delta\mathrm{p}K_{a1}$ vs. Hydroquinone ($\mathrm{def2\text{-}TZVPD+D3BJ}$)", fontsize=8.4)
ax2.set_title(r"(b) Anionic H-Bond vs. Cationic Acidification", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax2.grid(axis="x", ls=":", alpha=0.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.savefig(INTER / "pq_fig2_tzvpd_and_loo_audit.pdf", facecolor="#FFFFFF", bbox_inches="tight")
plt.close(fig)

# FIGURE 3: MARINE DOC OPERATING MAP (E_pH8.1 vs dpKa) & PARR ELECTROPHILICITY
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300,
                               gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28})

ax1.axhspan(0.10, 0.56, color="#F0FDFA", alpha=0.45, zorder=0)
ax1.axhline(0.10, color=TEAL, ls="--", lw=1.0, label=r"$\mathrm{O_2}$-tolerant margin ($E_{\mathrm{pH8.1}} \geq +0.10\,\mathrm{V}$)")
ax1.axvline(-0.35, color=CRIMSON, ls=":", lw=1.0, label=r"Seawater $\mathrm{pH}\,8.1$ protonation floor ($\Delta\mathrm{p}K_a \approx 0$ vs. BQ)")

for r in rows:
    col = TEAL if "Sigma" in r["family"] and r["z"] < 0 else (CRIMSON if r["z"] > 0 else (AMBER if "Ring" in r["family"] else NAVY))
    mk = "*" if r["mediator"] == "PQ_CH2SO3" else ("X" if r["z"] > 0 else "o")
    sz = 105 if r["mediator"] == "PQ_CH2SO3" else 56
    ax1.scatter(r["dpKa_vs_BQ_SVP"], r["E81_SVP_V"], s=sz, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=4)

ann_map = {
    "PQ_CH2SO3": (6, 4),
    "PQ_SO3": (-42, 6),
    "BQ_25_diSO3": (6, -4),
    "BQ_SO3": (6, 3),
    "PQ_C2H4SO3": (6, 4),
    "PQ_C3H6SO3": (6, -8),
    "PQ_C2H4NMe3": (6, 4),
    "BQ": (6, 4),
    "Duroquinone": (-25, -12),
}
for nm, (dx, dy) in ann_map.items():
    r = by_name[nm]
    ax1.annotate(nm.replace("_", "-"), (r["dpKa_vs_BQ_SVP"], r["E81_SVP_V"]),
                 xytext=(dx, dy), textcoords="offset points", fontsize=6.9,
                 fontweight="bold" if nm in ("PQ_CH2SO3", "PQ_C2H4NMe3") else "normal",
                 color=TEAL if nm == "PQ_CH2SO3" else (CRIMSON if "NMe3" in nm else "#0F172A"))

ax1.set_xlim(-4.2, 11.5)
ax1.set_ylim(-0.08, 0.56)
ax1.set_xlabel(r"Relative $\Delta\mathrm{p}K_{a1}(\mathrm{QH_2})$ vs. Hydroquinone (SVP)", fontsize=8.5)
ax1.set_ylabel(r"Seawater Redox Potential $E_{\mathrm{pH8.1}}$ vs. SHE (V)", fontsize=8.5)
ax1.set_title(r"(a) Seawater DOC Operating Window ($\mathrm{pH}\,8.1 \leftrightarrow 5.0$)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax1.grid(ls=":", alpha=0.45)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

# Panel B: Parr Electrophilicity comparison (Ring-Conjugated vs Sigma-Spacer)
om_list = ["BQ_SO3", "BQ_25_diSO3", "PQ_C2H4COO", "BQ", "NQ_SO3", "PQ_F", "PQ_C2H4SO3", "PQ_C3H6SO3", "PQ_C2H4NMe3", "PQ_SO3", "Duroquinone", "PQ_CH2SO3"]
yo = np.arange(len(om_list))
om_vals = [by_name[k]["omega_eV"] for k in om_list]
om_cols = [TEAL if k == "PQ_CH2SO3" else (CRIMSON if "BQ_" in k else NAVY) for k in om_list]

ax2.barh(yo, om_vals, height=0.58, color=om_cols, zorder=3)
for i, v in enumerate(om_vals):
    ax2.text(v - 0.08, yo[i], f"{v:.2f}", va="center", ha="right", fontsize=6.9, fontweight="bold", color="white")
ax2.set_yticks(yo)
ax2.set_yticklabels([k.replace("_", "-") for k in om_list], fontsize=7.2)
ax2.invert_yaxis()
ax2.set_xlim(0, 4.75)
ax2.set_xlabel(r"Parr Electrophilicity Index $\omega$ (eV)", fontsize=8.5)
ax2.set_title(r"(b) Electrophilicity Suppression ($\mathrm{PQ\text{-}CH_2SO_3^-}$ Lowest)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.savefig(INTER / "pq_fig3_marine_doc_pareto.pdf", facecolor="#FFFFFF", bbox_inches="tight")
plt.close(fig)

print("All 3 Plastoquinone DOC vector figures generated cleanly.")
