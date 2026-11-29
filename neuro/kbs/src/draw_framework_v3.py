#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Framework overview (Fig. 1), drawn at final print size.

The figure is included at 0.95\\textwidth, so it is authored at 6.9 in wide:
every label then reaches the page at the size it is written here (6-7 pt) and
nothing is scaled down into illegibility. Symbols are real subscripts, arrows sit
above the patches so no connector is occluded, and each column carries one
brain-analogue line naming the structures the block stands for.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse, Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fig", "2_framework_v3.pdf")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.4,
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.7,
})

INK = "#1B2A33"
GREY = "#5A6B75"
C_VES, E_VES = "#DCEBF7", "#1565C0"
C_VIS, E_VIS = "#DFF0DF", "#2E7D32"
C_TMP, E_TMP = "#FDEBD8", "#E06C00"
C_HIP, E_HIP = "#EEE2F4", "#6A1B9A"
C_MAP, E_MAP = "#DDF1F4", "#00838F"

W, H = 6.9, 3.15
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, 100)
ax.set_ylim(0, 45.6)
ax.axis("off")


def box(x0, y0, x1, y1, fc, ec, lw=0.8, rad=0.8, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=%s" % rad,
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def label(x, y, s, fs=6.2, ha="center", va="center", color=INK, weight="normal",
          style="normal", z=7):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, weight=weight,
            style=style, zorder=z)


def arrow(p, q, color=INK, lw=0.8, rad=0.0, z=8, ms=5.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw,
                                 connectionstyle="arc3,rad=%s" % rad,
                                 shrinkA=0.6, shrinkB=0.6, zorder=z))


def head(x, title, sub):
    label(x, 44.3, title, fs=7.6, weight="bold")
    label(x, 42.9, sub, fs=5.8, color=GREY, style="italic")


def brain(x0, y, lines):
    label(x0, y, "brain analogue", fs=5.2, ha="left", color="#37474F",
          weight="bold", style="italic")
    for k, s in enumerate(lines):
        label(x0, y - 1.55 - 1.5 * k, s, fs=5.1, ha="left", color="#37474F", style="italic")


# ============================================================ column A ====
head(15.5, "A   Perception", "the two senses")

box(1.0, 27.6, 30.0, 41.6, C_VES, E_VES)
label(15.5, 40.4, "Vestibular labyrinth", fs=6.8, weight="bold", color=E_VES)

cx, cy, r = 5.6, 34.4, 3.1
for ang, col in [(0, "#0D47A1"), (60, "#1565C0"), (-60, "#42A5F5")]:
    ax.add_patch(Ellipse((cx, cy), 2 * r, 0.92 * r, angle=ang, facecolor="none",
                         edgecolor=col, lw=1.0, zorder=3))
ax.add_patch(Circle((cx, cy), 0.55, facecolor="#90CAF9", edgecolor=E_VES, lw=0.6, zorder=4))
label(5.6, 29.6, "canals", fs=5.4, color=GREY)

ax.add_patch(Rectangle((10.2, 31.4), 9.4, 5.8, facecolor="white",
                       edgecolor="#90A4AE", lw=0.5, zorder=3))
t = np.linspace(0, 1, 140)
ax.plot(10.6 + t * 8.6, 35.0 + 0.72 * np.sin(2 * np.pi * 2.1 * t) * np.exp(-1.5 * t),
        color="#1565C0", lw=0.9, zorder=4)
ax.plot(10.6 + t * 8.6, 33.0 + 0.55 * np.sin(2 * np.pi * 3.2 * t + 0.8) * np.exp(-1.5 * t),
        color="#EF6C00", lw=0.9, zorder=4)
label(15.4, 29.3, "otolith organs", fs=5.4, color=GREY)

label(21.0, 37.8, r"$\omega_{\mathrm{imu}}$", fs=6.2, ha="left", color="#0D47A1")
label(21.0, 36.0, r"$a_{\mathrm{imu}}$", fs=6.2, ha="left", color="#EF6C00")
label(21.0, 33.6, "raw, 100 Hz", fs=5.0, ha="left", color=GREY)
label(21.0, 31.6, "no online bias", fs=5.0, ha="left", color=GREY)

box(1.0, 8.4, 30.0, 25.4, C_VIS, E_VIS)
label(15.5, 24.2, "Visual cortex", fs=6.8, weight="bold", color=E_VIS)

ax.add_patch(Rectangle((2.2, 14.6), 4.4, 6.4, facecolor="#ECEFF1",
                       edgecolor="#78909C", lw=0.5, zorder=3))
rng = np.random.default_rng(11)
ax.imshow(rng.random((8, 6)) * 0.2 + 0.76, extent=(2.2, 6.6, 14.6, 21.0),
          cmap="Greys", vmin=0, vmax=1, zorder=3, aspect="auto")
label(4.4, 13.4, "RGB", fs=5.6)

box(7.4, 13.2, 19.6, 21.6, "white", E_VIS, lw=0.6, rad=0.5)
label(8.0, 19.9, "dorsal", fs=5.0, ha="left", color=GREY, style="italic")
label(8.0, 18.2, "V1–MT–MST", fs=5.4, ha="left")
label(8.0, 15.6, "ventral", fs=5.0, ha="left", color=GREY, style="italic")
label(8.0, 14.0, "V1–V2–V4–IT", fs=5.4, ha="left")
ax.plot([8.0, 18.9], [17.2, 17.2], color="#C8E6C9", lw=0.5, zorder=4)
arrow((6.9, 17.9), (7.4, 17.9), rad=0.0)

box(21.0, 9.4, 29.6, 18.6, "#C8E6C9", E_VIS, lw=0.7, rad=0.6)
label(25.3, 17.4, "HART", fs=6.4, weight="bold")
label(25.3, 15.4, "attention", fs=4.8, color=GREY)
label(25.3, 14.0, "over time", fs=4.8, color=GREY)
label(25.3, 11.8, r"$\phi^{\mathrm{d}}_{t},\ \phi^{\mathrm{v}}_{t}$", fs=6.0)
arrow((19.6, 19.2), (21.0, 17.8), rad=-0.12, ms=5)
arrow((19.6, 15.6), (21.0, 15.6), rad=0.0, ms=5)

brain(1.0, 6.8, [
    "labyrinth $\\rightarrow$ vestibular nuclei:",
    "canals give $\\omega$, otoliths give $a$;",
    "retina $\\rightarrow$ LGN $\\rightarrow$ V1, then the dorsal",
    "V1–MT–MST and the ventral V1–V2–V4–IT streams",
])

# ============================================================ column B ====
head(47.0, "B   Temporal processing", "the two senses bound in time")

box(32.6, 33.0, 46.0, 41.6, C_TMP, E_TMP)
label(39.3, 40.4, "Fixed-gate LSTM", fs=6.8, weight="bold", color=E_TMP)
label(39.3, 38.6, r"$i{=}f{=}0.5,\ o{=}0.9$", fs=5.8)
label(39.3, 36.6, r"$c_t=f\!\odot\!c_{t-1}+i\!\odot\!\tilde c_t$", fs=5.8)
label(39.3, 34.6, "no training", fs=5.2, color=GREY, style="italic")

box(47.4, 33.0, 62.2, 41.6, C_TMP, E_TMP)
label(54.8, 40.4, "Attention", fs=6.8, weight="bold", color=E_TMP)
for k, (bx, bh) in enumerate([(48.4, 1.8), (51.0, 2.8), (53.6, 3.8), (56.2, 2.4), (58.8, 1.4)]):
    ax.add_patch(Rectangle((bx, 35.4), 2.2, bh, facecolor="#FFE0B2",
                           edgecolor="#BCAAA4", lw=0.5, zorder=3))
label(54.8, 34.2, r"$\alpha_k\propto\exp(q^{\top}\!k_k)$", fs=5.8)

box(32.6, 22.6, 62.2, 31.6, C_TMP, E_TMP)
label(47.4, 30.4, "Complementary fusion", fs=6.8, weight="bold", color=E_TMP)
fx, fy, fw, fh = 33.6, 23.4, 9.0, 4.6
ax.add_patch(Rectangle((fx, fy), fw, fh, facecolor="white", edgecolor="#D7CCC8",
                       lw=0.5, zorder=3))
f = np.linspace(0.02, 1, 200)
ax.plot(fx + f * fw, fy + 0.24 * fh + 0.60 * fh * f / (f + 0.15), color=E_VES, lw=1.0, zorder=4)
ax.plot(fx + f * fw, fy + 0.16 * fh + 0.55 * fh * (1 - f / (f + 0.15)), color=E_TMP, lw=1.0, zorder=4)
label(fx + 7.2, fy + 0.74 * fh, r"$h_{\mathrm{imu}}$", fs=5.4, color=E_VES)
label(fx + 1.6, fy + 0.62 * fh, r"$h_{\mathrm{vc}}$", fs=5.4, color=E_TMP)
label(44.2, 29.4, r"$\omega_{\mathrm{vc}}+\omega_{\mathrm{imu}}=1$", fs=6.0, ha="left")
label(44.2, 27.4, r"$\mathbf{v}^{\mathrm{f}}_t=\omega_{\mathrm{vc}}\mathbf{v}^{\mathrm{vc}}_t+\omega_{\mathrm{imu}}\mathbf{v}^{\mathrm{imu}}_t$",
      fs=5.8, ha="left")
label(44.2, 25.4, r"$\omega^{\mathrm{f}}_t=\omega_{\mathrm{vc}}\omega^{\mathrm{vc}}_t+\omega_{\mathrm{imu}}\omega^{\mathrm{imu}}_t$",
      fs=5.8, ha="left")
label(44.2, 23.6, r"$\omega_{\mathrm{vc}}{=}\omega_{\mathrm{imu}}{=}0.707$ at the split",
      fs=5.4, ha="left", color=GREY)

box(32.6, 11.0, 62.2, 20.8, C_HIP, E_HIP)
label(47.4, 19.6, "Hippocampal spatial cells", fs=6.8, weight="bold", color=E_HIP)
gx, gy, gw = 33.8, 12.8, 5.4
g = np.exp(-(((np.arange(30)[None, :] - 14.5) ** 2) + ((np.arange(30)[:, None] - 14.5) ** 2))
           / (2 * 3.6 ** 2))
ax.imshow(g, extent=(gx, gx + gw, gy, gy + gw), cmap="magma", zorder=3, aspect="auto")
label(36.5, 11.7, r"grid cells, $36^3$", fs=4.8)
ax.add_patch(Circle((45.2, 15.6), 2.4, facecolor="white", edgecolor=E_HIP, lw=0.6, zorder=3))
ax.add_patch(Wedge((45.2, 15.6), 2.4, 58, 112, facecolor="#CE93D8", edgecolor="none", zorder=4))
label(45.2, 15.6, r"$\psi$", fs=6.2, z=6)
label(45.2, 11.7, "head direction", fs=4.8)
arrow((gx + gw + 0.4, 15.6), (45.2 - 2.5, 15.6), ms=5)

box(49.6, 12.4, 61.4, 18.8, "white", E_HIP, lw=0.6, rad=0.6)
label(55.5, 17.4, "4-DoF pose", fs=6.2, weight="bold")
label(55.5, 15.6, r"$(x,y,z),\ \psi$", fs=5.8)
label(55.5, 13.8, "read out, not learned", fs=5.0, color=GREY)
arrow((47.9, 16.0), (49.6, 16.0), ms=5)

brain(32.6, 9.0, [
    "fixed gates mimic the retention of hippocampal",
    "replay while the output gate keeps the response",
    "motion-dominated; vestibular and visual streams",
    "meet in parietal cortex; pose is read from MEC",
    "grid cells and postsubicular head-direction cells",
])

# ============================================================ column C ====
head(81.2, "C   Location and mapping", "the knowledge kept")

box(63.4, 11.0, 99.0, 41.6, C_MAP, E_MAP)
label(79.5, 40.4, "Experience map", fs=6.8, weight="bold", color=E_MAP)
label(79.5, 39.0, "one node per view, one link per traversal", fs=4.9, color=GREY)

ax.add_patch(Rectangle((64.6, 24.6), 20.0, 12.8, facecolor="#F1F8E9",
                       edgecolor="#AED581", lw=0.6, zorder=2))
for (rx, ry, rw, rh) in [(65.8, 31.0, 4.6, 5.6), (71.4, 31.4, 4.0, 3.6), (76.6, 30.0, 5.0, 6.8),
                         (65.8, 25.6, 6.0, 4.4), (72.6, 26.0, 3.8, 4.0), (77.6, 25.6, 3.4, 3.2)]:
    ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#DCEDC8",
                           edgecolor="#C5E1A5", lw=0.4, zorder=3))

nodes = [(66.8, 33.6), (70.4, 34.6), (74.0, 33.2), (77.4, 34.4), (80.6, 32.4),
         (81.0, 28.4), (77.6, 26.6), (73.8, 27.4), (70.0, 28.6), (66.6, 27.0)]
for k in range(len(nodes) - 1):
    arrow(nodes[k], nodes[k + 1], color=E_MAP, lw=0.8, rad=0.0, ms=4)
arrow(nodes[6], nodes[1], color="#D81B60", lw=0.8, rad=0.15, ms=4)
arrow(nodes[9], nodes[4], color="#D81B60", lw=0.8, rad=-0.16, ms=4)
for (nx, ny) in nodes:
    ax.add_patch(Circle((nx, ny), 0.5, facecolor="#00838F",
                        edgecolor="white", lw=0.35, zorder=9))
label(88.4, 35.6, "loop", fs=5.2, color="#D81B60", ha="left")
ax.plot([86.6, 88.0], [35.6, 35.6], color="#D81B60", lw=0.8, zorder=8)
label(88.4, 34.2, "link", fs=5.2, color=E_MAP, ha="left")
ax.plot([86.6, 88.0], [34.2, 34.2], color=E_MAP, lw=0.8, zorder=8)

box(86.4, 26.4, 97.8, 32.4, "white", E_MAP, lw=0.6, rad=0.6)
label(92.1, 31.2, "state", fs=5.8, weight="bold")
label(92.1, 29.6, r"$(x,y,z,\psi)$", fs=5.8)
label(92.1, 28.2, "10-state EKF", fs=5.4)
label(92.1, 27.0, "no feature map", fs=5.0, color=GREY)

box(86.4, 15.0, 97.8, 24.4, "white", E_MAP, lw=0.6, rad=0.6)
label(92.1, 23.2, "writes back", fs=5.8, weight="bold")
label(92.1, 21.6, "loop link only", fs=5.4)
label(92.1, 19.8, "scale and closure", fs=5.0, color=GREY)
label(92.1, 18.2, "heads stay outside", fs=5.0, color=GREY)
label(92.1, 16.4, "the filter", fs=5.0, color=GREY)

label(73.4, 22.6, "nodes, links and re-anchoring", fs=5.2, color="#37474F")
label(73.4, 21.3, "events stay explicit", fs=5.2, color="#37474F")
arrow((84.4, 30.6), (86.5, 29.6), rad=-0.1, color=E_MAP, ms=5)

brain(63.4, 9.6, [
    "hippocampal place code and the map described for",
    "the rodent; the subiculum passes it to motor areas,",
    "as the 4-DoF estimate is handed to the consumer",
])

# =============================================== inter-column arrows ====
arrow((30.0, 36.4), (32.6, 37.6), rad=-0.08, lw=1.0)
arrow((30.0, 15.6), (32.6, 25.4), rad=0.10, lw=1.0)
arrow((62.3, 15.6), (63.4, 15.6), rad=0.0, lw=0.8)
label(63.8, 17.0, r"$\hat{\mathbf{p}}_t$", fs=4.8, ha="left")

plt.subplots_adjust(left=0.002, right=0.998, top=0.998, bottom=0.002)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=420, bbox_inches="tight", pad_inches=0.01)
print("saved", os.path.abspath(OUT))
