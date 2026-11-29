"""Framework figure, laid out for the real print width of the manuscript.

The manuscript is typeset in elsarticle [review,12pt], so \\textwidth is 390 pt
= 5.417 in and a figure* is included at exactly that width. The canvas below is
therefore 5.42 in wide and every font size is the size that reaches paper.
Two rows: A (perception) and B (temporal processing) side by side, then C
(location and mapping) across the full width.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Arc

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
})

INK = "#1B2A33"
GREY = "#5A6B75"
E_VES = "#1565C0"
E_VIS = "#2E7D32"
E_TMP = "#E65100"
E_MAP = "#00695C"
C_VES = "#E3F2FD"
C_VIS = "#E8F5E9"
C_TMP = "#FFF3E0"
C_MAP = "#E0F2F1"

W, H = 5.417, 3.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, y0, x1, y1, fc, ec, lw=0.7, rad=0.05, z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={rad}",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def t(x, y, s, fs=5.0, c=INK, ha="center", va="center", w="normal", st="normal",
      z=8, rot=0, ls=1.45):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w,
            fontstyle=st, zorder=z, rotation=rot, linespacing=ls)


def arr(p0, p1, c=INK, lw=0.7, rad=0.0, ms=4.5, ls="-"):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=ms,
                                linestyle=ls,
                                connectionstyle=f"arc3,rad={rad}"))


# ======================================================= A  Perception =======
XA0, XA1 = 0.03, 2.62
YA0, YA1 = 2.16, 3.92
box(XA0, YA0, XA1, YA1, C_VES, E_VES)
t(XA0 + 0.10, 3.82, "A  Perception", fs=6.2, c=E_VES, w="bold", ha="left")
t(XA0 + 0.10, 3.71, "the two senses", fs=4.7, c=GREY, ha="left", st="italic")

# vestibular labyrinth
box(0.11, 3.20, 1.38, 3.64, "white", E_VES, lw=0.6)
t(0.745, 3.575, "Vestibular labyrinth", fs=5.0, c=E_VES, w="bold")
for (a0, a1) in [(0, 180), (60, 240), (120, 300)]:
    ax.add_patch(Arc((0.27, 3.42), 0.26, 0.26, theta1=a0, theta2=a1,
                     color=E_VES, lw=0.45, zorder=6))
ax.add_patch(Circle((0.27, 3.42), 0.016, color=E_VES, zorder=7))
t(0.27, 3.26, "canals", fs=4.2, c=GREY)
xs = np.linspace(0, 1, 60)
ax.plot(0.50 + 0.26 * xs, 3.47 + 0.018 * np.sin(9 * xs), color=E_VES, lw=0.55, zorder=6)
ax.plot(0.50 + 0.26 * xs, 3.38 + 0.018 * np.sin(9 * xs + 1.0), color=E_TMP, lw=0.55, zorder=6)
t(0.63, 3.26, "otoliths", fs=4.2, c=GREY)
t(1.00, 3.47, r"$\omega_{\mathrm{imu}}$", fs=5.2, c=E_VES, ha="left")
t(1.00, 3.36, r"$a_{\mathrm{imu}}$", fs=5.2, c=E_TMP, ha="left")


# visual cortex
box(1.46, 3.20, 2.54, 3.64, "white", E_VIS, lw=0.6)
t(2.00, 3.575, "Visual cortex", fs=5.0, c=E_VIS, w="bold")
t(1.50, 3.46, "dorsal  V1–MT–MST", fs=4.5, ha="left")
t(1.50, 3.34, "ventral  V1–V2–V4–IT", fs=4.5, ha="left")

# HART
box(1.46, 2.74, 2.54, 3.10, C_VIS, E_VIS, lw=0.7)
t(2.00, 3.02, "HART", fs=5.4, w="bold", c=E_VIS)
t(2.00, 2.87, r"binds the streams into $\phi^{\mathrm{d}}_t,\ \phi^{\mathrm{v}}_t$", fs=4.2)
arr((2.00, 3.20), (2.00, 3.10), c=E_VIS, ms=4)

# frequency split of the two senses
ax.add_patch(Rectangle((0.20, 2.68), 0.92, 0.42, facecolor="white",
                       edgecolor="#B0BEC5", lw=0.4, zorder=3))
ff = np.linspace(0.03, 1, 60)
ax.plot(0.26 + 0.80 * ff, 2.74 + 0.26 * (1 - ff / (ff + 0.16)),
        color=E_TMP, lw=0.6, zorder=5)
ax.plot(0.26 + 0.80 * ff, 2.74 + 0.26 * (ff / (ff + 0.16)),
        color=E_VES, lw=0.6, zorder=5)
t(0.30, 2.99, "visual", fs=3.9, c=E_TMP, ha="left")
t(1.06, 2.90, "inertial", fs=3.9, c=E_VES, ha="right")

t(0.11, 2.60, "brain analogue", fs=4.4, c=GREY, w="bold", ha="left", st="italic")
t(0.11, 2.52,
  "labyrinth $\\to$ vestibular nuclei (canals carry $\\omega$,\notoliths carry $a$); retina $\\to$ LGN $\\to$ V1, then the\ndorsal MT/MST stream for motion and the\nventral IT stream for appearance",
  fs=4.4, c=INK, ha="left", va="top", ls=1.55)

# flow from A to B
arr((2.64, 3.42), (2.76, 3.42), c=INK, lw=0.8, ms=5)

# ================================================== B  Temporal =============
XB0, XB1 = 2.76, 5.38
box(XB0, YA0, XB1, YA1, C_TMP, E_TMP)
t(XB0 + 0.10, 3.82, "B  Temporal processing", fs=6.2, c=E_TMP, w="bold", ha="left")
t(XB0 + 0.10, 3.71, "the two senses bound in time", fs=4.7, c=GREY, ha="left", st="italic")

box(2.84, 3.18, 3.96, 3.64, C_TMP, E_TMP, lw=0.6)
t(3.40, 3.555, "Fixed-gate LSTM", fs=5.0, w="bold", c=E_TMP)
t(3.40, 3.42, r"$i{=}f{=}0.5,\ o{=}0.9$", fs=4.6)
t(3.40, 3.27, "no training, no backprop", fs=4.1, c=GREY)

box(4.08, 3.18, 5.30, 3.64, C_TMP, E_TMP, lw=0.6)
t(4.69, 3.555, "Attention", fs=5.0, w="bold", c=E_TMP)
for k, bh in enumerate([0.05, 0.09, 0.12, 0.075, 0.045]):
    ax.add_patch(Rectangle((4.22 + k * 0.13, 3.28), 0.09, bh, facecolor="#FFCC80",
                           edgecolor="#BCAAA4", lw=0.4, zorder=4))
t(4.90, 3.235, r"$\alpha_k\propto e^{q^{\top}k_k}$", fs=4.2)

box(2.84, 2.72, 5.30, 3.08, C_TMP, E_TMP, lw=0.6)
t(4.07, 3.00, r"Complementary fusion:  $\omega_{\mathrm{vc}}+\omega_{\mathrm{imu}}=1$",
  fs=4.9, w="bold", c=E_TMP)
t(4.07, 2.84, r"$\mathbf{v}^{\mathrm{f}}_t=\omega_{\mathrm{vc}}\mathbf{v}^{\mathrm{vc}}_t"
             r"+\omega_{\mathrm{imu}}\mathbf{v}^{\mathrm{imu}}_t$,  "
             r"$\omega^{\mathrm{f}}_t$ likewise", fs=4.6)
arr((3.40, 3.18), (3.40, 3.08), c=E_TMP, ms=4)
arr((4.69, 3.18), (4.69, 3.08), c=E_TMP, ms=4)

t(2.84, 2.64, "brain analogue", fs=4.4, c=GREY, w="bold", ha="left", st="italic")
t(2.84, 2.56,
  "fixed gates mimic the retention of hippocampal\nreplay, the output gate keeps the response\nmotion-dominated, and both streams converge in\nparietal cortex before the pose is read out",
  fs=4.4, c=INK, ha="left", va="top", ls=1.55)

# ================================================ C  Location and mapping ====
XC0, XC1 = 0.03, 5.38
YC0, YC1 = 0.10, 2.08
box(XC0, YC0, XC1, YC1, C_MAP, E_MAP)
t(XC0 + 0.10, 2.02, "C  Location and mapping", fs=6.2, c=E_MAP, w="bold", ha="left")
t(XC0 + 1.60, 2.01, "the knowledge kept", fs=4.7, c=GREY, ha="left", st="italic")

# experience map
ax.add_patch(Rectangle((0.18, 0.36), 2.22, 1.50, facecolor="#F1F8E9",
                       edgecolor="#AED581", lw=0.5, zorder=3))
for (rx, ry, rw, rh) in [(0.26, 1.40, 0.58, 0.38), (0.92, 1.46, 0.50, 0.32),
                         (1.52, 1.32, 0.66, 0.44), (0.28, 0.46, 0.66, 0.42),
                         (1.02, 0.44, 0.56, 0.36), (1.66, 0.48, 0.52, 0.38)]:
    ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#DCEDC8",
                           edgecolor="#C5E1A5", lw=0.4, zorder=4))

nodes = [(0.36, 1.64), (0.74, 1.72), (1.12, 1.60), (1.50, 1.68), (1.88, 1.50),
         (2.02, 1.06), (1.66, 0.84), (1.26, 0.94), (0.80, 0.86), (0.40, 0.98)]
for k in range(len(nodes) - 1):
    arr(nodes[k], nodes[k + 1], c=E_MAP, lw=0.65, ms=3.2)
arr(nodes[6], nodes[1], c="#C2185B", lw=0.65, rad=0.18, ms=3.2)
arr(nodes[9], nodes[4], c="#C2185B", lw=0.65, rad=-0.18, ms=3.2)
for (nx, ny) in nodes:
    ax.add_patch(Circle((nx, ny), 0.032, facecolor="#00838F", edgecolor="white",
                        lw=0.3, zorder=9))
ax.plot([2.46, 2.60], [1.78, 1.78], color="#C2185B", lw=0.65, zorder=8)
t(2.63, 1.78, "loop", fs=4.0, c="#C2185B", ha="left")
ax.plot([2.46, 2.60], [1.69, 1.69], color=E_MAP, lw=0.65, zorder=8)
t(2.63, 1.69, "link", fs=4.0, c=E_MAP, ha="left")
t(0.18, 0.28, "one node per view, one link per traversal",
  fs=4.2, c=GREY, ha="left", st="italic")

# state
box(2.94, 1.06, 4.10, 1.80, "white", E_MAP, lw=0.6)
t(3.52, 1.71, "state", fs=5.0, w="bold")
t(3.52, 1.58, r"$(x,y,z,\psi)$, 10-state EKF", fs=4.4)
t(3.52, 1.45, "no feature map", fs=4.1, c=GREY)
t(3.52, 1.28, r"$\hat{\mathbf{p}}_t,\ \hat\psi_t$ from the cell layers", fs=4.1, c=GREY)

box(4.20, 1.06, 5.30, 1.80, "white", E_MAP, lw=0.6)
t(4.75, 1.71, "writes back", fs=5.0, w="bold")
t(4.75, 1.58, "loop link only", fs=4.4)
t(4.75, 1.45, "scale and closure heads", fs=4.1, c=GREY)
t(4.75, 1.35, "stay outside the filter", fs=4.1, c=GREY)
t(4.75, 1.25, "train once, then frozen", fs=4.1, c=GREY)

arr((2.42, 1.24), (2.94, 1.30), c=E_MAP, ms=4)
arr((4.10, 1.44), (4.20, 1.44), c=E_MAP, ms=4)

t(2.94, 0.94, "brain analogue", fs=4.4, c=GREY, w="bold", ha="left", st="italic")
t(2.94, 0.86,
  "grid cells of the medial entorhinal cortex and\nhead-direction cells read out the pose; the map\nkeeps views as nodes and re-anchors when a\nloop link closes, as the subiculum passes the\nhippocampal place code to motor areas",
  fs=4.4, c=INK, ha="left", va="top", ls=1.55)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig",
                   "2_framework_v4.pdf")
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=500, bbox_inches="tight", pad_inches=0.01)
print("saved", os.path.abspath(OUT))


