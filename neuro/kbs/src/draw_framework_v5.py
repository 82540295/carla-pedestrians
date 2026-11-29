# -*- coding: utf-8 -*-
"""Fig.1 redrawn on the original four-panel layout.

Panels, titles, colours and image assets are the ones of the original
framework figure.  What changes: boxes no longer sit on panel borders, on
each other or on curves; symbols carry real subscripts; secondary caption
text inside the attention boxes is dropped so that every string left is
readable at the 5.417 in text width.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

W, H = 5.417, 2.50
BLUE = "#2E6EB4"
DARK = "#2F5597"
FILL = "#4472C4"
CYAN = "#CCF2F7"
TEAL = "#2E9C8F"
RED = "#C00000"
GREY = "#808080"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0.44, 0.44 + H)
ax.set_aspect("equal")
ax.axis("off")


def panel(x0, y0, x1, y1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                linewidth=0.9, edgecolor=BLUE, facecolor="none",
                                linestyle=(0, (4, 3))))


def title(text, cx, cy, fs=6.4):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold", color="black", zorder=6,
            bbox=dict(boxstyle="square,pad=0.16", facecolor="white",
                      edgecolor=BLUE, linewidth=0.7, linestyle=(0, (1.1, 1.1))))


def txt(x, y, s, fs=5.0, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, zorder=5, **kw)


def arw(x0, y0, x1, y1, lw=0.6, color=DARK, ms=3.6, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=ms,
                                lw=lw, color=color, shrinkA=0, shrinkB=0,
                                linestyle=ls))


def big_arrow(x0, x1, y):
    h = 0.065
    ax.add_patch(Polygon([[x0, y - h], [x1 - 0.05, y - h], [x1 - 0.05, y - 1.55 * h],
                          [x1, y], [x1 - 0.05, y + 1.55 * h], [x1 - 0.05, y + h],
                          [x0, y + h]],
                         closed=True, facecolor=FILL, edgecolor=DARK, lw=0.45,
                         zorder=4))


def img(name, x0, y0, x1, y1):
    im = plt.imread(os.path.join(ASSETS, name + ".png"))
    ax.imshow(im, extent=[x0, x1, y0, y1], aspect="auto", zorder=2)


def box(x0, y0, x1, y1, fc, ec, lw=0.5, rs=0.015, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=%s" % rs,
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


# ------------------------------------------------------------------ panels
panel(0.02, 0.52, 1.24, 2.88)
panel(1.38, 0.52, 2.82, 2.88)
panel(2.94, 0.52, 4.44, 2.88)
panel(4.54, 0.52, 5.40, 2.88)

title("Vestibular System", 0.63, 2.72, 6.2)
title("Visual Cortex", 2.10, 2.72, 6.4)
title("Temporal Processing", 3.69, 2.72, 6.4)
title("Location & Mapping", 4.97, 2.72, 5.3)

# ------------------------------------------------------------------ A
ax.add_patch(Circle((0.28, 2.04), 0.165, facecolor="none", edgecolor="black", lw=0.55))
box(0.250, 1.975, 0.310, 2.095, "#DCE6F2", "black", lw=0.4, rs=0.02)
txt(0.28, 2.28, "Cupula", fs=5.0)
arw(0.44, 2.04, 0.56, 2.04, ms=3.2)

box(0.10, 1.56, 0.48, 1.585, "#DCE6F2", "black", lw=0.4, rs=0.008)
box(0.10, 1.47, 0.48, 1.495, "#DCE6F2", "black", lw=0.4, rs=0.008)
for i in range(8):
    xx = 0.125 + i * 0.0455
    ax.plot([xx, xx], [1.495, 1.56], color="black", lw=0.3, zorder=3)
    ax.add_patch(Circle((xx, 1.549), 0.0068, facecolor="#808080",
                        edgecolor="none", zorder=4))
txt(0.10, 1.66, "Otolith", fs=5.0, ha="left")
arw(0.50, 1.52, 0.56, 1.52, ms=3.2)

# the two vestibular channels: wider plots, labels kept clear of the curves
tt = np.linspace(0, 1, 260)
rng = np.random.default_rng(7)


def burst(seed, centres, base=0.0, amp=0.8):
    r = np.random.default_rng(seed)
    y = r.normal(base, 0.04, tt.size)
    for c in centres:
        y = y + amp * np.exp(-((tt - c) ** 2) / (2 * 0.0055 ** 2))
    return y


y_r = burst(1, [0.16, 0.31, 0.50, 0.64, 0.85])
y_v = burst(2, [0.20, 0.47, 0.71, 0.89], base=0.1, amp=0.55)
ax.plot([0.62, 1.18], [2.13, 2.13], color="#E5E5E5", lw=0.35, zorder=2)
ax.plot(0.62 + tt * 0.54, 2.13 + 0.085 * y_r, color=RED, lw=0.45, zorder=3)
txt(0.62, 2.28, "$r_{\\mathrm{imu}}$", fs=5.4, ha="left")

ax.plot([0.62, 1.18], [1.50, 1.50], color="#E5E5E5", lw=0.35, zorder=2)
ax.plot(0.62 + tt * 0.54, 1.50 + 0.055 * y_v, color="#2E75B6", lw=0.45, zorder=3)
ax.plot(0.62 + tt * 0.54, 1.50 + 0.045 * y_r * 0.6 + 0.02, color="#548235",
        lw=0.4, zorder=3)
txt(0.62, 1.66, "$v_{\\mathrm{imu}}$", fs=5.4, ha="left")

# ------------------------------------------------------------------ plus
ax.plot([1.31, 1.31], [1.42, 1.68], color=FILL, lw=3.0, solid_capstyle="butt", zorder=4)
ax.plot([1.18, 1.44], [1.55, 1.55], color=FILL, lw=3.0, solid_capstyle="butt", zorder=4)

# ------------------------------------------------------------------ B
img("retina", 1.40, 2.00, 1.68, 2.32)
txt(1.41, 1.89, "MonocularTown", fs=4.8, ha="left")
txt(1.41, 1.81, "RGB", fs=4.8, ha="left")
img("v1stripes", 1.70, 2.04, 2.18, 2.36)
arw(2.18, 2.20, 2.26, 2.20, ms=3.4)
box(2.26, 2.09, 2.44, 2.33, "#FFE699", "#BF9000", lw=0.45)
txt(2.35, 2.21, "HART", fs=5.2)
txt(2.29, 1.995, "dual-stream", fs=4.8, ha="right")

ax.plot([2.35, 2.35], [2.09, 1.68], color="black", lw=0.6, zorder=3)
ax.plot([1.52, 2.72], [1.68, 1.68], color="black", lw=0.6, zorder=3)
arw(1.52, 1.72, 1.52, 1.68, ms=3.0)
arw(2.72, 1.72, 2.72, 1.68, ms=3.0)

txt(1.66, 1.58, "Dorsal stream", fs=5.0)
txt(1.66, 1.49, "(motion)", fs=4.7)
txt(2.32, 1.58, "Ventral stream", fs=5.0)
txt(2.32, 1.49, "(appearance)", fs=4.7)
txt(1.42, 1.36, "$V1\\!\\Rightarrow\\!MT\\!\\Rightarrow\\!MST$", fs=5.0, ha="left")
txt(2.10, 1.36, "$V1\\!\\Rightarrow\\!V2\\!\\Rightarrow\\!V4\\!\\Rightarrow\\!IT$", fs=5.0, ha="left")

# ------------------------------------------------------------------ C
big_arrow(2.83, 2.93, 1.70)
big_arrow(4.45, 4.53, 1.70)

txt(3.26, 2.54, "LSTM", fs=5.2)
txt(3.26, 2.45, "Fixed-Gate", fs=5.2)
txt(4.02, 2.54, "Lightweight", fs=5.2)
txt(4.02, 2.45, "Attention Module", fs=5.2)

# LSTM block diagram
in_x, out_x = 2.98, 3.56
rows = [2.30, 2.16, 2.02, 1.90]
for yy in rows:
    ax.add_patch(Circle((in_x, yy), 0.018, facecolor="white", edgecolor=DARK,
                        lw=0.45, zorder=4))
    ax.add_patch(Circle((out_x, yy), 0.018, facecolor="white", edgecolor=DARK,
                        lw=0.45, zorder=4))
box(3.06, 1.99, 3.48, 2.15, CYAN, TEAL, lw=0.55)
txt(3.27, 2.07, "Cell State", fs=4.8)
for yy in rows:
    ax.plot([in_x + 0.018, 3.06], [yy, 2.07], color="#9DB7DD", lw=0.3, zorder=3)
    ax.plot([3.48, out_x - 0.018], [2.07, yy], color="#9DB7DD", lw=0.3, zorder=3)

box(3.07, 2.19, 3.25, 2.29, CYAN, TEAL, lw=0.55)
txt(3.16, 2.24, "$i_0\\!=\\!0.55$", fs=4.5)
box(3.29, 2.19, 3.47, 2.29, CYAN, TEAL, lw=0.55)
txt(3.38, 2.24, "$f_0\\!=\\!0.60$", fs=4.5)
arw(3.16, 2.19, 3.16, 2.15, color=TEAL, ms=2.8)
arw(3.38, 2.19, 3.38, 2.15, color=TEAL, ms=2.8)
box(3.15, 1.79, 3.33, 1.89, CYAN, TEAL, lw=0.55)
txt(3.24, 1.84, "$o_0\\!=\\!0.92$", fs=4.5)
arw(3.24, 1.89, 3.24, 1.99, color=TEAL, ms=2.8)

# attention block
box(3.60, 2.03, 3.70, 2.11, "white", GREY, lw=0.4, rs=0.008)
txt(3.65, 2.07, "$F_t$", fs=4.3)
box(3.74, 2.13, 3.97, 2.31, "#B4C2EC", "#5B7BC4", lw=0.45)
txt(3.855, 2.235, "Global", fs=4.2, fontweight="bold")
txt(3.855, 2.175, "Branch", fs=4.2)
box(3.74, 1.85, 3.97, 2.03, "#DDDBB6", "#A6A45B", lw=0.45)
txt(3.855, 1.955, "Local", fs=4.2, fontweight="bold")
txt(3.855, 1.895, "Branch", fs=4.2)

ax.plot([3.70, 3.715], [2.07, 2.07], color=DARK, lw=0.4, zorder=3)
ax.plot([3.715, 3.715], [1.94, 2.22], color=DARK, lw=0.4, zorder=3)
arw(3.715, 2.22, 3.74, 2.22, color=DARK, ms=2.6)
arw(3.715, 1.94, 3.74, 1.94, color="#7F7F7F", ms=2.6, lw=0.4)

for yy, cc in [(2.22, DARK), (1.94, "#7F7F7F")]:
    ax.add_patch(Circle((4.045, yy), 0.017, facecolor="white", edgecolor=cc,
                        lw=0.4, zorder=4))
    ax.plot([4.034, 4.056], [yy - 0.010, yy + 0.010], color=cc, lw=0.35, zorder=5)
    ax.plot([4.034, 4.056], [yy + 0.010, yy - 0.010], color=cc, lw=0.35, zorder=5)
    arw(3.97, yy, 4.028, yy, color=cc, ms=2.4, lw=0.4)

ax.add_patch(Circle((4.10, 2.08), 0.020, facecolor="#8FDCCB", edgecolor=TEAL,
                    lw=0.4, zorder=4))
ax.plot([4.090, 4.110], [2.08, 2.08], color="black", lw=0.35, zorder=5)
ax.plot([4.10, 4.10], [2.070, 2.090], color="black", lw=0.35, zorder=5)
arw(4.062, 2.22, 4.088, 2.095, ms=2.4, lw=0.4)
arw(4.062, 1.94, 4.088, 2.065, ms=2.4, lw=0.4, color="#7F7F7F")

box(4.13, 2.04, 4.28, 2.12, "white", GREY, lw=0.4, rs=0.008)
txt(4.205, 2.08, "$F'_t$", fs=4.3)
arw(4.12, 2.08, 4.13, 2.08, color=TEAL, ms=2.4, lw=0.4)

# temporal features -> fusion
txt(3.62, 1.72, "Temporal", fs=5.0, ha="right")
txt(3.90, 1.72, "Features", fs=5.0, ha="left")
ax.annotate("", xy=(3.775, 1.57), xytext=(3.775, 1.69),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, lw=0.8,
                            color="black", shrinkA=0, shrinkB=0), zorder=4)

title("Complementary Fusion", 3.69, 1.50, 5.8)
xs = np.linspace(3.00, 4.38, 260)
mid = 3.69


def logistic(x, k):
    return 1.0 / (1.0 + np.exp(-k * (x - mid)))


y_hi = 1.42 - 0.24 * logistic(xs, 7.5)
y_lo = 1.18 + 0.24 * logistic(xs, 7.5)
ax.plot(xs, y_hi, color=RED, lw=1.0, zorder=3)
ax.plot(xs, y_lo, color="#1F1FB4", lw=1.0, zorder=3)
ax.plot([mid, mid], [1.10, 1.47], color="#1F1FB4", lw=0.4, ls=(0, (2, 2)), zorder=2)
txt(3.02, 1.055, "$\\omega_{vc}+\\omega_{imu}=1$", fs=4.6, ha="left",
    color="#1F1FB4")
txt(3.69, 1.055, "0.707", fs=4.6, fontweight="bold")
txt(4.37, 1.055, "$H_{LP}+H_{HP}=1$", fs=4.6, ha="right")

# hippocampal spatial cells
title("Hippocampal Spatial Cells", 3.69, 0.955, 5.4)
img("hdo", 3.02, 0.60, 3.24, 0.875)
txt(3.33, 0.735, "+", fs=7.2)
img("grid3d", 3.39, 0.58, 3.71, 0.875)
txt(3.79, 0.735, "$\\Rightarrow$", fs=6.2)
img("pose4dof", 3.86, 0.59, 4.16, 0.875)
txt(3.13, 0.565, "HD $\\psi,x,y,z$", fs=3.6)
txt(3.55, 0.565, "3D grid cell", fs=3.6)
txt(4.01, 0.565, "4-DoF pose", fs=3.6)

# ------------------------------------------------------------------ D
img("carla", 4.57, 0.68, 5.37, 2.42)
txt(4.97, 0.60, "experience map", fs=5.4)

out = os.path.join(HERE, "..", "fig")
fig.savefig(os.path.join(out, "2_framework_v5.pdf"), bbox_inches="tight",
            pad_inches=0.008)
fig.savefig(os.path.join(out, "2_framework_v5.png"), dpi=520,
            bbox_inches="tight", pad_inches=0.008)
print("saved")
