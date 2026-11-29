# -*- coding: utf-8 -*-
"""Fig.1 on the original three-column layout.

Column 1 holds Vestibular System above Visual Cortex, joined by the blue plus
sign; column 2 is Temporal Processing; column 3 is Location & Mapping.  Panel
titles, colours, the plus sign, the block arrows and the six image assets are
those of the original figure.  Only the collisions are fixed and the symbols
carry real subscripts.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

W, H = 5.417, 3.02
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
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def panel(x0, y0, x1, y1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.09",
                                linewidth=1.0, edgecolor=BLUE, facecolor="none",
                                linestyle=(0, (4, 3))))


def title(text, cx, cy, fs=7.0):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold", color="black", zorder=6,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white",
                      edgecolor=BLUE, linewidth=0.75, linestyle=(0, (1.1, 1.1))))


def txt(x, y, s, fs=5.4, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, zorder=5, **kw)


def arw(x0, y0, x1, y1, lw=0.65, color=DARK, ms=4.0, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=ms,
                                lw=lw, color=color, shrinkA=0, shrinkB=0,
                                linestyle=ls))


def big_arrow(x0, x1, y):
    h = 0.075
    ax.add_patch(Polygon([[x0, y - h], [x1 - 0.05, y - h], [x1 - 0.05, y - 1.55 * h],
                          [x1, y], [x1 - 0.05, y + 1.55 * h], [x1 - 0.05, y + h],
                          [x0, y + h]],
                         closed=True, facecolor=FILL, edgecolor=DARK, lw=0.5,
                         zorder=4))


def img(name, x0, y0, x1, y1):
    im = plt.imread(os.path.join(ASSETS, name + ".png"))
    ax.imshow(im, extent=[x0, x1, y0, y1], aspect="auto", zorder=2)


def box(x0, y0, x1, y1, fc, ec, lw=0.55, rs=0.018, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=%s" % rs,
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


# ------------------------------------------------------- column 1: two panels
panel(0.04, 1.70, 1.34, 2.96)
panel(0.04, 0.20, 1.34, 1.40)

title("Vestibular System", 0.69, 2.80, 6.6)
title("Visual Cortex", 0.69, 1.23, 6.8)

# ------------------------------------------------------------ A vestibular
ax.add_patch(Circle((0.27, 2.30), 0.150, facecolor="none", edgecolor="black", lw=0.6))
box(0.243, 2.245, 0.297, 2.355, "#DCE6F2", "black", lw=0.45, rs=0.02)
txt(0.27, 2.52, "Cupula", fs=5.2)
arw(0.418, 2.30, 0.545, 2.30, ms=3.4)

box(0.09, 1.88, 0.45, 1.905, "#DCE6F2", "black", lw=0.45, rs=0.008)
box(0.09, 1.79, 0.45, 1.815, "#DCE6F2", "black", lw=0.45, rs=0.008)
for i in range(8):
    xx = 0.115 + i * 0.0425
    ax.plot([xx, xx], [1.815, 1.88], color="black", lw=0.32, zorder=3)
    ax.add_patch(Circle((xx, 1.868), 0.0065, facecolor="#808080",
                        edgecolor="none", zorder=4))
txt(0.09, 1.97, "Otolith", fs=5.2, ha="left")
arw(0.47, 1.845, 0.545, 1.845, ms=3.4)

tt = np.linspace(0, 1, 260)


def burst(seed, centres, base=0.0, amp=0.8):
    r = np.random.default_rng(seed)
    y = r.normal(base, 0.04, tt.size)
    for c in centres:
        y = y + amp * np.exp(-((tt - c) ** 2) / (2 * 0.0055 ** 2))
    return y


y_r = burst(1, [0.16, 0.31, 0.50, 0.64, 0.85])
y_v = burst(2, [0.20, 0.47, 0.71, 0.89], base=0.1, amp=0.55)
x0, x1 = 0.56, 1.28

ax.plot([x0, x1], [2.20, 2.20], color="#D9D9D9", lw=0.45, zorder=2)
ax.plot(x0 + tt * (x1 - x0), 2.30 + 0.075 * y_r, color=RED, lw=0.5, zorder=3)
txt(0.56, 2.44, "$r_{\\mathrm{imu}}$", fs=5.6, ha="left")

ax.plot([x0, x1], [1.765, 1.765], color="#D9D9D9", lw=0.45, zorder=2)
ax.plot(x0 + tt * (x1 - x0), 1.865 + 0.042 * y_v, color="#2E75B6", lw=0.5, zorder=3)
ax.plot(x0 + tt * (x1 - x0), 1.865 + 0.032 * y_r * 0.6 + 0.008, color="#548235",
        lw=0.45, zorder=3)
txt(0.56, 1.97, "$v_{\\mathrm{imu}}$", fs=5.6, ha="left")

# ------------------------------------------------------------ plus sign
ax.plot([0.69, 0.69], [1.42, 1.68], color=FILL, lw=3.4, solid_capstyle="butt", zorder=4)
ax.plot([0.56, 0.82], [1.55, 1.55], color=FILL, lw=3.4, solid_capstyle="butt", zorder=4)

# ------------------------------------------------------------ B visual
img("retina", 0.10, 0.82, 0.42, 1.14)
txt(0.10, 0.72, "MonocularTown", fs=5.2, ha="left")
txt(0.10, 0.64, "RGB", fs=5.2, ha="left")
img("v1stripes", 0.44, 0.84, 0.96, 1.16)
arw(0.96, 1.00, 1.05, 1.00, ms=3.6)
box(1.05, 0.89, 1.27, 1.11, "#FFE699", "#BF9000", lw=0.5)
txt(1.16, 1.00, "HART", fs=5.4)
txt(1.13, 0.78, "dual-stream", fs=5.0, ha="right")

ax.plot([1.16, 1.16], [0.89, 0.52], color="black", lw=0.65, zorder=3)
ax.plot([0.24, 1.30], [0.52, 0.52], color="black", lw=0.65, zorder=3)
arw(0.24, 0.56, 0.24, 0.52, ms=3.2)
arw(1.30, 0.56, 1.30, 0.52, ms=3.2)

txt(0.42, 0.43, "Dorsal stream", fs=5.1)
txt(0.42, 0.36, "(motion)", fs=4.8)
txt(1.06, 0.43, "Ventral stream", fs=5.1)
txt(1.06, 0.36, "(appearance)", fs=4.8)
txt(0.10, 0.28, "$V1\\!\\Rightarrow\\!MT\\!\\Rightarrow\\!MST$", fs=5.1, ha="left")
txt(0.74, 0.28, "$V1\\!\\Rightarrow\\!V2\\!\\Rightarrow\\!V4\\!\\Rightarrow\\!IT$", fs=4.9, ha="left")

# ------------------------------------------------------- column 2: temporal
panel(1.46, 0.20, 4.02, 2.96)
title("Temporal Processing", 2.74, 2.80, 7.2)

big_arrow(1.35, 1.44, 1.55)
big_arrow(4.03, 4.13, 1.55)

txt(2.05, 2.60, "LSTM", fs=6.0)
txt(2.05, 2.49, "Fixed-Gate", fs=6.0)
txt(3.36, 2.60, "Lightweight", fs=6.0)
txt(3.36, 2.49, "Attention Module", fs=6.0)

# LSTM block
in_x, out_x = 1.52, 2.52
rows = [2.36, 2.20, 2.04, 1.90]
for yy in rows:
    ax.add_patch(Circle((in_x, yy), 0.020, facecolor="white", edgecolor=DARK,
                        lw=0.5, zorder=4))
    ax.add_patch(Circle((out_x, yy), 0.020, facecolor="white", edgecolor=DARK,
                        lw=0.5, zorder=4))
box(1.66, 1.98, 2.40, 2.18, CYAN, TEAL, lw=0.6)
txt(2.03, 2.08, "Cell State", fs=5.6)
for yy in rows:
    ax.plot([in_x + 0.02, 1.66], [yy, 2.08], color="#9DB7DD", lw=0.35, zorder=3)
    ax.plot([2.40, out_x - 0.02], [2.08, yy], color="#9DB7DD", lw=0.35, zorder=3)

box(1.68, 2.22, 1.94, 2.34, CYAN, TEAL, lw=0.6)
txt(1.81, 2.28, "$i_0\\!=\\!0.55$", fs=5.2)
box(2.02, 2.22, 2.28, 2.34, CYAN, TEAL, lw=0.6)
txt(2.15, 2.28, "$f_0\\!=\\!0.60$", fs=5.2)
arw(1.81, 2.22, 1.81, 2.18, color=TEAL, ms=3.0)
arw(2.15, 2.22, 2.15, 2.18, color=TEAL, ms=3.0)
box(1.80, 1.74, 2.06, 1.86, CYAN, TEAL, lw=0.6)
txt(1.93, 1.80, "$o_0\\!=\\!0.92$", fs=5.2)
arw(1.93, 1.86, 1.93, 1.98, color=TEAL, ms=3.0)

# attention block
box(2.70, 2.04, 2.84, 2.14, "white", GREY, lw=0.45, rs=0.010)
txt(2.77, 2.09, "$F_t$", fs=5.0)
box(2.92, 2.18, 3.40, 2.40, "#B4C2EC", "#5B7BC4", lw=0.5)
txt(3.16, 2.325, "Global", fs=4.9, fontweight="bold")
txt(3.16, 2.245, "Branch", fs=4.9)
box(2.92, 1.80, 3.40, 2.02, "#DDDBB6", "#A6A45B", lw=0.5)
txt(3.16, 1.945, "Local", fs=4.9, fontweight="bold")
txt(3.16, 1.865, "Branch", fs=4.9)

ax.plot([2.84, 2.86], [2.09, 2.09], color=DARK, lw=0.45, zorder=3)
ax.plot([2.86, 2.86], [1.91, 2.29], color=DARK, lw=0.45, zorder=3)
arw(2.86, 2.29, 2.92, 2.29, color=DARK, ms=2.8)
arw(2.86, 1.91, 2.92, 1.91, color="#7F7F7F", ms=2.8, lw=0.45)

for yy, cc in [(2.29, DARK), (1.91, "#7F7F7F")]:
    ax.add_patch(Circle((3.50, yy), 0.019, facecolor="white", edgecolor=cc,
                        lw=0.45, zorder=4))
    ax.plot([3.488, 3.512], [yy - 0.011, yy + 0.011], color=cc, lw=0.4, zorder=5)
    ax.plot([3.488, 3.512], [yy + 0.011, yy - 0.011], color=cc, lw=0.4, zorder=5)
    arw(3.40, yy, 3.481, yy, color=cc, ms=2.6, lw=0.45)

ax.add_patch(Circle((3.58, 2.10), 0.022, facecolor="#8FDCCB", edgecolor=TEAL,
                    lw=0.45, zorder=4))
ax.plot([3.568, 3.592], [2.10, 2.10], color="black", lw=0.4, zorder=5)
ax.plot([3.58, 3.58], [2.088, 2.112], color="black", lw=0.4, zorder=5)
arw(3.519, 2.29, 3.565, 2.115, ms=2.6, lw=0.45)
arw(3.519, 1.91, 3.565, 2.085, ms=2.6, lw=0.45, color="#7F7F7F")

box(3.62, 2.05, 3.90, 2.15, "white", GREY, lw=0.45, rs=0.010)
txt(3.76, 2.10, "$F'_t$", fs=5.0)
arw(3.602, 2.10, 3.62, 2.10, color=TEAL, ms=2.6, lw=0.45)

# temporal features -> fusion
txt(2.66, 1.78, "Temporal", fs=5.6, ha="right")
txt(2.82, 1.78, "Features", fs=5.6, ha="left")
ax.annotate("", xy=(2.74, 1.60), xytext=(2.74, 1.74),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, lw=0.9,
                            color="black", shrinkA=0, shrinkB=0), zorder=4)

title("Complementary Fusion", 2.74, 1.53, 6.8)
xs = np.linspace(1.52, 3.96, 280)
mid = 2.74


def logistic(x, k):
    return 1.0 / (1.0 + np.exp(-k * (x - mid)))


y_hi = 1.44 - 0.26 * logistic(xs, 6.0)
y_lo = 1.14 + 0.26 * logistic(xs, 6.0)
ax.plot(xs, y_hi, color=RED, lw=1.05, zorder=3)
ax.plot(xs, y_lo, color="#1F1FB4", lw=1.05, zorder=3)
ax.plot([mid, mid], [1.08, 1.48], color="#1F1FB4", lw=0.45, ls=(0, (2, 2)), zorder=2)
txt(1.54, 1.02, "$\\omega_{vc}+\\omega_{\\mathrm{imu}}=1$", fs=5.2, ha="left",
    color="#1F1FB4")
txt(2.74, 1.02, "0.707", fs=5.2, fontweight="bold")
txt(3.94, 1.02, "$H_{LP}+H_{HP}=1$", fs=5.2, ha="right")

# hippocampal spatial cells
title("Hippocampal Spatial Cells", 2.74, 0.93, 6.4)
img("hdo", 1.72, 0.50, 2.06, 0.84)
txt(2.20, 0.66, "+", fs=8.5)
img("grid3d", 2.30, 0.48, 2.76, 0.86)
txt(2.90, 0.66, "$\\Rightarrow$", fs=7.5)
img("pose4dof", 3.00, 0.49, 3.40, 0.85)
txt(1.89, 0.44, "HD $\\psi,x,y,z$", fs=4.3)
txt(2.53, 0.44, "3D grid cell", fs=4.3)
txt(3.20, 0.44, "4-DoF pose", fs=4.3)

# ------------------------------------------------------- column 3: mapping
panel(4.14, 0.20, 5.38, 2.96)
title("Location & Mapping", 4.76, 2.80, 6.2)
img("carla", 4.17, 0.40, 5.35, 2.60)
txt(4.76, 0.32, "experience map", fs=5.6)

out = os.path.join(HERE, "..", "fig")
fig.savefig(os.path.join(out, "2_framework_v6.pdf"), bbox_inches="tight",
            pad_inches=0.01)
fig.savefig(os.path.join(out, "2_framework_v6.png"), dpi=520,
            bbox_inches="tight", pad_inches=0.01)
print("saved")
