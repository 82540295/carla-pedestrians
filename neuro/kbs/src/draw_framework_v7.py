# -*- coding: utf-8 -*-
"""Fig.1 on the original three-column layout, with the three columns close to
equal width as in the original figure (35:33:30).  Column 1 holds Vestibular
System above Visual Cortex, joined by the blue plus sign; column 2 is Temporal
Processing; column 3 is Location & Mapping.  Only the collisions are fixed and
the symbols carry real subscripts.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle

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
            bbox=dict(boxstyle="square,pad=0.20", facecolor="white",
                      edgecolor=BLUE, linewidth=0.75, linestyle=(0, (1.1, 1.1))))


def txt(x, y, s, fs=5.4, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, zorder=5, **kw)


def arw(x0, y0, x1, y1, lw=0.65, color=DARK, ms=4.0, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=ms,
                                lw=lw, color=color, shrinkA=0, shrinkB=0,
                                linestyle=ls))


def big_arrow(x0, x1, y):
    h = 0.070
    ax.add_patch(Polygon([[x0, y - h], [x1 - 0.045, y - h], [x1 - 0.045, y - 1.55 * h],
                          [x1, y], [x1 - 0.045, y + 1.55 * h], [x1 - 0.045, y + h],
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


AXC = "#9A9A9A"


def axes_frame(x0, y0, x1, y1, ticks):
    for xa, ya, xb, yb in [(x0, y0, x0, y1), (x0, y0, x1, y0),
                           (x1, y0, x1, y1), (x0, y1, x1, y1)]:
        ax.plot([xa, xb], [ya, yb], color=AXC, lw=0.32, zorder=2)
    for yy, lab in ticks:
        ax.plot([x0, x0 + 0.010], [yy, yy], color=AXC, lw=0.28, zorder=3)
        ax.text(x0 - 0.005, yy, lab, fontsize=3.0, ha="right", va="center",
                color="#404040", zorder=5)
    n = 6
    for i in range(1, n):
        xx = x0 + (x1 - x0) * i / n
        ax.plot([xx, xx], [y0, y0 + 0.008], color=AXC, lw=0.26, zorder=3)


def legend(x, y, items, fs=2.9):
    for i, (lab, col) in enumerate(items):
        xx = x + i * 0.100
        ax.add_patch(Rectangle((xx, y - 0.006), 0.009, 0.012, facecolor=col,
                               edgecolor="none", zorder=6))
        ax.text(xx + 0.012, y, lab, fontsize=fs, ha="left", va="center",
                color="#404040", zorder=6)


# ------------------------------------------------------- column 1: two panels
panel(0.04, 1.70, 1.72, 2.96)
panel(0.04, 0.20, 1.72, 1.40)

title("Vestibular System", 0.88, 2.80, 6.8)
title("Visual Cortex", 0.88, 1.23, 7.0)

# ------------------------------------------------------------ A vestibular
ax.add_patch(Circle((0.24, 2.30), 0.155, facecolor="none", edgecolor="black", lw=0.6))
box(0.212, 2.245, 0.268, 2.355, "#DCE6F2", "black", lw=0.45, rs=0.02)
txt(0.24, 2.53, "Cupula", fs=5.4)
arw(0.398, 2.30, 0.535, 2.30, ms=3.6)

box(0.09, 1.88, 0.44, 1.905, "#DCE6F2", "black", lw=0.45, rs=0.008)
box(0.09, 1.79, 0.44, 1.815, "#DCE6F2", "black", lw=0.45, rs=0.008)
for i in range(8):
    xx = 0.112 + i * 0.0425
    ax.plot([xx, xx], [1.815, 1.88], color="black", lw=0.32, zorder=3)
    ax.add_patch(Circle((xx, 1.868), 0.0066, facecolor="#808080",
                        edgecolor="none", zorder=4))
txt(0.09, 1.97, "Otolith", fs=5.4, ha="left")
arw(0.46, 1.845, 0.535, 1.845, ms=3.6)

tt = np.linspace(0, 1, 260)


def burst(seed, centres, base=0.0, amp=0.8):
    r = np.random.default_rng(seed)
    y = r.normal(base, 0.04, tt.size)
    for c in centres:
        y = y + amp * np.exp(-((tt - c) ** 2) / (2 * 0.0055 ** 2))
    return y


y_r = burst(1, [0.16, 0.31, 0.50, 0.64, 0.85])
y_v = burst(2, [0.20, 0.47, 0.71, 0.89], base=0.1, amp=0.55)

x0, x1 = 0.575, 1.475
axes_frame(0.545, 2.15, 1.50, 2.45, [(2.16, "-25"), (2.44, "0")])
legend(0.605, 2.418, [("gx", "#C00000"), ("gy", "#FF6B4A"), ("gz", "#8B1A1A")])
ax.plot(x0 + tt * (x1 - x0), 2.295 + 0.058 * y_r, color=RED, lw=0.50, zorder=3)
txt(1.505, 2.33, "$r_{\\mathrm{imu}}$", fs=4.4, ha="left")

axes_frame(0.545, 1.72, 1.50, 2.02, [(1.73, "-25"), (1.87, "0"), (2.01, "25")])
legend(0.605, 1.988, [("ax", "#2E75B6"), ("ay", "#FFC000"), ("az", "#2E9C8F")])
ax.plot(x0 + tt * (x1 - x0), 1.860 + 0.032 * y_v, color="#2E75B6", lw=0.48, zorder=3)
ax.plot(x0 + tt * (x1 - x0), 1.860 + 0.024 * y_r * 0.6 + 0.006, color="#548235",
        lw=0.42, zorder=3)
txt(1.505, 1.86, "$v_{\\mathrm{imu}}$", fs=4.4, ha="left")

# ------------------------------------------------------------ plus sign
ax.plot([0.88, 0.88], [1.44, 1.66], color=FILL, lw=3.6, solid_capstyle="butt", zorder=4)
ax.plot([0.74, 1.02], [1.55, 1.55], color=FILL, lw=3.6, solid_capstyle="butt", zorder=4)

# ------------------------------------------------------------ B visual
img("retina", 0.09, 0.82, 0.44, 1.14)
txt(0.09, 0.72, "MonocularTown", fs=5.4, ha="left")
txt(0.09, 0.64, "RGB", fs=5.4, ha="left")
img("v1stripes", 0.46, 0.84, 1.02, 1.16)
arw(1.02, 1.00, 1.11, 1.00, ms=3.8)
box(1.11, 0.89, 1.36, 1.11, "#FFE699", "#BF9000", lw=0.5)
txt(1.235, 1.00, "HART", fs=5.6)
txt(1.21, 0.78, "dual-stream", fs=5.1, ha="right")

ax.plot([1.245, 1.245], [0.89, 0.50], color="black", lw=0.65, zorder=3)
ax.plot([0.26, 1.40], [0.50, 0.50], color="black", lw=0.65, zorder=3)
arw(0.26, 0.545, 0.26, 0.50, ms=3.4)
arw(1.40, 0.545, 1.40, 0.50, ms=3.4)

txt(0.47, 0.415, "Dorsal stream", fs=5.3)
txt(0.47, 0.345, "(motion)", fs=5.0)
txt(1.18, 0.415, "Ventral stream", fs=5.3)
txt(1.18, 0.345, "(appearance)", fs=5.0)
txt(0.09, 0.265, "$V1\\!\\Rightarrow\\!MT\\!\\Rightarrow\\!MST$", fs=5.3, ha="left")
txt(0.80, 0.265, "$V1\\!\\Rightarrow\\!V2\\!\\Rightarrow\\!V4\\!\\Rightarrow\\!IT$",
    fs=4.9, ha="left")

# ------------------------------------------------------- column 2: temporal
panel(1.82, 0.20, 3.62, 2.96)
title("Temporal Processing", 2.72, 2.80, 6.8)

big_arrow(1.735, 1.815, 1.55)
big_arrow(3.635, 3.715, 1.55)

txt(2.00, 2.61, "LSTM", fs=5.8)
txt(2.00, 2.50, "Fixed-Gate", fs=5.8)
txt(3.26, 2.61, "Lightweight", fs=5.4)
txt(3.26, 2.50, "Attention Module", fs=5.4)

# LSTM block
in_x, out_x = 1.88, 2.60
rows = [2.36, 2.21, 2.06, 1.92]
for yy in rows:
    ax.add_patch(Circle((in_x, yy), 0.019, facecolor="white", edgecolor=DARK,
                        lw=0.5, zorder=4))
    ax.add_patch(Circle((out_x, yy), 0.019, facecolor="white", edgecolor=DARK,
                        lw=0.5, zorder=4))
box(1.98, 1.98, 2.52, 2.18, CYAN, TEAL, lw=0.6)
txt(2.25, 2.08, "Cell State", fs=5.3)
for yy in rows:
    ax.plot([in_x + 0.019, 1.98], [yy, 2.08], color="#9DB7DD", lw=0.35, zorder=3)
    ax.plot([2.52, out_x - 0.019], [2.08, yy], color="#9DB7DD", lw=0.35, zorder=3)

box(1.99, 2.22, 2.23, 2.34, CYAN, TEAL, lw=0.6)
txt(2.11, 2.28, "$i_0\\!=\\!0.55$", fs=4.9)
box(2.28, 2.22, 2.52, 2.34, CYAN, TEAL, lw=0.6)
txt(2.40, 2.28, "$f_0\\!=\\!0.60$", fs=4.9)
arw(2.11, 2.22, 2.11, 2.18, color=TEAL, ms=2.9)
arw(2.40, 2.22, 2.40, 2.18, color=TEAL, ms=2.9)
box(2.13, 1.74, 2.37, 1.86, CYAN, TEAL, lw=0.6)
txt(2.25, 1.80, "$o_0\\!=\\!0.92$", fs=4.9)
arw(2.25, 1.86, 2.25, 1.98, color=TEAL, ms=2.9)

# attention block
box(2.64, 2.04, 2.79, 2.14, "white", GREY, lw=0.45, rs=0.010)
txt(2.715, 2.09, "$F_t$", fs=4.6)
box(2.83, 2.19, 3.33, 2.41, "#B4C2EC", "#5B7BC4", lw=0.5)
txt(3.08, 2.335, "Global", fs=4.7, fontweight="bold")
txt(3.08, 2.245, "Branch", fs=4.7)
box(2.83, 1.79, 3.33, 2.01, "#DDDBB6", "#A6A45B", lw=0.5)
txt(3.08, 1.935, "Local", fs=4.7, fontweight="bold")
txt(3.08, 1.845, "Branch", fs=4.7)

ax.plot([2.79, 2.81], [2.09, 2.09], color=DARK, lw=0.45, zorder=3)
ax.plot([2.81, 2.81], [1.90, 2.30], color=DARK, lw=0.45, zorder=3)
arw(2.81, 2.30, 2.83, 2.30, color=DARK, ms=2.7)
arw(2.81, 1.90, 2.83, 1.90, color="#7F7F7F", ms=2.7, lw=0.45)

for yy, cc in [(2.30, DARK), (1.90, "#7F7F7F")]:
    ax.add_patch(Circle((3.40, yy), 0.018, facecolor="white", edgecolor=cc,
                        lw=0.45, zorder=4))
    ax.plot([3.390, 3.410], [yy - 0.010, yy + 0.010], color=cc, lw=0.4, zorder=5)
    ax.plot([3.390, 3.410], [yy + 0.010, yy - 0.010], color=cc, lw=0.4, zorder=5)
    arw(3.33, yy, 3.382, yy, color=cc, ms=2.5, lw=0.45)

ax.add_patch(Circle((3.435, 2.10), 0.020, facecolor="#8FDCCB", edgecolor=TEAL,
                    lw=0.45, zorder=4))
ax.plot([3.425, 3.445], [2.10, 2.10], color="black", lw=0.4, zorder=5)
ax.plot([3.435, 3.435], [2.090, 2.110], color="black", lw=0.4, zorder=5)
arw(3.418, 2.30, 3.424, 2.113, ms=2.5, lw=0.45)
arw(3.418, 1.90, 3.424, 2.087, ms=2.5, lw=0.45, color="#7F7F7F")

box(3.465, 2.04, 3.605, 2.16, "white", GREY, lw=0.45, rs=0.010)
txt(3.535, 2.10, "$F'_t$", fs=4.6)

# temporal features -> fusion
txt(3.30, 1.705, "Temporal Features", fs=4.8)
ax.annotate("", xy=(3.30, 1.575), xytext=(3.30, 1.665),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=6.0, lw=0.85,
                            color="black", shrinkA=0, shrinkB=0), zorder=4)

title("Complementary Fusion", 2.72, 1.52, 6.6)
xs = np.linspace(1.88, 3.56, 280)
mid = 2.72


def logistic(x, k):
    return 1.0 / (1.0 + np.exp(-k * (x - mid)))


y_hi = 1.43 - 0.25 * logistic(xs, 6.2)
y_lo = 1.14 + 0.25 * logistic(xs, 6.2)
ax.plot(xs, y_hi, color=RED, lw=1.05, zorder=3)
ax.plot(xs, y_lo, color="#1F1FB4", lw=1.05, zorder=3)
ax.plot([mid, mid], [1.08, 1.47], color="#1F1FB4", lw=0.45, ls=(0, (2, 2)), zorder=2)
txt(1.89, 1.02, "$\\omega_{vc}+\\omega_{\\mathrm{imu}}=1$", fs=5.0, ha="left",
    color="#1F1FB4")
txt(2.72, 1.02, "0.707", fs=5.0, fontweight="bold")
txt(3.55, 1.02, "$H_{LP}+H_{HP}=1$", fs=5.0, ha="right")

# hippocampal spatial cells
title("Hippocampal Spatial Cells", 2.72, 0.93, 6.0)
img("hdo", 1.94, 0.50, 2.26, 0.84)
txt(2.38, 0.67, "+", fs=8.5)
img("grid3d", 2.44, 0.48, 2.86, 0.86)
txt(2.97, 0.67, "$\\Rightarrow$", fs=7.0)
img("pose4dof", 3.04, 0.49, 3.40, 0.85)
txt(2.10, 0.435, "HD $\\psi,x,y,z$", fs=4.1)
txt(2.65, 0.435, "3D grid cell", fs=4.1)
txt(3.22, 0.435, "4-DoF pose", fs=4.1)

# ------------------------------------------------------- column 3: mapping
panel(3.72, 0.20, 5.38, 2.96)
title("Location & Mapping", 4.55, 2.80, 6.2)
img("carla", 3.75, 0.40, 5.35, 2.60)
txt(4.55, 0.315, "experience map", fs=5.6)

out = os.path.join(HERE, "..", "fig")
fig.savefig(os.path.join(out, "2_framework_v7.pdf"), bbox_inches="tight",
            pad_inches=0.01)
fig.savefig(os.path.join(out, "2_framework_v7.png"), dpi=520,
            bbox_inches="tight", pad_inches=0.01)
print("saved")
