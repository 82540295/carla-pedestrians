# -*- coding: utf-8 -*-
"""Fig.1 taken straight from the original figure, with only two edits:
the panel title boxes are redrawn so no line cuts through the text, and the
inertial symbols carry real subscripts instead of an underscore glyph.
Everything else is the original raster.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))

SRC = os.path.abspath(os.path.join(HERE, "..", "fig", "other",
                                   "2_framework_ppt_old.pdf"))
import pypdfium2 as pdfium

BASE = pdfium.PdfDocument(SRC)[0].render(scale=4).to_pil().convert("RGB")
PW, PH = 960.0, 540.0
W = 5.417
K = W / PW
H = PH * K

BLUE = "#2E6EB4"
GREYFILL = "#EFEFEF"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

ax.imshow(BASE, extent=[0, W, 0, H], aspect="auto", zorder=1,
          interpolation="lanczos")


def X(p):
    return p * K


def Y(p):
    """p is measured from the top edge, in points of the 960x540 canvas."""
    return (PH - p) * K


def blank(x0, y0, x1, y1):
    ax.add_patch(Rectangle((X(x0), Y(y1)), X(x1) - X(x0), Y(y0) - Y(y1),
                           facecolor="white", edgecolor="none", zorder=7))


def tbox(text, x0, y0, x1, y1, fs):
    ax.add_patch(FancyBboxPatch((X(x0), Y(y1)), X(x1) - X(x0), Y(y0) - Y(y1),
                                boxstyle="round,pad=0,rounding_size=0.022",
                                facecolor=GREYFILL, edgecolor=BLUE, lw=0.85,
                                linestyle=(0, (2.0, 1.2)), zorder=8))
    ax.text(X((x0 + x1) / 2.0), Y((y0 + y1) / 2.0), text, fontsize=fs,
            fontweight="bold", family="sans-serif", ha="center", va="center",
            color="black", zorder=9)


# ---------------------------------------------------------------- title boxes
blank(93, 85.5, 261, 109)
tbox("Vestibular System", 96, 86.5, 258, 106.5, 5.9)

blank(112, 249, 243, 273)
tbox("Visual Cortex", 115, 251, 240, 271, 5.8)

blank(435, 85.5, 654, 109)
tbox("Temporal Processing", 438, 86.5, 651, 107, 6.9)

blank(439, 235, 650, 259)
tbox("Complementary Fusion", 442, 237, 647, 257, 6.4)

blank(438, 314, 676, 353)
tbox("Hippocampal Spatial Cells", 441, 330, 673, 351, 5.9)

blank(754, 91, 899, 112)
tbox("Location & Mapping", 757, 93, 896, 110, 4.9)

# ------------------------------------------------------- inertial subscripts
blank(283, 130, 330, 148)
ax.text(X(306.5), Y(139.0), "$r_{\\mathrm{imu}}$", fontsize=6.6, ha="center",
        va="center", zorder=9)
blank(278, 172, 329, 189)
ax.text(X(303.5), Y(180.5), "$v_{\\mathrm{imu}}$", fontsize=6.6, ha="center",
        va="center", zorder=9)

# ---------------------------------------------------- arrow into hippocampal
ax.annotate("", xy=(X(548.5), Y(328.0)), xytext=(X(548.5), Y(315.5)),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=1.9, lw=0.55,
                            color="black", shrinkA=0, shrinkB=0), zorder=9)

out = os.path.join(HERE, "..", "fig")
fig.savefig(os.path.join(out, "2_framework_v8.pdf"), facecolor="white")
fig.savefig(os.path.join(out, "2_framework_v8.png"), dpi=520,
            facecolor="white")
print("saved", W, H)







