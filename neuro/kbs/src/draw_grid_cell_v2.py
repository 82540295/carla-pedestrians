"""Redraw Fig. 3 (3D grid-cell network) at final print size.

Design rule: the figure is included with width=\\textwidth (6.9 in), so the
canvas is 6.9 in wide and every font size below is the size printed on paper.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
})

INK = "#263238"
GREY = "#546E7A"
PUR = "#6A1B9A"
PUR_L = "#F3E5F5"
ORG = "#EF6C00"
BLU = "#0277BD"

FIG_W, FIG_H = 6.9, 3.30
fig = plt.figure(figsize=(FIG_W, FIG_H))


def panel_title(ax, x, y, s, c):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7.0, fontweight="bold",
            color=c, ha="left", va="bottom")


# ===================================================== (a) activity packet ====
axa = fig.add_axes([0.008, 0.04, 0.315, 0.86])
axa.set_xlim(0, 1); axa.set_ylim(0, 1); axa.axis("off")
panel_title(axa, 0.02, 0.95, "(a)  activity packet $A^{\\mathrm{g}}_t$", PUR)

N = 36
cx, cy = 17.5, 17.5
gx = np.arange(N)[None, :] - cx
gy = np.arange(N)[:, None] - cy
A = np.exp(-(gx ** 2 + gy ** 2) / (2 * 5.0 ** 2))
A /= A.sum()

axa.imshow(A ** 0.30, extent=(0.16, 0.72, 0.52, 0.94), cmap="magma", aspect="auto",
           zorder=2, origin="lower")
for g in range(0, N + 1, 6):
    xf = 0.16 + 0.56 * g / N
    yf = 0.52 + 0.42 * g / N
    axa.plot([xf, xf], [0.52, 0.94], color="white", lw=0.25, alpha=0.35, zorder=3)
    axa.plot([0.16, 0.72], [yf, yf], color="white", lw=0.25, alpha=0.35, zorder=3)
axa.add_patch(Rectangle((0.16, 0.52), 0.56, 0.42, fill=False, ec=PUR, lw=0.6, zorder=4))
axa.plot([0.16 + 0.56 * cx / N], [0.52 + 0.42 * cy / N], "+", ms=6, mew=0.9,
         color="white", zorder=6)
axa.plot([0.16 + 0.56 * cx / N], [0.52 + 0.42 * cy / N], "o", ms=2.4, mfc="none",
         mec="white", mew=0.7, zorder=6)

axa.text(0.44, 0.505, "$x$", fontsize=5.6, ha="center", va="top", color=GREY)
axa.text(0.145, 0.73, "$y$", fontsize=5.6, ha="right", va="center", color=GREY,
         rotation=90)
axa.text(0.71, 0.925, "slice at $\\hat z_t$", fontsize=4.8, ha="right", va="top",
         color="white")

axa.text(0.44, 0.455, r"one packet, $\sigma\approx5$ cells", fontsize=5.4,
         ha="center", va="top", color=INK)
axa.text(0.02, 0.385,
         r"$A^{\mathrm{g}}_t\in\mathbb{R}^{36\times36\times36}$, mass $=1$",
         fontsize=5.2, ha="left", va="top", color=INK)
axa.text(0.02, 0.305,
         "readout is the centre of mass\nof this packet:",
         fontsize=5.2, ha="left", va="top", color=INK)
axa.text(0.02, 0.215,
         r"$\hat{\mathbf{p}}_t=\sum_{i,j,k}\mathbf{c}_{i,j,k}"
         r"A^{\mathrm{g}}_{i,j,k}\,/\sum_{i,j,k}A^{\mathrm{g}}_{i,j,k}$",
         fontsize=5.4, ha="left", va="top", color=PUR)
axa.text(0.02, 0.115,
         "no place cell is needed: the bump\ncentre carries the place code",
         fontsize=5.0, ha="left", va="top", color=GREY)

# ================================================== (b) excitation kernel ====
axb = fig.add_axes([0.335, 0.04, 0.30, 0.86])
axb.set_xlim(0, 1); axb.set_ylim(0, 1); axb.axis("off")
panel_title(axb, 0.02, 0.95, "(b)  kernel $\\mathcal{K}^{\\mathrm{g}}$ on a torus", PUR)

K = 7
s = 1.5
pos = np.arange(K) - K // 2
one = np.exp(-pos ** 2 / (2 * s ** 2))
K3 = np.outer(one, one)
view = np.tile(K3, (3, 3))[K - 4:2 * K + 4, K - 4:2 * K + 4]

axb.imshow(view, extent=(0.10, 0.90, 0.46, 0.88), cmap="Blues", aspect="auto",
           zorder=2, origin="lower")
axb.add_patch(Rectangle((0.10 + 0.80 * 4 / 15, 0.46 + 0.42 * 4 / 15),
                        0.80 * 7 / 15, 0.42 * 7 / 15,
                        fill=False, ec=BLU, lw=0.8, zorder=5))
axb.text(0.50, 0.885, "one cell's $7\\times7$ footprint, $\\sigma=1.5$",
         fontsize=5.0, ha="center", va="bottom", color=GREY)

axb.annotate("", xy=(0.02, 0.67), xytext=(0.10, 0.67),
             arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ORG, mutation_scale=4))
axb.annotate("", xy=(0.98, 0.67), xytext=(0.90, 0.67),
             arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ORG, mutation_scale=4))
axb.text(0.50, 0.405, "index arithmetic wraps: neighbours of $i{=}0$ sit at $i{=}35$",
         fontsize=5.0, ha="center", va="top", color=ORG)
axb.text(0.02, 0.315,
         r"$\mathcal{K}^{\mathrm{g}}_{a,b,c}=\prod_{u\in\{a,b,c\}}"
         r"\mathcal{N}(u;0,\sigma)$",
         fontsize=5.6, ha="left", va="top", color=INK)
axb.text(0.02, 0.240,
         "separable, so the 3D convolution\nis three 1-D passes",
         fontsize=5.0, ha="left", va="top", color=GREY)
axb.text(0.02, 0.160,
         r"$7\times7\times7$ excitation, $\sigma=1.5$",
         fontsize=5.2, ha="left", va="top", color=INK)
axb.text(0.02, 0.105,
         r"$5\times5\times5$ inhibition, $\sigma=2$",
         fontsize=5.2, ha="left", va="top", color=INK)
axb.text(0.02, 0.050,
         "the ratio fixes one stable bump",
         fontsize=5.0, ha="left", va="top", color=GREY)

# ================================================== (c) the update chain =====
axc = fig.add_axes([0.650, 0.03, 0.345, 0.90])
axc.set_xlim(0, 100); axc.set_ylim(0, 100); axc.axis("off")
panel_title(axc, 0.0, 0.96, "(c)  one frame of the attractor", PUR)


def chain_box(x, y, w, h, txt, fc="white", ec=PUR, fs=5.3, bold=False):
    axc.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=0.8",
                                 facecolor=fc, edgecolor=ec, lw=0.6, zorder=3))
    axc.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
             color=INK, zorder=4,
             fontweight="bold" if bold else "normal", linespacing=1.35)


def chain_arrow(x, y0, y1, c=PUR):
    axc.annotate("", xy=(x, y1), xytext=(x, y0),
                 arrowprops=dict(arrowstyle="-|>", lw=0.7, color=c,
                                 mutation_scale=5, shrinkA=0, shrinkB=0))


X, W = 6.0, 88.0
chain_box(X, 84.0, W, 10.0, r"fused kinematics $\mathbf{v}^{\mathrm{f}}_t$, "
                           r"$\omega^{\mathrm{f}}_t$", fc="#E1F5FE", ec=BLU, fs=5.2)
chain_box(X, 69.0, W, 10.0, r"shift $\lfloor\gamma\,v^{\mathrm{f}}\Delta t\rfloor$ "
                           r"cells along $x,y,z$", fs=5.0)
chain_box(X, 50.0, W, 13.5, "excite $\\mathcal{K}^{\\mathrm{g}}$, then inhibit\n"
                            r"$[\,\cdot-\theta_g]_+$ and renormalise", fs=5.0)
chain_box(X, 33.0, W, 11.5, r"packet $A^{\mathrm{g}}_t$, still one bump", fs=5.0)
chain_box(X, 16.0, W, 11.5, r"readout $\hat{\mathbf{p}}_t$, $\hat\psi_t$", fs=5.0)

chain_arrow(X + W / 2, 84.0, 79.2)
chain_arrow(X + W / 2, 69.0, 63.7)
chain_arrow(X + W / 2, 50.0, 44.7)
chain_arrow(X + W / 2, 33.0, 27.7)

axc.text(X, 12.5, "a matched template injects $E_0(30-e^{1.2d_m})/30$\n"
                  "at its recorded cell (off in the deployed system)",
         fontsize=4.7, color=GREY, ha="left", va="top", linespacing=1.5)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig",
                   "3d_grid_cell_network_v2.pdf")
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=420, bbox_inches="tight", pad_inches=0.01)
print("saved", os.path.abspath(OUT))
