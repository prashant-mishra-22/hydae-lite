# make_architecture.py — run from project root
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import matplotlib.patches as mpatches
import os

os.makedirs("images", exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 7))
ax.set_xlim(0, 16)
ax.set_ylim(0, 7)
ax.axis("off")

# -------- colour palette --------
C_INPUT   = "#E8EAF6"
C_FROZEN  = "#B3E5FC"
C_TRAIN   = "#FFCCBC"
C_HYP     = "#C8E6C9"
C_DIFF    = "#FFF9C4"
C_DIFF_FR = "#FFF59D"

def badge(x, y, kind):
    """Draw a small coloured circle badge: 'F' frozen (blue), 'T' trainable (orange)."""
    if kind == "F":
        color, label = "#1565C0", "F"      # deep blue = frozen
    elif kind == "T":
        color, label = "#E65100", "T"      # deep orange = trainable
    else:
        return
    ax.add_patch(Circle((x, y), radius=0.14, facecolor=color,
                        edgecolor="white", linewidth=1.2, zorder=5))
    ax.text(x, y, label, ha="center", va="center",
            fontsize=7, color="white", fontweight="bold", zorder=6)

def box(x, y, w, h, text, color, frozen=None, bold=False):
    """Draw a rounded box; `frozen=True` adds an 'F' badge, `frozen=False` adds a 'T' badge."""
    box_patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=1.2, edgecolor="#333333", facecolor=color,
    )
    ax.add_patch(box_patch)
    ax.text(x + w/2, y + h/2, text,
            ha="center", va="center", fontsize=9,
            fontweight="bold" if bold else "normal")
    if frozen is True:
        badge(x + w - 0.1, y + h - 0.1, "F")
    elif frozen is False:
        badge(x + w - 0.1, y + h - 0.1, "T")

def arrow(x1, y1, x2, y2, color="#333333", style="-|>", lw=1.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=14,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
    ))

# -------- top row: semantic pipeline --------
box(0.2, 5.6, 1.1, 0.8, "Input image\n224×224×3", C_INPUT, bold=True)
box(1.7, 5.6, 1.5, 0.8, "TinyCLIP\nViT-8M/16", C_FROZEN, frozen=True)
box(3.6, 5.6, 1.1, 0.8, "MLP\n3-layer", C_TRAIN, frozen=False)
box(5.0, 5.6, 1.4, 0.8, "Transformer\nEncoder (3L)", C_TRAIN, frozen=False)
box(6.8, 5.6, 1.2, 0.8, "Hyp Linear\n(exp₀)", C_HYP, frozen=False)
box(8.3, 5.6, 1.1, 0.8, "Hyperbolic\nDisk", C_HYP, bold=True)
box(9.7, 5.6, 1.2, 0.8, "Hyp Decoder\n(log₀)", C_HYP, frozen=False)
box(11.2, 5.6, 1.4, 0.8, "Transformer\nDecoder (18L)", C_TRAIN, frozen=False)
box(12.9, 5.6, 1.0, 0.8, "c′ proj\n→ 768", C_TRAIN, frozen=False)

for x1, x2 in [(1.3, 1.7), (3.2, 3.6), (4.7, 5.0), (6.4, 6.8),
               (8.0, 8.3), (9.4, 9.7), (10.9, 11.2), (12.6, 12.9)]:
    arrow(x1, 6.0, x2, 6.0)

ax.text(0.75, 6.6, "x", fontsize=11, fontweight="bold")
ax.text(3.05, 6.6, "c (512)", fontsize=9, style="italic", color="#444")
ax.text(5.35, 6.6, "256-d", fontsize=9, style="italic", color="#444")
ax.text(8.55, 6.6, "c_h", fontsize=10, fontweight="bold")
ax.text(11.55, 6.6, "c′ (512)", fontsize=9, style="italic", color="#444")

# -------- bottom row: diffusion pipeline --------
box(0.2, 2.0, 1.1, 0.8, "Input image\n224×224×3", C_INPUT, bold=True)
box(1.7, 2.0, 1.5, 0.8, "TAESD\n(Tiny VAE)", C_FROZEN, frozen=True)
box(3.6, 2.0, 1.1, 0.8, "z₀\n4×28×28", C_DIFF)
box(5.0, 2.0, 1.1, 0.8, "Add noise\n→ z_t", C_DIFF)
box(6.6, 2.0, 2.6, 0.8, "bk-sdm-tiny UNet\n(conditioned on c′)", C_DIFF_FR, frozen=True)
box(9.7, 2.0, 1.3, 0.8, "Noise\nprediction", C_DIFF)
box(11.5, 2.0, 1.5, 0.8, "TAESD\ndecode → x′", C_FROZEN, frozen=True)

for x1, x2 in [(1.3, 1.7), (3.2, 3.6), (4.7, 5.0), (6.1, 6.6), (9.2, 9.7), (11.0, 11.5)]:
    arrow(x1, 2.4, x2, 2.4)

# -------- cross-link: c′ proj → UNet --------
arrow(13.4, 5.6, 8.0, 2.8, color="#C62828", lw=2.0, rad=-0.25)
ax.text(10.8, 4.1, "c′  (conditioning)", fontsize=9, color="#C62828",
        fontweight="bold", style="italic")

# -------- loss arrow --------
arrow(10.35, 2.0, 10.35, 1.4, color="#6A1B9A", lw=1.8)
box(9.5, 0.6, 1.7, 0.7, "MSE(ε̂, ε)", "#E1BEE7", bold=True)

# -------- legend (drawn patches, no emoji) --------
legend_items = [
    mpatches.Patch(facecolor="#1565C0", edgecolor="white", label="Frozen  (F badge, FP16)"),
    mpatches.Patch(facecolor="#E65100", edgecolor="white", label="Trainable (T badge, FP32)"),
    mpatches.Patch(facecolor=C_HYP,     edgecolor="#333", label="Hyperbolic ops"),
    mpatches.Patch(facecolor=C_DIFF_FR, edgecolor="#333", label="Frozen diffusion"),
]
ax.legend(handles=legend_items, loc="upper right", fontsize=8,
          frameon=True, edgecolor="#333", ncol=4,
          bbox_to_anchor=(1.0, 0.98))

# -------- stage shading --------
ax.axhspan(5.3, 6.8, alpha=0.04, color="#1976D2")
ax.axhspan(1.7, 3.0, alpha=0.04, color="#F57C00")
ax.text(0.3, 6.7, "Stage I + II — semantic / hyperbolic path",
        fontsize=9, color="#1976D2", fontweight="bold")
ax.text(0.3, 2.95, "Diffusion branch — reconstruction objective",
        fontsize=9, color="#F57C00", fontweight="bold")

plt.tight_layout()
plt.savefig("images/architecture_hypdae_lite.png", dpi=200, bbox_inches="tight")
plt.show()
print("✓ Saved images/architecture_hypdae_lite.png")
